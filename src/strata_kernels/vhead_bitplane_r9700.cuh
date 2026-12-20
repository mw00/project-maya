// Copyright (c) 2026 Niko1221 and the Strata contributors
// SPDX-License-Identifier: MIT
//
// src/kernels/cuda/vhead_bitplane_r9700.cuh - Radeon AI PRO R9700 (gfx1201, Wave32 INT8 WMMA 16x16x16)
// exact 2-stage Cauchy-Schwarz Bit-Plane LM head repack & Stage 1 kernels (Q8_0, Q6_K, Q4_K, Q5_K).
// Included only from vhead_bitplane.cu under #if defined(__HIPCC__) && !defined(STRATA_HIP_GFX906).
#pragma once

#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx1200__) || defined(__gfx1201__))
#define STRATA_VHEAD_GFX12 1
#define STRATA_VHEAD_GFX11 0
#define STRATA_VHEAD_HIP_WMMA 1
using vhr_i8x8_t  = int __attribute__((ext_vector_type(2)));
using vhr_i32x8_t = int __attribute__((ext_vector_type(8)));
__device__ __forceinline__ vhr_i32x8_t vhr_wmma_s8(vhr_i8x8_t a, vhr_i8x8_t b, vhr_i32x8_t c) {
    return __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a, true, b, c, false);
}
#elif defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx1100__) || defined(__gfx1101__) || \
      defined(__gfx1102__) || defined(__gfx1103__) || defined(__gfx1150__) || defined(__gfx1151__))
#define STRATA_VHEAD_GFX12 0
#define STRATA_VHEAD_GFX11 1
#define STRATA_VHEAD_HIP_WMMA 1
using vhr_i8x16_t = int __attribute__((ext_vector_type(4)));
using vhr_i32x8_t = int __attribute__((ext_vector_type(8)));
__device__ __forceinline__ vhr_i32x8_t vhr_wmma_s8_g11(vhr_i8x16_t a, vhr_i8x16_t b, vhr_i32x8_t c) {
    return __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a, true, b, c, false);
}
#else
#define STRATA_VHEAD_GFX12 0
#define STRATA_VHEAD_GFX11 0
#define STRATA_VHEAD_HIP_WMMA 0
#endif

// ---- gfx1201 Wave32 WMMA 16x16x16 Repack Kernels ----
// Lane (hi, l16) owns row = tile * 16 + l16:
//   pk.x = 8 4-bit nibbles for k = 8*hi .. 8*hi+7
//   pk.y = 8 4-bit nibbles for k = 16 + 8*hi .. 16 + 8*hi+7
__global__ void repack_q8_0_r97_kernel(const uint8_t* __restrict__ src, uint2* __restrict__ hi_tiled,
                                       uint16_t* __restrict__ d_tiled, uint16_t* __restrict__ rho_sb,
                                       int n_in, int n_out) {
    const int tile = (int) blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    const int n_tiles = (n_out + 15) >> 4;
    if (tile >= n_tiles) return;
    const int lane = threadIdx.x & 31;
    const int l16 = lane & 15;
    const int hi  = lane >> 4;
    const int nb  = n_in >> 5;
    const int bpg = nb / kRhoGroups;
    const int r   = tile * 16 + l16;
    const bool valid = r < n_out;
    const uint8_t* rsrc = src + (size_t) (valid ? r : 0) * (size_t) nb * 34u;

    for (int grp = 0; grp < kRhoGroups; ++grp) {
        double err_sq = 0.0;
        const int b_end = (grp + 1) * bpg;
        for (int b = grp * bpg; b < b_end; ++b) {
            uint32_t px = 0u, py = 0u;
            if (valid) {
                const uint8_t* blk = rsrc + (size_t) b * 34u;
                const uint16_t d_bits = (uint16_t) blk[0] | ((uint16_t) blk[1] << 8);
                const int8_t* qs = reinterpret_cast<const int8_t*>(blk + 2);
                const uint16_t p0 = pack_q8_hi4(qs, 8 * hi + 0);
                const uint16_t p1 = pack_q8_hi4(qs, 8 * hi + 4);
                const uint16_t p2 = pack_q8_hi4(qs, 16 + 8 * hi + 0);
                const uint16_t p3 = pack_q8_hi4(qs, 16 + 8 * hi + 4);
                px = (uint32_t) p0 | ((uint32_t) p1 << 16);
                py = (uint32_t) p2 | ((uint32_t) p3 << 16);
                if (hi == 0) d_tiled[((size_t) tile * nb + b) * 16 + l16] = d_bits;
                const float d = __half2float(__ushort_as_half(d_bits));
                int lsq = 0;
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const int c0 = ((int) qs[8 * hi + j] & 15) - 8;
                    const int c1 = ((int) qs[16 + 8 * hi + j] & 15) - 8;
                    lsq += c0 * c0 + c1 * c1;
                }
                err_sq += (double) d * (double) d * (double) lsq;
            } else if (hi == 0) {
                d_tiled[((size_t) tile * nb + b) * 16 + l16] = 0;
            }
            hi_tiled[((size_t) tile * nb + b) * 32 + lane] = make_uint2(px, py);
        }
        err_sq += __shfl_xor_sync(0xffffffffu, err_sq, 16);
        if (hi == 0 && valid) {
            rho_sb[(size_t) r * kRhoGroups + grp] = f32_to_f16_round_up((float) sqrt(err_sq) * kBoundSafety);
        }
    }
}

__global__ void repack_q6_k_r97_kernel(const uint8_t* __restrict__ src, uint2* __restrict__ hi_tiled,
                                       uint16_t* __restrict__ d_tiled, uint16_t* __restrict__ rho_sb,
                                       int n_in, int n_out) {
    const int tile = (int) blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    const int n_tiles = (n_out + 15) >> 4;
    if (tile >= n_tiles) return;
    const int lane = threadIdx.x & 31;
    const int l16 = lane & 15;
    const int hi  = lane >> 4;
    const int nb  = n_in >> 5;
    const int nsb = n_in >> 8;
    const int bpg = nb / kRhoGroups;
    const int r   = tile * 16 + l16;
    const bool valid = r < n_out;
    const uint8_t* rsrc = src + (size_t) (valid ? r : 0) * (size_t) nsb * 210u;

    for (int grp = 0; grp < kRhoGroups; ++grp) {
        double err_sq = 0.0;
        const int b_end = (grp + 1) * bpg;
        for (int b = grp * bpg; b < b_end; ++b) {
            const int sb = b >> 3;
            const int g32 = b & 7;
            const int sub0 = 2 * g32;
            const int sub1 = sub0 + 1;
            float w0[8], w1[8];
            float mn = 0.0f, mx = 0.0f;
            if (valid) {
                const uint8_t* blk = rsrc + (size_t) sb * 210u;
                const float d_all = __half2float(__ushort_as_half((uint16_t) blk[208] | ((uint16_t) blk[209] << 8)));
                const float ds0 = d_all * (float) reinterpret_cast<const int8_t*>(blk + 192)[sub0];
                const float ds1 = d_all * (float) reinterpret_cast<const int8_t*>(blk + 192)[sub1];
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    w0[j] = ds0 * (float) decode_q6k_elem(blk, sub0, 8 * hi + j);
                    w1[j] = ds1 * (float) decode_q6k_elem(blk, sub1, 8 * hi + j);
                    mn = fminf(mn, fminf(w0[j], w1[j]));
                    mx = fmaxf(mx, fmaxf(w0[j], w1[j]));
                }
            } else {
#pragma unroll
                for (int j = 0; j < 8; ++j) { w0[j] = 0.0f; w1[j] = 0.0f; }
            }
            mn = fminf(mn, __shfl_xor_sync(0xffffffffu, mn, 16));
            mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 16));
            uint32_t px = 0u, py = 0u;
            if (!valid) {
                if (hi == 0) d_tiled[((size_t) tile * nb + b) * 16 + l16] = 0;
            } else {
                const float d32 = fmaxf(-mn / 8.0f, mx / 7.0f);
                const __half d_h = __float2half_rn(d32);
                const float d_q = __half2float(d_h);
                if (hi == 0) d_tiled[((size_t) tile * nb + b) * 16 + l16] = __half_as_ushort(d_h);
                const float inv_d = (d_q > 0.0f) ? (1.0f / d_q) : 0.0f;
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const int q0 = (d_q > 0.0f) ? max(-8, min(7, __float2int_rn(w0[j] * inv_d))) : 0;
                    const int q1 = (d_q > 0.0f) ? max(-8, min(7, __float2int_rn(w1[j] * inv_d))) : 0;
                    px |= (uint32_t) (q0 & 0xF) << (4 * j);
                    py |= (uint32_t) (q1 & 0xF) << (4 * j);
                    const double e0 = (double) w0[j] - (double) d_q * (double) q0;
                    const double e1 = (double) w1[j] - (double) d_q * (double) q1;
                    err_sq += e0 * e0 + e1 * e1;
                }
            }
            hi_tiled[((size_t) tile * nb + b) * 32 + lane] = make_uint2(px, py);
        }
        err_sq += __shfl_xor_sync(0xffffffffu, err_sq, 16);
        if (hi == 0 && valid) {
            rho_sb[(size_t) r * kRhoGroups + grp] = f32_to_f16_round_up((float) sqrt(err_sq) * kBoundSafety);
        }
    }
}

template <bool IS_Q5K>
__global__ void repack_q45_k_r97_kernel(const uint8_t* __restrict__ src, uint2* __restrict__ hi_tiled,
                                        uint16_t* __restrict__ d_tiled, uint16_t* __restrict__ m_tiled,
                                        uint16_t* __restrict__ rho_sb, int n_in, int n_out) {
    const int tile = (int) blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    const int n_tiles = (n_out + 15) >> 4;
    if (tile >= n_tiles) return;
    const int lane = threadIdx.x & 31;
    const int l16 = lane & 15;
    const int hi  = lane >> 4;
    const int nb  = n_in >> 5;
    const int nsb = n_in >> 8;
    const int bpg = nb / kRhoGroups;
    constexpr size_t kBlkBytes = IS_Q5K ? 176u : 144u;
    const int r = tile * 16 + l16;
    const bool valid = r < n_out;
    const uint8_t* rsrc = src + (size_t) (valid ? r : 0) * (size_t) nsb * kBlkBytes;

    for (int grp = 0; grp < kRhoGroups; ++grp) {
        double err_sq = 0.0;
        const int b_end = (grp + 1) * bpg;
        for (int b = grp * bpg; b < b_end; ++b) {
            uint32_t px = 0u, py = 0u;
            if (!valid) {
                if (hi == 0) {
                    d_tiled[((size_t) tile * nb + b) * 16 + l16] = 0;
                    m_tiled[((size_t) tile * nb + b) * 16 + l16] = 0;
                }
            } else {
                const int sb = b >> 3;
                const int sub = b & 7;
                const int pair = sub >> 1;
                const int sh = 4 * (sub & 1);
                const uint8_t* blk = rsrc + (size_t) sb * kBlkBytes;
                const float d_all = __half2float(__ushort_as_half((uint16_t) blk[0] | ((uint16_t) blk[1] << 8)));
                const float m_all = __half2float(__ushort_as_half((uint16_t) blk[2] | ((uint16_t) blk[3] << 8)));
                uint8_t sc_u, mn_u;
                get_scale_min_k4_u8(sub, blk + 4, sc_u, mn_u);
                const double d_sub = (double) d_all * (double) sc_u;
                const double m_sub = (double) m_all * (double) mn_u;
                const double d_eff = IS_Q5K ? (2.0 * d_sub) : d_sub;
                const double off_eff = (IS_Q5K ? 16.5 : 8.0) * d_sub - m_sub;
                const __half d_h = __float2half_rn((float) d_eff);
                const __half m_h = __float2half_rn((float) off_eff);
                const double d_q = (double) __half2float(d_h);
                const double off_q = (double) __half2float(m_h);
                if (hi == 0) {
                    d_tiled[((size_t) tile * nb + b) * 16 + l16] = __half_as_ushort(d_h);
                    m_tiled[((size_t) tile * nb + b) * 16 + l16] = __half_as_ushort(m_h);
                }
                const uint8_t* qs = blk + (IS_Q5K ? 48 : 16) + 32 * pair;
                const uint8_t* qh = blk + 16;
                auto pack8 = [&](int base_k) -> uint32_t {
                    uint32_t out_p = 0u;
#pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        const int k = base_k + j;
                        int q = (qs[k] >> sh) & 0x0F;
                        if constexpr (IS_Q5K) {
                            q |= ((qh[k] >> sub) & 1) << 4;
                            const int v = q - 16;
                            const int hi4 = v >> 1;
                            const double lo = (v & 1) ? 0.5 : -0.5;
                            out_p |= (uint32_t) (hi4 & 0xF) << (4 * j);
                            const double e = (d_eff - d_q) * (double) hi4 + (off_eff - off_q) + d_sub * lo;
                            err_sq += e * e;
                        } else {
                            const int hi4 = q - 8;
                            out_p |= (uint32_t) (hi4 & 0xF) << (4 * j);
                            const double e = (d_eff - d_q) * (double) hi4 + (off_eff - off_q);
                            err_sq += e * e;
                        }
                    }
                    return out_p;
                };
                px = pack8(8 * hi);
                py = pack8(16 + 8 * hi);
            }
            hi_tiled[((size_t) tile * nb + b) * 32 + lane] = make_uint2(px, py);
        }
        err_sq += __shfl_xor_sync(0xffffffffu, err_sq, 16);
        if (hi == 0 && valid) {
            rho_sb[(size_t) r * kRhoGroups + grp] = f32_to_f16_round_up((float) sqrt(err_sq) * kBoundSafety);
        }
    }
}

// ---- Stage 1 RDNA4 (gfx1201) + RDNA3/3.5 (gfx1100..gfx1151) Wave32 INT8 WMMA 16x16x16 Upper-Plane Scan ----
// MTILE=1 (T<=16), MTILE=2 (T<=32), MTILE=4 (T<=64 single-pass!).
// MODE: 0 = Q8_0, 1 = Q6_K, 2 = Q4_K/Q5_K
template <int MODE, int MTILE = 1>
__global__ void __launch_bounds__(128) vhead_stage1_r97_kernel(
    const uint2* __restrict__ hi_tiled, const uint16_t* __restrict__ d_tiled,
    const uint16_t* __restrict__ m_tiled, const uint16_t* __restrict__ rho_sb,
    const Q81Block* __restrict__ xq, const float* __restrict__ x_norm_sb,
    const float* __restrict__ x_sum, int n_in, int n_out, int T,
    int32_t* __restrict__ d_max_lo, float* __restrict__ d_tile_hi,
    unsigned long long* __restrict__ d_seed_best) {
#if STRATA_VHEAD_HIP_WMMA
    constexpr bool IS_Q6K  = (MODE == 1);
    constexpr bool HAS_OFF = (MODE == 2);
    constexpr int kActPad  = 264;  // 256B (8 * 32B) + 8B pad -> 8B aligned & 0 LDS bank conflicts!
    constexpr int kRows    = MTILE * 16;

    const int tid = (int) threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int l16  = lane & 15;
    const int hi   = lane >> 4;
    const int tile = (int) blockIdx.x * 4 + warp;
    const int n_tiles = (n_out + 15) >> 4;
    const int nb32 = n_in >> 5;

    __shared__ __align__(8) int8_t s_xq[kRows][kActPad];
    __shared__ float s_dx[kRows][8];
    __shared__ float s_xsum[IS_Q6K ? 1 : kRows][8];
    __shared__ float s_xnorm[kRows][kRhoGroups];

    for (int i = tid; i < kRows * kRhoGroups; i += 128) {
        const int t = i / kRhoGroups;
        const int g = i - t * kRhoGroups;
        s_xnorm[t][g] = (t < T) ? x_norm_sb[(size_t) t * kRhoGroups + g] : 0.0f;
    }

    float acc[MTILE][8];
#pragma unroll
    for (int mt = 0; mt < MTILE; ++mt)
#pragma unroll
        for (int k = 0; k < 8; ++k) acc[mt][k] = 0.0f;

    const bool tile_ok = (tile < n_tiles);
    const uint2* hi2_base = tile_ok ? (hi_tiled + (size_t) tile * (size_t) nb32 * 32u + lane) : nullptr;
    const uint16_t* dt_base = tile_ok ? (d_tiled + (size_t) tile * (size_t) nb32 * 16u) : nullptr;
    const uint16_t* mt_base = (HAS_OFF && tile_ok) ? (m_tiled + (size_t) tile * (size_t) nb32 * 16u) : nullptr;

    for (int k_blk0 = 0; k_blk0 < nb32; k_blk0 += 8) {
        for (int idx = tid; idx < kRows * 8; idx += 128) {
            const int t = idx >> 3;
            const int b = idx & 7;
            uint2* dst2 = reinterpret_cast<uint2*>(&s_xq[t][b * 32]);
            if (t < T) {
                const Q81Block& blk = xq[(size_t) t * nb32 + k_blk0 + b];
                const float dx = __low2float(blk.ds);
                s_dx[t][b] = (MODE == 0) ? (16.0f * dx) : dx;
                if constexpr (HAS_OFF) {
                    s_xsum[t][b] = x_sum[(size_t) t * nb32 + (k_blk0 + b)];
                } else if constexpr (!IS_Q6K) {
                    s_xsum[t][b] = 8.0f * x_sum[(size_t) t * nb32 + (k_blk0 + b)];
                }
                const uint32_t* s32 = reinterpret_cast<const uint32_t*>(blk.qs);
                dst2[0] = make_uint2(s32[0], s32[1]);
                dst2[1] = make_uint2(s32[2], s32[3]);
                dst2[2] = make_uint2(s32[4], s32[5]);
                dst2[3] = make_uint2(s32[6], s32[7]);
            } else {
                s_dx[t][b] = 0.0f;
                if constexpr (!IS_Q6K) s_xsum[t][b] = 0.0f;
                dst2[0] = make_uint2(0u, 0u);
                dst2[1] = make_uint2(0u, 0u);
                dst2[2] = make_uint2(0u, 0u);
                dst2[3] = make_uint2(0u, 0u);
            }
        }
        __syncthreads();

        if (tile_ok) {
#pragma unroll
            for (int b = 0; b < 8; ++b) {
                const uint2 pk = __ldg(hi2_base + (size_t) (k_blk0 + b) * 32u);
#if STRATA_VHEAD_GFX12
                const vhr_i8x8_t a0 = {(int) unpack_s4x4((uint16_t) (pk.x & 0xFFFFu)),
                                       (int) unpack_s4x4((uint16_t) (pk.x >> 16))};
                const vhr_i8x8_t a1 = {(int) unpack_s4x4((uint16_t) (pk.y & 0xFFFFu)),
                                       (int) unpack_s4x4((uint16_t) (pk.y >> 16))};

                const uint4 db4 = __ldg(reinterpret_cast<const uint4*>(dt_base + (size_t) (k_blk0 + b) * 16u + 8 * hi));
                const __half2* dbh = reinterpret_cast<const __half2*>(&db4);
                const uint4 mb4 = HAS_OFF ? __ldg(reinterpret_cast<const uint4*>(mt_base + (size_t) (k_blk0 + b) * 16u + 8 * hi))
                                          : make_uint4(0u, 0u, 0u, 0u);
                const __half2* mbh = reinterpret_cast<const __half2*>(&mb4);

#pragma unroll
                for (int mt = 0; mt < MTILE; ++mt) {
                    const int tk = mt * 16 + l16;
                    const int2 b0v = *reinterpret_cast<const int2*>(&s_xq[tk][b * 32 + 8 * hi]);
                    const int2 b1v = *reinterpret_cast<const int2*>(&s_xq[tk][b * 32 + 16 + 8 * hi]);
                    vhr_i32x8_t d = {0, 0, 0, 0, 0, 0, 0, 0};
                    d = vhr_wmma_s8(a0, vhr_i8x8_t{b0v.x, b0v.y}, d);
                    d = vhr_wmma_s8(a1, vhr_i8x8_t{b1v.x, b1v.y}, d);
                    const float dx = s_dx[tk][b];
                    const float xs = IS_Q6K ? 0.0f : s_xsum[tk][b];
#pragma unroll
                    for (int k2 = 0; k2 < 4; ++k2) {
                        const float2 dw2 = __half22float2(dbh[k2]);
                        const float fv0 = static_cast<float>(d[2 * k2 + 0]);
                        const float fv1 = static_cast<float>(d[2 * k2 + 1]);
                        if constexpr (IS_Q6K) {
                            acc[mt][2 * k2 + 0] = fmaf(dw2.x * dx, fv0, acc[mt][2 * k2 + 0]);
                            acc[mt][2 * k2 + 1] = fmaf(dw2.y * dx, fv1, acc[mt][2 * k2 + 1]);
                        } else if constexpr (HAS_OFF) {
                            const float2 ov2 = __half22float2(mbh[k2]);
                            acc[mt][2 * k2 + 0] = fmaf(dw2.x * dx, fv0, fmaf(ov2.x, xs, acc[mt][2 * k2 + 0]));
                            acc[mt][2 * k2 + 1] = fmaf(dw2.y * dx, fv1, fmaf(ov2.y, xs, acc[mt][2 * k2 + 1]));
                        } else {
                            acc[mt][2 * k2 + 0] = fmaf(dw2.x, fmaf(dx, fv0, xs), acc[mt][2 * k2 + 0]);
                            acc[mt][2 * k2 + 1] = fmaf(dw2.y, fmaf(dx, fv1, xs), acc[mt][2 * k2 + 1]);
                        }
                    }
                }
#else
                const int px0 = (int) unpack_s4x4((uint16_t) (pk.x & 0xFFFFu));
                const int px1 = (int) unpack_s4x4((uint16_t) (pk.x >> 16));
                const int py0 = (int) unpack_s4x4((uint16_t) (pk.y & 0xFFFFu));
                const int py1 = (int) unpack_s4x4((uint16_t) (pk.y >> 16));
                const int ox0 = __shfl_xor_sync(0xffffffffu, px0, 16);
                const int ox1 = __shfl_xor_sync(0xffffffffu, px1, 16);
                const int oy0 = __shfl_xor_sync(0xffffffffu, py0, 16);
                const int oy1 = __shfl_xor_sync(0xffffffffu, py1, 16);
                const vhr_i8x16_t a0 = { hi == 0 ? px0 : ox0, hi == 0 ? px1 : ox1,
                                         hi == 0 ? ox0 : px0, hi == 0 ? ox1 : px1 };
                const vhr_i8x16_t a1 = { hi == 0 ? py0 : oy0, hi == 0 ? py1 : oy1,
                                         hi == 0 ? oy0 : py0, hi == 0 ? oy1 : py1 };

                const uint4 d_lo4 = __ldg(reinterpret_cast<const uint4*>(dt_base + (size_t) (k_blk0 + b) * 16u + 0));
                const uint4 d_hi4 = __ldg(reinterpret_cast<const uint4*>(dt_base + (size_t) (k_blk0 + b) * 16u + 8));
                const __half2* dhl = reinterpret_cast<const __half2*>(&d_lo4);
                const __half2* dhh = reinterpret_cast<const __half2*>(&d_hi4);
                float dw_r[8];
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    const float2 f0 = __half22float2(dhl[k]);
                    const float2 f1 = __half22float2(dhh[k]);
                    dw_r[k]     = (hi == 0) ? f0.x : f0.y;
                    dw_r[k + 4] = (hi == 0) ? f1.x : f1.y;
                }
                float ov_r[8];
                if constexpr (HAS_OFF) {
                    const uint4 m_lo4 = __ldg(reinterpret_cast<const uint4*>(mt_base + (size_t) (k_blk0 + b) * 16u + 0));
                    const uint4 m_hi4 = __ldg(reinterpret_cast<const uint4*>(mt_base + (size_t) (k_blk0 + b) * 16u + 8));
                    const __half2* mhl = reinterpret_cast<const __half2*>(&m_lo4);
                    const __half2* mhh = reinterpret_cast<const __half2*>(&m_hi4);
#pragma unroll
                    for (int k = 0; k < 4; ++k) {
                        const float2 f0 = __half22float2(mhl[k]);
                        const float2 f1 = __half22float2(mhh[k]);
                        ov_r[k]     = (hi == 0) ? f0.x : f0.y;
                        ov_r[k + 4] = (hi == 0) ? f1.x : f1.y;
                    }
                }

#pragma unroll
                for (int mt = 0; mt < MTILE; ++mt) {
                    const int tk = mt * 16 + l16;
                    const int4 b0v = *reinterpret_cast<const int4*>(&s_xq[tk][b * 32 + 0]);
                    const int4 b1v = *reinterpret_cast<const int4*>(&s_xq[tk][b * 32 + 16]);
                    vhr_i32x8_t d = {0, 0, 0, 0, 0, 0, 0, 0};
                    d = vhr_wmma_s8_g11(a0, vhr_i8x16_t{b0v.x, b0v.y, b0v.z, b0v.w}, d);
                    d = vhr_wmma_s8_g11(a1, vhr_i8x16_t{b1v.x, b1v.y, b1v.z, b1v.w}, d);
                    const float dx = s_dx[tk][b];
                    const float xs = IS_Q6K ? 0.0f : s_xsum[tk][b];
#pragma unroll
                    for (int k = 0; k < 8; ++k) {
                        const float fv = static_cast<float>(d[k]);
                        if constexpr (IS_Q6K) {
                            acc[mt][k] = fmaf(dw_r[k] * dx, fv, acc[mt][k]);
                        } else if constexpr (HAS_OFF) {
                            acc[mt][k] = fmaf(dw_r[k] * dx, fv, fmaf(ov_r[k], xs, acc[mt][k]));
                        } else {
                            acc[mt][k] = fmaf(dw_r[k], fmaf(dx, fv, xs), acc[mt][k]);
                        }
                    }
                }
#endif
            }
        }
        __syncthreads();
    }

    if (!tile_ok) return;

    float best_hi[MTILE], best_lo[MTILE], best_ap[MTILE];
    int   best_r[MTILE];
#pragma unroll
    for (int mt = 0; mt < MTILE; ++mt) {
        best_hi[mt] = -1.0e30f;
        best_lo[mt] = -1.0e30f;
        best_ap[mt] = -1.0e30f;
        best_r[mt]  = n_out - 1;
    }

#pragma unroll
    for (int k = 0; k < 8; ++k) {
        const int r = tile * 16 + (STRATA_VHEAD_GFX12 ? (8 * hi + k) : (2 * k + hi));
        if (r < n_out) {
            const uint4 rpk = __ldg(reinterpret_cast<const uint4*>(rho_sb + (size_t) r * kRhoGroups));
            const __half2* rh = reinterpret_cast<const __half2*>(&rpk);
#pragma unroll
            for (int mt = 0; mt < MTILE; ++mt) {
                const int tk = mt * 16 + l16;
                if (tk < T) {
                    float rad = 0.0f;
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const float2 rf = __half22float2(rh[j]);
                        rad = fmaf(rf.x, s_xnorm[tk][2 * j + 0], rad);
                        rad = fmaf(rf.y, s_xnorm[tk][2 * j + 1], rad);
                    }
                    const float ap = acc[mt][k];
                    rad += 1e-3f * fabsf(ap) + 1e-4f;
                    const float hi_v = ap + rad;
                    const float lo_v = ap - rad;
                    if (hi_v > best_hi[mt]) best_hi[mt] = hi_v;
                    if (lo_v > best_lo[mt]) best_lo[mt] = lo_v;
                    if (ap > best_ap[mt] || (ap == best_ap[mt] && r < best_r[mt])) {
                        best_ap[mt] = ap;
                        best_r[mt] = r;
                    }
                }
            }
        }
    }

#pragma unroll
    for (int mt = 0; mt < MTILE; ++mt) {
        const int tk = mt * 16 + l16;
        const float o_hi = __shfl_xor_sync(0xffffffffu, best_hi[mt], 16);
        const float o_lo = __shfl_xor_sync(0xffffffffu, best_lo[mt], 16);
        const float o_ap = __shfl_xor_sync(0xffffffffu, best_ap[mt], 16);
        const int   o_r  = __shfl_xor_sync(0xffffffffu, best_r[mt], 16);
        if (o_hi > best_hi[mt]) best_hi[mt] = o_hi;
        if (o_lo > best_lo[mt]) best_lo[mt] = o_lo;
        if (o_ap > best_ap[mt] || (o_ap == best_ap[mt] && o_r < best_r[mt])) { best_ap[mt] = o_ap; best_r[mt] = o_r; }

        if (hi == 0 && tk < T) {
            d_tile_hi[(size_t) tk * (size_t) n_tiles + (size_t) tile] = best_hi[mt];
            if (best_lo[mt] > -1.0e29f) atomic_max_float(d_max_lo + tk, best_lo[mt]);
            if (best_ap[mt] > -1.0e29f) atomicMax(d_seed_best + tk, pack_val_row(best_ap[mt], best_r[mt]));
        }
    }
#else
    (void) hi_tiled; (void) d_tiled; (void) m_tiled; (void) rho_sb; (void) xq;
    (void) x_norm_sb; (void) x_sum; (void) n_in; (void) n_out; (void) T;
    (void) d_max_lo; (void) d_tile_hi; (void) d_seed_best;
#endif
}
