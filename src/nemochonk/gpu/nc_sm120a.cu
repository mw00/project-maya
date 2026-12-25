// SPDX-License-Identifier: LicenseRef-Maya-Attribution-1.0
// Project Maya - nemochonk
//
// Clean-room Blackwell (sm_120a / sm_121a) native block-scaled W4A8 (E2M1 x E4M3 with UE8M0 scales)
// grouped MXFP4 MoE prefill kernels.
//
// Design overview:
//   - GGML MXFP4 stores 32 weights per 17-byte block: blk[0] = UE8M0 exponent byte (bias 127),
//     blk[1..16] = 16 bytes with low nibbles holding k=0..15 and high nibbles holding k=16..31.
//   - Blackwell mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e2m1.e4m3.f32.ue8m0
//     takes E2M1 codes zero-padded in bits [5:2] of each byte, with a[0]/a[1] holding k=0..15 and
//     a[2]/a[3] holding k=16..31. Unpacking 4 GGML MXFP4 bytes into 8 E2M1 operand bytes is two
//     bitwise instructions ((w & 0x0f0f0f0f) << 2 and (w >> 2) & 0x3c3c3c3c) with zero LUT,
//     zero FP16 conversion, and hardware block-scale application.
//   - Activations are quantized once per layer into MXFP8 (E4M3 + UE8M0 per 32 elements) inside
//     the existing w.x16 scratch buffer (1.03125 B/elem vs 2 B/elem allocated -> zero extra VRAM).
//   - moe_up fuses clamped ReLU^2 + register-level 32-row MXFP8 requantization straight into
//     w.exp_up so moe_down consumes MXFP8 directly with no intermediate kernel or FP16 bounce.

#include "nc_sm120a.cuh"

#include <cmath>
#include <cstdint>

namespace nc {
namespace sm120a {
namespace {

__device__ __forceinline__ void ld256_f32(const float * p, float4 & lo, float4 & hi) {
    asm volatile("ld.global.v8.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, [%8];\n"
                 : "=f"(lo.x), "=f"(lo.y), "=f"(lo.z), "=f"(lo.w),
                   "=f"(hi.x), "=f"(hi.y), "=f"(hi.z), "=f"(hi.w)
                 : "l"(p));
}

// Convert two FP32 values (lo -> low byte [7:0], hi -> high byte [15:8]) into packed E4M3x2.
__device__ __forceinline__ uint16_t cvt_f32x2_to_e4m3x2(float lo, float hi) {
    uint16_t out;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;\n" : "=h"(out) : "f"(hi), "f"(lo));
    return out;
}

// Hardware-safe unaligned 16-byte read-only load via 4-5 aligned 32-bit LDGs + funnelshift.
__device__ __forceinline__ uint4 ldg_u128_unaligned(const uint8_t * p) {
    const uintptr_t  addr = reinterpret_cast<uintptr_t>(p);
    const uint32_t   sh   = static_cast<uint32_t>(addr & 3u) << 3;
    const uint32_t * a    = reinterpret_cast<const uint32_t *>(addr & ~static_cast<uintptr_t>(3u));
    const uint32_t   w0   = __ldg(a + 0);
    const uint32_t   w1   = __ldg(a + 1);
    const uint32_t   w2   = __ldg(a + 2);
    const uint32_t   w3   = __ldg(a + 3);
    if (sh == 0u) { return make_uint4(w0, w1, w2, w3); }
    const uint32_t w4 = __ldg(a + 4);
    return make_uint4(__funnelshift_r(w0, w1, sh),
                      __funnelshift_r(w1, w2, sh),
                      __funnelshift_r(w2, w3, sh),
                      __funnelshift_r(w3, w4, sh));
}

// Sanitize 0xFF UE8M0 byte (NaN in Blackwell hardware) to 0x00.
__device__ __forceinline__ uint8_t clean_ue8m0_byte(uint8_t s) {
    return (s == 0xffu) ? 0u : s;
}

// Compute UE8M0 exponent byte and inverse scale (2^(127 - sb)) for E4M3 (max finite 448.0f).
__device__ __forceinline__ void calc_mxfp8_scale(float amax, uint8_t & out_sb, float & out_inv) {
    if (amax > 0.0f) {
        const float need = amax * (1.0f / 448.0f);
        uint32_t exp_u = (__float_as_uint(need) + 0x007fffffu) >> 23;
        if (exp_u < 1u) { exp_u = 1u; }
        if (exp_u > 254u) { exp_u = 254u; }
        out_sb  = static_cast<uint8_t>(exp_u);
        out_inv = __uint_as_float((254u - exp_u) << 23);
    } else {
        out_sb  = 0u;
        out_inv = 0.0f;
    }
}

// Native sm_120a block-scaled W4A8 MMA: D[16x8] += (A[16x32] E2M1 * SFA) * (B[32x8] E4M3 * SFB).
// kBid selects which byte of sfa/sfb holds the UE8M0 block scale (0 for k=0..31, 1 for k=32..63).
template <uint16_t kBid>
__device__ __forceinline__ void mma_w4a8_16832(float (&d)[4], const uint32_t (&a)[4],
                                               uint32_t b0, uint32_t b1,
                                               uint32_t sfa, uint32_t sfb) {
    constexpr uint16_t kTid = 0;
    asm volatile(
        "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e2m1.e4m3.f32.ue8m0 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, %10, {%11,%12}, %13, {%11,%12};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]),
          "r"(b0), "r"(b1),
          "r"(sfa), "h"(kBid), "h"(kTid),
          "r"(sfb));
}

// Quantize float[n_rows][n_in] -> E4M3[n_rows][n_in] + UE8M0[n_rows][n_in/32].
// 256 threads/CTA (64 quads), each quad quantizes one 32-element block per iteration (8 floats/lane).
__global__ __launch_bounds__(256)
void quant_f32_to_mxfp8_kernel(const float * __restrict__ x, int x_stride, int n_in,
                               uint8_t * __restrict__ out_fp8, uint8_t * __restrict__ out_sf) {
    const int row  = static_cast<int>(blockIdx.x);
    const int tid  = static_cast<int>(threadIdx.x);
    const int quad = tid >> 2;
    const int ql   = tid & 3;
    const int nb   = n_in >> 5;

    const float *   xr = x + static_cast<size_t>(row) * static_cast<size_t>(x_stride);
    uint8_t *       od = out_fp8 + static_cast<size_t>(row) * static_cast<size_t>(n_in);
    uint8_t *       os = out_sf + static_cast<size_t>(row) * static_cast<size_t>(nb);

    for (int b = quad; b < nb; b += 64) {
        const float * p = xr + static_cast<size_t>(b) * 32u + static_cast<size_t>(ql) * 8u;
        float4 f0, f1;
        if ((reinterpret_cast<uintptr_t>(p) & 31u) == 0u) {
            ld256_f32(p, f0, f1);
        } else {
            f0 = *reinterpret_cast<const float4 *>(p);
            f1 = *reinterpret_cast<const float4 *>(p + 4);
        }
        float amax = fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f0.z), fabsf(f0.w)));
        amax = fmaxf(amax, fmaxf(fmaxf(fabsf(f1.x), fabsf(f1.y)), fmaxf(fabsf(f1.z), fabsf(f1.w))));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));

        uint8_t sb = 0u;
        float inv = 0.0f;
        calc_mxfp8_scale(amax, sb, inv);

        const uint16_t h0 = cvt_f32x2_to_e4m3x2(f0.x * inv, f0.y * inv);
        const uint16_t h1 = cvt_f32x2_to_e4m3x2(f0.z * inv, f0.w * inv);
        const uint16_t h2 = cvt_f32x2_to_e4m3x2(f1.x * inv, f1.y * inv);
        const uint16_t h3 = cvt_f32x2_to_e4m3x2(f1.z * inv, f1.w * inv);
        const uint2 pack = make_uint2(static_cast<uint32_t>(h0) | (static_cast<uint32_t>(h1) << 16),
                                      static_cast<uint32_t>(h2) | (static_cast<uint32_t>(h3) << 16));
        *reinterpret_cast<uint2 *>(od + static_cast<size_t>(b) * 32u + static_cast<size_t>(ql) * 8u) = pack;
        if (ql == 0) { os[b] = sb; }
    }
}

// Double-buffered 128x64x64 W4A8 grouped MXFP4 MoE kernel (Up or Down).
// 256 threads (8 warps: 4x2), ~18.5 KiB SMEM -> up to 4 CTAs/SM, 1 __syncthreads() per BK=64 step.
template <bool IS_UP>
__global__ __launch_bounds__(256, 2)
void moe_mxfp4_w4a8_128x64_k64_kernel(const uint8_t * __restrict__ W,
                                      const uint8_t * const * __restrict__ table,
                                      uint64_t expert_stride, int n_in, int n_out, int k,
                                      const int32_t * __restrict__ uniq_eids,
                                      const int32_t * __restrict__ exp_off,
                                      const int32_t * __restrict__ sorted_pairs,
                                      const int32_t * __restrict__ tile_u,
                                      const int32_t * __restrict__ tile_c0,
                                      const int32_t * __restrict__ d_n_tiles,
                                      const float * __restrict__ wts,
                                      const uint8_t * __restrict__ x_fp8,
                                      const uint8_t * __restrict__ x_sf,
                                      uint8_t * __restrict__ y_fp8,
                                      uint8_t * __restrict__ y_sf,
                                      float * __restrict__ slot_out) {
    __shared__ __align__(16) uint32_t sm_W[2][128][8];    // 8192 B: raw GGML MXFP4 payload (2 blocks x 16B)
    __shared__ __align__(16) uint16_t sm_Ws[2][128];      //  512 B: 2 UE8M0 scale bytes per row
    __shared__ __align__(16) uint32_t sm_X[2][64][20];    // 10240 B: 64B E4M3 activations (+4 u32 pad -> 16B aligned)
    __shared__ __align__(16) uint16_t sm_Xs[2][64];       //  256 B: 2 UE8M0 scale bytes per token
    __shared__ int32_t s_pairs[64];
    __shared__ int32_t s_src[64];
    __shared__ float   s_wts[64];

    const int idx = static_cast<int>(blockIdx.y);
    if (idx >= *d_n_tiles) { return; }
    const int u  = tile_u[idx];
    const int c0 = tile_c0[idx];
    const int p1 = exp_off[u + 1];
    const int m  = (p1 - c0 < 64) ? (p1 - c0) : 64;
    if (m <= 0) { return; }

    const int32_t   eid      = uniq_eids[u];
    const uint8_t * exp_base = table ? table[eid] : (W + static_cast<uint64_t>(eid) * expert_stride);
    if (!exp_base) { return; }

    const int tid   = static_cast<int>(threadIdx.x);
    const int warp  = tid >> 5;
    const int lane  = tid & 31;
    const int g     = lane >> 2;   // 0..7
    const int t     = lane & 3;    // 0..3
    const int w_row = warp & 3;    // 0..3 -> 32 rows/warp
    const int w_col = warp >> 2;   // 0..1 -> 16 or 32 cols/warp
    const int row0  = static_cast<int>(blockIdx.x) * 128;
    const int nb    = n_in >> 5;
    const int nk    = nb >> 1;

    if (tid < 64) {
        if (tid < m) {
            const int32_t pr = sorted_pairs[c0 + tid];
            s_pairs[tid] = pr;
            s_src[tid]   = IS_UP ? (pr / k) : pr;
            if constexpr (!IS_UP) { s_wts[tid] = __ldg(&wts[pr]); }
        } else {
            s_pairs[tid] = 0;
            s_src[tid]   = 0;
            if constexpr (!IS_UP) { s_wts[tid] = 0.0f; }
        }
    }
    __syncthreads();

    const bool small_m = (m <= 32);
    const int  c_base  = small_m ? (w_col * 16) : (w_col * 32);
    const int  n_tiles = small_m ? 2 : 4;
    const bool active_warp = (c_base < m);

    // Weight loader mapping: 256 threads = 128 rows x 2 blocks (exactly 1 MXFP4 block/thread).
    const int w_rr  = tid >> 1;
    const int w_bi  = tid & 1;
    const int gr_w  = row0 + w_rr;
    const uint8_t * row_w = (gr_w < n_out) ? (exp_base + static_cast<size_t>(gr_w) * static_cast<size_t>(nb) * 17u) : nullptr;

    // Activation loader mapping: 256 threads = 64 tokens x 4 uint4s (exactly 16B/thread).
    const int x_tt  = tid >> 2;
    const int x_q4  = tid & 3;
    const bool has_x = (x_tt < m);
    const int32_t x_row_id = has_x ? s_src[x_tt] : 0;
    const uint8_t * row_x  = has_x ? (x_fp8 + static_cast<size_t>(x_row_id) * static_cast<size_t>(n_in) + static_cast<size_t>(x_q4) * 16u) : nullptr;
    const uint8_t * row_xs = (has_x && x_q4 < 2) ? (x_sf + static_cast<size_t>(x_row_id) * static_cast<size_t>(nb) + x_q4) : nullptr;

    auto fetch_stage = [&](int b, uint4 & out_w, uint8_t & out_ws, uint4 & out_x, uint8_t & out_xs) {
        if (row_w != nullptr) {
            const uint8_t * blk = row_w + static_cast<size_t>(b * 2 + w_bi) * 17u;
            out_ws = clean_ue8m0_byte(__ldg(blk));
            out_w  = ldg_u128_unaligned(blk + 1);
        } else {
            out_ws = 0u;
            out_w  = make_uint4(0u, 0u, 0u, 0u);
        }
        if (row_x != nullptr) {
            out_x = *reinterpret_cast<const uint4 *>(row_x + static_cast<size_t>(b) * 64u);
        } else {
            out_x = make_uint4(0u, 0u, 0u, 0u);
        }
        if (row_xs != nullptr) {
            out_xs = clean_ue8m0_byte(row_xs[b * 2]);
        } else {
            out_xs = 0u;
        }
    };

    auto store_stage = [&](int st, const uint4 & in_w, uint8_t in_ws, const uint4 & in_x, uint8_t in_xs) {
        *reinterpret_cast<uint4 *>(&sm_W[st][w_rr][w_bi * 4]) = in_w;
        reinterpret_cast<uint8_t *>(&sm_Ws[st][w_rr])[w_bi]   = in_ws;
        *reinterpret_cast<uint4 *>(&sm_X[st][x_tt][x_q4 * 4]) = in_x;
        if (x_q4 < 2) { reinterpret_cast<uint8_t *>(&sm_Xs[st][x_tt])[x_q4] = in_xs; }
    };

    float acc[2][4][4];
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            acc[mi][ni][0] = 0.0f;
            acc[mi][ni][1] = 0.0f;
            acc[mi][ni][2] = 0.0f;
            acc[mi][ni][3] = 0.0f;
        }
    }

    if (nk > 0) {
        uint4 w0, x0;
        uint8_t ws0, xs0;
        fetch_stage(0, w0, ws0, x0, xs0);
        store_stage(0, w0, ws0, x0, xs0);
        __syncthreads();
    }

    int cur = 0;
    for (int b = 0; b < nk; ++b) {
        uint4 nw = make_uint4(0u, 0u, 0u, 0u), nx = make_uint4(0u, 0u, 0u, 0u);
        uint8_t nws = 0u, nxs = 0u;
        if (b + 1 < nk) { fetch_stage(b + 1, nw, nws, nx, nxs); }

        if (active_warp) {
            const int r_base = w_row * 32;
            const uint32_t sfa0 = (t < 2) ? static_cast<uint32_t>(sm_Ws[cur][r_base + 0  + g + t * 8]) : 0u;
            const uint32_t sfa1 = (t < 2) ? static_cast<uint32_t>(sm_Ws[cur][r_base + 16 + g + t * 8]) : 0u;

            uint32_t sfb[4];
            #pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                sfb[ni] = (ni < n_tiles && t == 0) ? static_cast<uint32_t>(sm_Xs[cur][c_base + ni * 8 + g]) : 0u;
            }

            // Block 0 (k = 0..31, bid = 0)
            {
                const uint32_t w00 = sm_W[cur][r_base + 0  + g][t];
                const uint32_t w01 = sm_W[cur][r_base + 8  + g][t];
                const uint32_t w10 = sm_W[cur][r_base + 16 + g][t];
                const uint32_t w11 = sm_W[cur][r_base + 24 + g][t];
                const uint32_t a0[4] = {
                    (w00 & 0x0f0f0f0fu) << 2,
                    (w01 & 0x0f0f0f0fu) << 2,
                    (w00 >> 2) & 0x3c3c3c3cu,
                    (w01 >> 2) & 0x3c3c3c3cu,
                };
                const uint32_t a1[4] = {
                    (w10 & 0x0f0f0f0fu) << 2,
                    (w11 & 0x0f0f0f0fu) << 2,
                    (w10 >> 2) & 0x3c3c3c3cu,
                    (w11 >> 2) & 0x3c3c3c3cu,
                };
                #pragma unroll
                for (int ni = 0; ni < 4; ++ni) {
                    if (ni < n_tiles) {
                        const int col = c_base + ni * 8 + g;
                        const uint32_t b0 = sm_X[cur][col][t];
                        const uint32_t b1 = sm_X[cur][col][4 + t];
                        mma_w4a8_16832<0>(acc[0][ni], a0, b0, b1, sfa0, sfb[ni]);
                        mma_w4a8_16832<0>(acc[1][ni], a1, b0, b1, sfa1, sfb[ni]);
                    }
                }
            }
            // Block 1 (k = 32..63, bid = 1)
            {
                const uint32_t w00 = sm_W[cur][r_base + 0  + g][4 + t];
                const uint32_t w01 = sm_W[cur][r_base + 8  + g][4 + t];
                const uint32_t w10 = sm_W[cur][r_base + 16 + g][4 + t];
                const uint32_t w11 = sm_W[cur][r_base + 24 + g][4 + t];
                const uint32_t a0[4] = {
                    (w00 & 0x0f0f0f0fu) << 2,
                    (w01 & 0x0f0f0f0fu) << 2,
                    (w00 >> 2) & 0x3c3c3c3cu,
                    (w01 >> 2) & 0x3c3c3c3cu,
                };
                const uint32_t a1[4] = {
                    (w10 & 0x0f0f0f0fu) << 2,
                    (w11 & 0x0f0f0f0fu) << 2,
                    (w10 >> 2) & 0x3c3c3c3cu,
                    (w11 >> 2) & 0x3c3c3c3cu,
                };
                #pragma unroll
                for (int ni = 0; ni < 4; ++ni) {
                    if (ni < n_tiles) {
                        const int col = c_base + ni * 8 + g;
                        const uint32_t b0 = sm_X[cur][col][8 + t];
                        const uint32_t b1 = sm_X[cur][col][12 + t];
                        mma_w4a8_16832<1>(acc[0][ni], a0, b0, b1, sfa0, sfb[ni]);
                        mma_w4a8_16832<1>(acc[1][ni], a1, b0, b1, sfa1, sfb[ni]);
                    }
                }
            }
        }

        if (b + 1 < nk) {
            const int nxt = cur ^ 1;
            store_stage(nxt, nw, nws, nx, nxs);
            __syncthreads();
            cur = nxt;
        }
    }

    if (!active_warp) { return; }

    const int gr_base = row0 + w_row * 32;
    if constexpr (IS_UP) {
        const int nb_out = n_out >> 5;
        const int blk_out = gr_base >> 5;
        auto relu2_clamped = [](float v) -> float {
            const float tv = 16.0f * tanhf(v * (1.0f / 16.0f));
            const float rv = fmaxf(tv, 0.0f);
            return rv * rv;
        };
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            if (ni >= n_tiles) { break; }
            #pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int lc = c_base + ni * 8 + 2 * t + h;
                float v0 = (gr_base + 0  + g < n_out) ? relu2_clamped(acc[0][ni][0 + h]) : 0.0f;
                float v1 = (gr_base + 8  + g < n_out) ? relu2_clamped(acc[0][ni][2 + h]) : 0.0f;
                float v2 = (gr_base + 16 + g < n_out) ? relu2_clamped(acc[1][ni][0 + h]) : 0.0f;
                float v3 = (gr_base + 24 + g < n_out) ? relu2_clamped(acc[1][ni][2 + h]) : 0.0f;

                float amax = fmaxf(fmaxf(v0, v1), fmaxf(v2, v3));
                amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 4));
                amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 8));
                amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 16));

                if (lc < m) {
                    uint8_t sb = 0u;
                    float inv = 0.0f;
                    calc_mxfp8_scale(amax, sb, inv);

                    const uint16_t p01 = cvt_f32x2_to_e4m3x2(v0 * inv, v1 * inv);
                    const uint16_t p23 = cvt_f32x2_to_e4m3x2(v2 * inv, v3 * inv);
                    const int32_t pr = s_pairs[lc];
                    uint8_t * dst = y_fp8 + static_cast<size_t>(pr) * static_cast<size_t>(n_out) + static_cast<size_t>(gr_base);
                    if (gr_base + 0  + g < n_out) { dst[0  + g] = static_cast<uint8_t>(p01 & 0xffu); }
                    if (gr_base + 8  + g < n_out) { dst[8  + g] = static_cast<uint8_t>(p01 >> 8); }
                    if (gr_base + 16 + g < n_out) { dst[16 + g] = static_cast<uint8_t>(p23 & 0xffu); }
                    if (gr_base + 24 + g < n_out) { dst[24 + g] = static_cast<uint8_t>(p23 >> 8); }
                    if (g == 0 && blk_out < nb_out) {
                        y_sf[static_cast<size_t>(pr) * static_cast<size_t>(nb_out) + static_cast<size_t>(blk_out)] = sb;
                    }
                }
            }
        }
    } else {
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            if (ni >= n_tiles) { break; }
            #pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int lc = c_base + ni * 8 + 2 * t + h;
                if (lc < m) {
                    const int32_t pr = s_pairs[lc];
                    const float   wt = s_wts[lc];
                    float * dst = slot_out + static_cast<size_t>(pr) * static_cast<size_t>(n_out) + static_cast<size_t>(gr_base);
                    if (gr_base + 0  + g < n_out) { dst[0  + g] = acc[0][ni][0 + h] * wt; }
                    if (gr_base + 8  + g < n_out) { dst[8  + g] = acc[0][ni][2 + h] * wt; }
                    if (gr_base + 16 + g < n_out) { dst[16 + g] = acc[1][ni][0 + h] * wt; }
                    if (gr_base + 24 + g < n_out) { dst[24 + g] = acc[1][ni][2 + h] * wt; }
                }
            }
        }
    }
}

}  // namespace

bool binary_ready(int major, int minor) {
    cudaFuncAttributes fa{};
    if (cudaFuncGetAttributes(&fa, quant_f32_to_mxfp8_kernel) == cudaSuccess &&
        fa.binaryVersion == major * 10 + minor) {
        return true;
    }
    (void) cudaGetLastError();
    return false;
}

void launch_quant_f32_to_mxfp8(const float * x, int x_stride, int n_rows, int n_in,
                               uint8_t * out_fp8, uint8_t * out_sf, cudaStream_t st) {
    if (n_rows <= 0 || n_in <= 0) { return; }
    quant_f32_to_mxfp8_kernel<<<static_cast<unsigned>(n_rows), 256u, 0u, st>>>(
        x, x_stride, n_in, out_fp8, out_sf);
}

void launch_moe_up_mxfp4_w4a8(const uint8_t * W, const uint8_t * const * table, uint64_t expert_stride,
                              int n_in, int n_out, int k,
                              const int32_t * uniq_eids, const int32_t * exp_off,
                              const int32_t * sorted_pairs, const int32_t * tile_u,
                              const int32_t * tile_c0, const int32_t * d_n_tiles, int max_tiles,
                              const uint8_t * x_fp8, const uint8_t * x_sf,
                              uint8_t * y_fp8, uint8_t * y_sf, cudaStream_t st) {
    if (max_tiles <= 0 || n_out <= 0 || n_in <= 0) { return; }
    const dim3 grid(static_cast<unsigned>((n_out + 127) / 128), static_cast<unsigned>(max_tiles), 1u);
    moe_mxfp4_w4a8_128x64_k64_kernel<true><<<grid, 256u, 0u, st>>>(
        W, table, expert_stride, n_in, n_out, k,
        uniq_eids, exp_off, sorted_pairs, tile_u, tile_c0, d_n_tiles,
        nullptr, x_fp8, x_sf, y_fp8, y_sf, nullptr);
}

void launch_moe_down_slot_mxfp4_w4a8(const uint8_t * W, const uint8_t * const * table, uint64_t expert_stride,
                                     int n_in, int n_out,
                                     const int32_t * uniq_eids, const int32_t * exp_off,
                                     const int32_t * sorted_pairs, const int32_t * tile_u,
                                     const int32_t * tile_c0, const int32_t * d_n_tiles, int max_tiles,
                                     const float * wts, const uint8_t * x_fp8, const uint8_t * x_sf,
                                     float * slot_out, cudaStream_t st) {
    if (max_tiles <= 0 || n_out <= 0 || n_in <= 0) { return; }
    const dim3 grid(static_cast<unsigned>((n_out + 127) / 128), static_cast<unsigned>(max_tiles), 1u);
    moe_mxfp4_w4a8_128x64_k64_kernel<false><<<grid, 256u, 0u, st>>>(
        W, table, expert_stride, n_in, n_out, 1,
        uniq_eids, exp_off, sorted_pairs, tile_u, tile_c0, d_n_tiles,
        wts, x_fp8, x_sf, nullptr, nullptr, slot_out);
}

}  // namespace sm120a
}  // namespace nc
