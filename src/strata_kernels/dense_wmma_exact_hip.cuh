// Copyright (c) 2026 Niko1221 and the Strata contributors
// SPDX-License-Identifier: MIT
//
// dense_wmma_exact_hip.cuh - 0.000000-ULP bit-exact Wave32 INT8 WMMA dense kernels
// for BOTH AMD RDNA4 (gfx1200/gfx1201, R9700) and RDNA3/3.5 (gfx1100..gfx1151, Strix Halo).
//
// Included inside namespace r97_dense in dense_i8_tc.cu under #if defined(__HIPCC__).
// Covers Q8_0 (n_in = 512 / 2048 / 4096, single & pair, T = 4..128) and Q4_K / Q5_K / IQ4_XS
// with exact stock native_mmvq warp-ascending + XOR-16,8,4,2,1 FP32 reduction trees.
#pragma once

#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx1200__) || defined(__gfx1201__))
#define KQP_DENSE_WMMA_GFX12 1
#define KQP_DENSE_WMMA_GFX11 0
#define KQP_DENSE_HAS_WMMA   1
using kqp_i8_frag_t = int __attribute__((ext_vector_type(2)));
using kqp_i32x8_t   = int __attribute__((ext_vector_type(8)));
__device__ __forceinline__ int kqp_wmma_row_of(int k, int hi) { return hi * 8 + k; }
__device__ __forceinline__ kqp_i32x8_t kqp_wmma_s8_8(uint2 a8, int2 b8, kqp_i32x8_t c, int hi) {
    const kqp_i8_frag_t fa = (hi == 0) ? kqp_i8_frag_t{(int) a8.x, (int) a8.y} : kqp_i8_frag_t{0, 0};
    const kqp_i8_frag_t fb = (hi == 0) ? kqp_i8_frag_t{b8.x, b8.y}             : kqp_i8_frag_t{0, 0};
    return __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, fa, true, fb, c, false);
}
__device__ __forceinline__ kqp_i32x8_t kqp_wmma_s8_4(int a4, int b4, kqp_i32x8_t c, int hi) {
    const kqp_i8_frag_t fa = (hi == 0) ? kqp_i8_frag_t{a4, 0} : kqp_i8_frag_t{0, 0};
    const kqp_i8_frag_t fb = (hi == 0) ? kqp_i8_frag_t{b4, 0} : kqp_i8_frag_t{0, 0};
    return __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, fa, true, fb, c, false);
}
#elif defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx1100__) || defined(__gfx1101__) || \
      defined(__gfx1102__) || defined(__gfx1103__) || defined(__gfx1150__) || defined(__gfx1151__))
#define KQP_DENSE_WMMA_GFX12 0
#define KQP_DENSE_WMMA_GFX11 1
#define KQP_DENSE_HAS_WMMA   1
using kqp_i8_frag_t = int __attribute__((ext_vector_type(4)));
using kqp_i32x8_t   = int __attribute__((ext_vector_type(8)));
__device__ __forceinline__ int kqp_wmma_row_of(int k, int hi) { return 2 * k + hi; }
__device__ __forceinline__ kqp_i32x8_t kqp_wmma_s8_8(uint2 a8, int2 b8, kqp_i32x8_t c, int) {
    const kqp_i8_frag_t fa = {(int) a8.x, (int) a8.y, 0, 0};
    const kqp_i8_frag_t fb = {b8.x, b8.y, 0, 0};
    return __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, fa, true, fb, c, false);
}
__device__ __forceinline__ kqp_i32x8_t kqp_wmma_s8_4(int a4, int b4, kqp_i32x8_t c, int) {
    const kqp_i8_frag_t fa = {a4, 0, 0, 0};
    const kqp_i8_frag_t fb = {b4, 0, 0, 0};
    return __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, fa, true, fb, c, false);
}
#else
#define KQP_DENSE_WMMA_GFX12 0
#define KQP_DENSE_WMMA_GFX11 0
#define KQP_DENSE_HAS_WMMA   0
#endif

// ---- Unified RDNA4 (gfx1201) + RDNA3.5 (gfx1151) 0-ULP Exact-Tree INT8 WMMA Q8_0 Kernel ----
// Supports N_IN = 512, 2048, 4096; MTILE = 1 (T=1..16) or 2 (T=17..32); PAIR = false (single) or true (w1+w2).
// 8 waves (256 threads) / 16 rows: wave = b8 (0..7). Preserves exact native_q8_0_mmvq warp-ascending +
// XOR-16,8,4 (over b8=0..7) + XOR-2,1 (over q4=0..3) FP32 reduction tree -> 0.000000 ULP bit-identical!
template <int N_IN, int MTILE, bool PAIR = false, bool WIDE = false>
__global__ void __launch_bounds__(256, (MTILE == 1 ? 2 : 1)) kqp_dense_i8_wmma_q80_exact_kernel(
    const uint8_t* __restrict__ w1, const Q81Block* __restrict__ xq,
    float* __restrict__ y1, int n_out, int T,
    const uint8_t* __restrict__ w2 = nullptr, float* __restrict__ y2 = nullptr,
    int n_chunks = 1) {
#if KQP_DENSE_HAS_WMMA
    static_assert(N_IN == 512 || N_IN == 1024 || N_IN == 2048 || N_IN == 4096,
                  "Q8_0 exact WMMA supports n_in 512, 1024, 2048, or 4096");
    static_assert(MTILE == 1 || MTILE == 2, "MTILE must be 1 or 2");
    constexpr int kRows  = MTILE * 16;
    constexpr int NB32   = N_IN >> 5;
    constexpr int NW_ACT = (NB32 >= 32) ? 4 : (NB32 >> 3);  // 2 for 512, 4 for 1024/2048/4096
    constexpr int NITER  = (NB32 >= 32) ? (NB32 >> 5) : 1;  // 1 for 512/1024, 2 for 2048, 4 for 4096
    constexpr size_t RBYTES = (size_t) NB32 * 34u;

    __shared__ union {
        struct {
            __align__(8) int8_t s_xq[NITER][kRows][kActPad];
            float s_xd[NITER][kRows][8];
        } x;
        struct {
            float s_red[8][16][16];
            float s_q4[4][16][16];
        } r;
    } u;

    int bx = (int) blockIdx.x;
    if constexpr (WIDE) {
        const int ch = bx % n_chunks;
        bx /= n_chunks;
        const int t0 = ch * kRows;
        T = (T - t0 > kRows) ? kRows : (T - t0);
        xq += (size_t) t0 * (size_t) NB32;
        y1 += (size_t) t0 * (size_t) n_out;
        if constexpr (PAIR) y2 += (size_t) t0 * (size_t) n_out;
    } else {
        (void) n_chunks;
    }
    const uint8_t* weights = w1;
    float* out = y1;
    if constexpr (PAIR) {
        const int blocks_per = (n_out + 15) / 16;
        if (bx >= blocks_per) {
            bx -= blocks_per;
            weights = w2;
            out = y2;
        }
    } else {
        (void) w2; (void) y2;
    }

    const int tid  = (int) threadIdx.x;
    const int b8   = tid >> 5;          // 0..7
    const int lane = tid & 31;
    const int l16  = lane & 15;
    const int hi   = lane >> 4;
    const int row0 = bx * 16;
    const int r_my = row0 + l16;
    const bool r_ok = (r_my < n_out);
    const uint8_t* w_my = r_ok ? (weights + (size_t) r_my * RBYTES) : nullptr;

    if (T < kRows) {
#pragma unroll
        for (int st = 0; st < NITER; ++st) {
            for (int i = tid; i < kRows * 32; i += 256) {
                const int tk = i >> 5;
                if (tk >= T) *reinterpret_cast<uint2*>(&u.x.s_xq[st][tk][(i & 31) * 8]) = make_uint2(0u, 0u);
            }
            for (int i = tid; i < kRows * 8; i += 256) {
                const int tk = i >> 3;
                if (tk >= T) u.x.s_xd[st][tk][i & 7] = 0.0f;
            }
        }
    }

    auto stage_slot = [&](int slot, int kb0) {
        for (int idx = tid; idx < kRows * 8; idx += 256) {
            const int tk = idx >> 3;
            const int b  = idx & 7;
            if (tk < T) {
                const Q81Block& xb = xq[(size_t) tk * NB32 + (size_t) (kb0 + b)];
                u.x.s_xd[slot][tk][b] = __low2float(xb.ds);
                const uint32_t* s32 = reinterpret_cast<const uint32_t*>(xb.qs);
                uint2* d2 = reinterpret_cast<uint2*>(&u.x.s_xq[slot][tk][b * 32]);
                d2[0] = make_uint2(s32[0], s32[1]);
                d2[1] = make_uint2(s32[2], s32[3]);
                d2[2] = make_uint2(s32[4], s32[5]);
                d2[3] = make_uint2(s32[6], s32[7]);
            }
        }
    };

    float acc[MTILE][4][8];
#pragma unroll
    for (int mt = 0; mt < MTILE; ++mt)
#pragma unroll
        for (int q4 = 0; q4 < 4; ++q4)
#pragma unroll
            for (int k = 0; k < 8; ++k) acc[mt][q4][k] = 0.0f;

#pragma unroll 1
    for (int w = 0; w < NW_ACT; ++w) {
#pragma unroll
        for (int it = 0; it < NITER; ++it) {
            stage_slot(it, w * 8 + it * 32);
        }
        __syncthreads();

        float dw_sh[NITER][8];
#pragma unroll
        for (int it = 0; it < NITER; ++it) {
            const uint8_t* blk = r_ok ? (w_my + (size_t) (w * 8 + it * 32 + b8) * 34u) : nullptr;
            const float dw_my = r_ok ? ld_fp16_b2(blk) : 0.0f;
#pragma unroll
            for (int k = 0; k < 8; ++k) dw_sh[it][k] = __shfl_sync(0xFFFFFFFFu, dw_my, kqp_wmma_row_of(k, hi));
        }

#pragma unroll
        for (int q4 = 0; q4 < 4; ++q4) {
            float sw[MTILE][8];
#pragma unroll 1
            for (int it = 0; it < NITER; ++it) {
                const uint8_t* blk = r_ok ? (w_my + (size_t) (w * 8 + it * 32 + b8) * 34u) : nullptr;
#if KQP_DENSE_WMMA_GFX12
                const uint2 av = (r_ok && hi == 0) ? ld64_u(blk + 2 + q4 * 8) : make_uint2(0u, 0u);
#else
                const uint2 av = r_ok ? ld64_u(blk + 2 + q4 * 8) : make_uint2(0u, 0u);
#endif
#pragma unroll
                for (int mt = 0; mt < MTILE; ++mt) {
                    const int tk = mt * 16 + l16;
#if KQP_DENSE_WMMA_GFX12
                    const int2 bv = (hi == 0) ? *reinterpret_cast<const int2*>(&u.x.s_xq[it][tk][b8 * 32 + q4 * 8]) : make_int2(0, 0);
#else
                    const int2 bv = *reinterpret_cast<const int2*>(&u.x.s_xq[it][tk][b8 * 32 + q4 * 8]);
#endif
                    kqp_i32x8_t dot = {0, 0, 0, 0, 0, 0, 0, 0};
                    dot = kqp_wmma_s8_8(av, bv, dot, hi);
                    const float dx = u.x.s_xd[it][tk][b8];
#pragma unroll
                    for (int k = 0; k < 8; ++k) {
                        const float val = __fmul_rn(__fmul_rn(dw_sh[it][k], dx), (float) dot[k]);
                        sw[mt][k] = (it == 0) ? __fadd_rn(0.0f, val) : __fadd_rn(sw[mt][k], val);
                    }
                }
            }
#pragma unroll
            for (int mt = 0; mt < MTILE; ++mt)
#pragma unroll
                for (int k = 0; k < 8; ++k)
                    acc[mt][q4][k] = (w == 0) ? sw[mt][k] : __fadd_rn(acc[mt][q4][k], sw[mt][k]);
        }
        __syncthreads();
    }

    // Exact XOR-16, 8, 4 (over b8=0..7) then XOR-2, 1 (over q4=0..3)
#pragma unroll
    for (int mt = 0; mt < MTILE; ++mt) {
        const int tk = mt * 16 + l16;
        const int tk_end = (T - mt * 16 < 16) ? (T - mt * 16) : 16;
        if (tk_end > 0) {
#pragma unroll
            for (int q4 = 0; q4 < 4; ++q4) {
                if (tk < T) {
#pragma unroll
                    for (int k = 0; k < 8; ++k) u.r.s_red[b8][l16][kqp_wmma_row_of(k, hi)] = acc[mt][q4][k];
                }
                __syncthreads();
                for (int idx = tid; idx < tk_end * 16; idx += 256) {
                    const int t16 = idx >> 4;
                    const int rr  = idx & 15;
                    const float p0 = __fadd_rn(u.r.s_red[0][t16][rr], u.r.s_red[4][t16][rr]);
                    const float p1 = __fadd_rn(u.r.s_red[1][t16][rr], u.r.s_red[5][t16][rr]);
                    const float p2 = __fadd_rn(u.r.s_red[2][t16][rr], u.r.s_red[6][t16][rr]);
                    const float p3 = __fadd_rn(u.r.s_red[3][t16][rr], u.r.s_red[7][t16][rr]);
                    const float e0 = __fadd_rn(p0, p2);
                    const float e1 = __fadd_rn(p1, p3);
                    u.r.s_q4[q4][t16][rr] = __fadd_rn(e0, e1);
                }
                __syncthreads();
            }
            for (int idx = tid; idx < tk_end * 16; idx += 256) {
                const int t16 = idx >> 4;
                const int rr  = idx & 15;
                if (row0 + rr < n_out) {
                    const float s2_0 = __fadd_rn(u.r.s_q4[0][t16][rr], u.r.s_q4[2][t16][rr]);
                    const float s2_1 = __fadd_rn(u.r.s_q4[1][t16][rr], u.r.s_q4[3][t16][rr]);
                    out[(size_t) (mt * 16 + t16) * (size_t) n_out + row0 + rr] = __fadd_rn(s2_0, s2_1);
                }
            }
            if constexpr (MTILE == 2) {
                if (mt == 0) __syncthreads();
            }
        }
    }
#else
    (void) w1; (void) xq; (void) y1; (void) n_out; (void) T; (void) w2; (void) y2; (void) n_chunks;
#endif
}

// ---- Unified RDNA4 (gfx1201) + RDNA3.5 (gfx1151) 0-ULP Exact-Tree INT8 WMMA Q6_K Kernel (n_in=2048) ----
// Matches native_q6_k_mmvq_kernel<false> (WARPS=4, kbx=w,w+4, XOR-16,8,4,2,1) bit-for-bit (0.000000 ULP)!
// Zero-spill design: stages both kbx = w and w+4 into 19.5 KB LDS + keeps sw[MTILE][8] (16 VGPRs).
template <int MTILE, bool WIDE = false>
__global__ void __launch_bounds__(256, (MTILE == 1 ? 2 : 1)) kqp_dense_i8_wmma_q6k_exact_kernel(
    const uint8_t* __restrict__ weights, const Q81Block* __restrict__ xq,
    float* __restrict__ out, int n_out, int T, int n_chunks = 1) {
#if KQP_DENSE_HAS_WMMA
    static_assert(MTILE == 1 || MTILE == 2, "MTILE must be 1 or 2");
    constexpr int kRows = MTILE * 16;
    constexpr int NB32  = 64;             // 2048 / 32
    constexpr size_t RBYTES = 8u * 210u;  // 8 Q6KBlocks per 2048-wide row

    __shared__ union {
        struct {
            __align__(8) int8_t s_xq[2][kRows][kActPad];
            float s_xd[2][kRows][8];
            float s_dw[2][16];
            int8_t s_sc0[2][8][16];
            int8_t s_sc1[2][8][16];
        } x;
        struct {
            float s_red[8][16][16];
            float s_q4[4][16][16];
        } r;
    } u;

    int bx = (int) blockIdx.x;
    if constexpr (WIDE) {
        const int ch = bx % n_chunks;
        bx /= n_chunks;
        const int t0 = ch * kRows;
        T = (T - t0 > kRows) ? kRows : (T - t0);
        xq  += (size_t) t0 * (size_t) NB32;
        out += (size_t) t0 * (size_t) n_out;
    } else {
        (void) n_chunks;
    }

    const int tid  = (int) threadIdx.x;
    const int w8   = tid >> 5;           // 0..7 -> iqs = w8 * 4 + q4
    const int lane = tid & 31;
    const int l16  = lane & 15;
    const int hi   = lane >> 4;
    const int row0 = bx * 16;
    const int r_my = row0 + l16;
    const bool r_ok = (r_my < n_out);
    const uint8_t* w_my = r_ok ? (weights + (size_t) r_my * RBYTES) : nullptr;

    const int half_blk = w8 >> 2;              // 0 or 1
    const int q8_sub   = (w8 & 3) >> 1;        // 0 or 1
    const int bq8_0    = 4 * half_blk + q8_sub;
    const int bq8_1    = bq8_0 + 2;
    const int sc_off   = 8 * half_blk + (w8 & 3);
    const int vh_sh    = 2 * q8_sub;
    const int u_base   = (w8 & 1) << 2;        // 0 or 4

    if (T < kRows) {
#pragma unroll
        for (int it = 0; it < 2; ++it) {
            for (int i = tid; i < kRows * 32; i += 256) {
                const int tk = i >> 5;
                if (tk >= T) *reinterpret_cast<uint2*>(&u.x.s_xq[it][tk][(i & 31) * 8]) = make_uint2(0u, 0u);
            }
            for (int i = tid; i < kRows * 8; i += 256) {
                const int tk = i >> 3;
                if (tk >= T) u.x.s_xd[it][tk][i & 7] = 0.0f;
            }
        }
    }

    auto stage_blk = [&](int it, int kbx) {
        const int kb0 = kbx * 8;
        for (int idx = tid; idx < kRows * 8; idx += 256) {
            const int tk = idx >> 3;
            const int b  = idx & 7;
            if (tk < T) {
                const Q81Block& xb = xq[(size_t) tk * NB32 + (size_t) (kb0 + b)];
                u.x.s_xd[it][tk][b] = __low2float(xb.ds);
                const uint32_t* s32 = reinterpret_cast<const uint32_t*>(xb.qs);
                uint2* d2 = reinterpret_cast<uint2*>(&u.x.s_xq[it][tk][b * 32]);
                d2[0] = make_uint2(s32[0], s32[1]);
                d2[1] = make_uint2(s32[2], s32[3]);
                d2[2] = make_uint2(s32[4], s32[5]);
                d2[3] = make_uint2(s32[6], s32[7]);
            }
        }
        if (hi == 0) {
            const uint8_t* blk = r_ok ? (w_my + (size_t) kbx * 210u) : nullptr;
            if (w8 == 0) u.x.s_dw[it][l16] = r_ok ? ld_fp16_b2(blk + 208) : 0.0f;
            u.x.s_sc0[it][w8][l16] = r_ok ? reinterpret_cast<const int8_t*>(blk + 192)[sc_off]     : (int8_t) 0;
            u.x.s_sc1[it][w8][l16] = r_ok ? reinterpret_cast<const int8_t*>(blk + 192)[sc_off + 4] : (int8_t) 0;
        }
    };

    float acc[MTILE][4][8];
#pragma unroll
    for (int mt = 0; mt < MTILE; ++mt)
#pragma unroll
        for (int q4 = 0; q4 < 4; ++q4)
#pragma unroll
            for (int k = 0; k < 8; ++k) acc[mt][q4][k] = 0.0f;

#pragma unroll 1
    for (int w = 0; w < 4; ++w) {
        stage_blk(0, w);
        stage_blk(1, w + 4);
        __syncthreads();
#pragma unroll
        for (int q4 = 0; q4 < 4; ++q4) {
            const int uw = u_base + q4;
            float sw[MTILE][8];
#pragma unroll 1
            for (int it = 0; it < 2; ++it) {
                const int kbx = w + it * 4;
                const uint8_t* blk = r_ok ? (w_my + (size_t) kbx * 210u) : nullptr;
                int vi0 = 0, vi1 = 0;
#if KQP_DENSE_WMMA_GFX12
                if (r_ok && hi == 0) {
#else
                if (r_ok) {
#endif
                    const uint32_t vl = ld32_u(blk + w8 * 16 + q4 * 4);
                    const uint32_t vh = ld32_u(blk + 128 + (8 * half_blk + uw) * 4) >> vh_sh;
                    vi0 = (int) ((((vl & 0x0f0f0f0fu) | ((vh << 4) & 0x30303030u)) + 0x60606060u) ^ 0x80808080u);
                    vi1 = (int) (((((vl >> 4) & 0x0f0f0f0fu) | (vh & 0x30303030u)) + 0x60606060u) ^ 0x80808080u);
                }
#pragma unroll
                for (int mt = 0; mt < MTILE; ++mt) {
                    const int tk = mt * 16 + l16;
#if KQP_DENSE_WMMA_GFX12
                    const int u0 = (hi == 0) ? *reinterpret_cast<const int*>(&u.x.s_xq[it][tk][bq8_0 * 32 + uw * 4]) : 0;
                    const int u1 = (hi == 0) ? *reinterpret_cast<const int*>(&u.x.s_xq[it][tk][bq8_1 * 32 + uw * 4]) : 0;
#else
                    const int u0 = *reinterpret_cast<const int*>(&u.x.s_xq[it][tk][bq8_0 * 32 + uw * 4]);
                    const int u1 = *reinterpret_cast<const int*>(&u.x.s_xq[it][tk][bq8_1 * 32 + uw * 4]);
#endif
                    kqp_i32x8_t d0 = {0, 0, 0, 0, 0, 0, 0, 0};
                    kqp_i32x8_t d1 = {0, 0, 0, 0, 0, 0, 0, 0};
                    d0 = kqp_wmma_s8_4(vi0, u0, d0, hi);
                    d1 = kqp_wmma_s8_4(vi1, u1, d1, hi);
                    const float d8_0 = u.x.s_xd[it][tk][bq8_0];
                    const float d8_1 = u.x.s_xd[it][tk][bq8_1];
#pragma unroll
                    for (int k = 0; k < 8; ++k) {
                        const int rr = kqp_wmma_row_of(k, hi);
                        float sumf = 0.0f;
                        sumf += d8_0 * (float) (d0[k] * (int) u.x.s_sc0[it][w8][rr]);
                        sumf += d8_1 * (float) (d1[k] * (int) u.x.s_sc1[it][w8][rr]);
                        const float val = u.x.s_dw[it][rr] * sumf;
                        sw[mt][k] = (it == 0) ? (0.0f + val) : (sw[mt][k] + val);
                    }
                }
            }
#pragma unroll
            for (int mt = 0; mt < MTILE; ++mt)
#pragma unroll
                for (int k = 0; k < 8; ++k)
                    acc[mt][q4][k] = (w == 0) ? sw[mt][k] : (acc[mt][q4][k] + sw[mt][k]);
        }
        __syncthreads();
    }

#pragma unroll
    for (int mt = 0; mt < MTILE; ++mt) {
        const int tk = mt * 16 + l16;
        const int tk_end = (T - mt * 16 < 16) ? (T - mt * 16) : 16;
        if (tk_end > 0) {
#pragma unroll
            for (int q4 = 0; q4 < 4; ++q4) {
                if (tk < T) {
#pragma unroll
                    for (int k = 0; k < 8; ++k) u.r.s_red[w8][l16][kqp_wmma_row_of(k, hi)] = acc[mt][q4][k];
                }
                __syncthreads();
                for (int idx = tid; idx < tk_end * 16; idx += 256) {
                    const int t16 = idx >> 4;
                    const int rr  = idx & 15;
                    const float p0 = __fadd_rn(u.r.s_red[0][t16][rr], u.r.s_red[4][t16][rr]);
                    const float p1 = __fadd_rn(u.r.s_red[1][t16][rr], u.r.s_red[5][t16][rr]);
                    const float p2 = __fadd_rn(u.r.s_red[2][t16][rr], u.r.s_red[6][t16][rr]);
                    const float p3 = __fadd_rn(u.r.s_red[3][t16][rr], u.r.s_red[7][t16][rr]);
                    const float e0 = __fadd_rn(p0, p2);
                    const float e1 = __fadd_rn(p1, p3);
                    u.r.s_q4[q4][t16][rr] = __fadd_rn(e0, e1);
                }
                __syncthreads();
            }
            for (int idx = tid; idx < tk_end * 16; idx += 256) {
                const int t16 = idx >> 4;
                const int rr  = idx & 15;
                if (row0 + rr < n_out) {
                    const float s2_0 = __fadd_rn(u.r.s_q4[0][t16][rr], u.r.s_q4[2][t16][rr]);
                    const float s2_1 = __fadd_rn(u.r.s_q4[1][t16][rr], u.r.s_q4[3][t16][rr]);
                    out[(size_t) (mt * 16 + t16) * (size_t) n_out + row0 + rr] = __fadd_rn(s2_0, s2_1);
                }
            }
            if constexpr (MTILE == 2) {
                if (mt == 0) __syncthreads();
            }
        }
    }
#else
    (void) weights; (void) xq; (void) out; (void) n_out; (void) T; (void) n_chunks;
#endif
}

// rdna_q80_wmma_mmvq only runs for ncols <= 16; for T > 16 stock falls back to scalar native_mmvq
// which is 0.000000-ULP identical to kqp_dense_i8_wmma_q80_exact_kernel, so only defer T <= 16!
static inline bool kqp_strix_defer_q80_to_fast_dec(int T) {
    if (T > 16 || !strata::core::kqp_strix_exact()) return false;
    const char* v = std::getenv("STRATA_HIP_FAST_DEC");
    return v != nullptr && v[0] != '\0' && v[0] != '0';
}

static bool launch_kqp_exact_hip(int ggml_type, const void* weights, const void* x_q8_1, float* y,
                                 int n_in, int n_out, int T, cudaStream_t s) {
    if (T < 4 || n_out <= 0) return false;
    const auto* w = reinterpret_cast<const uint8_t*>(weights);
    const auto* xq = reinterpret_cast<const Q81Block*>(x_q8_1);
    const size_t x_col_blk = (size_t) (n_in >> 5);
    const unsigned grid16 = (unsigned) ((n_out + 15) / 16);
    const bool is_strix = strata::core::kqp_strix_active();

    if (ggml_type == kTypeQ6_K && n_in == 2048 && T >= (is_strix ? 16 : 8)) {
        if (T <= 16) {
            kqp_dense_i8_wmma_q6k_exact_kernel<1, false><<<grid16, 256u, 0, s>>>(w, xq, y, n_out, T);
        } else {
            const int n_chunks = (T + 15) / 16;
            kqp_dense_i8_wmma_q6k_exact_kernel<1, true><<<grid16 * (unsigned) n_chunks, 256u, 0, s>>>(
                w, xq, y, n_out, T, n_chunks);
        }
        return cudaGetLastError() == cudaSuccess;
    }

    const bool q8_in_ok = (n_in == 512 || n_in == 1024 || n_in == 2048 || n_in == 4096);
    const bool q8_shape_ok = is_strix
        ? (!kqp_strix_defer_q80_to_fast_dec(T) && q8_in_ok && T >= 16)
        : (n_in == 512 || n_in == 1024 || (n_in == 2048 && T >= 12) || n_in == 4096);
    if (ggml_type == kTypeQ8_0 && q8_shape_ok) {
        if (T <= 16) {
            if (n_in == 512)       kqp_dense_i8_wmma_q80_exact_kernel<512,  1, false, false><<<grid16, 256u, 0, s>>>(w, xq, y, n_out, T);
            else if (n_in == 1024) kqp_dense_i8_wmma_q80_exact_kernel<1024, 1, false, false><<<grid16, 256u, 0, s>>>(w, xq, y, n_out, T);
            else if (n_in == 2048) kqp_dense_i8_wmma_q80_exact_kernel<2048, 1, false, false><<<grid16, 256u, 0, s>>>(w, xq, y, n_out, T);
            else                   kqp_dense_i8_wmma_q80_exact_kernel<4096, 1, false, false><<<grid16, 256u, 0, s>>>(w, xq, y, n_out, T);
        } else if (n_in == 512 || n_in == 1024) {
            // Small n_in (weights L2/MALL-resident): WIDE MTILE=1 maximizes occupancy (2 blocks/CU) in 1 launch.
            const int n_chunks = (T + 15) / 16;
            const unsigned grid_w = grid16 * (unsigned) n_chunks;
            if (n_in == 512) kqp_dense_i8_wmma_q80_exact_kernel<512,  1, false, true><<<grid_w, 256u, 0, s>>>(w, xq, y, n_out, T, nullptr, nullptr, n_chunks);
            else             kqp_dense_i8_wmma_q80_exact_kernel<1024, 1, false, true><<<grid_w, 256u, 0, s>>>(w, xq, y, n_out, T, nullptr, nullptr, n_chunks);
        } else if (T <= 32) {
            if (n_in == 2048) kqp_dense_i8_wmma_q80_exact_kernel<2048, 2, false, false><<<grid16, 256u, 0, s>>>(w, xq, y, n_out, T);
            else              kqp_dense_i8_wmma_q80_exact_kernel<4096, 2, false, false><<<grid16, 256u, 0, s>>>(w, xq, y, n_out, T);
        } else {
            // Large n_in (2048/4096): single-launch WIDE MTILE=2 reuses each Q8_0 weight row across 32 tokens + shares in L2 across chunks.
            const int n_chunks = (T + 31) / 32;
            const unsigned grid_w = grid16 * (unsigned) n_chunks;
            if (n_in == 2048) kqp_dense_i8_wmma_q80_exact_kernel<2048, 2, false, true><<<grid_w, 256u, 0, s>>>(w, xq, y, n_out, T, nullptr, nullptr, n_chunks);
            else              kqp_dense_i8_wmma_q80_exact_kernel<4096, 2, false, true><<<grid_w, 256u, 0, s>>>(w, xq, y, n_out, T, nullptr, nullptr, n_chunks);
        }
        return cudaGetLastError() == cudaSuccess;
    }

    // For IQ4_XS, Q4_K, Q5_K on gfx1201, tile T > 32 into <=32 chunks through existing 0-ULP launch_exact_r97.
    if (strata::core::kqp_r9700_active() &&
        (ggml_type == kTypeIQ4_XS || ggml_type == kTypeQ4_K || ggml_type == kTypeQ5_K) &&
        (n_in == 2048 || n_in == 4096)) {
        for (int t0 = 0; t0 < T; t0 += 32) {
            const int nt = (T - t0 > 32) ? 32 : (T - t0);
            if (!launch_exact_r97(ggml_type, weights, xq + (size_t) t0 * x_col_blk, y + (size_t) t0 * (size_t) n_out, n_in, n_out, nt, s))
                return false;
        }
        return true;
    }
    return false;
}

static bool launch_kqp_pair_exact_hip(int ggml_type, const void* w1, const void* w2, const void* x_q8_1,
                                      float* y1, float* y2, int n_in, int n_out, int T, cudaStream_t s) {
    if (T < 4 || n_out <= 0 || ggml_type != kTypeQ8_0) return false;
    if (n_in != 512 && n_in != 1024 && n_in != 2048 && n_in != 4096) return false;
    if (strata::core::kqp_strix_active() && (T < 16 || kqp_strix_defer_q80_to_fast_dec(T))) return false;
    const auto* p1 = reinterpret_cast<const uint8_t*>(w1);
    const auto* p2 = reinterpret_cast<const uint8_t*>(w2);
    const auto* xq = reinterpret_cast<const Q81Block*>(x_q8_1);
    const unsigned grid = (unsigned) (2 * ((n_out + 15) / 16));
    if (T <= 16) {
        if (n_in == 512)       kqp_dense_i8_wmma_q80_exact_kernel<512,  1, true, false><<<grid, 256u, 0, s>>>(p1, xq, y1, n_out, T, p2, y2);
        else if (n_in == 1024) kqp_dense_i8_wmma_q80_exact_kernel<1024, 1, true, false><<<grid, 256u, 0, s>>>(p1, xq, y1, n_out, T, p2, y2);
        else if (n_in == 2048) kqp_dense_i8_wmma_q80_exact_kernel<2048, 1, true, false><<<grid, 256u, 0, s>>>(p1, xq, y1, n_out, T, p2, y2);
        else                   kqp_dense_i8_wmma_q80_exact_kernel<4096, 1, true, false><<<grid, 256u, 0, s>>>(p1, xq, y1, n_out, T, p2, y2);
    } else if (n_in == 512 || n_in == 1024 || n_out <= 512) {
        const int n_chunks = (T + 15) / 16;
        const unsigned grid_w = grid * (unsigned) n_chunks;
        if (n_in == 512)       kqp_dense_i8_wmma_q80_exact_kernel<512,  1, true, true><<<grid_w, 256u, 0, s>>>(p1, xq, y1, n_out, T, p2, y2, n_chunks);
        else if (n_in == 1024) kqp_dense_i8_wmma_q80_exact_kernel<1024, 1, true, true><<<grid_w, 256u, 0, s>>>(p1, xq, y1, n_out, T, p2, y2, n_chunks);
        else if (n_in == 2048) kqp_dense_i8_wmma_q80_exact_kernel<2048, 1, true, true><<<grid_w, 256u, 0, s>>>(p1, xq, y1, n_out, T, p2, y2, n_chunks);
        else                   kqp_dense_i8_wmma_q80_exact_kernel<4096, 1, true, true><<<grid_w, 256u, 0, s>>>(p1, xq, y1, n_out, T, p2, y2, n_chunks);
    } else if (T <= 32) {
        if (n_in == 2048) kqp_dense_i8_wmma_q80_exact_kernel<2048, 2, true, false><<<grid, 256u, 0, s>>>(p1, xq, y1, n_out, T, p2, y2);
        else              kqp_dense_i8_wmma_q80_exact_kernel<4096, 2, true, false><<<grid, 256u, 0, s>>>(p1, xq, y1, n_out, T, p2, y2);
    } else {
        const int n_chunks = (T + 31) / 32;
        const unsigned grid_w = grid * (unsigned) n_chunks;
        if (n_in == 2048) kqp_dense_i8_wmma_q80_exact_kernel<2048, 2, true, true><<<grid_w, 256u, 0, s>>>(p1, xq, y1, n_out, T, p2, y2, n_chunks);
        else              kqp_dense_i8_wmma_q80_exact_kernel<4096, 2, true, true><<<grid_w, 256u, 0, s>>>(p1, xq, y1, n_out, T, p2, y2, n_chunks);
    }
    return cudaGetLastError() == cudaSuccess;
}
