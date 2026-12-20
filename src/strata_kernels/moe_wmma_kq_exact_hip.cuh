// Copyright (c) 2026 Niko1221 and the Strata contributors
// SPDX-License-Identifier: MIT
//
// moe_wmma_kq_exact_hip.cuh - 0.000000-ULP bit-exact Wave32 INT8 WMMA Grouped MoE kernels
// for BOTH AMD RDNA4 (gfx1200/gfx1201, R9700) and RDNA3/3.5 (gfx1100..gfx1151, Strix Halo).
//
// Included inside iq_kernels.cu under #if defined(__HIPCC__) && !defined(STRATA_HIP_GFX906).
// Covers 100% of GSQ-RCO-Q4_K_S (+ Q3_K_XL / Q3_K / Q3_K_XXS) routed formats:
//   - IQ4_XS (23), Q3_K (11), Q2_K (10), Q2_0 (42), Q4_K (12)
// Processes up to 16 routed entries per expert group in ONE weight pass on INT8 Matrix Cores
// (v_wmma_i32_16x16x16_iu8), applying exact Split<TY>/S27<12> per-block FP32 scaling and exact
// stock native_gu_fused_kernel / native_down_lds_kernel XOR-tree FP32 reduction -> 0.000000 ULP!
#pragma once

#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx1200__) || defined(__gfx1201__))
#define KQP_MOE_WMMA_GFX12 1
#define KQP_MOE_WMMA_GFX11 0
#define KQP_MOE_HAS_WMMA   1
using kqp_moe_i8_frag_t = int __attribute__((ext_vector_type(2)));
using kqp_moe_i32x8_t   = int __attribute__((ext_vector_type(8)));
__device__ __forceinline__ int kqp_moe_row_of(int k, int hi) { return hi * 8 + k; }
__device__ __forceinline__ kqp_moe_i32x8_t kqp_moe_wmma_s8_16(
    int a0, int a1, int a2, int a3, int b0, int b1, int b2, int b3, kqp_moe_i32x8_t c, int hi) {
    const kqp_moe_i8_frag_t fa = (hi == 0) ? kqp_moe_i8_frag_t{a0, a1} : kqp_moe_i8_frag_t{a2, a3};
    const kqp_moe_i8_frag_t fb = (hi == 0) ? kqp_moe_i8_frag_t{b0, b1} : kqp_moe_i8_frag_t{b2, b3};
    return __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, fa, true, fb, c, false);
}
__device__ __forceinline__ kqp_moe_i32x8_t kqp_moe_wmma_s8_8(
    int a0, int a1, int b0, int b1, kqp_moe_i32x8_t c, int hi) {
    const kqp_moe_i8_frag_t fa = (hi == 0) ? kqp_moe_i8_frag_t{a0, a1} : kqp_moe_i8_frag_t{0, 0};
    const kqp_moe_i8_frag_t fb = (hi == 0) ? kqp_moe_i8_frag_t{b0, b1} : kqp_moe_i8_frag_t{0, 0};
    return __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, fa, true, fb, c, false);
}
#elif defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx1100__) || defined(__gfx1101__) || \
      defined(__gfx1102__) || defined(__gfx1103__) || defined(__gfx1150__) || defined(__gfx1151__))
#define KQP_MOE_WMMA_GFX12 0
#define KQP_MOE_WMMA_GFX11 1
#define KQP_MOE_HAS_WMMA   1
using kqp_moe_i8_frag_t = int __attribute__((ext_vector_type(4)));
using kqp_moe_i32x8_t   = int __attribute__((ext_vector_type(8)));
__device__ __forceinline__ int kqp_moe_row_of(int k, int hi) { return 2 * k + hi; }
__device__ __forceinline__ kqp_moe_i32x8_t kqp_moe_wmma_s8_16(
    int a0, int a1, int a2, int a3, int b0, int b1, int b2, int b3, kqp_moe_i32x8_t c, int) {
    const kqp_moe_i8_frag_t fa = {a0, a1, a2, a3};
    const kqp_moe_i8_frag_t fb = {b0, b1, b2, b3};
    return __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, fa, true, fb, c, false);
}
__device__ __forceinline__ kqp_moe_i32x8_t kqp_moe_wmma_s8_8(
    int a0, int a1, int b0, int b1, kqp_moe_i32x8_t c, int) {
    const kqp_moe_i8_frag_t fa = {a0, a1, 0, 0};
    const kqp_moe_i8_frag_t fb = {b0, b1, 0, 0};
    return __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, fa, true, fb, c, false);
}
#else
#define KQP_MOE_WMMA_GFX12 0
#define KQP_MOE_WMMA_GFX11 0
#define KQP_MOE_HAS_WMMA   0
#endif

__device__ __forceinline__ uint32_t kqp_moe_ld32_u(const uint8_t* p) {
    uint32_t v;
    __builtin_memcpy(&v, p, 4);
    return v;
}
__device__ __forceinline__ uint2 kqp_moe_ld64_u(const uint8_t* p) {
    uint2 v;
    __builtin_memcpy(&v, p, 8);
    return v;
}
__device__ __forceinline__ float kqp_moe_ld_fp16(const uint8_t* p) {
    half h;
    __builtin_memcpy(&h, p, 2);
    return __half2float(h);
}

// Fast bit-exact IQ4_NL / IQ4_XS 4-byte -> (lo4, hi4) signed int8 decode using kvalues_iq4nl.
__device__ __forceinline__ int2 kqp_moe_iq4_4(uint32_t q) {
    return get_int_from_table_16((int) q, kvalues_iq4nl);
}

// Evaluate ONE 32-element sub-block `b` (0..7) of super-block `ch` for 16 rows x 16 tokens in `s_xq`.
// Returns 8 float contributions `out_val[0..7]` matching Split<TY>::apply bit-for-bit!
template <int TY>
__device__ __forceinline__ void kqp_moe_subblock_wmma(
    const uint8_t* w_my, bool r_ok, int ch, int b,
    const int8_t (*s_xq)[kR97MoeActPad], const float (*s_xd)[8], const short2 (*s_q2u)[8],
    int l16, int hi, float (&out_val)[8]) {
#if KQP_MOE_HAS_WMMA
    const int2 xv0 = *reinterpret_cast<const int2*>(&s_xq[l16][b * 32 + 0]);
    const int2 xv1 = *reinterpret_cast<const int2*>(&s_xq[l16][b * 32 + 8]);
    const int2 xv2 = *reinterpret_cast<const int2*>(&s_xq[l16][b * 32 + 16]);
    const int2 xv3 = *reinterpret_cast<const int2*>(&s_xq[l16][b * 32 + 24]);
    const float dx = s_xd[l16][b];

    if constexpr (TY == 23) {  // IQ4_XS
        const uint8_t* blk = r_ok ? (w_my + (size_t) ch * sizeof(block_iq4_xs)) : nullptr;
        const float d_all_my = r_ok ? kqp_moe_ld_fp16(blk) : 0.0f;
        const uint16_t sh = r_ok ? *reinterpret_cast<const uint16_t*>(blk + 2) : (uint16_t) 0u;
        const uint32_t sl = r_ok ? kqp_moe_ld32_u(blk + 4) : 0u;
        const int ls_my = r_ok ? ((int) (((sl >> (4 * b)) & 0x0Fu) | (((sh >> (2 * b)) & 3u) << 4)) - 32) : 0;

        int2 v0 = make_int2(0, 0), v1 = make_int2(0, 0), v2 = make_int2(0, 0), v3 = make_int2(0, 0);
        if (r_ok) {
#if KQP_MOE_WMMA_GFX12
            const uint2 rq = kqp_moe_ld64_u(blk + 8 + b * 16 + hi * 8);
            const int2 t0 = kqp_moe_iq4_4(rq.x);
            const int2 t1 = kqp_moe_iq4_4(rq.y);
            if (hi == 0) { v0 = t0; v1 = t1; } else { v2 = t0; v3 = t1; }
#else
            const uint2 rq0 = kqp_moe_ld64_u(blk + 8 + b * 16 + 0);
            const uint2 rq1 = kqp_moe_ld64_u(blk + 8 + b * 16 + 8);
            v0 = kqp_moe_iq4_4(rq0.x);
            v1 = kqp_moe_iq4_4(rq0.y);
            v2 = kqp_moe_iq4_4(rq1.x);
            v3 = kqp_moe_iq4_4(rq1.y);
#endif
        }
        kqp_moe_i32x8_t dot = {0, 0, 0, 0, 0, 0, 0, 0};
        dot = kqp_moe_wmma_s8_16(v0.x, v1.x, v2.x, v3.x, xv0.x, xv0.y, xv1.x, xv1.y, dot, hi);
        dot = kqp_moe_wmma_s8_16(v0.y, v1.y, v2.y, v3.y, xv2.x, xv2.y, xv3.x, xv3.y, dot, hi);
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const int rr = kqp_moe_row_of(k, hi);
            const float d_all = __shfl_sync(0xFFFFFFFFu, d_all_my, rr);
            const int ls      = __shfl_sync(0xFFFFFFFFu, ls_my, rr);
            out_val[k] = __fmul_rn(__fmul_rn(d_all, dx), (float) (dot[k] * ls));
        }
    } else if constexpr (TY == 11) {  // Q3_K
        const block_q3_K* bq = r_ok ? (reinterpret_cast<const block_q3_K*>(w_my) + ch) : nullptr;
        const float d_all_my = r_ok ? __half2float(bq->d) : 0.0f;
        const uint32_t sc_pack_my = r_ok
            ? ((uint32_t) (q3_k_scale_at(bq->scales, 2 * b + 0) & 0xFFFF) |
               ((uint32_t) (q3_k_scale_at(bq->scales, 2 * b + 1) & 0xFFFF) << 16))
            : 0u;
        const int n = b >> 2, j = b & 3, shift = 2 * j;
        int w0 = 0, w1 = 0, w2 = 0, w3 = 0, w4 = 0, w5 = 0, w6 = 0, w7 = 0;
        if (r_ok) {
            const uint8_t* q = bq->qs + 32 * n;
            const uint8_t* hm_p = bq->hmask;
            auto dec = [&](int k_idx) -> int {
                const uint32_t ql = (kqp_moe_ld32_u(q + 4 * k_idx) >> shift) & 0x03030303u;
                const uint32_t hm = (kqp_moe_ld32_u(hm_p + 4 * k_idx) >> b) & 0x01010101u;
                return __vsub4((int) (ql | (hm << 2)), 0x04040404);
            };
#if KQP_MOE_WMMA_GFX12
            if (hi == 0) { w0 = dec(0); w1 = dec(1); w4 = dec(4); w5 = dec(5); }
            else         { w2 = dec(2); w3 = dec(3); w6 = dec(6); w7 = dec(7); }
#else
            w0 = dec(0); w1 = dec(1); w2 = dec(2); w3 = dec(3);
            w4 = dec(4); w5 = dec(5); w6 = dec(6); w7 = dec(7);
#endif
        }
        kqp_moe_i32x8_t dot0 = {0, 0, 0, 0, 0, 0, 0, 0};
        kqp_moe_i32x8_t dot1 = {0, 0, 0, 0, 0, 0, 0, 0};
        dot0 = kqp_moe_wmma_s8_16(w0, w1, w2, w3, xv0.x, xv0.y, xv1.x, xv1.y, dot0, hi);
        dot1 = kqp_moe_wmma_s8_16(w4, w5, w6, w7, xv2.x, xv2.y, xv3.x, xv3.y, dot1, hi);
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const int rr = kqp_moe_row_of(k, hi);
            const float d_all = __shfl_sync(0xFFFFFFFFu, d_all_my, rr);
            const uint32_t sp = __shfl_sync(0xFFFFFFFFu, sc_pack_my, rr);
            const int s0 = (int) (int16_t) (sp & 0xFFFFu);
            const int s1 = (int) (int16_t) (sp >> 16);
            out_val[k] = (d_all * dx) * (float) (dot0[k] * s0 + dot1[k] * s1);
        }
    } else if constexpr (TY == 10) {  // Q2_K
        const block_q2_K* bq = r_ok ? (reinterpret_cast<const block_q2_K*>(w_my) + ch) : nullptr;
        uint32_t dm_my = 0u, sc_my = 0u;
        if (r_ok) {
            __builtin_memcpy(&dm_my, &bq->dm, 4);
            sc_my = (uint32_t) bq->scales[2 * b + 0] | ((uint32_t) bq->scales[2 * b + 1] << 8);
        }
        const int n = b >> 2, j = b & 3, shift = 2 * j;
        int w0 = 0, w1 = 0, w2 = 0, w3 = 0, w4 = 0, w5 = 0, w6 = 0, w7 = 0;
        if (r_ok) {
            const uint8_t* q = bq->qs + 32 * n;
            auto dec = [&](int k_idx) -> int {
                return (int) ((kqp_moe_ld32_u(q + 4 * k_idx) >> shift) & 0x03030303u);
            };
#if KQP_MOE_WMMA_GFX12
            if (hi == 0) { w0 = dec(0); w1 = dec(1); w4 = dec(4); w5 = dec(5); }
            else         { w2 = dec(2); w3 = dec(3); w6 = dec(6); w7 = dec(7); }
#else
            w0 = dec(0); w1 = dec(1); w2 = dec(2); w3 = dec(3);
            w4 = dec(4); w5 = dec(5); w6 = dec(6); w7 = dec(7);
#endif
        }
        kqp_moe_i32x8_t dot0 = {0, 0, 0, 0, 0, 0, 0, 0};
        kqp_moe_i32x8_t dot1 = {0, 0, 0, 0, 0, 0, 0, 0};
        dot0 = kqp_moe_wmma_s8_16(w0, w1, w2, w3, xv0.x, xv0.y, xv1.x, xv1.y, dot0, hi);
        dot1 = kqp_moe_wmma_s8_16(w4, w5, w6, w7, xv2.x, xv2.y, xv3.x, xv3.y, dot1, hi);
        const short2 su = s_q2u[l16][b];
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const int rr = kqp_moe_row_of(k, hi);
            const uint32_t dmp = __shfl_sync(0xFFFFFFFFu, dm_my, rr);
            const uint32_t scp = __shfl_sync(0xFFFFFFFFu, sc_my, rr);
            const float2 dm = __half22float2(*reinterpret_cast<const half2*>(&dmp));
            const int sc0 = (int) (scp & 0xFFu), sc1 = (int) ((scp >> 8) & 0xFFu);
            const int s0 = sc0 & 0x0F, m0 = sc0 >> 4;
            const int s1 = sc1 & 0x0F, m1 = sc1 >> 4;
            const int sumi = dot0[k] * s0 + dot1[k] * s1;
            const int sumu = (int) su.x * m0 + (int) su.y * m1;
            out_val[k] = dx * (dm.x * (float) sumi - dm.y * (float) sumu);
        }
    } else if constexpr (TY == 42) {  // Q2_0
        const block_q2_0* bq = r_ok ? (reinterpret_cast<const block_q2_0*>(w_my) + ch * 4 + (b >> 1)) : nullptr;
        const float d2_my = r_ok ? (float) bq->d : 0.0f;
        const int iqs = b & 1;
        int qx0 = 0, qy0 = 0, qx1 = 0, qy1 = 0, qx2 = 0, qy2 = 0, qx3 = 0, qy3 = 0;
        if (r_ok) {
            const int16_t* qs = reinterpret_cast<const int16_t*>(bq->qs) + iqs * 4;
            auto dec = [&](int j, int& ox, int& oy) {
                const int q = qs[j];
                const int qe = __byte_perm(0x020100FF, 0x020100FF, q >> 0);
                const int qo = __byte_perm(0x020100FF, 0x020100FF, q >> 2);
                ox = __byte_perm(qe, qo, 0x5140);
                oy = __byte_perm(qe, qo, 0x7362);
            };
#if KQP_MOE_WMMA_GFX12
            if (hi == 0) { dec(0, qx0, qy0); dec(2, qx2, qy2); }
            else         { dec(1, qx1, qy1); dec(3, qx3, qy3); }
#else
            dec(0, qx0, qy0); dec(1, qx1, qy1); dec(2, qx2, qy2); dec(3, qx3, qy3);
#endif
        }
        kqp_moe_i32x8_t dot = {0, 0, 0, 0, 0, 0, 0, 0};
        dot = kqp_moe_wmma_s8_16(qx0, qy0, qx1, qy1, xv0.x, xv0.y, xv1.x, xv1.y, dot, hi);
        dot = kqp_moe_wmma_s8_16(qx2, qy2, qx3, qy3, xv2.x, xv2.y, xv3.x, xv3.y, dot, hi);
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const int rr = kqp_moe_row_of(k, hi);
            const float d2 = __shfl_sync(0xFFFFFFFFu, d2_my, rr);
            out_val[k] = d2 * dx * (float) dot[k];
        }
    }
#else
    (void) w_my; (void) r_ok; (void) ch; (void) b; (void) s_xq; (void) s_xd; (void) s_q2u; (void) l16; (void) hi;
    for (int k = 0; k < 8; ++k) out_val[k] = 0.0f;
#endif
}

// ============================================================================
// 0-ULP Exact INT8 WMMA Grouped Gate/Up + Fused SwiGLU + Q8_1 (K = 2048)
// Formats: IQ4_XS (23), Q3_K (11), Q2_K (10), Q2_0 (42)
// Grid: (n_ff / 32, cap_groups), Block: 256 threads (2 groups of 4 waves: grp 0=gate, grp 1=up).
// Processes 32 gate + 32 up rows in 2 x 16-row passes, up to 16 entries/expert per weight pass!
// ============================================================================
template <int TG>
__global__ void __launch_bounds__(256, 2) moe_gu_wmma_exact_hip_kernel(
    const unsigned long long* __restrict__ grp_ptr,
    const int32_t* __restrict__ grp_start,
    const int32_t* __restrict__ n_groups,
    const int32_t* __restrict__ ent_tok,
    const block_q8_1* __restrict__ xq,
    NativeExpertLayout L,
    block_q8_1* __restrict__ hq,
    int min_cnt) {
#if KQP_MOE_HAS_WMMA
    const int g = (int) blockIdx.y;
    if (g >= *n_groups) return;
    const int e0 = grp_start[g], e1 = grp_start[g + 1];
    const int cnt = e1 - e0;
    if (cnt < min_cnt) return;

    __shared__ union {
        struct {
            __align__(8) int8_t s_xq[16][kR97MoeActPad];  // 4,224 B
            float s_xd[16][8];                            //   512 B
            short2 s_q2u[TG == 10 ? 16 : 1][8];           //   256 B (Q2_K only)
        } x;
        float s_red[2][4][16][16];                        // 8,192 B
    } u;
    __shared__ float s_gu[16][64];                        // 4,096 B -> 12.3 KiB total LDS!

    const int tid  = (int) threadIdx.x;
    const int wave = tid >> 5;
    const int grp  = wave >> 2;  // 0 = gate, 1 = up
    const int gw   = wave & 3;   // 0..3 -> owns b_a = gw, b_b = gw + 4
    const int lane = tid & 31;
    const int l16  = lane & 15;
    const int hi   = lane >> 4;

    const uint8_t* blob = (const uint8_t*) grp_ptr[g];
    const int xb = (int) (L.n_embd >> 5);   // 64 for 2048
    const int hb = (int) (L.n_ff >> 5);     // 16 for 512
    const int r0 = (int) blockIdx.x * 32;
    const int ba = gw, bb = gw + 4;
    constexpr int kChBase[4] = {0, 2, 1, 3};

    for (int c0 = e0; c0 < e1; c0 += 16) {
        const int cn = min(16, e1 - c0);

        for (int p = 0; p < 2; ++p) {
            const int row0 = r0 + p * 16;
            const int r_my = row0 + l16;
            const uint8_t* w_my = blob + (grp ? L.up_off : (size_t) 0) + (size_t) r_my * L.gu_row;

            // Zero inactive token rows once per pass
            if (cn < 16) {
                for (int i = tid; i < 16 * 32; i += 256) {
                    const int tk = i >> 5;
                    if (tk >= cn) *reinterpret_cast<uint2*>(&u.x.s_xq[tk][(i & 31) * 8]) = make_uint2(0u, 0u);
                }
                for (int i = tid; i < 128; i += 256) {
                    const int tk = i >> 3;
                    if (tk >= cn) {
                        u.x.s_xd[tk][i & 7] = 0.0f;
                        if constexpr (TG == 10) u.x.s_q2u[tk][i & 7] = make_short2(0, 0);
                    }
                }
            }

            float b0_a[8], b1_a[8], b0_b[8], b1_b[8];
#pragma unroll
            for (int k = 0; k < 8; ++k) { b0_a[k] = 0.0f; b1_a[k] = 0.0f; b0_b[k] = 0.0f; b1_b[k] = 0.0f; }

#pragma unroll 1
            for (int g4 = 0; g4 < 4; ++g4) {
                const int cb = kChBase[g4];
                float p_a[8], p_b[8];
#pragma unroll 1
                for (int w4 = 0; w4 < 2; ++w4) {
                    const int ch = cb + (w4 << 2);
                    const int kb0 = ch << 3;
                    // Cooperatively stage cn <= 16 tokens x 8 Q8_1 blocks (256 threads = 2 threads/block)
                    const int st_blk  = tid >> 1;
                    const int st_half = tid & 1;
                    const int st_tk   = st_blk >> 3;
                    const int st_b    = st_blk & 7;
                    if (st_tk < cn) {
                        const block_q8_1& xblk = xq[(size_t) ent_tok[c0 + st_tk] * xb + (size_t) (kb0 + st_b)];
                        if (st_half == 0) u.x.s_xd[st_tk][st_b] = __low2float(xblk.ds);
                        const uint32_t* s32 = reinterpret_cast<const uint32_t*>(xblk.qs) + st_half * 4;
                        uint2* d2 = reinterpret_cast<uint2*>(&u.x.s_xq[st_tk][st_b * 32 + st_half * 16]);
                        const uint32_t q0 = s32[0], q1 = s32[1], q2 = s32[2], q3 = s32[3];
                        d2[0] = make_uint2(q0, q1);
                        d2[1] = make_uint2(q2, q3);
                        if constexpr (TG == 10) {
                            int su = 0;
                            su = __builtin_amdgcn_sudot4(true, 0x01010101, true, (int) q0, su, false);
                            su = __builtin_amdgcn_sudot4(true, 0x01010101, true, (int) q1, su, false);
                            su = __builtin_amdgcn_sudot4(true, 0x01010101, true, (int) q2, su, false);
                            su = __builtin_amdgcn_sudot4(true, 0x01010101, true, (int) q3, su, false);
                            if (st_half == 0) u.x.s_q2u[st_tk][st_b].x = (short) su;
                            else              u.x.s_q2u[st_tk][st_b].y = (short) su;
                        }
                    }
                    __syncthreads();

                    float va[8], vb[8];
                    kqp_moe_subblock_wmma<TG>(w_my, true, ch, ba, u.x.s_xq, u.x.s_xd, u.x.s_q2u, l16, hi, va);
                    kqp_moe_subblock_wmma<TG>(w_my, true, ch, bb, u.x.s_xq, u.x.s_xd, u.x.s_q2u, l16, hi, vb);
#pragma unroll
                    for (int k = 0; k < 8; ++k) {
                        p_a[k] = (w4 == 0) ? __fadd_rn(0.0f, va[k]) : __fadd_rn(p_a[k], va[k]);
                        p_b[k] = (w4 == 0) ? __fadd_rn(0.0f, vb[k]) : __fadd_rn(p_b[k], vb[k]);
                    }
                    __syncthreads();
                }
                if (g4 == 0) {
#pragma unroll
                    for (int k = 0; k < 8; ++k) { b0_a[k] = p_a[k]; b0_b[k] = p_b[k]; }
                } else if (g4 == 1) {
#pragma unroll
                    for (int k = 0; k < 8; ++k) {
                        b0_a[k] = __fadd_rn(b0_a[k], p_a[k]);
                        b0_b[k] = __fadd_rn(b0_b[k], p_b[k]);
                    }
                } else if (g4 == 2) {
#pragma unroll
                    for (int k = 0; k < 8; ++k) { b1_a[k] = p_a[k]; b1_b[k] = p_b[k]; }
                } else {
#pragma unroll
                    for (int k = 0; k < 8; ++k) {
                        b1_a[k] = __fadd_rn(b1_a[k], p_a[k]);
                        b1_b[k] = __fadd_rn(b1_b[k], p_b[k]);
                    }
                }
            }

            // Write XOR-4 combined partials to union s_red
            if (l16 < cn) {
#pragma unroll
                for (int k = 0; k < 8; ++k) {
                    const float ca = __fadd_rn(b0_a[k], b1_a[k]);
                    const float cb = __fadd_rn(b0_b[k], b1_b[k]);
                    u.s_red[grp][gw][l16][kqp_moe_row_of(k, hi)] = __fadd_rn(ca, cb);
                }
            }
            __syncthreads();

            // Exact XOR-2, XOR-1 into s_gu[tk][0..31 (gate) | 32..63 (up)]
            for (int idx = tid; idx < cn * 32; idx += 256) {
                const int tk  = idx >> 5;
                const int rg  = (idx >> 4) & 1;   // 0 = gate, 1 = up
                const int rr  = idx & 15;
                const float e0 = __fadd_rn(u.s_red[rg][0][tk][rr], u.s_red[rg][2][tk][rr]);
                const float e1 = __fadd_rn(u.s_red[rg][1][tk][rr], u.s_red[rg][3][tk][rr]);
                s_gu[tk][rg * 32 + p * 16 + rr] = __fadd_rn(e0, e1);
            }
            __syncthreads();
        }

        // Exact stock SwiGLU + Q8_1 quantization across cn entries (8 waves -> <= 2 iters!)
        for (int j = wave; j < cn; j += 8) {
            const float gg = s_gu[j][lane], uu = s_gu[j][32 + lane];
            const float xi = rdna23_swiglu_prod(gg, uu);
            float amax = fabsf(xi), sum = xi;
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) {
                amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
                sum += __shfl_xor_sync(0xffffffffu, sum, o);
            }
            const float d = q8_1_finite(amax / 127.0f);
            const int8_t q = q8_1_quant(xi, d, amax);
            block_q8_1* y = hq + (size_t) (c0 + j) * hb + blockIdx.x;
            y->qs[lane] = q;
            if (lane == 0) y->ds = q8_1_ds(d, sum);
        }
        __syncthreads();
    }
#else
    (void) grp_ptr; (void) grp_start; (void) n_groups; (void) ent_tok; (void) xq; (void) L; (void) hq; (void) min_cnt;
#endif
}

// ============================================================================
// 0-ULP Exact INT8 WMMA Grouped Down Projection (K = 512 = 2 super-blocks!)
// Formats: IQ4_XS (23), Q3_K (11), Q2_K (10), Q2_0 (42)
// Grid: (n_embd / 32, cap_groups), Block: 256 threads (2 groups of 4 waves -> 32 output rows/CTA).
// Stages BOTH super-blocks of cn <= 16 entries ONCE into LDS (1 barrier total for K=512!).
// ============================================================================
template <int TD>
__global__ void __launch_bounds__(256, 2) moe_down_wmma_exact_hip_kernel(
    const unsigned long long* __restrict__ grp_ptr,
    const int32_t* __restrict__ grp_start,
    const int32_t* __restrict__ n_groups,
    const int32_t* __restrict__ ent_dst,
    const block_q8_1* __restrict__ hq,
    NativeExpertLayout L,
    float* __restrict__ out,
    int min_cnt) {
#if KQP_MOE_HAS_WMMA
    const int g = (int) blockIdx.y;
    if (g >= *n_groups) return;
    const int e0 = grp_start[g], e1 = grp_start[g + 1];
    const int cnt = e1 - e0;
    if (cnt < min_cnt) return;

    __shared__ union {
        struct {
            __align__(8) int8_t s_xq[2][16][kR97MoeActPad];  // 8,448 B
            float s_xd[2][16][8];                            // 1,024 B
            short2 s_q2u[2][TD == 10 ? 16 : 1][8];           //   512 B -> 10.0 KiB total LDS!
        } x;
        float s_red[2][4][16][16];                           // 8,192 B
    } u;

    const int tid  = (int) threadIdx.x;
    const int wave = tid >> 5;
    const int grp  = wave >> 2;  // 0 or 1 -> 16 rows each = 32 rows/CTA
    const int gw   = wave & 3;   // 0..3 -> owns b_a = gw, b_b = gw + 4
    const int lane = tid & 31;
    const int l16  = lane & 15;
    const int hi   = lane >> 4;

    const uint8_t* blob = (const uint8_t*) grp_ptr[g];
    const int hb = (int) (L.n_ff >> 5);  // 16
    const int row0 = ((int) blockIdx.x * 2 + grp) * 16;
    const int r_my = row0 + l16;
    const bool r_ok = (r_my < (int) L.n_embd);
    const uint8_t* w_my = r_ok ? (blob + L.down_off + (size_t) r_my * L.d_row) : nullptr;
    const int ba = gw, bb = gw + 4;

    for (int c0 = e0; c0 < e1; c0 += 16) {
        const int cn = min(16, e1 - c0);

        // Stage all cn <= 16 entries x 16 Q8_1 blocks (2 super-blocks) in ONE cooperative pass!
        for (int idx = tid; idx < 256; idx += 256) {
            const int tk = idx >> 4;
            const int b16 = idx & 15;
            const int ch = b16 >> 3;
            const int b  = b16 & 7;
            if (tk < cn) {
                const block_q8_1& hblk = hq[(size_t) (c0 + tk) * hb + (size_t) b16];
                u.x.s_xd[ch][tk][b] = __low2float(hblk.ds);
                const uint32_t* s32 = reinterpret_cast<const uint32_t*>(hblk.qs);
                uint2* d2 = reinterpret_cast<uint2*>(&u.x.s_xq[ch][tk][b * 32]);
                const uint32_t q0 = s32[0], q1 = s32[1], q2 = s32[2], q3 = s32[3];
                const uint32_t q4 = s32[4], q5 = s32[5], q6 = s32[6], q7 = s32[7];
                d2[0] = make_uint2(q0, q1);
                d2[1] = make_uint2(q2, q3);
                d2[2] = make_uint2(q4, q5);
                d2[3] = make_uint2(q6, q7);
                if constexpr (TD == 10) {
                    int su0 = 0, su1 = 0;
                    su0 = __builtin_amdgcn_sudot4(true, 0x01010101, true, (int) q0, su0, false);
                    su0 = __builtin_amdgcn_sudot4(true, 0x01010101, true, (int) q1, su0, false);
                    su0 = __builtin_amdgcn_sudot4(true, 0x01010101, true, (int) q2, su0, false);
                    su0 = __builtin_amdgcn_sudot4(true, 0x01010101, true, (int) q3, su0, false);
                    su1 = __builtin_amdgcn_sudot4(true, 0x01010101, true, (int) q4, su1, false);
                    su1 = __builtin_amdgcn_sudot4(true, 0x01010101, true, (int) q5, su1, false);
                    su1 = __builtin_amdgcn_sudot4(true, 0x01010101, true, (int) q6, su1, false);
                    su1 = __builtin_amdgcn_sudot4(true, 0x01010101, true, (int) q7, su1, false);
                    u.x.s_q2u[ch][tk][b] = make_short2((short) su0, (short) su1);
                }
            } else {
                u.x.s_xd[ch][tk][b] = 0.0f;
                uint2* d2 = reinterpret_cast<uint2*>(&u.x.s_xq[ch][tk][b * 32]);
                d2[0] = make_uint2(0u, 0u); d2[1] = make_uint2(0u, 0u);
                d2[2] = make_uint2(0u, 0u); d2[3] = make_uint2(0u, 0u);
                if constexpr (TD == 10) u.x.s_q2u[ch][tk][b] = make_short2(0, 0);
            }
        }
        __syncthreads();

        float va0[8], va1[8], vb0[8], vb1[8];
        kqp_moe_subblock_wmma<TD>(w_my, r_ok, 0, ba, u.x.s_xq[0], u.x.s_xd[0], u.x.s_q2u[0], l16, hi, va0);
        kqp_moe_subblock_wmma<TD>(w_my, r_ok, 1, ba, u.x.s_xq[1], u.x.s_xd[1], u.x.s_q2u[1], l16, hi, va1);
        kqp_moe_subblock_wmma<TD>(w_my, r_ok, 0, bb, u.x.s_xq[0], u.x.s_xd[0], u.x.s_q2u[0], l16, hi, vb0);
        kqp_moe_subblock_wmma<TD>(w_my, r_ok, 1, bb, u.x.s_xq[1], u.x.s_xd[1], u.x.s_q2u[1], l16, hi, vb1);
        __syncthreads();

        // Exact XOR-8 (sb=0 + sb=1) then XOR-4 (ba + bb)
        if (l16 < cn) {
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                const float sa = __fadd_rn(__fadd_rn(0.0f, va0[k]), __fadd_rn(0.0f, va1[k]));
                const float sb = __fadd_rn(__fadd_rn(0.0f, vb0[k]), __fadd_rn(0.0f, vb1[k]));
                u.s_red[grp][gw][l16][kqp_moe_row_of(k, hi)] = __fadd_rn(sa, sb);
            }
        }
        __syncthreads();

        // Exact XOR-2, XOR-1 -> write out[ent_dst * n_embd + r]
        const int base_row = (int) blockIdx.x * 32;
        for (int idx = tid; idx < cn * 32; idx += 256) {
            const int tk = idx >> 5;
            const int rg = (idx >> 4) & 1;
            const int rr = idx & 15;
            const int row = base_row + rg * 16 + rr;
            if (row < (int) L.n_embd) {
                const float e0s = __fadd_rn(u.s_red[rg][0][tk][rr], u.s_red[rg][2][tk][rr]);
                const float e1s = __fadd_rn(u.s_red[rg][1][tk][rr], u.s_red[rg][3][tk][rr]);
                out[(size_t) ent_dst[c0 + tk] * L.n_embd + (size_t) row] = __fadd_rn(e0s, e1s);
            }
        }
        __syncthreads();
    }
#else
    (void) grp_ptr; (void) grp_start; (void) n_groups; (void) ent_dst; (void) hq; (void) L; (void) out; (void) min_cnt;
#endif
}

// ============================================================================
// 0-ULP Exact INT8 WMMA Grouped Q4_K (type 12) Gate/Up (K=2048) & Down (K=512)
// Matches S27<12> / vec_dot_q4_K_q8_1_impl_vmmq bit-for-bit on both gfx1201 & gfx1151!
// ============================================================================
__device__ __forceinline__ void kqp_moe_q4k_eval_sb(
    const uint8_t* blk, bool r_ok, int j, int qp,
    const int8_t (*s_xq)[kR97MoeActPad], const float (*s_xd)[8], const int16_t (*s_xsum)[8][4],
    int l16, int hi, float (&out_qi)[2][8]) {
#if KQP_MOE_HAS_WMMA
    const int b0 = 2 * j;
    const int jm = j & 1;
    const uint32_t j_hi = (uint32_t) (-int32_t(j >= 2));
    uint32_t dm_my = 0u, scm_my = 0u;
    if (r_ok) {
        dm_my = kqp_moe_ld32_u(blk);
        const uint16_t* sc16 = reinterpret_cast<const uint16_t*>(blk + 4);
        const uint32_t s0 = sc16[jm];
        const uint32_t s2 = sc16[jm + 2];
        const uint32_t s4 = sc16[jm + 4];
        const uint16_t aux0 = (uint16_t) (((s0 & 0x3f3fu) & ~j_hi) |
                              ((((s4 >> 0) & 0x0f0fu) | ((s0 & 0xc0c0u) >> 2)) & j_hi));
        const uint16_t aux1 = (uint16_t) (((s2 & 0x3f3fu) & ~j_hi) |
                              ((((s4 >> 4) & 0x0f0fu) | ((s2 & 0xc0c0u) >> 2)) & j_hi));
        scm_my = (uint32_t) aux0 | ((uint32_t) aux1 << 16);
    }
    float dmx[8], dmy[8];
    uint32_t scm_sh[8];
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        const int rr = kqp_moe_row_of(k, hi);
        const uint32_t dmp = __shfl_sync(0xFFFFFFFFu, dm_my, rr);
        const float2 dmf = __half22float2(*reinterpret_cast<const half2*>(&dmp));
        dmx[k] = dmf.x;
        dmy[k] = dmf.y;
        scm_sh[k] = __shfl_sync(0xFFFFFFFFu, scm_my, rr);
    }

    const float d8_0 = s_xd[l16][b0 + 0];
    const float d8_1 = s_xd[l16][b0 + 1];

#pragma unroll
    for (int qi = 0; qi < 2; ++qi) {
        const int q4 = qp * 2 + qi;
        uint32_t a0_0 = 0u, a0_1 = 0u, a1_0 = 0u, a1_1 = 0u;
#if KQP_MOE_WMMA_GFX12
        const bool load_ok = r_ok && (hi == 0);
#else
        const bool load_ok = r_ok;
#endif
        if (load_ok) {
            const uint8_t* ql_p = blk + 16 + 16 * b0 + 4 * q4;
            const uint32_t vl0 = kqp_moe_ld32_u(ql_p);
            const uint32_t vl1 = kqp_moe_ld32_u(ql_p + 16);
            a0_0 = vl0 & 0x0f0f0f0fu;
            a0_1 = vl1 & 0x0f0f0f0fu;
            a1_0 = (vl0 >> 4) & 0x0f0f0f0fu;
            a1_1 = (vl1 >> 4) & 0x0f0f0f0fu;
        }
#if KQP_MOE_WMMA_GFX12
        const int2 b0v = (hi == 0) ? *reinterpret_cast<const int2*>(&s_xq[l16][(b0 + 0) * 32 + q4 * 8]) : make_int2(0, 0);
        const int2 b1v = (hi == 0) ? *reinterpret_cast<const int2*>(&s_xq[l16][(b0 + 1) * 32 + q4 * 8]) : make_int2(0, 0);
#else
        const int2 b0v = *reinterpret_cast<const int2*>(&s_xq[l16][(b0 + 0) * 32 + q4 * 8]);
        const int2 b1v = *reinterpret_cast<const int2*>(&s_xq[l16][(b0 + 1) * 32 + q4 * 8]);
#endif
        kqp_moe_i32x8_t dot0 = {0, 0, 0, 0, 0, 0, 0, 0};
        kqp_moe_i32x8_t dot1 = {0, 0, 0, 0, 0, 0, 0, 0};
        dot0 = kqp_moe_wmma_s8_8((int) a0_0, (int) a0_1, b0v.x, b0v.y, dot0, hi);
        dot1 = kqp_moe_wmma_s8_8((int) a1_0, (int) a1_1, b1v.x, b1v.y, dot1, hi);

        const int s8_0 = (int) s_xsum[l16][b0 + 0][q4];
        const int s8_1 = (int) s_xsum[l16][b0 + 1][q4];
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const uint32_t sc_pack = scm_sh[k];
            const int sc0 = (int) (sc_pack & 0xFFu);
            const int sc1 = (int) ((sc_pack >> 8) & 0xFFu);
            const int m0  = (int) ((sc_pack >> 16) & 0xFFu);
            const int m1  = (int) ((sc_pack >> 24) & 0xFFu);
            float sumf_d = 0.0f;
            float sumf_m = 0.0f;
            sumf_d += d8_0 * (float) (dot0[k] * sc0);
            sumf_m += d8_0 * (float) (s8_0 * m0);
            sumf_d += d8_1 * (float) (dot1[k] * sc1);
            sumf_m += d8_1 * (float) (s8_1 * m1);
            out_qi[qi][k] = dmx[k] * sumf_d - dmy[k] * sumf_m;
        }
    }
#else
    (void) blk; (void) r_ok; (void) j; (void) qp; (void) s_xq; (void) s_xd; (void) s_xsum; (void) l16; (void) hi;
    for (int qi = 0; qi < 2; ++qi) for (int k = 0; k < 8; ++k) out_qi[qi][k] = 0.0f;
#endif
}

__global__ void __launch_bounds__(256, 2) moe_down_wmma_q4k_exact_hip_kernel(
    const unsigned long long* __restrict__ grp_ptr,
    const int32_t* __restrict__ grp_start,
    const int32_t* __restrict__ n_groups,
    const int32_t* __restrict__ ent_dst,
    const block_q8_1* __restrict__ hq,
    NativeExpertLayout L,
    float* __restrict__ out,
    int min_cnt) {
#if KQP_MOE_HAS_WMMA
    const int g = (int) blockIdx.y;
    if (g >= *n_groups) return;
    const int e0 = grp_start[g], e1 = grp_start[g + 1];
    const int cnt = e1 - e0;
    if (cnt < min_cnt) return;

    __shared__ union {
        struct {
            __align__(8) int8_t s_xq[2][16][kR97MoeActPad];  // 8,448 B
            float s_xd[2][16][8];                            // 1,024 B
            int16_t s_xsum[2][16][8][4];                     // 2,048 B -> 11.5 KiB total LDS!
        } x;
        float s_red[4][4][16][16];                           // 16,384 B
    } u;

    const int tid  = (int) threadIdx.x;
    const int wave = tid >> 5;
    const int j    = wave >> 1;  // 0..3
    const int qp   = wave & 1;   // 0..1
    const int lane = tid & 31;
    const int l16  = lane & 15;
    const int hi   = lane >> 4;

    const uint8_t* blob = (const uint8_t*) grp_ptr[g];
    const int hb = (int) (L.n_ff >> 5);  // 16
    const int row0 = (int) blockIdx.x * 16;
    const int r_my = row0 + l16;
    const bool r_ok = (r_my < (int) L.n_embd);
    const uint8_t* w_my = r_ok ? (blob + L.down_off + (size_t) r_my * L.d_row) : nullptr;

    for (int c0 = e0; c0 < e1; c0 += 16) {
        const int cn = min(16, e1 - c0);
        for (int idx = tid; idx < 256; idx += 256) {
            const int tk = idx >> 4;
            const int b16 = idx & 15;
            const int ch = b16 >> 3;
            const int b  = b16 & 7;
            if (tk < cn) {
                const block_q8_1& hblk = hq[(size_t) (c0 + tk) * hb + (size_t) b16];
                u.x.s_xd[ch][tk][b] = __low2float(hblk.ds);
                const uint32_t* s32 = reinterpret_cast<const uint32_t*>(hblk.qs);
                uint2* d2 = reinterpret_cast<uint2*>(&u.x.s_xq[ch][tk][b * 32]);
#pragma unroll
                for (int q4 = 0; q4 < 4; ++q4) {
                    const uint32_t u0 = s32[q4], u1 = s32[q4 + 4];
                    d2[q4] = make_uint2(u0, u1);
                    const int s0 = __builtin_amdgcn_sudot4(true, 0x01010101, true, (int) u0, 0, false);
                    const int s1 = __builtin_amdgcn_sudot4(true, 0x01010101, true, (int) u1, s0, false);
                    u.x.s_xsum[ch][tk][b][q4] = (int16_t) s1;
                }
            } else {
                u.x.s_xd[ch][tk][b] = 0.0f;
                uint2* d2 = reinterpret_cast<uint2*>(&u.x.s_xq[ch][tk][b * 32]);
                d2[0] = make_uint2(0u, 0u); d2[1] = make_uint2(0u, 0u);
                d2[2] = make_uint2(0u, 0u); d2[3] = make_uint2(0u, 0u);
                u.x.s_xsum[ch][tk][b][0] = 0; u.x.s_xsum[ch][tk][b][1] = 0;
                u.x.s_xsum[ch][tk][b][2] = 0; u.x.s_xsum[ch][tk][b][3] = 0;
            }
        }
        __syncthreads();

        float v0[2][8], v1[2][8];
        kqp_moe_q4k_eval_sb(w_my, r_ok, j, qp, u.x.s_xq[0], u.x.s_xd[0], u.x.s_xsum[0], l16, hi, v0);
        kqp_moe_q4k_eval_sb(r_ok ? (w_my + sizeof(block_q4_K)) : nullptr, r_ok, j, qp, u.x.s_xq[1], u.x.s_xd[1], u.x.s_xsum[1], l16, hi, v1);
        __syncthreads();

        if (l16 < cn) {
#pragma unroll
            for (int qi = 0; qi < 2; ++qi) {
                const int q4 = qp * 2 + qi;
#pragma unroll
                for (int k = 0; k < 8; ++k) {
                    u.s_red[j][q4][l16][kqp_moe_row_of(k, hi)] = __fadd_rn(__fadd_rn(0.0f, v0[qi][k]), __fadd_rn(0.0f, v1[qi][k]));
                }
            }
        }
        __syncthreads();

        for (int idx = tid; idx < cn * 16; idx += 256) {
            const int tk = idx >> 4;
            const int rr = idx & 15;
            if (row0 + rr < (int) L.n_embd) {
                float s4[4];
#pragma unroll
                for (int q4 = 0; q4 < 4; ++q4) {
                    const float s8_0 = __fadd_rn(u.s_red[0][q4][tk][rr], u.s_red[2][q4][tk][rr]);
                    const float s8_1 = __fadd_rn(u.s_red[1][q4][tk][rr], u.s_red[3][q4][tk][rr]);
                    s4[q4] = __fadd_rn(s8_0, s8_1);
                }
                const float s2_0 = __fadd_rn(s4[0], s4[2]);
                const float s2_1 = __fadd_rn(s4[1], s4[3]);
                out[(size_t) ent_dst[c0 + tk] * L.n_embd + (size_t) (row0 + rr)] = __fadd_rn(s2_0, s2_1);
            }
        }
        __syncthreads();
    }
#else
    (void) grp_ptr; (void) grp_start; (void) n_groups; (void) ent_dst; (void) hq; (void) L; (void) out; (void) min_cnt;
#endif
}

__global__ void __launch_bounds__(256, 2) moe_gu_wmma_q4k_exact_hip_kernel(
    const unsigned long long* __restrict__ grp_ptr,
    const int32_t* __restrict__ grp_start,
    const int32_t* __restrict__ n_groups,
    const int32_t* __restrict__ ent_tok,
    const block_q8_1* __restrict__ xq,
    NativeExpertLayout L,
    block_q8_1* __restrict__ hq,
    int min_cnt) {
#if KQP_MOE_HAS_WMMA
    const int g = (int) blockIdx.y;
    if (g >= *n_groups) return;
    const int e0 = grp_start[g], e1 = grp_start[g + 1];
    const int cnt = e1 - e0;
    if (cnt < min_cnt) return;

    __shared__ union {
        struct {
            __align__(8) int8_t s_xq[16][kR97MoeActPad];  // 4,224 B
            float s_xd[16][8];                            //   512 B
            int16_t s_xsum[16][8][4];                     // 1,024 B
        } x;
        float s_red[4][4][16][16];                        // 16,384 B
    } u;
    __shared__ float s_gu[16][64];                        //  4,096 B -> 20.5 KiB total LDS (3 CTAs/CU!)

    const int tid  = (int) threadIdx.x;
    const int wave = tid >> 5;
    const int j    = wave >> 1;  // 0..3
    const int qp   = wave & 1;   // 0..1
    const int lane = tid & 31;
    const int l16  = lane & 15;
    const int hi   = lane >> 4;

    const uint8_t* blob = (const uint8_t*) grp_ptr[g];
    const int xb = (int) (L.n_embd >> 5);   // 64
    const int hb = (int) (L.n_ff >> 5);     // 16
    const int r0 = (int) blockIdx.x * 32;

    for (int c0 = e0; c0 < e1; c0 += 16) {
        const int cn = min(16, e1 - c0);

        for (int p4 = 0; p4 < 4; ++p4) {  // 0=gate[0..15], 1=gate[16..31], 2=up[0..15], 3=up[16..31]
            const bool is_up = (p4 >= 2);
            const int half_p = p4 & 1;
            const int r_my = r0 + half_p * 16 + l16;
            const uint8_t* w_my = blob + (is_up ? L.up_off : (size_t) 0) + (size_t) r_my * L.gu_row;

            if (cn < 16) {
                for (int i = tid; i < 16 * 32; i += 256) {
                    const int tk = i >> 5;
                    if (tk >= cn) *reinterpret_cast<uint2*>(&u.x.s_xq[tk][(i & 31) * 8]) = make_uint2(0u, 0u);
                }
                for (int i = tid; i < 128; i += 256) {
                    const int tk = i >> 3;
                    const int b  = i & 7;
                    if (tk >= cn) {
                        u.x.s_xd[tk][b] = 0.0f;
                        u.x.s_xsum[tk][b][0] = 0; u.x.s_xsum[tk][b][1] = 0;
                        u.x.s_xsum[tk][b][2] = 0; u.x.s_xsum[tk][b][3] = 0;
                    }
                }
            }

            float acc_e[2][8], acc_o[2][8];
#pragma unroll
            for (int qi = 0; qi < 2; ++qi)
#pragma unroll
                for (int k = 0; k < 8; ++k) { acc_e[qi][k] = 0.0f; acc_o[qi][k] = 0.0f; }

            // Exact stock lane L = eo*16 + j*4 + q4 accumulates kbx = eo, eo+2, eo+4, eo+6 in ascending order!
#pragma unroll 1
            for (int ch = 0; ch < 8; ++ch) {
                const int kb0 = ch << 3;
                if (tid < 128) {
                    const int tk = tid >> 3;
                    const int b  = tid & 7;
                    if (tk < cn) {
                        const block_q8_1& xblk = xq[(size_t) ent_tok[c0 + tk] * xb + (size_t) (kb0 + b)];
                        u.x.s_xd[tk][b] = __low2float(xblk.ds);
                        const uint32_t* s32 = reinterpret_cast<const uint32_t*>(xblk.qs);
                        uint2* d2 = reinterpret_cast<uint2*>(&u.x.s_xq[tk][b * 32]);
#pragma unroll
                        for (int q4 = 0; q4 < 4; ++q4) {
                            const uint32_t u0 = s32[q4], u1 = s32[q4 + 4];
                            d2[q4] = make_uint2(u0, u1);
                            const int s0 = __builtin_amdgcn_sudot4(true, 0x01010101, true, (int) u0, 0, false);
                            const int s1 = __builtin_amdgcn_sudot4(true, 0x01010101, true, (int) u1, s0, false);
                            u.x.s_xsum[tk][b][q4] = (int16_t) s1;
                        }
                    }
                }
                __syncthreads();

                float v[2][8];
                kqp_moe_q4k_eval_sb(w_my + (size_t) ch * sizeof(block_q4_K), true, j, qp, u.x.s_xq, u.x.s_xd, u.x.s_xsum, l16, hi, v);
                if ((ch & 1) == 0) {
#pragma unroll
                    for (int qi = 0; qi < 2; ++qi)
#pragma unroll
                        for (int k = 0; k < 8; ++k)
                            acc_e[qi][k] = (ch == 0) ? __fadd_rn(0.0f, v[qi][k]) : __fadd_rn(acc_e[qi][k], v[qi][k]);
                } else {
#pragma unroll
                    for (int qi = 0; qi < 2; ++qi)
#pragma unroll
                        for (int k = 0; k < 8; ++k)
                            acc_o[qi][k] = (ch == 1) ? __fadd_rn(0.0f, v[qi][k]) : __fadd_rn(acc_o[qi][k], v[qi][k]);
                }
                __syncthreads();
            }

            if (l16 < cn) {
#pragma unroll
                for (int qi = 0; qi < 2; ++qi) {
                    const int q4 = qp * 2 + qi;
#pragma unroll
                    for (int k = 0; k < 8; ++k) {
                        u.s_red[j][q4][l16][kqp_moe_row_of(k, hi)] = __fadd_rn(acc_e[qi][k], acc_o[qi][k]);
                    }
                }
            }
            __syncthreads();

            for (int idx = tid; idx < cn * 16; idx += 256) {
                const int tk = idx >> 4;
                const int rr = idx & 15;
                float s4[4];
#pragma unroll
                for (int q4 = 0; q4 < 4; ++q4) {
                    const float s8_0 = __fadd_rn(u.s_red[0][q4][tk][rr], u.s_red[2][q4][tk][rr]);
                    const float s8_1 = __fadd_rn(u.s_red[1][q4][tk][rr], u.s_red[3][q4][tk][rr]);
                    s4[q4] = __fadd_rn(s8_0, s8_1);
                }
                const float s2_0 = __fadd_rn(s4[0], s4[2]);
                const float s2_1 = __fadd_rn(s4[1], s4[3]);
                s_gu[tk][(is_up ? 32 : 0) + half_p * 16 + rr] = __fadd_rn(s2_0, s2_1);
            }
            __syncthreads();
        }

        for (int jw = wave; jw < cn; jw += 8) {
            const float gg = s_gu[jw][lane], uu = s_gu[jw][32 + lane];
            const float xi = rdna23_swiglu_prod(gg, uu);
            float amax = fabsf(xi), sum = xi;
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) {
                amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
                sum += __shfl_xor_sync(0xffffffffu, sum, o);
            }
            const float d = q8_1_finite(amax / 127.0f);
            const int8_t q = q8_1_quant(xi, d, amax);
            block_q8_1* y = hq + (size_t) (c0 + jw) * hb + blockIdx.x;
            y->qs[lane] = q;
            if (lane == 0) y->ds = q8_1_ds(d, sum);
        }
        __syncthreads();
    }
#else
    (void) grp_ptr; (void) grp_start; (void) n_groups; (void) ent_tok; (void) xq; (void) L; (void) hq; (void) min_cnt;
#endif
}

inline bool kqp_hip_wmma_moe_type_ok(int t) {
    return t == 23 || t == 12 || t == 11 || t == 10 || t == 42;
}
