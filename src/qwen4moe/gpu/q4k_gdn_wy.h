// Project Maya - qwen4moe
//
// gpu/q4k_gdn_wy.h - Ampere+ (sm_80+) BF16 Tensor Core Gated DeltaNet WY chunk prefill (S = 128, C = 64).
// Used in fast mode (--repeatable off); keeps the recurrent state M in FP32 registers across chunks while
// computing all 64x128 / 64x64 / 32x128 chunk GEMMs with m16n8k16 BF16 MMA and fusing gdn_out into a.y.
#pragma once

#include "q4_gpu.h"
#include "q4a_gdn.h"

#include <cstdint>

constexpr size_t   q4kf_gdn_wy_mat_lds    = 35840u;  // max(2*64*136*2, 2*64*65*4) + 768 = 35584 -> aligned 35840 B
constexpr size_t   q4kf_gdn_wy_state_lds  = 46080u;  // 34816 (sM 128x136) + 9216 (sA 64x72) + 1536 = 45568 <= 46080 B
constexpr size_t   q4kf_gdn_conv_prep_lds = 64u;     // up to 8 warp sums (32 B -> 64 B)
constexpr int      q4kf_gdn_cp_tt         = 32;      // tokens per CTA in q4k_gdn_conv_prep_fast
constexpr uint64_t q4kf_gdn_wy_block      = 14464u;  // compact BF16 Wk/Wq + F32 Uv/eG/dC per (chunk, head)

struct q4_u4 { uint32_t x, y, z, w; };
struct q4_f4 { float x, y, z, w; };

Q4_DEV void q4_st_u4(void * p, q4_u4 v) {
#if defined(Q4_GPU_CUDA) && defined(__CUDA_ARCH__)
    *reinterpret_cast<uint4 *>(p) = make_uint4(v.x, v.y, v.z, v.w);
#elif defined(Q4_GPU_HIP) && defined(__HIP_DEVICE_COMPILE__)
    *reinterpret_cast<uint4 *>(p) = make_uint4(v.x, v.y, v.z, v.w);
#else
    memcpy(p, &v, sizeof(v));
#endif
}

Q4_DEV q4_f4 q4_ld_f4(const void * p) {
#if defined(Q4_GPU_CUDA) && defined(__CUDA_ARCH__)
    const float4 v = *reinterpret_cast<const float4 *>(p);
    return q4_f4{ v.x, v.y, v.z, v.w };
#elif defined(Q4_GPU_HIP) && defined(__HIP_DEVICE_COMPILE__)
    const float4 v = *reinterpret_cast<const float4 *>(p);
    return q4_f4{ v.x, v.y, v.z, v.w };
#else
    q4_f4 v;
    memcpy(&v, p, sizeof(v));
    return v;
#endif
}

Q4_DEV void q4_st_f4(void * p, q4_f4 v) {
#if defined(Q4_GPU_CUDA) && defined(__CUDA_ARCH__)
    *reinterpret_cast<float4 *>(p) = make_float4(v.x, v.y, v.z, v.w);
#elif defined(Q4_GPU_HIP) && defined(__HIP_DEVICE_COMPILE__)
    *reinterpret_cast<float4 *>(p) = make_float4(v.x, v.y, v.z, v.w);
#else
    memcpy(p, &v, sizeof(v));
#endif
}

Q4_DEV uint32_t q4_pack_bf16x2_fast(float a, float b) {
#if defined(Q4_GPU_CUDA) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    uint32_t r;
    asm("cvt.rn.bf16x2.f32 %0, %2, %1;" : "=r"(r) : "f"(a), "f"(b));
    return r;
#else
    return (uint32_t) q4_f32_to_bf16(a) | ((uint32_t) q4_f32_to_bf16(b) << 16);
#endif
}

Q4_DEV float q4_expf_fast(float x) {
#if defined(Q4_GPU_CUDA) && defined(__CUDA_ARCH__)
    return __expf(x);
#else
    return q4_expf(x);
#endif
}

Q4_DEV float q4_rsqrtf_fast(float x) {
#if defined(Q4_GPU_CUDA) && defined(__CUDA_ARCH__)
    return rsqrtf(x);
#else
    return 1.0f / q4_sqrtf(x);
#endif
}

Q4_DEV float q4_sigmoid_fast(float x) {
    return 1.0f / (1.0f + q4_expf_fast(-x));
}

Q4_DEV float q4_warp_sum_fast(const q4_item & it, float v) {
    Q4_UNROLL
    for (int o = Q4_WARP / 2; o > 0; o >>= 1) {
        v = v + q4_shfl_xor(it, v, o);
    }
    return v;
}

#if defined(Q4_GPU_CUDA) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
#    define Q4_CUDA_MMA_SM80 1

Q4_DEV void q4_mma_bf16_m16n8k16(float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

Q4_DEV void q4_mma_bf16_m16n8k16(float (&d)[4], const uint32_t (&a)[4], const uint32_t (&b)[2]) {
    q4_mma_bf16_m16n8k16(d, a, b[0], b[1]);
}

Q4_DEV void q4_ldmatrix4(uint32_t (&r)[4], const void * p) {
    const uint32_t s = (uint32_t) __cvta_generic_to_shared(p);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(s));
}

Q4_DEV void q4_cp_async16(void * sdst, const void * gsrc, int bytes) {
    const uint32_t s = (uint32_t) __cvta_generic_to_shared(sdst);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(s), "l"(gsrc), "r"(bytes) : "memory");
}

Q4_DEV void q4_cp_async_commit() {
    asm volatile("cp.async.commit_group;" ::: "memory");
}

Q4_DEV void q4_cp_async_wait0() {
    asm volatile("cp.async.wait_group 0;" ::: "memory");
}
#endif

// Part 0: Fused q4k_gdn_conv_prep_fast<128> (S == 128, dc == 4, Hv <= 128, T >= 4, no snap/x_raw).
// Grid: (2 * Hk + Hv, ceil(T / 32)). Each CTA owns one 128-dim head across 32 tokens: causal conv1d + SiLU,
// on-the-fly L2 norm for Q/K heads (h_blk < 2 * Hk), plus beta/g for value heads (h_blk == 2 * Hk).
// Eliminates the full round-trip read+write of Q/K between gdn_conv and gdn_prep.

template <int NT>
Q4_DEV void q4k_gdn_conv_prep_fast(const q4_item & it, unsigned char * lds, const q4a_gdn & a) {
    static_assert(NT == 128, "q4k_gdn_conv_prep_fast: NT = 128");
    constexpr int S     = 128;
    constexpr int DC    = 4;
    constexpr int K1    = DC - 1;
    constexpr int NWARP = NT / Q4_WARP;
    const int     T     = a.seq.step->T;
    const int     t0    = it.by() * q4kf_gdn_cp_tt;
    if (t0 >= T) {
        return;
    }
    const int t1    = q4_min(T, t0 + q4kf_gdn_cp_tt);
    const int h_blk = it.bx();
    const int tid   = it.tid();
    const int c     = h_blk * S + tid;
    const int cd    = q4a_gdn_cd(a);
    const bool is_qk = h_blk < 2 * a.Hk;
    const bool do_bg = (h_blk == 2 * a.Hk) && (tid < a.Hv);

    float *       st  = q4a_gdn_conv_state(a, a.seq.step->slot) + (size_t) c * K1;
    const float * w   = a.conv_w + (size_t) c * DC;
    const float * xc  = a.qkv + (size_t) c;
    const size_t  ld  = (size_t) a.ld_qkv;
    float *       red = reinterpret_cast<float *>(lds);

    const float wr0 = w[0], wr1 = w[1], wr2 = w[2], wr3 = w[3];
    float       w0  = (t0 - 3 < 0) ? st[t0] : xc[(size_t) (t0 - 3) * ld];
    float       w1  = (t0 - 2 < 0) ? st[t0 + 1] : xc[(size_t) (t0 - 2) * ld];
    float       w2  = (t0 - 1 < 0) ? st[t0 + 2] : xc[(size_t) (t0 - 1) * ld];

    const int wid  = q4_warp_id(it);
    const int lane = q4_lane(it);

    for (int t = t0; t < t1; ++t) {
        const float xv  = xc[(size_t) t * ld];
        const float sum = q4_fma(xv, wr3, q4_fma(w2, wr2, q4_fma(w1, wr1, w0 * wr0)));
        float       v   = sum * q4_sigmoid_fast(sum);
        w0              = w1;
        w1              = w2;
        w2              = xv;
        if (is_qk) {
            float ss = v * v;
            Q4_UNROLL
            for (int d = Q4_WARP >> 1; d >= 1; d >>= 1) {
                ss = ss + q4_shfl_xor(it, ss, d);
            }
            float * rb = red + (t & 1) * NWARP;
            if (lane == 0) {
                rb[wid] = ss;
            }
            q4_sync(it);
            float tot = 0.0f;
            Q4_UNROLL
            for (int j = 0; j < NWARP; ++j) {
                tot = tot + rb[j];
            }
            v = v * q4_rsqrtf_fast(tot + a.eps);
        }
        a.x[(size_t) t * (size_t) cd + (size_t) c] = v;
        if (do_bg) {
            const float bl = a.b[(size_t) t * (size_t) a.ld_b + (size_t) tid];
            const float al = a.al[(size_t) t * (size_t) a.ld_al + (size_t) tid];
            a.beta[(size_t) t * (size_t) a.Hv + (size_t) tid] = q4_sigmoid_fast(bl);
            a.g[(size_t) t * (size_t) a.Hv + (size_t) tid]    = q4x_softplus(al + a.dt[tid]) * a.a[tid];
        }
    }
    if (t0 == 0) {
        st[0] = xc[(size_t) (T - 3) * ld];
        st[1] = xc[(size_t) (T - 2) * ld];
        st[2] = xc[(size_t) (T - 1) * ld];
    }
}

// ----------------------------------------------------------------------------------------------------------------
// Part 1: q4k_gdn_wy_mat_tc<128> (grid (ceil(T/64), Hv), S == 128, C == 64)

template <int NT>
Q4_DEV void q4k_gdn_wy_mat_bf16(const q4_item & it, unsigned char * lds, const q4a_gdn & a, int chunk0) {
    static_assert(NT == 128, "q4k_gdn_wy_mat_tc: NT = 128");
#if defined(Q4_CUDA_MMA_SM80)
    constexpr int C = 64, CP = 65, S = 128, STR128 = 136, STR64 = 72;
    const int     T  = a.seq.step->T;
    const int     c_loc = it.bx();
    const int     c     = chunk0 + c_loc;
    const int     h     = it.by();
    const int     t0    = c * C;
    if (t0 >= T) {
        return;
    }
    const int Cc   = q4_min(C, T - t0);
    const int Hv   = a.Hv;
    const int kh   = h % a.Hk;
    const int kd   = q4a_gdn_kd(a);
    const int cd   = q4a_gdn_cd(a);
    const int tid  = it.tid();
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int wm   = warp >> 1;  // 0..1
    const int wn   = warp & 1;   // 0..1
    const int g    = lane >> 2;
    const int tr   = lane & 3;

    const float * xk = a.x + (size_t) t0 * cd + kd + kh * S;
    const float * xq = a.x + (size_t) t0 * cd + kh * S;
    const float * xv = a.x + (size_t) t0 * cd + 2 * kd + h * S;

    // Phase 1: Stage K[64][128] and Q[64][128] as BF16, compute KK = K @ K^T and QK = Q @ K^T via MMA
    uint16_t * sK  = reinterpret_cast<uint16_t *>(lds);                        // [64][136] = 17408 B
    uint16_t * sQ  = sK + C * STR128;                                          // [64][136] = 17408 B
    float *    gv  = reinterpret_cast<float *>(lds + 34816u);                  // [64]
    float *    bv  = gv + C;                                                   // [64]
    float *    bw  = bv + C;                                                   // [64]

    for (int e = tid; e < C * (S / 8); e += NT) {
        const int r  = e >> 4;
        const int i8 = (e & 15) << 3;
        if (r < Cc) {
            const float * pk = xk + (size_t) r * cd + i8;
            const q4_f4   k0 = q4_ld_f4(pk);
            const q4_f4   k1 = q4_ld_f4(pk + 4);
            q4_st_u4(sK + r * STR128 + i8,
                     q4_u4{ q4_pack_bf16x2_fast(k0.x, k0.y), q4_pack_bf16x2_fast(k0.z, k0.w),
                            q4_pack_bf16x2_fast(k1.x, k1.y), q4_pack_bf16x2_fast(k1.z, k1.w) });
            const float * pq = xq + (size_t) r * cd + i8;
            const q4_f4   q0 = q4_ld_f4(pq);
            const q4_f4   q1 = q4_ld_f4(pq + 4);
            q4_st_u4(sQ + r * STR128 + i8,
                     q4_u4{ q4_pack_bf16x2_fast(q0.x, q0.y), q4_pack_bf16x2_fast(q0.z, q0.w),
                            q4_pack_bf16x2_fast(q1.x, q1.y), q4_pack_bf16x2_fast(q1.z, q1.w) });
        } else {
            q4_st_u4(sK + r * STR128 + i8, q4_u4{ 0u, 0u, 0u, 0u });
            q4_st_u4(sQ + r * STR128 + i8, q4_u4{ 0u, 0u, 0u, 0u });
        }
    }
    if (tid < C) {
        gv[tid] = tid < Cc ? a.g[(size_t) (t0 + tid) * Hv + h] : 0.0f;
        bv[tid] = tid < Cc ? a.beta[(size_t) (t0 + tid) * Hv + h] : 0.0f;
    }
    q4_sync(it);

    float kk[2][4][4], qk[2][4][4];
    Q4_UNROLL
    for (int mi = 0; mi < 2; ++mi) {
        Q4_UNROLL
        for (int nj = 0; nj < 4; ++nj) {
            Q4_UNROLL
            for (int r = 0; r < 4; ++r) {
                kk[mi][nj][r] = 0.0f;
                qk[mi][nj][r] = 0.0f;
            }
        }
    }
    const int m_base = wm * 32;
    const int n_base = wn * 32;
    Q4_UNROLL
    for (int k0 = 0; k0 < S; k0 += 16) {
        uint32_t ka0[4], ka1[4], qa0[4], qa1[4], kb0[4], kb1[4];
        q4_ldmatrix4(ka0, &sK[(m_base + 0 + (lane & 15)) * STR128 + k0 + (lane >> 4) * 8]);
        q4_ldmatrix4(ka1, &sK[(m_base + 16 + (lane & 15)) * STR128 + k0 + (lane >> 4) * 8]);
        q4_ldmatrix4(qa0, &sQ[(m_base + 0 + (lane & 15)) * STR128 + k0 + (lane >> 4) * 8]);
        q4_ldmatrix4(qa1, &sQ[(m_base + 16 + (lane & 15)) * STR128 + k0 + (lane >> 4) * 8]);
        q4_ldmatrix4(kb0, &sK[(n_base + 0 + (lane & 15)) * STR128 + k0 + (lane >> 4) * 8]);
        q4_ldmatrix4(kb1, &sK[(n_base + 16 + (lane & 15)) * STR128 + k0 + (lane >> 4) * 8]);
        q4_mma_bf16_m16n8k16(kk[0][0], ka0, kb0[0], kb0[2]);
        q4_mma_bf16_m16n8k16(kk[0][1], ka0, kb0[1], kb0[3]);
        q4_mma_bf16_m16n8k16(kk[0][2], ka0, kb1[0], kb1[2]);
        q4_mma_bf16_m16n8k16(kk[0][3], ka0, kb1[1], kb1[3]);
        q4_mma_bf16_m16n8k16(kk[1][0], ka1, kb0[0], kb0[2]);
        q4_mma_bf16_m16n8k16(kk[1][1], ka1, kb0[1], kb0[3]);
        q4_mma_bf16_m16n8k16(kk[1][2], ka1, kb1[0], kb1[2]);
        q4_mma_bf16_m16n8k16(kk[1][3], ka1, kb1[1], kb1[3]);
        q4_mma_bf16_m16n8k16(qk[0][0], qa0, kb0[0], kb0[2]);
        q4_mma_bf16_m16n8k16(qk[0][1], qa0, kb0[1], kb0[3]);
        q4_mma_bf16_m16n8k16(qk[0][2], qa0, kb1[0], kb1[2]);
        q4_mma_bf16_m16n8k16(qk[0][3], qa0, kb1[1], kb1[3]);
        q4_mma_bf16_m16n8k16(qk[1][0], qa1, kb0[0], kb0[2]);
        q4_mma_bf16_m16n8k16(qk[1][1], qa1, kb0[1], kb0[3]);
        q4_mma_bf16_m16n8k16(qk[1][2], qa1, kb1[0], kb1[2]);
        q4_mma_bf16_m16n8k16(qk[1][3], qa1, kb1[1], kb1[3]);
    }
    q4_sync(it);

    // Phase 2: Reuse LDS for P[64][65] (16640 B) and TI[64][65] (16640 B):
    //   P[r][s] = k_r . k_s for s < r, and P[s][r] = q_r . k_s for s <= r (so P holds both triangles cleanly!)
    float * P  = reinterpret_cast<float *>(lds);  // [64][65] = 16640 B
    float * TI = P + C * CP;                      // [64][65] = 16640 B
    auto store_p = [&](int r, int s, float vkk, float vqk) {
        if (s < r) {
            P[r * CP + s] = vkk;
            P[s * CP + r] = vqk;
        } else if (s == r) {
            P[r * CP + r] = vqk;
        }
    };
    Q4_UNROLL
    for (int mi = 0; mi < 2; ++mi) {
        const int r_lo = m_base + mi * 16 + g;
        const int r_hi = r_lo + 8;
        Q4_UNROLL
        for (int nj = 0; nj < 4; ++nj) {
            const int s_lo = n_base + nj * 8 + 2 * tr;
            const int s_hi = s_lo + 1;
            store_p(r_lo, s_lo, kk[mi][nj][0], qk[mi][nj][0]);
            store_p(r_lo, s_hi, kk[mi][nj][1], qk[mi][nj][1]);
            store_p(r_hi, s_lo, kk[mi][nj][2], qk[mi][nj][2]);
            store_p(r_hi, s_hi, kk[mi][nj][3], qk[mi][nj][3]);
        }
    }
    q4_sync(it);

    // Compact block layout inside q4a_gdn_wy_block(128) = 20608 floats (all offsets 16B aligned for cp.async16):
    //   Wk_bf16 [64][128] u16 (4096 f32) | Wq_bf16 [64][64] u16 (2048 f32) | Uv [64][128] f32 (8192) | eG [64] | dC [64]
    float *    blk = a.wy + ((uint64_t) c_loc * (uint64_t) Hv + (uint64_t) h) * q4kf_gdn_wy_block;
    uint16_t * Wk  = reinterpret_cast<uint16_t *>(blk);
    uint16_t * Wq  = reinterpret_cast<uint16_t *>(blk + 4096u);
    float *    Uv  = blk + 6144u;
    float *    eG  = blk + 14336u;
    float *    dC  = blk + 14400u;

    if (tid < Cc) {
        const int  r  = tid;
        uint16_t * wq = Wq + r * C;
        wq[r]         = q4_f32_to_bf16(P[r * CP + r]);
        float sr      = 0.0f;
        for (int s = r - 1; s >= 0; --s) {
            sr            = sr + gv[s + 1];
            const float D = q4_expf_fast(sr);
            wq[s]         = q4_f32_to_bf16(D * P[s * CP + r]);
            P[r * CP + s] = (bv[r] * D) * P[r * CP + s];
            if (r == Cc - 1) {
                dC[s] = D;
            }
        }
        for (int s = r + 1; s < C; ++s) {
            wq[s] = 0u;
        }
        const float eg = q4_expf_fast(sr + gv[0]);
        eG[r]          = eg;
        bw[r]          = bv[r] * eg;
        if (r == Cc - 1) {
            dC[r] = 1.0f;
        }
    }
    q4_sync(it);

    // Solve TI = (I + A)^-1 via 4x16x16 parallel block inversion (128 threads; >10x shorter critical path)
    for (int e = tid; e < C * CP; e += NT) {
        TI[e] = 0.0f;
    }
    q4_sync(it);
    if (tid < 64) {
        const int b     = tid >> 4;
        const int c0    = b * 16;
        const int col   = c0 + (tid & 15);
        const int r_end = (c0 + 16) < Cc ? (c0 + 16) : Cc;
        if (col < Cc) {
            TI[col * CP + col] = 1.0f;
            for (int r = col + 1; r < r_end; ++r) {
                float s_ = 0.0f;
                for (int s = col; s < r; ++s) {
                    s_ = q4_fma(P[r * CP + s], TI[s * CP + col], s_);
                }
                TI[r * CP + col] = -s_;
            }
        }
    }
    q4_sync(it);
    // Merge 16x16 -> 32x32: T10 = -TI_11 * P_10 (stored in upper triangle TI[c][r]), then TI_10 = T10 * TI_00
    for (int e = tid; e < 512; e += NT) {
        const int p  = e >> 8;
        const int r0 = p * 32 + 16;
        const int c0 = p * 32;
        const int r  = r0 + ((e >> 4) & 15);
        const int c  = c0 + (e & 15);
        float     s_ = 0.0f;
        if (r < Cc) {
            for (int k = r0; k <= r; ++k) {
                s_ = q4_fma(TI[r * CP + k], P[k * CP + c], s_);
            }
        }
        TI[c * CP + r] = -s_;
    }
    q4_sync(it);
    for (int e = tid; e < 512; e += NT) {
        const int p  = e >> 8;
        const int r0 = p * 32 + 16;
        const int c0 = p * 32;
        const int r  = r0 + ((e >> 4) & 15);
        const int c  = c0 + (e & 15);
        if (r < Cc) {
            float s_ = 0.0f;
            for (int k = c; k < c0 + 16; ++k) {
                s_ = q4_fma(TI[k * CP + r], TI[k * CP + c], s_);
            }
            TI[r * CP + c] = s_;
        }
    }
    q4_sync(it);
    // Merge 32x32 -> 64x64: T_BA = -TI_BB * P_BA (in upper triangle TI[c][r]), then TI_BA = T_BA * TI_AA
    if (Cc > 32) {
        for (int e = tid; e < 1024; e += NT) {
            const int r  = 32 + (e >> 5);
            const int c  = e & 31;
            float     s_ = 0.0f;
            if (r < Cc) {
                for (int k = 32; k <= r; ++k) {
                    s_ = q4_fma(TI[r * CP + k], P[k * CP + c], s_);
                }
            }
            TI[c * CP + r] = -s_;
        }
        q4_sync(it);
        for (int e = tid; e < 1024; e += NT) {
            const int r = 32 + (e >> 5);
            const int c = e & 31;
            if (r < Cc) {
                float s_ = 0.0f;
                for (int k = c; k < 32; ++k) {
                    s_ = q4_fma(TI[k * CP + r], TI[k * CP + c], s_);
                }
                TI[r * CP + c] = s_;
            }
        }
        q4_sync(it);
    }

    // Phase 3: Wk = TI @ (diag(bw) K) and Uv = TI @ (diag(bv) V) via MMA
    // Convert TI (at offset 16640 B) -> BF16 sTI[64][72] (at offset 0, 9216 B: no overlap!)
    uint16_t * sTI = reinterpret_cast<uint16_t *>(lds);  // [64][72] = 9216 B
    for (int e = tid; e < C * C; e += NT) {
        const int r       = e >> 6;
        const int s       = e & 63;
        sTI[r * STR64 + s] = q4_f32_to_bf16((r < Cc && s <= r) ? TI[r * CP + s] : 0.0f);
    }
    q4_sync(it);

    // Stage sKT[128][72] (at offset 9216 B: 9216 + 18432 = 27648 B <= 34816 B)
    uint16_t * sXT = reinterpret_cast<uint16_t *>(lds + 9216u);  // [128][72] = 18432 B
    auto run_ti_x = [&](const float * src_x, const float * sc, float * dst_f32, uint16_t * dst_bf16) {
        for (int e = tid; e < C * (S / 4); e += NT) {
            const int s  = e >> 5;
            const int i4 = (e & 31) << 2;
            if (s < Cc) {
                const float sv = sc[s];
                const q4_f4 v  = q4_ld_f4(src_x + (size_t) s * cd + i4);
                sXT[(i4 + 0) * STR64 + s] = q4_f32_to_bf16(sv * v.x);
                sXT[(i4 + 1) * STR64 + s] = q4_f32_to_bf16(sv * v.y);
                sXT[(i4 + 2) * STR64 + s] = q4_f32_to_bf16(sv * v.z);
                sXT[(i4 + 3) * STR64 + s] = q4_f32_to_bf16(sv * v.w);
            } else {
                sXT[(i4 + 0) * STR64 + s] = 0u;
                sXT[(i4 + 1) * STR64 + s] = 0u;
                sXT[(i4 + 2) * STR64 + s] = 0u;
                sXT[(i4 + 3) * STR64 + s] = 0u;
            }
        }
        q4_sync(it);
        // 4 warps: wm (0..1) -> 32 rows of sTI, wn (0..1) -> 64 cols of sXT (2 passes of 32 cols)
        Q4_UNROLL
        for (int half = 0; half < 2; ++half) {
            float o[2][4][4];
            Q4_UNROLL
            for (int mi = 0; mi < 2; ++mi) {
                Q4_UNROLL
                for (int nj = 0; nj < 4; ++nj) {
                    o[mi][nj][0] = 0.0f; o[mi][nj][1] = 0.0f; o[mi][nj][2] = 0.0f; o[mi][nj][3] = 0.0f;
                }
            }
            const int col_base = (wn * 2 + half) * 32;
            Q4_UNROLL
            for (int k0 = 0; k0 < C; k0 += 16) {
                uint32_t ta0[4], ta1[4], xb0[4], xb1[4];
                q4_ldmatrix4(ta0, &sTI[(m_base + 0 + (lane & 15)) * STR64 + k0 + (lane >> 4) * 8]);
                q4_ldmatrix4(ta1, &sTI[(m_base + 16 + (lane & 15)) * STR64 + k0 + (lane >> 4) * 8]);
                q4_ldmatrix4(xb0, &sXT[(col_base + 0 + (lane & 15)) * STR64 + k0 + (lane >> 4) * 8]);
                q4_ldmatrix4(xb1, &sXT[(col_base + 16 + (lane & 15)) * STR64 + k0 + (lane >> 4) * 8]);
                q4_mma_bf16_m16n8k16(o[0][0], ta0, xb0[0], xb0[2]);
                q4_mma_bf16_m16n8k16(o[0][1], ta0, xb0[1], xb0[3]);
                q4_mma_bf16_m16n8k16(o[0][2], ta0, xb1[0], xb1[2]);
                q4_mma_bf16_m16n8k16(o[0][3], ta0, xb1[1], xb1[3]);
                q4_mma_bf16_m16n8k16(o[1][0], ta1, xb0[0], xb0[2]);
                q4_mma_bf16_m16n8k16(o[1][1], ta1, xb0[1], xb0[3]);
                q4_mma_bf16_m16n8k16(o[1][2], ta1, xb1[0], xb1[2]);
                q4_mma_bf16_m16n8k16(o[1][3], ta1, xb1[1], xb1[3]);
            }
            Q4_UNROLL
            for (int mi = 0; mi < 2; ++mi) {
                const int r_lo = m_base + mi * 16 + g;
                const int r_hi = r_lo + 8;
                Q4_UNROLL
                for (int nj = 0; nj < 4; ++nj) {
                    const int i_lo = col_base + nj * 8 + 2 * tr;
                    if (dst_bf16 != nullptr) {
                        uint32_t * d32 = reinterpret_cast<uint32_t *>(dst_bf16);
                        if (r_lo < Cc) {
                            d32[((size_t) r_lo * S + i_lo) >> 1] = q4_pack_bf16x2_fast(o[mi][nj][0], o[mi][nj][1]);
                        }
                        if (r_hi < Cc) {
                            d32[((size_t) r_hi * S + i_lo) >> 1] = q4_pack_bf16x2_fast(o[mi][nj][2], o[mi][nj][3]);
                        }
                    } else {
                        if (r_lo < Cc) {
                            dst_f32[(size_t) r_lo * S + i_lo]     = o[mi][nj][0];
                            dst_f32[(size_t) r_lo * S + i_lo + 1] = o[mi][nj][1];
                        }
                        if (r_hi < Cc) {
                            dst_f32[(size_t) r_hi * S + i_lo]     = o[mi][nj][2];
                            dst_f32[(size_t) r_hi * S + i_lo + 1] = o[mi][nj][3];
                        }
                    }
                }
            }
        }
        q4_sync(it);
    };

    run_ti_x(xk, bw, nullptr, Wk);
    run_ti_x(xv, bv, Uv, nullptr);
#else
    (void) it; (void) lds; (void) a;
#endif
}

// ----------------------------------------------------------------------------------------------------------------
// Part 2: q4k_gdn_wy_state_tc<256> (grid (Hv), S == 128, C == 64; 1 CTA per head = 1 wave on 36 SMs,
// entire 128x128 FP32 state M in registers (64 regs/thread), full 128x136 BF16 sM in LDS so ALL 8 warps stay
// 100% active across every phase (pack M once/chunk, 8-warp Wk@M^T, Q@M^T, Wq@u^T, u^T@K, fused gdn_out)).

template <int NT>
Q4_DEV void q4k_gdn_wy_state_bf16(const q4_item & it, unsigned char * lds, const q4a_gdn & a, int chunk0, int nch_max) {
    static_assert(NT == 256, "q4k_gdn_wy_state_tc: NT = 256");
#if defined(Q4_CUDA_MMA_SM80)
    constexpr int C = 64, S = 128, STR128 = 136, STR64 = 72;
    const int     T = a.seq.step->T;
    if (T <= 0) {
        return;
    }
    const int h    = it.bx();
    const int kh   = h % a.Hk;
    const int kd   = q4a_gdn_kd(a);
    const int vd   = q4a_gdn_vd(a);
    const int cd   = q4a_gdn_cd(a);
    const int tid  = it.tid();
    const int warp = tid >> 5;   // 0..7
    const int lane = tid & 31;
    const int wm   = warp & 1;   // 0..1: state rows [0..63] / [64..127] (output value-dim half)
    const int wn   = warp >> 1;  // 0..3: state cols [32*wn..+31] AND token rows [16*wn..+15]
    const int g    = lane >> 2;
    const int tr   = lane & 3;
    const int wr0  = wn * 16;
    const int j_h  = wm * 64;

    // LDS carving (total 45568 B <= q4kf_gdn_wy_state_lds = 46080 B < 48 KiB):
    //   Phases 1-3: sM[128][136] (34816 B) + sA[64][72] (9216 B) = 44032 B
    //   Phase 4:    sUT[128][72] (18432 B) + sWq[64][72] (9216 B) = 27648 B (inside first 44032 B)
    //   Phase 5:    sUT[128][72] (18432 B) + sKT[128][72] (18432 B) = 36864 B (inside first 44032 B)
    //   Scalars at 44032 B: sEG[64] + sDC[64] + sNW[128] + sSS[128] = 1536 B
    uint16_t * sM  = reinterpret_cast<uint16_t *>(lds);            // 34816 B
    uint16_t * sA  = sM + S * STR128;                              //  9216 B (64 x 72)
    uint16_t * sUT = sM;                                           // 18432 B (128 x 72)
    uint16_t * sWq = sUT + S * STR64;                              //  9216 B (64 x 72)
    uint16_t * sKT = sUT + S * STR64;                              // 18432 B (128 x 72)
    float *    sEG = reinterpret_cast<float *>(sA + C * STR64);    //   256 B
    float *    sDC = sEG + C;                                      //   256 B
    float *    sNW = sDC + C;                                      //   512 B
    float *    sSS = sNW + S;                                      //   512 B

    if (tid < S && a.norm_w != nullptr) {
        sNW[tid] = a.norm_w[tid];
    }

    // Load FP32 state M[128][128] into registers: (wm, wn) owns 64 rows x 32 cols = 64 floats/thread
    float * M_base = q4a_gdn_ssm(a, a.seq.step->slot) + (size_t) (h * S) * S;
    float   m[4][4][4];
    Q4_UNROLL
    for (int mi = 0; mi < 4; ++mi) {
        const int r_lo = j_h + mi * 16 + g;
        const int r_hi = r_lo + 8;
        Q4_UNROLL
        for (int nj = 0; nj < 4; ++nj) {
            const int c_lo = wn * 32 + nj * 8 + 2 * tr;
            m[mi][nj][0]   = M_base[(size_t) r_lo * S + c_lo];
            m[mi][nj][1]   = M_base[(size_t) r_lo * S + c_lo + 1];
            m[mi][nj][2]   = M_base[(size_t) r_hi * S + c_lo];
            m[mi][nj][3]   = M_base[(size_t) r_hi * S + c_lo + 1];
        }
    }

    const float scale    = 1.0f / q4_sqrtf((float) S);
    const int   nch_tot  = (T + C - 1) / C;
    const int   nch      = q4_min(nch_max, nch_tot - chunk0);
    if (nch <= 0) { return; }
    const bool  fuse_out = (a.fuse_out != 0u && a.y != nullptr && a.z != nullptr && a.norm_w != nullptr);

    auto run_mat_m_half = [&](int khalf, float (&dst)[8][4]) {
        const int k_base = khalf * 64;
        Q4_UNROLL
        for (int k0 = 0; k0 < 64; k0 += 16) {
            uint32_t wa[4];
            q4_ldmatrix4(wa, &sA[(wr0 + (lane & 15)) * STR64 + k0 + (lane >> 4) * 8]);
            Q4_UNROLL
            for (int b = 0; b < 4; ++b) {
                uint32_t mb[4];
                q4_ldmatrix4(mb, &sM[(j_h + b * 16 + (lane & 15)) * STR128 + k_base + k0 + (lane >> 4) * 8]);
                q4_mma_bf16_m16n8k16(dst[2 * b + 0], wa, mb[0], mb[2]);
                q4_mma_bf16_m16n8k16(dst[2 * b + 1], wa, mb[1], mb[3]);
            }
        }
    };

    for (int c_loc = 0; c_loc < nch; ++c_loc) {
        const int        c   = chunk0 + c_loc;
        const int        t0  = c * C;
        const int        Cc  = q4_min(C, T - t0);
        const float *    blk = a.wy + ((uint64_t) c_loc * (uint64_t) a.Hv + (uint64_t) h) * q4kf_gdn_wy_block;
        const uint16_t * Wk  = reinterpret_cast<const uint16_t *>(blk);
        const uint16_t * Wq  = reinterpret_cast<const uint16_t *>(blk + 4096u);
        const float *    Uv  = blk + 6144u;
        const float *    eG  = blk + 14336u;
        const float *    dC  = blk + 14400u;
        const float *    xk  = a.x + (size_t) t0 * cd + kd + kh * S;
        const float *    xq  = a.x + (size_t) t0 * cd + kh * S;

        // 1. Async load Wk[0..63][0..63] -> sA, load eG/dC, pack FULL M[128][128] -> sM (ONCE per chunk, all 8 warps!)
        Q4_UNROLL
        for (int e = tid; e < C * (64 / 8); e += NT) {
            const int       r    = e >> 3;
            const int       i8   = (e & 7) << 3;
            const bool      ok   = r < Cc;
            const uint8_t * gsrc = reinterpret_cast<const uint8_t *>(Wk + (ok ? ((size_t) r * S + i8) : 0u));
            q4_cp_async16(&sA[r * STR64 + i8], gsrc, ok ? 16 : 0);
        }
        q4_cp_async_commit();
        if (tid < C) {
            sEG[tid] = tid < Cc ? eG[tid] : 0.0f;
            sDC[tid] = tid < Cc ? dC[tid] : 0.0f;
        }
        Q4_UNROLL
        for (int mi = 0; mi < 4; ++mi) {
            const int r_lo = j_h + mi * 16 + g;
            const int r_hi = r_lo + 8;
            Q4_UNROLL
            for (int nj = 0; nj < 4; ++nj) {
                const int c_lo               = wn * 32 + nj * 8 + 2 * tr;
                sM[r_lo * STR128 + c_lo]     = q4_f32_to_bf16(m[mi][nj][0]);
                sM[r_lo * STR128 + c_lo + 1] = q4_f32_to_bf16(m[mi][nj][1]);
                sM[r_hi * STR128 + c_lo]     = q4_f32_to_bf16(m[mi][nj][2]);
                sM[r_hi * STR128 + c_lo + 1] = q4_f32_to_bf16(m[mi][nj][3]);
            }
        }
        q4_cp_async_wait0();
        q4_sync(it);

        // 2. u = Uv - Wk @ M^T (all 8 warps active!)
        float u_reg[8][4];
        Q4_UNROLL
        for (int nj = 0; nj < 8; ++nj) {
            u_reg[nj][0] = 0.0f; u_reg[nj][1] = 0.0f; u_reg[nj][2] = 0.0f; u_reg[nj][3] = 0.0f;
        }
        run_mat_m_half(0, u_reg);
        q4_sync(it);
        Q4_UNROLL
        for (int e = tid; e < C * (64 / 8); e += NT) {
            const int       r    = e >> 3;
            const int       i8   = (e & 7) << 3;
            const bool      ok   = r < Cc;
            const uint8_t * gsrc = reinterpret_cast<const uint8_t *>(Wk + (ok ? ((size_t) r * S + 64 + i8) : 0u));
            q4_cp_async16(&sA[r * STR64 + i8], gsrc, ok ? 16 : 0);
        }
        q4_cp_async_commit();
        q4_cp_async_wait0();
        q4_sync(it);
        run_mat_m_half(1, u_reg);
        {
            const int r_lo = wr0 + g;
            const int r_hi = r_lo + 8;
            Q4_UNROLL
            for (int nj = 0; nj < 8; ++nj) {
                const int c_lo = nj * 8 + 2 * tr;
                u_reg[nj][0]   = r_lo < Cc ? (Uv[(size_t) r_lo * S + j_h + c_lo] - u_reg[nj][0]) : 0.0f;
                u_reg[nj][1]   = r_lo < Cc ? (Uv[(size_t) r_lo * S + j_h + c_lo + 1] - u_reg[nj][1]) : 0.0f;
                u_reg[nj][2]   = r_hi < Cc ? (Uv[(size_t) r_hi * S + j_h + c_lo] - u_reg[nj][2]) : 0.0f;
                u_reg[nj][3]   = r_hi < Cc ? (Uv[(size_t) r_hi * S + j_h + c_lo + 1] - u_reg[nj][3]) : 0.0f;
            }
        }
        q4_sync(it);

        // 3. yq = eG * (Q @ M^T) reusing FULL sM (all 8 warps active!)
        auto load_q_half = [&](int khalf) {
            const int k_base = khalf * 64;
            Q4_UNROLL
            for (int e = tid; e < C * (64 / 8); e += NT) {
                const int r  = e >> 3;
                const int i8 = (e & 7) << 3;
                if (r < Cc) {
                    const float * p  = xq + (size_t) r * cd + k_base + i8;
                    const q4_f4   f0 = q4_ld_f4(p);
                    const q4_f4   f1 = q4_ld_f4(p + 4);
                    q4_st_u4(sA + r * STR64 + i8,
                             q4_u4{ q4_pack_bf16x2_fast(f0.x, f0.y), q4_pack_bf16x2_fast(f0.z, f0.w),
                                    q4_pack_bf16x2_fast(f1.x, f1.y), q4_pack_bf16x2_fast(f1.z, f1.w) });
                } else {
                    q4_st_u4(sA + r * STR64 + i8, q4_u4{ 0u, 0u, 0u, 0u });
                }
            }
        };
        float yq[8][4];
        Q4_UNROLL
        for (int nj = 0; nj < 8; ++nj) {
            yq[nj][0] = 0.0f; yq[nj][1] = 0.0f; yq[nj][2] = 0.0f; yq[nj][3] = 0.0f;
        }
        load_q_half(0);
        q4_sync(it);
        run_mat_m_half(0, yq);
        q4_sync(it);
        load_q_half(1);
        q4_sync(it);
        run_mat_m_half(1, yq);
        {
            const float eg_lo = sEG[wr0 + g];
            const float eg_hi = sEG[wr0 + g + 8];
            Q4_UNROLL
            for (int nj = 0; nj < 8; ++nj) {
                yq[nj][0] *= eg_lo;
                yq[nj][1] *= eg_lo;
                yq[nj][2] *= eg_hi;
                yq[nj][3] *= eg_hi;
            }
        }
        q4_sync(it);

        // 4. Async load Wq[64][64] -> sWq, pack FULL u^T[128][64] -> sUT (all 8 warps!), compute yq += Wq @ u^T
        Q4_UNROLL
        for (int e = tid; e < C * (C / 8); e += NT) {
            const int       r    = e >> 3;
            const int       s8   = (e & 7) << 3;
            const bool      ok   = r < Cc;
            const uint8_t * gsrc = reinterpret_cast<const uint8_t *>(Wq + (ok ? ((size_t) r * C + s8) : 0u));
            q4_cp_async16(&sWq[r * STR64 + s8], gsrc, ok ? 16 : 0);
        }
        q4_cp_async_commit();
        {
            const int r_lo = wr0 + g;
            const int r_hi = r_lo + 8;
            Q4_UNROLL
            for (int nj = 0; nj < 8; ++nj) {
                const int c_lo                       = j_h + nj * 8 + 2 * tr;
                sUT[c_lo * STR64 + r_lo]             = q4_f32_to_bf16(u_reg[nj][0]);
                sUT[(c_lo + 1) * STR64 + r_lo]       = q4_f32_to_bf16(u_reg[nj][1]);
                sUT[c_lo * STR64 + r_hi]             = q4_f32_to_bf16(u_reg[nj][2]);
                sUT[(c_lo + 1) * STR64 + r_hi]       = q4_f32_to_bf16(u_reg[nj][3]);
            }
        }
        q4_cp_async_wait0();
        q4_sync(it);

        Q4_UNROLL
        for (int k0 = 0; k0 < C; k0 += 16) {
            uint32_t wqa[4];
            q4_ldmatrix4(wqa, &sWq[(wr0 + (lane & 15)) * STR64 + k0 + (lane >> 4) * 8]);
            Q4_UNROLL
            for (int b = 0; b < 4; ++b) {
                uint32_t ub[4];
                q4_ldmatrix4(ub, &sUT[(j_h + b * 16 + (lane & 15)) * STR64 + k0 + (lane >> 4) * 8]);
                q4_mma_bf16_m16n8k16(yq[2 * b + 0], wqa, ub[0], ub[2]);
                q4_mma_bf16_m16n8k16(yq[2 * b + 1], wqa, ub[1], ub[3]);
            }
        }

        // Output store: fused RMSNorm + norm_w + sigmoid(z) -> a.y when fuse_out, else raw scale*yq -> a.o
        {
            const int r_lo = wr0 + g;
            const int r_hi = r_lo + 8;
            if (fuse_out) {
                float ss_lo = 0.0f;
                float ss_hi = 0.0f;
                Q4_UNROLL
                for (int nj = 0; nj < 8; ++nj) {
                    yq[nj][0] *= scale;
                    yq[nj][1] *= scale;
                    yq[nj][2] *= scale;
                    yq[nj][3] *= scale;
                    ss_lo = q4_fma(yq[nj][0], yq[nj][0], ss_lo);
                    ss_lo = q4_fma(yq[nj][1], yq[nj][1], ss_lo);
                    ss_hi = q4_fma(yq[nj][2], yq[nj][2], ss_hi);
                    ss_hi = q4_fma(yq[nj][3], yq[nj][3], ss_hi);
                }
                ss_lo += q4_shfl_xor(it, ss_lo, 1);
                ss_lo += q4_shfl_xor(it, ss_lo, 2);
                ss_hi += q4_shfl_xor(it, ss_hi, 1);
                ss_hi += q4_shfl_xor(it, ss_hi, 2);
                if (tr == 0) {
                    sSS[r_lo * 2 + wm] = ss_lo;
                    sSS[r_hi * 2 + wm] = ss_hi;
                }
                q4_sync(it);
                const float inv_lo = q4_rsqrtf_fast((sSS[r_lo * 2 + 0] + sSS[r_lo * 2 + 1]) / (float) S + a.eps);
                const float inv_hi = q4_rsqrtf_fast((sSS[r_hi * 2 + 0] + sSS[r_hi * 2 + 1]) / (float) S + a.eps);
                const float * z_lo = r_lo < Cc ? (a.z + (size_t) (t0 + r_lo) * (size_t) a.ld_z + (size_t) h * S + j_h)
                                               : nullptr;
                const float * z_hi = r_hi < Cc ? (a.z + (size_t) (t0 + r_hi) * (size_t) a.ld_z + (size_t) h * S + j_h)
                                               : nullptr;
                float *       y_lo = r_lo < Cc ? (a.y + (size_t) (t0 + r_lo) * (size_t) a.ld_y + (size_t) h * S + j_h)
                                               : nullptr;
                float *       y_hi = r_hi < Cc ? (a.y + (size_t) (t0 + r_hi) * (size_t) a.ld_y + (size_t) h * S + j_h)
                                               : nullptr;
                Q4_UNROLL
                for (int nj = 0; nj < 8; ++nj) {
                    const int   c_lo = nj * 8 + 2 * tr;
                    const float nw0  = sNW[j_h + c_lo];
                    const float nw1  = sNW[j_h + c_lo + 1];
                    if (y_lo != nullptr) {
                        y_lo[c_lo]     = (yq[nj][0] * inv_lo) * nw0 * q4_sigmoid_fast(z_lo[c_lo]);
                        y_lo[c_lo + 1] = (yq[nj][1] * inv_lo) * nw1 * q4_sigmoid_fast(z_lo[c_lo + 1]);
                    }
                    if (y_hi != nullptr) {
                        y_hi[c_lo]     = (yq[nj][2] * inv_hi) * nw0 * q4_sigmoid_fast(z_hi[c_lo]);
                        y_hi[c_lo + 1] = (yq[nj][3] * inv_hi) * nw1 * q4_sigmoid_fast(z_hi[c_lo + 1]);
                    }
                }
            } else {
                Q4_UNROLL
                for (int nj = 0; nj < 8; ++nj) {
                    const int c_lo = nj * 8 + 2 * tr;
                    if (r_lo < Cc) {
                        a.o[(size_t) (t0 + r_lo) * (size_t) vd + (size_t) (h * S + j_h + c_lo)]     = scale * yq[nj][0];
                        a.o[(size_t) (t0 + r_lo) * (size_t) vd + (size_t) (h * S + j_h + c_lo + 1)] = scale * yq[nj][1];
                    }
                    if (r_hi < Cc) {
                        a.o[(size_t) (t0 + r_hi) * (size_t) vd + (size_t) (h * S + j_h + c_lo)]     = scale * yq[nj][2];
                        a.o[(size_t) (t0 + r_hi) * (size_t) vd + (size_t) (h * S + j_h + c_lo + 1)] = scale * yq[nj][3];
                    }
                }
            }
        }
        q4_sync(it);

        // 5. M = egl * M + (dC * u)^T @ K directly onto FP32 m[4][4][4] (ALL 8 warps active!)
        const float egl = sEG[Cc - 1];
        Q4_UNROLL
        for (int mi = 0; mi < 4; ++mi) {
            Q4_UNROLL
            for (int nj = 0; nj < 4; ++nj) {
                m[mi][nj][0] *= egl;
                m[mi][nj][1] *= egl;
                m[mi][nj][2] *= egl;
                m[mi][nj][3] *= egl;
            }
        }
        {
            const int   r_lo  = wr0 + g;
            const int   r_hi  = r_lo + 8;
            const float dc_lo = sDC[r_lo];
            const float dc_hi = sDC[r_hi];
            Q4_UNROLL
            for (int nj = 0; nj < 8; ++nj) {
                const int c_lo                 = j_h + nj * 8 + 2 * tr;
                sUT[c_lo * STR64 + r_lo]       = q4_f32_to_bf16(dc_lo * u_reg[nj][0]);
                sUT[(c_lo + 1) * STR64 + r_lo] = q4_f32_to_bf16(dc_lo * u_reg[nj][1]);
                sUT[c_lo * STR64 + r_hi]       = q4_f32_to_bf16(dc_hi * u_reg[nj][2]);
                sUT[(c_lo + 1) * STR64 + r_hi] = q4_f32_to_bf16(dc_hi * u_reg[nj][3]);
            }
        }
        for (int e = tid; e < C * (S / 4); e += NT) {
            const int s  = e >> 5;
            const int i4 = (e & 31) << 2;
            if (s < Cc) {
                const q4_f4 kv            = q4_ld_f4(xk + (size_t) s * cd + i4);
                sKT[(i4 + 0) * STR64 + s] = q4_f32_to_bf16(kv.x);
                sKT[(i4 + 1) * STR64 + s] = q4_f32_to_bf16(kv.y);
                sKT[(i4 + 2) * STR64 + s] = q4_f32_to_bf16(kv.z);
                sKT[(i4 + 3) * STR64 + s] = q4_f32_to_bf16(kv.w);
            } else {
                sKT[(i4 + 0) * STR64 + s] = 0u;
                sKT[(i4 + 1) * STR64 + s] = 0u;
                sKT[(i4 + 2) * STR64 + s] = 0u;
                sKT[(i4 + 3) * STR64 + s] = 0u;
            }
        }
        q4_sync(it);

        const int col0 = wn * 32;
        Q4_UNROLL
        for (int k0 = 0; k0 < C; k0 += 16) {
            uint32_t kb0[4], kb1[4];
            q4_ldmatrix4(kb0, &sKT[(col0 + 0 + (lane & 15)) * STR64 + k0 + (lane >> 4) * 8]);
            q4_ldmatrix4(kb1, &sKT[(col0 + 16 + (lane & 15)) * STR64 + k0 + (lane >> 4) * 8]);
            Q4_UNROLL
            for (int mi = 0; mi < 4; ++mi) {
                uint32_t ua[4];
                q4_ldmatrix4(ua, &sUT[(j_h + mi * 16 + (lane & 15)) * STR64 + k0 + (lane >> 4) * 8]);
                q4_mma_bf16_m16n8k16(m[mi][0], ua, kb0[0], kb0[2]);
                q4_mma_bf16_m16n8k16(m[mi][1], ua, kb0[1], kb0[3]);
                q4_mma_bf16_m16n8k16(m[mi][2], ua, kb1[0], kb1[2]);
                q4_mma_bf16_m16n8k16(m[mi][3], ua, kb1[1], kb1[3]);
            }
        }
        q4_sync(it);
    }

    // Store final FP32 state M[128][128]
    Q4_UNROLL
    for (int mi = 0; mi < 4; ++mi) {
        const int r_lo = j_h + mi * 16 + g;
        const int r_hi = r_lo + 8;
        Q4_UNROLL
        for (int nj = 0; nj < 4; ++nj) {
            const int c_lo                       = wn * 32 + nj * 8 + 2 * tr;
            M_base[(size_t) r_lo * S + c_lo]     = m[mi][nj][0];
            M_base[(size_t) r_lo * S + c_lo + 1] = m[mi][nj][1];
            M_base[(size_t) r_hi * S + c_lo]     = m[mi][nj][2];
            M_base[(size_t) r_hi * S + c_lo + 1] = m[mi][nj][3];
        }
    }
#else
    (void) it; (void) lds; (void) a;
#endif
}
