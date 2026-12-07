// Project Maya - qwen4moe
//
// gpu/q4k_gdn_fast.h - Ampere+ (sm_80+) BF16 Tensor Core Gated DeltaNet WY chunk prefill (S = 128, C = 64).
// Used in fast mode (--repeatable off); keeps the recurrent state M in FP32 registers across chunks while
// computing all 64x128 / 64x64 / 32x128 chunk GEMMs with m16n8k16 BF16 MMA. Uses only q4_gpu.h primitives.
#pragma once

#include "q4_gpu.h"
#include "q4a_gdn.h"

#include <cstdint>

constexpr size_t q4kf_gdn_wy_mat_lds         = 32768u;  // 32768 B exact (3*(32768+1024)=101376 <= 102400 -> true 3 CTAs/SM!)
constexpr size_t q4kf_gdn_wy_state_lds       = 46080u;  // 34816 (sM 128x136) + 9216 (sA 64x72) + 1536 = 45568 <= 46080 B
constexpr size_t q4kf_gdn_wy_state_split_lds = 27136u;  // 8704 (sM 32x136) + 17408 (sA 64x136) + 512 (sEG,sDC) = 26624 <= 27136 B
constexpr size_t q4kf_gdn_conv_prep_lds      = 64u;     // up to 8 warp sums (32 B -> 64 B)
constexpr size_t q4kf_gdn_scan_out_lds       = 2688u;   // 5*128*4 (sQ,sK,sV,sO,sNW) + 128 (sRed) = 2688 B
constexpr size_t q4kf_gdn_scan_out_split_lds = 2176u;   // 3*128*4 (sQ,sK,sV) + 128 (sRed) -> 2176 B (4-way S-split!)
constexpr int    q4kf_gdn_cp_tt              = 32;      // tokens per CTA in q4k_gdn_conv_prep_fast

// ----------------------------------------------------------------------------------------------------------------
// Part 0a: Fused decode q4k_gdn_conv_prep_dec<128> (T <= 8, S == 128, dc == 4, Hv <= 128, x_raw == nullptr).
// Grid: (2 * Hk + Hv), Block: 128. Replaces BOTH gdn_conv and gdn_prep (incl. spec_snap) in one launch!

template <int NT>
Q4_DEV void q4k_gdn_conv_prep_dec(const q4_item & it, unsigned char * lds, const q4a_gdn & a) {
    static_assert(NT == 128, "q4k_gdn_conv_prep_dec: NT = 128");
    constexpr int S     = 128;
    constexpr int DC    = 4;
    constexpr int K1    = DC - 1;
    constexpr int NWARP = NT / Q4_WARP;
    const int     T     = a.seq.step->T;
    if (T <= 0) {
        return;
    }
    const int  h_blk = it.bx();
    const int  tid   = it.tid();
    const int  c     = h_blk * S + tid;
    const int  cd    = q4a_gdn_cd(a);
    const bool is_qk = h_blk < 2 * a.Hk;
    const bool do_bg = (h_blk == 2 * a.Hk) && (tid < a.Hv);

    float *       st  = q4a_gdn_conv_state(a, a.seq.step->slot) + (size_t) c * K1;
    const float * w   = a.conv_w + (size_t) c * DC;
    const float * xc  = a.qkv + (size_t) c;
    const size_t  ld  = (size_t) a.ld_qkv;
    float *       red = reinterpret_cast<float *>(lds);

    const float wr0 = w[0], wr1 = w[1], wr2 = w[2], wr3 = w[3];
    float       w0  = st[0], w1 = st[1], w2 = st[2];
    const int   wid = q4_warp_id(it);
    const int   ln  = q4_lane(it);

    for (int t = 0; t < T; ++t) {
        const float xv  = xc[(size_t) t * ld];
        const float sum = q4_fma(xv, wr3, q4_fma(w2, wr2, q4_fma(w1, wr1, w0 * wr0)));
        float       v   = sum * q4_sigmoid_fast(sum);
        w0              = w1;
        w1              = w2;
        w2              = xv;
        if (a.snap_base != nullptr && t + 1 < T) {
            if (a.snap_bf16 != 0u) {
                uint16_t * sp =
                    reinterpret_cast<uint16_t *>(a.snap_base + (uint64_t) t * a.snap_stride + (a.st.off >> 1)) +
                    (size_t) c * K1;
                sp[0] = q4_f32_to_bf16(w0);
                sp[1] = q4_f32_to_bf16(w1);
                sp[2] = q4_f32_to_bf16(w2);
            } else {
                float * sp = reinterpret_cast<float *>(a.snap_base + (uint64_t) t * a.snap_stride + a.st.off) +
                             (size_t) c * K1;
                sp[0] = w0;
                sp[1] = w1;
                sp[2] = w2;
            }
        }
        if (is_qk) {
            float ss = v * v;
            Q4_UNROLL
            for (int d = Q4_WARP >> 1; d >= 1; d >>= 1) {
                ss = ss + q4_shfl_xor(it, ss, d);
            }
            float * rb = red + (t & 1) * NWARP;
            if (ln == 0) {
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
    st[0] = w0;
    st[1] = w1;
    st[2] = w2;
}

// ----------------------------------------------------------------------------------------------------------------
// Part 0b: Fused decode q4k_gdn_scan_out_dec<512> (T <= 8, S == 128, fuse_out).
// Grid: (Hv) = 32 CTAs (1 wave on 36 SMs), Block: 512 (4 sibling lanes per state row j = 0..127 -> 32 floats/thread).
// Zero barriers inside state dot products (2 shuffles: xor 1, xor 2), keeps M in registers across all T tokens,
// supports spec_snap, and fuses RMSNorm + norm_w + sigmoid(z) (eliminates gdn_out launches and B_O round-trip).

template <int NT>
Q4_DEV void q4k_gdn_scan_out_dec(const q4_item & it, unsigned char * lds, const q4a_gdn & a) {
    static_assert(NT == 512, "q4k_gdn_scan_out_dec: NT = 512");
    constexpr int S     = 128;
    constexpr int NWARP = NT / Q4_WARP;
    const int     T     = a.seq.step->T;
    if (T <= 0) {
        return;
    }
    const int h   = it.bx();
    const int kh  = h % a.Hk;
    const int kd  = q4a_gdn_kd(a);
    const int cd  = q4a_gdn_cd(a);
    const int tid = it.tid();
    const int row = tid >> 2;  // 0..127
    const int sub = tid & 3;   // 0..3 (32 key dims = 8 float4)
    const int k0  = sub * 32;

    float * sQ   = reinterpret_cast<float *>(lds);  // 512 B
    float * sK   = sQ + S;                          // 512 B
    float * sV   = sK + S;                          // 512 B
    float * sO   = sV + S;                          // 512 B
    float * sNW  = sO + S;                          // 512 B
    float * sRed = sNW + S;                         // 128 B

    if (tid < S) {
        sNW[tid] = a.norm_w[tid];
    }

    float * M_row = q4a_gdn_ssm(a, a.seq.step->slot) + (size_t) (h * S + row) * S + k0;
    q4_f4   m[8];
    Q4_UNROLL
    for (int i = 0; i < 8; ++i) {
        m[i] = q4_ld_f4(M_row + i * 4);
    }

    const float scale = 1.0f / q4_sqrtf((float) S);
    const int   wid   = q4_warp_id(it);
    const int   ln    = q4_lane(it);

    for (int t = 0; t < T; ++t) {
        const float * xt = a.x + (size_t) t * (size_t) cd;
        if (tid < S) {
            sQ[tid] = xt[kh * S + tid];
        } else if (tid < 2 * S) {
            const int d = tid - S;
            sK[d]       = xt[kd + kh * S + d];
        } else if (tid < 3 * S) {
            const int d = tid - 2 * S;
            sV[d]       = xt[2 * kd + h * S + d];
        }
        q4_sync(it);

        const float gv = q4_expf_fast(a.g[(size_t) t * (size_t) a.Hv + (size_t) h]);
        const float bv = a.beta[(size_t) t * (size_t) a.Hv + (size_t) h];
        const float vj = sV[row];

        q4_f4 kv[8];
        float d = 0.0f;
        Q4_UNROLL
        for (int i = 0; i < 8; ++i) {
            kv[i]  = q4_ld_f4(sK + k0 + i * 4);
            m[i].x = m[i].x * gv;
            m[i].y = m[i].y * gv;
            m[i].z = m[i].z * gv;
            m[i].w = m[i].w * gv;
            d      = q4_fma(m[i].x, kv[i].x, d);
            d      = q4_fma(m[i].y, kv[i].y, d);
            d      = q4_fma(m[i].z, kv[i].z, d);
            d      = q4_fma(m[i].w, kv[i].w, d);
        }
        d = d + q4_shfl_xor(it, d, 1);
        d = d + q4_shfl_xor(it, d, 2);

        const float delta = (vj - d) * bv;
        float       oj    = 0.0f;
        Q4_UNROLL
        for (int i = 0; i < 8; ++i) {
            const q4_f4 qv = q4_ld_f4(sQ + k0 + i * 4);
            m[i].x         = q4_fma(kv[i].x, delta, m[i].x);
            m[i].y         = q4_fma(kv[i].y, delta, m[i].y);
            m[i].z         = q4_fma(kv[i].z, delta, m[i].z);
            m[i].w         = q4_fma(kv[i].w, delta, m[i].w);
            oj             = q4_fma(m[i].x, qv.x, oj);
            oj             = q4_fma(m[i].y, qv.y, oj);
            oj             = q4_fma(m[i].z, qv.z, oj);
            oj             = q4_fma(m[i].w, qv.w, oj);
        }
        oj = oj + q4_shfl_xor(it, oj, 1);
        oj = oj + q4_shfl_xor(it, oj, 2);
        if (sub == 0) {
            sO[row] = oj * scale;
        }
        if (a.snap_base != nullptr && t + 1 < T) {
            if (a.snap_bf16 != 0u) {
                uint16_t * sp =
                    reinterpret_cast<uint16_t *>(a.snap_base + (uint64_t) t * a.snap_stride + (a.ssm_off >> 1)) +
                    (size_t) (h * S + row) * S + k0;
                Q4_UNROLL
                for (int i = 0; i < 4; ++i) {
                    const q4_f4 f0 = m[2 * i + 0];
                    const q4_f4 f1 = m[2 * i + 1];
                    q4_st_u4(sp + i * 8,
                             q4_u4{ q4_pack_bf16x2_fast(f0.x, f0.y), q4_pack_bf16x2_fast(f0.z, f0.w),
                                    q4_pack_bf16x2_fast(f1.x, f1.y), q4_pack_bf16x2_fast(f1.z, f1.w) });
                }
            } else {
                float * sp = reinterpret_cast<float *>(a.snap_base + (uint64_t) t * a.snap_stride + a.ssm_off) +
                             (size_t) (h * S + row) * S + k0;
                Q4_UNROLL
                for (int i = 0; i < 8; ++i) {
                    q4_st_f4(sp + i * 4, m[i]);
                }
            }
        }
        q4_sync(it);

        // Fused gdn_out: RMSNorm(sO) * sNW * sigmoid(z) -> a.y
        float ss = (tid < S) ? (sO[tid] * sO[tid]) : 0.0f;
        ss       = q4_warp_sum_fast(it, ss);
        if (ln == 0) {
            sRed[wid] = ss;
        }
        q4_sync(it);
        if (tid < S) {
            float tot = 0.0f;
            Q4_UNROLL
            for (int w = 0; w < NWARP; ++w) {
                tot = tot + sRed[w];
            }
            const float inv = q4_rsqrtf_fast(tot / (float) S + a.eps);
            const float zv  = a.z[(size_t) t * (size_t) a.ld_z + (size_t) h * S + (size_t) tid];
            a.y[(size_t) t * (size_t) a.ld_y + (size_t) h * S + (size_t) tid] =
                (sO[tid] * inv) * sNW[tid] * q4_sigmoid_fast(zv);
        }
        if (t + 1 < T) {
            q4_sync(it);
        }
    }

    Q4_UNROLL
    for (int i = 0; i < 8; ++i) {
        q4_st_f4(M_row + i * 4, m[i]);
    }
}

// ----------------------------------------------------------------------------------------------------------------
// Part 0c: 8-way S-split 128B-coalesced fused decode q4k_gdn_scan_out_dec_split<128> (T <= 8, S == 128, fuse_out).
// Grid: (Hv, 8) = 256 CTAs, Block: 128 (16 state rows/CTA, 8 threads/row -> 8 x 16B = 128B full-cache-line coalescing
// on M_row read/write and 64B coalescing on BF16 snapshots, only 4 float4/thread -> ~56 regs, high SM occupancy!).

Q4_DEV float q4kf_gdn_ld_cg_f32(const float * p) {
#if defined(__CUDA_ARCH__)
    float v;
    asm volatile("ld.global.cg.f32 %0, [%1];" : "=f"(v) : "l"(p) : "memory");
    return v;
#else
    return *p;
#endif
}

Q4_DEV void q4kf_gdn_st_cg_f32(float * p, float v) {
#if defined(__CUDA_ARCH__)
    asm volatile("st.global.cg.f32 [%0], %1;" ::"l"(p), "f"(v) : "memory");
#else
    *p = v;
#endif
}

Q4_DEV unsigned q4kf_gdn_arrive_u32(unsigned * p, unsigned v) {
#if defined(Q4_CUDA_MMA_SM80)
    return q4_arrive_acq_rel_u32(p, v);
#elif defined(Q4_GPU_CUDA) || defined(Q4_GPU_HIP)
    __threadfence();
    const unsigned old = q4_atomic_add(p, v);
    __threadfence();
    return old;
#else
    return q4_atomic_add(p, v);
#endif
}

template <int NT>
Q4_DEV void q4k_gdn_scan_out_dec_split(const q4_item & it, unsigned char * lds, const q4a_gdn & a, float * tmp) {
    static_assert(NT == 128, "q4k_gdn_scan_out_dec_split: NT = 128");
    constexpr int S     = 128;
    constexpr int SPLIT = 8;
    constexpr int RPB   = S / SPLIT;  // 16 rows/CTA (8 threads/row)
    constexpr int NWARP = NT / Q4_WARP;
    const int     T     = a.seq.step->T;
    if (T <= 0) {
        return;
    }
    const int h   = it.bx();
    const int ch  = it.by();
    const int kh  = h % a.Hk;
    const int kd  = q4a_gdn_kd(a);
    const int cd  = q4a_gdn_cd(a);
    const int tid = it.tid();
    const int row = ch * RPB + (tid >> 3);  // 0..127
    const int sub = tid & 7;                // 0..7 (each i=0..3 reads 8x16B = 128B contiguous cache line!)

    float * sQ   = reinterpret_cast<float *>(lds);  // 512 B
    float * sK   = sQ + S;                          // 512 B
    float * sV   = sK + S;                          // 512 B
    float * sRed = sV + S;                          // 128 B

    float *    tmp_o   = tmp;                                      // [8][Hv][128]
    float *    tmp_ss  = tmp_o + (size_t) 8 * (size_t) a.Hv * S;   // [8][Hv][8]
    unsigned * tmp_cnt = reinterpret_cast<unsigned *>(tmp_ss + (size_t) 8 * (size_t) a.Hv * SPLIT);  // [Hv]

    float * M_row = q4a_gdn_ssm(a, a.seq.step->slot) + (size_t) (h * S + row) * S + sub * 4;
    q4_f4   m[4];
    Q4_UNROLL
    for (int i = 0; i < 4; ++i) {
        m[i] = q4_ld_f4(M_row + i * 32);
    }

    const float scale = 1.0f / q4_sqrtf((float) S);
    const int   wid   = q4_warp_id(it);
    const int   ln    = q4_lane(it);

    for (int t = 0; t < T; ++t) {
        const float * xt = a.x + (size_t) t * (size_t) cd;
        sQ[tid]          = xt[kh * S + tid];
        sK[tid]          = xt[kd + kh * S + tid];
        sV[tid]          = xt[2 * kd + h * S + tid];
        q4_sync(it);

        const float gv = q4_expf_fast(a.g[(size_t) t * (size_t) a.Hv + (size_t) h]);
        const float bv = a.beta[(size_t) t * (size_t) a.Hv + (size_t) h];
        const float vj = sV[row];

        q4_f4 kv[4];
        float d = 0.0f;
        Q4_UNROLL
        for (int i = 0; i < 4; ++i) {
            kv[i]  = q4_ld_f4(sK + i * 32 + sub * 4);
            m[i].x = m[i].x * gv;
            m[i].y = m[i].y * gv;
            m[i].z = m[i].z * gv;
            m[i].w = m[i].w * gv;
            d      = q4_fma(m[i].x, kv[i].x, d);
            d      = q4_fma(m[i].y, kv[i].y, d);
            d      = q4_fma(m[i].z, kv[i].z, d);
            d      = q4_fma(m[i].w, kv[i].w, d);
        }
        d = d + q4_shfl_xor(it, d, 1);
        d = d + q4_shfl_xor(it, d, 2);
        d = d + q4_shfl_xor(it, d, 4);

        const float delta = (vj - d) * bv;
        float       oj    = 0.0f;
        Q4_UNROLL
        for (int i = 0; i < 4; ++i) {
            const q4_f4 qv = q4_ld_f4(sQ + i * 32 + sub * 4);
            m[i].x         = q4_fma(kv[i].x, delta, m[i].x);
            m[i].y         = q4_fma(kv[i].y, delta, m[i].y);
            m[i].z         = q4_fma(kv[i].z, delta, m[i].z);
            m[i].w         = q4_fma(kv[i].w, delta, m[i].w);
            oj             = q4_fma(m[i].x, qv.x, oj);
            oj             = q4_fma(m[i].y, qv.y, oj);
            oj             = q4_fma(m[i].z, qv.z, oj);
            oj             = q4_fma(m[i].w, qv.w, oj);
        }
        oj = oj + q4_shfl_xor(it, oj, 1);
        oj = oj + q4_shfl_xor(it, oj, 2);
        oj = oj + q4_shfl_xor(it, oj, 4);
        const float ov = oj * scale;
        if (sub == 0) {
            q4kf_gdn_st_cg_f32(&tmp_o[((size_t) t * (size_t) a.Hv + (size_t) h) * S + (size_t) row], ov);
        }
        float ss = (sub == 0) ? (ov * ov) : 0.0f;
        ss       = q4_warp_sum_fast(it, ss);
        if (ln == 0) {
            sRed[wid] = ss;
        }
        if (a.snap_base != nullptr && t + 1 < T) {
            if (a.snap_bf16 != 0u) {
                uint16_t * sp =
                    reinterpret_cast<uint16_t *>(a.snap_base + (uint64_t) t * a.snap_stride + (a.ssm_off >> 1)) +
                    (size_t) (h * S + row) * S + sub * 4;
                Q4_UNROLL
                for (int i = 0; i < 4; ++i) {
                    const uint32_t p0 = q4_pack_bf16x2_fast(m[i].x, m[i].y);
                    const uint32_t p1 = q4_pack_bf16x2_fast(m[i].z, m[i].w);
                    *reinterpret_cast<q4_u2 *>(sp + i * 32) = q4_u2{ p0, p1 };
                }
            } else {
                float * sp = reinterpret_cast<float *>(a.snap_base + (uint64_t) t * a.snap_stride + a.ssm_off) +
                             (size_t) (h * S + row) * S + sub * 4;
                Q4_UNROLL
                for (int i = 0; i < 4; ++i) {
                    q4_st_f4(sp + i * 32, m[i]);
                }
            }
        }
        q4_sync(it);
        if (tid == 0) {
            float tot = 0.0f;
            Q4_UNROLL
            for (int w = 0; w < NWARP; ++w) {
                tot = tot + sRed[w];
            }
            q4kf_gdn_st_cg_f32(&tmp_ss[((size_t) t * (size_t) a.Hv + (size_t) h) * SPLIT + (size_t) ch], tot);
        }
        if (t + 1 < T) {
            q4_sync(it);
        }
    }

    Q4_UNROLL
    for (int i = 0; i < 4; ++i) {
        q4_st_f4(M_row + i * 32, m[i]);
    }
    if (sub == 0) {
#if defined(Q4_GPU_CUDA) || defined(Q4_GPU_HIP)
        __threadfence();
#endif
    }
    q4_sync(it);
    if (tid == 0) {
        sRed[0] = (q4kf_gdn_arrive_u32(&tmp_cnt[h], 1u) + 1u == (unsigned) SPLIT) ? 1.0f : 0.0f;
    }
    q4_sync(it);
    if (sRed[0] != 0.0f) {
#if defined(Q4_GPU_CUDA) || defined(Q4_GPU_HIP)
        __threadfence();
#endif
        const float nw = a.norm_w[tid];
        for (int t = 0; t < T; ++t) {
            const float * ssp = &tmp_ss[((size_t) t * (size_t) a.Hv + (size_t) h) * SPLIT];
            const float   tot = ((q4kf_gdn_ld_cg_f32(ssp + 0) + q4kf_gdn_ld_cg_f32(ssp + 1)) +
                                 (q4kf_gdn_ld_cg_f32(ssp + 2) + q4kf_gdn_ld_cg_f32(ssp + 3))) +
                                ((q4kf_gdn_ld_cg_f32(ssp + 4) + q4kf_gdn_ld_cg_f32(ssp + 5)) +
                                 (q4kf_gdn_ld_cg_f32(ssp + 6) + q4kf_gdn_ld_cg_f32(ssp + 7)));
            const float   inv = q4_rsqrtf_fast(tot / (float) S + a.eps);
            const size_t  ob  = ((size_t) t * (size_t) a.Hv + (size_t) h) * S;
            const size_t  zb  = (size_t) t * (size_t) a.ld_z + (size_t) h * S;
            const size_t  yb  = (size_t) t * (size_t) a.ld_y + (size_t) h * S;
            const float   ov  = q4kf_gdn_ld_cg_f32(&tmp_o[ob + (size_t) tid]);
            a.y[yb + (size_t) tid] = (ov * inv) * nw * q4_sigmoid_fast(a.z[zb + (size_t) tid]);
        }
        if (tid == 0) {
            tmp_cnt[h] = 0u;
        }
    }
}

// ----------------------------------------------------------------------------------------------------------------
// Part 0: Fused q4k_gdn_conv_prep_fast<128> (S == 128, dc == 4, Hv <= 128, T >= 4, no snap/x_raw).
// Grid: (2 * Hk + Hv, ceil(T / 32)). Each CTA owns one 128-dim head across 32 tokens: causal conv1d + SiLU,
// on-the-fly L2 norm for Q/K heads (h_blk < 2 * Hk), plus beta/g for value heads (h_blk == 2 * Hk).
// Eliminates the full round-trip read+write of Q/K between gdn_conv and gdn_prep.

template <int NT, bool BF16_IO = false>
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

    float *          st   = q4a_gdn_conv_state(a, a.seq.step->slot) + (size_t) c * K1;
    const float *    w    = a.conv_w + (size_t) c * DC;
    const float *    xc   = a.qkv + (size_t) c;
    const uint16_t * xc16 = reinterpret_cast<const uint16_t *>(a.qkv) + (size_t) c;
    const size_t     ld   = (size_t) a.ld_qkv;
    float *          red  = reinterpret_cast<float *>(lds);
    auto             ld_x = [&](int t) -> float {
        if constexpr (BF16_IO) {
            return q4_bf16_to_f32(xc16[(size_t) t * ld]);
        } else {
            return xc[(size_t) t * ld];
        }
    };

    const float wr0 = w[0], wr1 = w[1], wr2 = w[2], wr3 = w[3];
    float       w0  = (t0 - 3 < 0) ? st[t0] : ld_x(t0 - 3);
    float       w1  = (t0 - 2 < 0) ? st[t0 + 1] : ld_x(t0 - 2);
    float       w2  = (t0 - 1 < 0) ? st[t0 + 2] : ld_x(t0 - 1);

    const int wid  = q4_warp_id(it);
    const int lane = q4_lane(it);

    float xv = ld_x(t0);
    for (int t = t0; t < t1; ++t) {
        const float xv_next = (t + 1 < t1) ? ld_x(t + 1) : 0.0f;
        const float sum     = q4_fma(xv, wr3, q4_fma(w2, wr2, q4_fma(w1, wr1, w0 * wr0)));
        float       v       = sum * q4_sigmoid_fast(sum);
        w0                  = w1;
        w1                  = w2;
        w2                  = xv;
        xv                  = xv_next;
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
        if constexpr (BF16_IO) {
            reinterpret_cast<uint16_t *>(a.x)[(size_t) t * (size_t) cd + (size_t) c] = q4_f32_to_bf16(v);
        } else {
            a.x[(size_t) t * (size_t) cd + (size_t) c] = v;
        }
        if (do_bg) {
            const float bl = a.b[(size_t) t * (size_t) a.ld_b + (size_t) tid];
            const float al = a.al[(size_t) t * (size_t) a.ld_al + (size_t) tid];
            a.beta[(size_t) t * (size_t) a.Hv + (size_t) tid] = q4_sigmoid_fast(bl);
            a.g[(size_t) t * (size_t) a.Hv + (size_t) tid]    = q4x_softplus(al + a.dt[tid]) * a.a[tid];
        }
    }
    if (t0 == 0) {
        if (a.snap_base != nullptr && a.snap_stride == 0u && T >= 4) {
            float * st_s = reinterpret_cast<float *>(a.snap_base + a.st.off) + (size_t) c * K1;
            st_s[0]      = ld_x(T - 4);
            st_s[1]      = ld_x(T - 3);
            st_s[2]      = ld_x(T - 2);
        }
        st[0] = ld_x(T - 3);
        st[1] = ld_x(T - 2);
        st[2] = ld_x(T - 1);
    }
}

// ----------------------------------------------------------------------------------------------------------------
// Part 1: q4k_gdn_wy_mat_tc<128> (grid (ceil(T/64), paired ? Hk : Hv), S == 128, C == 64)
// Paired-head mode (Hv == 2*Hk): computes sK, sQ, K@K^T and Q@K^T ONCE per key head kh (stored in 8 KiB FP16 P_raw)
// and processes both value heads h = kh and h = kh + Hk, storing compact BF16 Wk/Wq/Uv!

template <int NT, bool BF16_X = false>
Q4_DEV void q4k_gdn_wy_mat_tc(const q4_item & it, unsigned char * lds, const q4a_gdn & a) {
    static_assert(NT == 128, "q4k_gdn_wy_mat_tc: NT = 128");
#if defined(Q4_CUDA_MMA_SM80)
    constexpr int C = 64, S = 128;
    const int     T_full    = a.seq.step->T;
    const bool    snap_tail = (a.snap_base != nullptr && a.snap_stride == 0u && T_full >= 2);
    const int     T         = snap_tail ? (T_full - 1) : T_full;
    const int     c         = it.bx();
    const int     Hv        = a.Hv;
    const int     Hk        = a.Hk;
    const bool    paired    = (Hv == 2 * Hk && it.nby() == Hk);
    const int     h0        = it.by();
    const int     n_pair    = paired ? 2 : 1;
    const int     t0        = c * C;
    if (t0 >= T) {
        return;
    }
    const int Cc   = q4_min(C, T - t0);
    const int kh   = h0 % Hk;
    const int kd   = q4a_gdn_kd(a);
    const int cd   = q4a_gdn_cd(a);
    const int tid  = it.tid();
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int wm   = warp >> 1;  // 0..1
    const int wn   = warp & 1;   // 0..1
    const int g    = lane >> 2;
    const int tr   = lane & 3;

    const float *    xk   = a.x + (size_t) t0 * cd + kd + kh * S;
    const float *    xq   = a.x + (size_t) t0 * cd + kh * S;
    const uint16_t * xk16 = reinterpret_cast<const uint16_t *>(a.x) + (size_t) t0 * cd + kd + kh * S;
    const uint16_t * xq16 = reinterpret_cast<const uint16_t *>(a.x) + (size_t) t0 * cd + kh * S;

    // Phase 1: Stage K[64][128] and Q[64][128] as XOR-swizzled BF16 (32 KiB exact, 0 bank conflicts!),
    // compute KK = K @ K^T and QK = Q @ K^T ONCE per kh.
    uint16_t * sK = reinterpret_cast<uint16_t *>(lds);  // [64][128] = 16384 B
    uint16_t * sQ = sK + C * S;                         // [64][128] = 16384 B

    if constexpr (BF16_X) {
        for (int e = tid; e < C * (S / 8); e += NT) {
            const int  r   = e >> 4;
            const int  c8  = e & 15;
            const int  i8  = c8 << 3;
            const int  sw8 = (c8 ^ (r & 7)) << 3;
            const bool ok  = r < Cc;
            q4_cp_async16(sK + r * S + sw8, ok ? (xk16 + (size_t) r * cd + i8) : xk16, ok ? 16 : 0);
            q4_cp_async16(sQ + r * S + sw8, ok ? (xq16 + (size_t) r * cd + i8) : xq16, ok ? 16 : 0);
        }
        q4_cp_async_commit();
        q4_cp_async_wait0();
    } else {
        for (int e = tid; e < C * (S / 8); e += NT) {
            const int r   = e >> 4;
            const int c8  = e & 15;
            const int i8  = c8 << 3;
            const int sw8 = (c8 ^ (r & 7)) << 3;
            if (r < Cc) {
                const float * pk = xk + (size_t) r * cd + i8;
                const q4_f4   k0 = q4_ld_f4(pk);
                const q4_f4   k1 = q4_ld_f4(pk + 4);
                q4_st_u4(sK + r * S + sw8,
                         q4_u4{ q4_pack_bf16x2_fast(k0.x, k0.y), q4_pack_bf16x2_fast(k0.z, k0.w),
                                q4_pack_bf16x2_fast(k1.x, k1.y), q4_pack_bf16x2_fast(k1.z, k1.w) });
                const float * pq = xq + (size_t) r * cd + i8;
                const q4_f4   q0 = q4_ld_f4(pq);
                const q4_f4   q1 = q4_ld_f4(pq + 4);
                q4_st_u4(sQ + r * S + sw8,
                         q4_u4{ q4_pack_bf16x2_fast(q0.x, q0.y), q4_pack_bf16x2_fast(q0.z, q0.w),
                                q4_pack_bf16x2_fast(q1.x, q1.y), q4_pack_bf16x2_fast(q1.z, q1.w) });
            } else {
                q4_st_u4(sK + r * S + sw8, q4_u4{ 0u, 0u, 0u, 0u });
                q4_st_u4(sQ + r * S + sw8, q4_u4{ 0u, 0u, 0u, 0u });
            }
        }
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
        uint32_t  ka0[4], ka1[4], qa0[4], qa1[4], kb0[4], kb1[4];
        const int c8  = (k0 >> 3) + (lane >> 4);
        const int rm0 = m_base + 0 + (lane & 15);
        const int rm1 = m_base + 16 + (lane & 15);
        const int rn0 = n_base + 0 + (lane & 15);
        const int rn1 = n_base + 16 + (lane & 15);
        q4_ldmatrix4(ka0, &sK[rm0 * S + ((c8 ^ (rm0 & 7)) << 3)]);
        q4_ldmatrix4(ka1, &sK[rm1 * S + ((c8 ^ (rm1 & 7)) << 3)]);
        q4_ldmatrix4(qa0, &sQ[rm0 * S + ((c8 ^ (rm0 & 7)) << 3)]);
        q4_ldmatrix4(qa1, &sQ[rm1 * S + ((c8 ^ (rm1 & 7)) << 3)]);
        q4_ldmatrix4(kb0, &sK[rn0 * S + ((c8 ^ (rn0 & 7)) << 3)]);
        q4_ldmatrix4(kb1, &sK[rn1 * S + ((c8 ^ (rn1 & 7)) << 3)]);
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

    // Exact 32768 B layout for TRUE 3 CTAs/SM on sm_86 (3 * (32768 + 1024) = 101376 <= 102400):
    //   [    0 ..  8192): FP16 P_raw[64][64] (read-only across paired heads)
    //   [ 8192 .. 24576): Phase 2: XOR-swizzled FP32 M[64][64] (0 bank conflicts); Phase 3: BF16 sXT[128][64]
    //   [24576 .. 32768): Phase 2: D[4][16][17] (4352 B) + gv/bv/bw (768 B); Phase 3: BF16 sTI[64][64] (8192 B)
    uint16_t * P_raw = reinterpret_cast<uint16_t *>(lds);          // [64][64]   =  8192 B
    float *    M     = reinterpret_cast<float *>(lds + 8192u);     // [64][64]   = 16384 B (XOR-swizzled)
    float *    D     = reinterpret_cast<float *>(lds + 24576u);    // [4][16][17]=  4352 B
    float *    gv    = D + 4 * 16 * 17;                            // [64]       =   256 B
    float *    bv    = gv + C;                                     // [64]       =   256 B
    float *    bw    = bv + C;                                     // [64]       =   256 B (ends at 29696 B)
    auto       mat   = [&](int r, int c_) -> float & { return M[(r << 6) + (c_ ^ (r & 31))]; };
    auto store_praw = [&](int r, int s, float vkk, float vqk) {
        if (s < r) {
            P_raw[r * C + s] = q4_f32_to_f16_fast(vkk);
            P_raw[s * C + r] = q4_f32_to_f16_fast(vqk);
        } else if (s == r) {
            P_raw[r * C + r] = q4_f32_to_f16_fast(vqk);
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
            store_praw(r_lo, s_lo, kk[mi][nj][0], qk[mi][nj][0]);
            store_praw(r_lo, s_hi, kk[mi][nj][1], qk[mi][nj][1]);
            store_praw(r_hi, s_lo, kk[mi][nj][2], qk[mi][nj][2]);
            store_praw(r_hi, s_hi, kk[mi][nj][3], qk[mi][nj][3]);
        }
    }
    q4_sync(it);

    for (int ph = 0; ph < n_pair; ++ph) {
        const int        h    = h0 + ph * Hk;
        const float *    xv   = a.x + (size_t) t0 * cd + 2 * kd + h * S;
        const uint16_t * xv16 = reinterpret_cast<const uint16_t *>(a.x) + (size_t) t0 * cd + 2 * kd + h * S;
        if (tid < C) {
            gv[tid] = tid < Cc ? a.g[(size_t) (t0 + tid) * Hv + h] : 0.0f;
            bv[tid] = tid < Cc ? a.beta[(size_t) (t0 + tid) * Hv + h] : 0.0f;
        }
        q4_sync(it);

        // Compact BF16 block layout inside q4a_gdn_wy_block(128):
        //   Wk_bf16 [64][128] u16 (4096 f32) | Wq_bf16 [64][64] u16 (2048 f32) | Uv_bf16 [64][128] u16 (4096 f32) | eG [64] | dC [64]
        float *    blk = a.wy + ((uint64_t) c * (uint64_t) Hv + (uint64_t) h) * q4a_gdn_wy_block(S);
        uint16_t * Wk  = reinterpret_cast<uint16_t *>(blk);
        uint16_t * Wq  = reinterpret_cast<uint16_t *>(blk + 4096u);
        uint16_t * Uv  = reinterpret_cast<uint16_t *>(blk + 6144u);
        float *    eG  = blk + 10240u;
        float *    dC  = blk + 10304u;

        // Parallel 2-warp inclusive prefix sum of gv[0..63]
        if (tid < 64) {
            float x = gv[tid];
            Q4_UNROLL
            for (int d = 1; d < 32; d <<= 1) {
                const float up = q4_shfl(it, x, lane >= d ? (lane - d) : lane);
                if (lane >= d) {
                    x += up;
                }
            }
            if (tid == 31) {
                bw[0] = x;
            }
            gv[tid] = x;
        }
        q4_sync(it);
        if (tid >= 32 && tid < 64) {
            gv[tid] = gv[tid] + bw[0];
        }
        q4_sync(it);

        if (tid < C) {
            if (tid < Cc) {
                const float eg = q4_expf_fast(gv[tid]);
                eG[tid]        = eg;
                bw[tid]        = bv[tid] * eg;
                dC[tid]        = (tid == Cc - 1) ? 1.0f : q4_expf_fast(gv[Cc - 1] - gv[tid]);
            } else {
                bw[tid] = 0.0f;
            }
        }
        uint32_t * Wq32 = reinterpret_cast<uint32_t *>(Wq);
        for (int e = tid; e < Cc * (C / 2); e += NT) {
            const int   r  = e >> 5;
            const int   p  = e & 31;
            const int   s0 = p << 1;
            const int   s1 = s0 + 1;
            const float gr = gv[r];
            const float br = bv[r];
            float       w0 = 0.0f;
            float       w1 = 0.0f;
            if (s0 < r) {
                const float D0 = q4_expf_fast(gr - gv[s0]);
                w0             = D0 * q4_f16_to_f32(P_raw[s0 * C + r]);
                mat(r, s0)     = (br * D0) * q4_f16_to_f32(P_raw[r * C + s0]);
            } else if (s0 == r) {
                w0 = q4_f16_to_f32(P_raw[r * C + r]);
            }
            if (s1 < r) {
                const float D1 = q4_expf_fast(gr - gv[s1]);
                w1             = D1 * q4_f16_to_f32(P_raw[s1 * C + r]);
                mat(r, s1)     = (br * D1) * q4_f16_to_f32(P_raw[r * C + s1]);
            } else if (s1 == r) {
                w1 = q4_f16_to_f32(P_raw[r * C + r]);
            }
            Wq32[r * (C / 2) + p] = q4_pack_bf16x2_fast(w0, w1);
        }
        q4_sync(it);

        // In-place 4x16x16 parallel block inversion TI = (I + A)^-1 inside XOR-swizzled M[64][64] + D[4][16][17]:
        // Step 1: 4 diagonal 16x16 inverses into D[b][lr][lc]
        if (tid < 64) {
            const int b     = tid >> 4;
            const int c0    = b * 16;
            const int lc    = tid & 15;
            const int col   = c0 + lc;
            const int r_end = (c0 + 16) < Cc ? (c0 + 16) : Cc;
            float *   db    = D + b * (16 * 17);
            if (col < Cc) {
                db[lc * 17 + lc] = 1.0f;
                for (int r = col + 1; r < r_end; ++r) {
                    const int lr = r - c0;
                    float     s_ = 0.0f;
                    for (int ls = lc; ls < lr; ++ls) {
                        s_ = q4_fma(mat(r, c0 + ls), db[ls * 17 + lc], s_);
                    }
                    db[lr * 17 + lc] = -s_;
                }
            }
        }
        q4_sync(it);
        // Step 2a: tmp_10 = -TI_11 * A_10 into strict upper triangle mat(c_, r)
        for (int e = tid; e < 512; e += NT) {
            const int     p   = e >> 8;
            const int     r0  = p * 32 + 16;
            const int     c0  = p * 32;
            const int     lr  = (e >> 4) & 15;
            const int     r   = r0 + lr;
            const int     c_  = c0 + (e & 15);
            const float * d11 = D + (2 * p + 1) * (16 * 17);
            float         s_  = 0.0f;
            if (r < Cc) {
                for (int lk = 0; lk <= lr; ++lk) {
                    s_ = q4_fma(d11[lr * 17 + lk], mat(r0 + lk, c_), s_);
                }
            }
            mat(c_, r) = -s_;
        }
        q4_sync(it);
        // Step 2b: TI_10 = tmp_10 * TI_00 overwrites mat(r, c_)
        for (int e = tid; e < 512; e += NT) {
            const int     p   = e >> 8;
            const int     r0  = p * 32 + 16;
            const int     c0  = p * 32;
            const int     r   = r0 + ((e >> 4) & 15);
            const int     lc  = e & 15;
            const int     c_  = c0 + lc;
            const float * d00 = D + (2 * p) * (16 * 17);
            if (r < Cc) {
                float s_ = 0.0f;
                for (int lk = lc; lk < 16; ++lk) {
                    s_ = q4_fma(mat(c0 + lk, r), d00[lk * 17 + lc], s_);
                }
                mat(r, c_) = s_;
            }
        }
        q4_sync(it);
        // Step 2c: copy diagonal 16x16 blocks D -> M so 32x32 TI_00 and TI_11 are complete in M
        for (int e = tid; e < 4 * 256; e += NT) {
            const int b  = e >> 8;
            const int lr = (e >> 4) & 15;
            const int lc = e & 15;
            if (lc <= lr) {
                const int r = b * 16 + lr;
                if (r < Cc) {
                    mat(r, b * 16 + lc) = D[b * (16 * 17) + lr * 17 + lc];
                }
            }
        }
        q4_sync(it);
        // Step 3: 32x32 off-diagonal block (Cc > 32)
        if (Cc > 32) {
            for (int e = tid; e < 1024; e += NT) {
                const int r  = 32 + (e >> 5);
                const int c_ = e & 31;
                float     s_ = 0.0f;
                if (r < Cc) {
                    for (int k = 32; k <= r; ++k) {
                        s_ = q4_fma(mat(r, k), mat(k, c_), s_);
                    }
                }
                mat(c_, r) = -s_;
            }
            q4_sync(it);
            for (int e = tid; e < 1024; e += NT) {
                const int r  = 32 + (e >> 5);
                const int c_ = e & 31;
                if (r < Cc) {
                    float s_ = 0.0f;
                    for (int k = c_; k < 32; ++k) {
                        s_ = q4_fma(mat(k, r), mat(k, c_), s_);
                    }
                    mat(r, c_) = s_;
                }
            }
            q4_sync(it);
        }

        // Phase 3: Wk = TI @ (diag(beta*eG) K) and Uv = TI @ (diag(beta) V) -> compact BF16 using XOR-swizzled sTI & sXT!
        //   Cache bv/bw into 4 warp regs BEFORE overwriting [24576..32768) with sTI -> 0 global loads, exact 32 KiB (3 CTAs/SM)!
        //   sTI[64][64] (8192 B) at lds + 24576 (zero overlap with M at 8192..24576!)
        //   sXT[128][64] (16384 B) at lds + 8192 (over M after sTI copy sync!)
        const float r_bv0 = bv[2 * lane];
        const float r_bv1 = bv[2 * lane + 1];
        const float r_bw0 = bw[2 * lane];
        const float r_bw1 = bw[2 * lane + 1];
        q4_sync(it);

        uint16_t * sTI = reinterpret_cast<uint16_t *>(lds + 24576u);
        uint16_t * sXT = reinterpret_cast<uint16_t *>(lds + 8192u);
        for (int e = tid; e < C * (C / 8); e += NT) {
            const int r   = e >> 3;
            const int c8  = e & 7;
            const int s0  = c8 << 3;
            const int sw8 = (c8 ^ (r & 7)) << 3;
            uint32_t  pk[4];
            Q4_UNROLL
            for (int q = 0; q < 4; ++q) {
                const int   sa = s0 + 2 * q;
                const int   sb = sa + 1;
                const float va = (r < Cc && sa <= r) ? mat(r, sa) : 0.0f;
                const float vb = (r < Cc && sb <= r) ? mat(r, sb) : 0.0f;
                pk[q]          = q4_pack_bf16x2_fast(va, vb);
            }
            q4_st_u4(sTI + r * C + sw8, q4_u4{ pk[0], pk[1], pk[2], pk[3] });
        }
        q4_sync(it);

        auto run_ti_x = [&](const float * src_x, const uint16_t * src_x16, bool mul_eg, uint16_t * dst_bf16) {
            const float my_sc0 = mul_eg ? r_bw0 : r_bv0;
            const float my_sc1 = mul_eg ? r_bw1 : r_bv1;
            for (int e = tid; e < (C / 2) * S; e += NT) {
                const int   sp  = e >> 7;
                const int   i   = e & 127;
                const int   s0  = sp << 1;
                const int   s1  = s0 + 1;
                const int   c8  = s0 >> 3;
                const int   sw8 = ((c8 ^ (i & 7)) << 3) + (s0 & 7);
                const float sc0 = q4_shfl(it, my_sc0, sp);
                const float sc1 = q4_shfl(it, my_sc1, sp);
                float       v0  = 0.0f;
                float       v1  = 0.0f;
                if (s0 < Cc) {
                    const float x0 = BF16_X ? q4_bf16_to_f32(src_x16[(size_t) s0 * cd + i]) : src_x[(size_t) s0 * cd + i];
                    v0             = sc0 * x0;
                }
                if (s1 < Cc) {
                    const float x1 = BF16_X ? q4_bf16_to_f32(src_x16[(size_t) s1 * cd + i]) : src_x[(size_t) s1 * cd + i];
                    v1             = sc1 * x1;
                }
                *reinterpret_cast<uint32_t *>(sXT + i * C + sw8) = q4_pack_bf16x2_fast(v0, v1);
            }
            q4_sync(it);
            uint32_t * d32 = reinterpret_cast<uint32_t *>(dst_bf16);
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
                    uint32_t  ta0[4], ta1[4], xb0[4], xb1[4];
                    const int c8  = (k0 >> 3) + (lane >> 4);
                    const int rt0 = m_base + 0 + (lane & 15);
                    const int rt1 = m_base + 16 + (lane & 15);
                    const int rx0 = col_base + 0 + (lane & 15);
                    const int rx1 = col_base + 16 + (lane & 15);
                    q4_ldmatrix4(ta0, &sTI[rt0 * C + ((c8 ^ (rt0 & 7)) << 3)]);
                    q4_ldmatrix4(ta1, &sTI[rt1 * C + ((c8 ^ (rt1 & 7)) << 3)]);
                    q4_ldmatrix4(xb0, &sXT[rx0 * C + ((c8 ^ (rx0 & 7)) << 3)]);
                    q4_ldmatrix4(xb1, &sXT[rx1 * C + ((c8 ^ (rx1 & 7)) << 3)]);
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
                        if (r_lo < Cc) {
                            d32[((size_t) r_lo * S + i_lo) >> 1] = q4_pack_bf16x2_fast(o[mi][nj][0], o[mi][nj][1]);
                        }
                        if (r_hi < Cc) {
                            d32[((size_t) r_hi * S + i_lo) >> 1] = q4_pack_bf16x2_fast(o[mi][nj][2], o[mi][nj][3]);
                        }
                    }
                }
            }
            q4_sync(it);
        };

        run_ti_x(xk, xk16, true, Wk);
        run_ti_x(xv, xv16, false, Uv);
    }
#else
    (void) it; (void) lds; (void) a;
#endif
}

// ----------------------------------------------------------------------------------------------------------------
// Part 2: q4k_gdn_wy_state_tc<256> (grid (Hv), S == 128, C == 64; 1 CTA per head = 1 wave on 36 SMs,
// entire 128x128 FP32 state M in registers (64 regs/thread), full 128x136 BF16 sM in LDS so ALL 8 warps stay
// 100% active across every phase (pack M once/chunk, 8-warp Wk@M^T, Q@M^T, Wq@u^T, u^T@K, fused gdn_out)).

template <int NT>
Q4_DEV void q4k_gdn_wy_state_tc(const q4_item & it, unsigned char * lds, const q4a_gdn & a) {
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
    const int   nch      = (T + C - 1) / C;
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

    for (int c = 0; c < nch; ++c) {
        const int        t0  = c * C;
        const int        Cc  = q4_min(C, T - t0);
        const float *    blk = a.wy + ((uint64_t) c * (uint64_t) a.Hv + (uint64_t) h) * q4a_gdn_wy_block(S);
        const uint16_t * Wk  = reinterpret_cast<const uint16_t *>(blk);
        const uint16_t * Wq  = reinterpret_cast<const uint16_t *>(blk + 4096u);
        const uint32_t * Uv2 = reinterpret_cast<const uint32_t *>(blk + 6144u);
        const float *    eG  = blk + 10240u;
        const float *    dC  = blk + 10304u;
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
                if (r_lo < Cc) {
                    const uint32_t u = Uv2[((size_t) r_lo * S + j_h + c_lo) >> 1];
                    u_reg[nj][0]     = q4_bf16_lo(u) - u_reg[nj][0];
                    u_reg[nj][1]     = q4_bf16_hi(u) - u_reg[nj][1];
                } else {
                    u_reg[nj][0] = 0.0f;
                    u_reg[nj][1] = 0.0f;
                }
                if (r_hi < Cc) {
                    const uint32_t u = Uv2[((size_t) r_hi * S + j_h + c_lo) >> 1];
                    u_reg[nj][2]     = q4_bf16_lo(u) - u_reg[nj][2];
                    u_reg[nj][3]     = q4_bf16_hi(u) - u_reg[nj][3];
                } else {
                    u_reg[nj][2] = 0.0f;
                    u_reg[nj][3] = 0.0f;
                }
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

// ----------------------------------------------------------------------------------------------------------------
// Part 2b: 4-way S-split q4k_gdn_wy_state_tc_split<128> (grid (Hv, 4) = 128 CTAs -> fills all 82 SMs on sm_86!).
// Each CTA owns 32 value rows of M[128][128] (32 floats/thread -> ~96 regs, 26 KiB smem -> 3 CTAs/SM), loads
// FULL 128-wide Wk and Q in a single pass (zero K-half split barriers), writes raw scale*yq to a.o.

template <int NT, bool SNAP_TAIL = false, bool BF16_X = false>
Q4_DEV void q4k_gdn_wy_state_tc_split(const q4_item & it, unsigned char * lds, const q4a_gdn & a) {
    static_assert(NT == 128, "q4k_gdn_wy_state_tc_split: NT = 128");
#if defined(Q4_CUDA_MMA_SM80)
    constexpr int C = 64, S = 128, JB = 32, STR128 = 136, STR64 = 72;
    const int     T_full    = a.seq.step->T;
    const bool    snap_tail = SNAP_TAIL && (a.snap_base != nullptr && a.snap_stride == 0u && T_full >= 2);
    const int     T         = snap_tail ? (T_full - 1) : T_full;
    if (T_full <= 0) {
        return;
    }
    const int h      = it.bx();
    const int jb     = it.by();  // 0..3
    const int j_base = jb * JB;
    const int kh     = h % a.Hk;
    const int kd     = q4a_gdn_kd(a);
    const int vd     = q4a_gdn_vd(a);
    const int cd     = q4a_gdn_cd(a);
    const int tid    = it.tid();
    const int warp   = tid >> 5;  // 0..3
    const int lane   = tid & 31;
    const int g      = lane >> 2;
    const int tr     = lane & 3;
    const int wr0    = warp * 16;

    // LDS (26624 B <= q4kf_gdn_wy_state_split_lds = 27136 B):
    //   Phases 1-3: sM[32][136] (8704 B) + sA[64][136] (17408 B) = 26112 B
    //   Phase 4:    sUT[32][72] (4608 B) + sWq[64][72] (9216 B)  = 13824 B (within first 26112 B)
    //   Phase 5:    sUT[32][72] (4608 B) + sKT[128][72] (18432 B) = 23040 B (within first 26112 B)
    //   Scalars at 26112 B: sEG[64] + sDC[64] = 512 B
    uint16_t * sM  = reinterpret_cast<uint16_t *>(lds);             //  8704 B
    uint16_t * sA  = sM + JB * STR128;                              // 17408 B
    uint16_t * sUT = sM;                                            //  4608 B
    uint16_t * sWq = sUT + JB * STR64;                              //  9216 B
    uint16_t * sKT = sUT + JB * STR64;                              // 18432 B
    float *    sEG = reinterpret_cast<float *>(sA + C * STR128);    //   256 B
    float *    sDC = sEG + C;                                       //   256 B

    float * M_base = q4a_gdn_ssm(a, a.seq.step->slot) + (size_t) (h * S) * S;
    float   m[2][4][4];
    Q4_UNROLL
    for (int mi = 0; mi < 2; ++mi) {
        const int r_lo = j_base + mi * 16 + g;
        const int r_hi = r_lo + 8;
        Q4_UNROLL
        for (int nj = 0; nj < 4; ++nj) {
            const int c_lo = warp * 32 + nj * 8 + 2 * tr;
            m[mi][nj][0]   = M_base[(size_t) r_lo * S + c_lo];
            m[mi][nj][1]   = M_base[(size_t) r_lo * S + c_lo + 1];
            m[mi][nj][2]   = M_base[(size_t) r_hi * S + c_lo];
            m[mi][nj][3]   = M_base[(size_t) r_hi * S + c_lo + 1];
        }
    }

    const float scale = 1.0f / q4_sqrtf((float) S);
    const int   nch   = (T + C - 1) / C;

    auto run_mat_m_full = [&](float (&dst)[4][4]) {
        Q4_UNROLL
        for (int k0 = 0; k0 < S; k0 += 16) {
            uint32_t wa[4];
            q4_ldmatrix4(wa, &sA[(wr0 + (lane & 15)) * STR128 + k0 + (lane >> 4) * 8]);
            Q4_UNROLL
            for (int b = 0; b < 2; ++b) {
                uint32_t mb[4];
                q4_ldmatrix4(mb, &sM[(b * 16 + (lane & 15)) * STR128 + k0 + (lane >> 4) * 8]);
                q4_mma_bf16_m16n8k16(dst[2 * b + 0], wa, mb[0], mb[2]);
                q4_mma_bf16_m16n8k16(dst[2 * b + 1], wa, mb[1], mb[3]);
            }
        }
    };

    for (int c = 0; c < nch; ++c) {
        const int        t0  = c * C;
        const int        Cc  = q4_min(C, T - t0);
        const float *    blk = a.wy + ((uint64_t) c * (uint64_t) a.Hv + (uint64_t) h) * q4a_gdn_wy_block(S);
        const uint16_t * Wk  = reinterpret_cast<const uint16_t *>(blk);
        const uint16_t * Wq  = reinterpret_cast<const uint16_t *>(blk + 4096u);
        const uint32_t * Uv2 = reinterpret_cast<const uint32_t *>(blk + 6144u);
        const float *    eG   = blk + 10240u;
        const float *    dC   = blk + 10304u;
        const float *    xk   = a.x + (size_t) t0 * cd + kd + kh * S;
        const float *    xq   = a.x + (size_t) t0 * cd + kh * S;
        const uint16_t * xk16 = reinterpret_cast<const uint16_t *>(a.x) + (size_t) t0 * cd + kd + kh * S;
        const uint16_t * xq16 = reinterpret_cast<const uint16_t *>(a.x) + (size_t) t0 * cd + kh * S;

        // 1. Async load FULL Wk[64][128] -> sA, load eG/dC, pack M_sub[32][128] -> sM
        Q4_UNROLL
        for (int e = tid; e < C * (S / 8); e += NT) {
            const int       r    = e >> 4;
            const int       i8   = (e & 15) << 3;
            const bool      ok   = r < Cc;
            const uint8_t * gsrc = reinterpret_cast<const uint8_t *>(Wk + (ok ? ((size_t) r * S + i8) : 0u));
            q4_cp_async16(&sA[r * STR128 + i8], gsrc, ok ? 16 : 0);
        }
        q4_cp_async_commit();
        if (tid < C) {
            sEG[tid] = tid < Cc ? eG[tid] : 0.0f;
            sDC[tid] = tid < Cc ? dC[tid] : 0.0f;
        }
        Q4_UNROLL
        for (int mi = 0; mi < 2; ++mi) {
            const int lr_lo = mi * 16 + g;
            const int lr_hi = lr_lo + 8;
            Q4_UNROLL
            for (int nj = 0; nj < 4; ++nj) {
                const int c_lo                = warp * 32 + nj * 8 + 2 * tr;
                sM[lr_lo * STR128 + c_lo]     = q4_f32_to_bf16(m[mi][nj][0]);
                sM[lr_lo * STR128 + c_lo + 1] = q4_f32_to_bf16(m[mi][nj][1]);
                sM[lr_hi * STR128 + c_lo]     = q4_f32_to_bf16(m[mi][nj][2]);
                sM[lr_hi * STR128 + c_lo + 1] = q4_f32_to_bf16(m[mi][nj][3]);
            }
        }
        q4_cp_async_wait0();
        q4_sync(it);

        // 2. u_reg = Uv - Wk @ M_sub^T (full 128-wide in 1 pass!)
        float u_reg[4][4];
        Q4_UNROLL
        for (int nj = 0; nj < 4; ++nj) {
            u_reg[nj][0] = 0.0f; u_reg[nj][1] = 0.0f; u_reg[nj][2] = 0.0f; u_reg[nj][3] = 0.0f;
        }
        run_mat_m_full(u_reg);
        {
            const int r_lo = wr0 + g;
            const int r_hi = r_lo + 8;
            Q4_UNROLL
            for (int nj = 0; nj < 4; ++nj) {
                const int c_lo = nj * 8 + 2 * tr;
                if (r_lo < Cc) {
                    const uint32_t u = Uv2[((size_t) r_lo * S + j_base + c_lo) >> 1];
                    u_reg[nj][0]     = q4_bf16_lo(u) - u_reg[nj][0];
                    u_reg[nj][1]     = q4_bf16_hi(u) - u_reg[nj][1];
                } else {
                    u_reg[nj][0] = 0.0f;
                    u_reg[nj][1] = 0.0f;
                }
                if (r_hi < Cc) {
                    const uint32_t u = Uv2[((size_t) r_hi * S + j_base + c_lo) >> 1];
                    u_reg[nj][2]     = q4_bf16_lo(u) - u_reg[nj][2];
                    u_reg[nj][3]     = q4_bf16_hi(u) - u_reg[nj][3];
                } else {
                    u_reg[nj][2] = 0.0f;
                    u_reg[nj][3] = 0.0f;
                }
            }
        }
        q4_sync(it);

        // 3. Load FULL Q[64][128] -> sA, compute yq = eG * (Q @ M_sub^T) in 1 pass
        if constexpr (BF16_X) {
            Q4_UNROLL
            for (int e = tid; e < C * (S / 8); e += NT) {
                const int  r   = e >> 4;
                const int  i8  = (e & 15) << 3;
                const bool ok  = r < Cc;
                q4_cp_async16(&sA[r * STR128 + i8], ok ? (xq16 + (size_t) r * cd + i8) : xq16, ok ? 16 : 0);
            }
            q4_cp_async_commit();
            q4_cp_async_wait0();
        } else {
            Q4_UNROLL
            for (int e = tid; e < C * (S / 8); e += NT) {
                const int r  = e >> 4;
                const int i8 = (e & 15) << 3;
                if (r < Cc) {
                    const float * p  = xq + (size_t) r * cd + i8;
                    const q4_f4   f0 = q4_ld_f4(p);
                    const q4_f4   f1 = q4_ld_f4(p + 4);
                    q4_st_u4(sA + r * STR128 + i8,
                             q4_u4{ q4_pack_bf16x2_fast(f0.x, f0.y), q4_pack_bf16x2_fast(f0.z, f0.w),
                                    q4_pack_bf16x2_fast(f1.x, f1.y), q4_pack_bf16x2_fast(f1.z, f1.w) });
                } else {
                    q4_st_u4(sA + r * STR128 + i8, q4_u4{ 0u, 0u, 0u, 0u });
                }
            }
        }
        q4_sync(it);

        float yq[4][4];
        Q4_UNROLL
        for (int nj = 0; nj < 4; ++nj) {
            yq[nj][0] = 0.0f; yq[nj][1] = 0.0f; yq[nj][2] = 0.0f; yq[nj][3] = 0.0f;
        }
        run_mat_m_full(yq);
        {
            const float eg_lo = sEG[wr0 + g];
            const float eg_hi = sEG[wr0 + g + 8];
            Q4_UNROLL
            for (int nj = 0; nj < 4; ++nj) {
                yq[nj][0] *= eg_lo;
                yq[nj][1] *= eg_lo;
                yq[nj][2] *= eg_hi;
                yq[nj][3] *= eg_hi;
            }
        }
        q4_sync(it);

        // 4. Async load Wq[64][64] -> sWq, pack u^T[32][64] -> sUT, compute yq += Wq @ u^T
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
            for (int nj = 0; nj < 4; ++nj) {
                const int c_lo                 = nj * 8 + 2 * tr;
                sUT[c_lo * STR64 + r_lo]       = q4_f32_to_bf16(u_reg[nj][0]);
                sUT[(c_lo + 1) * STR64 + r_lo] = q4_f32_to_bf16(u_reg[nj][1]);
                sUT[c_lo * STR64 + r_hi]       = q4_f32_to_bf16(u_reg[nj][2]);
                sUT[(c_lo + 1) * STR64 + r_hi] = q4_f32_to_bf16(u_reg[nj][3]);
            }
        }
        q4_cp_async_wait0();
        q4_sync(it);

        Q4_UNROLL
        for (int k0 = 0; k0 < C; k0 += 16) {
            uint32_t wqa[4];
            q4_ldmatrix4(wqa, &sWq[(wr0 + (lane & 15)) * STR64 + k0 + (lane >> 4) * 8]);
            Q4_UNROLL
            for (int b = 0; b < 2; ++b) {
                uint32_t ub[4];
                q4_ldmatrix4(ub, &sUT[(b * 16 + (lane & 15)) * STR64 + k0 + (lane >> 4) * 8]);
                q4_mma_bf16_m16n8k16(yq[2 * b + 0], wqa, ub[0], ub[2]);
                q4_mma_bf16_m16n8k16(yq[2 * b + 1], wqa, ub[1], ub[3]);
            }
        }

        // Write scale * yq -> a.o (compact BF16x2 when fuse_out bit 0 set halves B_O DRAM traffic!)
        {
            const int r_lo = wr0 + g;
            const int r_hi = r_lo + 8;
            if ((a.fuse_out & 1u) != 0u) {
                uint32_t * o32 = reinterpret_cast<uint32_t *>(a.o);
                Q4_UNROLL
                for (int nj = 0; nj < 4; ++nj) {
                    const int c_lo = nj * 8 + 2 * tr;
                    if (r_lo < Cc) {
                        o32[((size_t) (t0 + r_lo) * (size_t) vd + (size_t) (h * S + j_base + c_lo)) >> 1] =
                            q4_pack_bf16x2_fast(scale * yq[nj][0], scale * yq[nj][1]);
                    }
                    if (r_hi < Cc) {
                        o32[((size_t) (t0 + r_hi) * (size_t) vd + (size_t) (h * S + j_base + c_lo)) >> 1] =
                            q4_pack_bf16x2_fast(scale * yq[nj][2], scale * yq[nj][3]);
                    }
                }
            } else {
                Q4_UNROLL
                for (int nj = 0; nj < 4; ++nj) {
                    const int c_lo = nj * 8 + 2 * tr;
                    if (r_lo < Cc) {
                        float * op = a.o + (size_t) (t0 + r_lo) * (size_t) vd + (size_t) (h * S + j_base + c_lo);
                        op[0]      = scale * yq[nj][0];
                        op[1]      = scale * yq[nj][1];
                    }
                    if (r_hi < Cc) {
                        float * op = a.o + (size_t) (t0 + r_hi) * (size_t) vd + (size_t) (h * S + j_base + c_lo);
                        op[0]      = scale * yq[nj][2];
                        op[1]      = scale * yq[nj][3];
                    }
                }
            }
        }
        q4_sync(it);

        // 5. M_sub = egl * M_sub + (dC * u)^T @ K
        const float egl = sEG[Cc - 1];
        Q4_UNROLL
        for (int mi = 0; mi < 2; ++mi) {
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
            for (int nj = 0; nj < 4; ++nj) {
                const int c_lo                 = nj * 8 + 2 * tr;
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
                if constexpr (BF16_X) {
                    const q4_u2 kv            = q4_ld_u2(xk16 + (size_t) s * cd + i4);
                    sKT[(i4 + 0) * STR64 + s] = (uint16_t) (kv.x & 0xFFFFu);
                    sKT[(i4 + 1) * STR64 + s] = (uint16_t) (kv.x >> 16);
                    sKT[(i4 + 2) * STR64 + s] = (uint16_t) (kv.y & 0xFFFFu);
                    sKT[(i4 + 3) * STR64 + s] = (uint16_t) (kv.y >> 16);
                } else {
                    const q4_f4 kv            = q4_ld_f4(xk + (size_t) s * cd + i4);
                    sKT[(i4 + 0) * STR64 + s] = q4_f32_to_bf16(kv.x);
                    sKT[(i4 + 1) * STR64 + s] = q4_f32_to_bf16(kv.y);
                    sKT[(i4 + 2) * STR64 + s] = q4_f32_to_bf16(kv.z);
                    sKT[(i4 + 3) * STR64 + s] = q4_f32_to_bf16(kv.w);
                }
            } else {
                sKT[(i4 + 0) * STR64 + s] = 0u;
                sKT[(i4 + 1) * STR64 + s] = 0u;
                sKT[(i4 + 2) * STR64 + s] = 0u;
                sKT[(i4 + 3) * STR64 + s] = 0u;
            }
        }
        q4_sync(it);

        const int col0 = warp * 32;
        Q4_UNROLL
        for (int k0 = 0; k0 < C; k0 += 16) {
            uint32_t kb0[4], kb1[4];
            q4_ldmatrix4(kb0, &sKT[(col0 + 0 + (lane & 15)) * STR64 + k0 + (lane >> 4) * 8]);
            q4_ldmatrix4(kb1, &sKT[(col0 + 16 + (lane & 15)) * STR64 + k0 + (lane >> 4) * 8]);
            Q4_UNROLL
            for (int mi = 0; mi < 2; ++mi) {
                uint32_t ua[4];
                q4_ldmatrix4(ua, &sUT[(mi * 16 + (lane & 15)) * STR64 + k0 + (lane >> 4) * 8]);
                q4_mma_bf16_m16n8k16(m[mi][0], ua, kb0[0], kb0[2]);
                q4_mma_bf16_m16n8k16(m[mi][1], ua, kb0[1], kb0[3]);
                q4_mma_bf16_m16n8k16(m[mi][2], ua, kb1[0], kb1[2]);
                q4_mma_bf16_m16n8k16(m[mi][3], ua, kb1[1], kb1[3]);
            }
        }
        q4_sync(it);
    }

    if constexpr (SNAP_TAIL) {
        if (snap_tail) {
        // 1. Save exact recurrent state after T_full - 1 tokens into the prefill restore-point slot
        float * M_snap = reinterpret_cast<float *>(a.snap_base + a.ssm_off) + (size_t) (h * S) * S;
        Q4_UNROLL
        for (int mi = 0; mi < 2; ++mi) {
            const int r_lo = j_base + mi * 16 + g;
            const int r_hi = r_lo + 8;
            Q4_UNROLL
            for (int nj = 0; nj < 4; ++nj) {
                const int c_lo                       = warp * 32 + nj * 8 + 2 * tr;
                M_snap[(size_t) r_lo * S + c_lo]     = m[mi][nj][0];
                M_snap[(size_t) r_lo * S + c_lo + 1] = m[mi][nj][1];
                M_snap[(size_t) r_hi * S + c_lo]     = m[mi][nj][2];
                M_snap[(size_t) r_hi * S + c_lo + 1] = m[mi][nj][3];
            }
        }
        // 2. Exact single-token rank-1 delta-net step for final token tl = T_full - 1 right in registers
        const int tl  = T_full - 1;
        float *   sQ1 = reinterpret_cast<float *>(lds);         // [128] = 512 B
        float *   sK1 = sQ1 + S;                                // [128] = 512 B
        float *   sV1 = sK1 + S;                                // [32]  = 128 B
        float *   sD1 = sV1 + JB;                               // [4][32] = 512 B
        float *   sO1 = sD1 + 4 * JB;                           // [4][32] = 512 B
        if constexpr (BF16_X) {
            const uint16_t * xt16 = reinterpret_cast<const uint16_t *>(a.x) + (size_t) tl * (size_t) cd;
            sQ1[tid]              = q4_bf16_to_f32(xt16[kh * S + tid]);
            sK1[tid]              = q4_bf16_to_f32(xt16[kd + kh * S + tid]);
            if (tid < JB) {
                sV1[tid] = q4_bf16_to_f32(xt16[2 * kd + h * S + j_base + tid]);
            }
        } else {
            const float * xt = a.x + (size_t) tl * (size_t) cd;
            sQ1[tid]         = xt[kh * S + tid];
            sK1[tid]         = xt[kd + kh * S + tid];
            if (tid < JB) {
                sV1[tid] = xt[2 * kd + h * S + j_base + tid];
            }
        }
        q4_sync(it);

        const float gv1 = q4_expf_fast(a.g[(size_t) tl * (size_t) a.Hv + (size_t) h]);
        const float bv1 = a.beta[(size_t) tl * (size_t) a.Hv + (size_t) h];
        Q4_UNROLL
        for (int mi = 0; mi < 2; ++mi) {
            float d_lo = 0.0f, d_hi = 0.0f;
            Q4_UNROLL
            for (int nj = 0; nj < 4; ++nj) {
                const int   c_lo = warp * 32 + nj * 8 + 2 * tr;
                const float k0   = sK1[c_lo];
                const float k1   = sK1[c_lo + 1];
                m[mi][nj][0] *= gv1;
                m[mi][nj][1] *= gv1;
                m[mi][nj][2] *= gv1;
                m[mi][nj][3] *= gv1;
                d_lo = q4_fma(m[mi][nj][0], k0, q4_fma(m[mi][nj][1], k1, d_lo));
                d_hi = q4_fma(m[mi][nj][2], k0, q4_fma(m[mi][nj][3], k1, d_hi));
            }
            d_lo += q4_shfl_xor(it, d_lo, 1);
            d_lo += q4_shfl_xor(it, d_lo, 2);
            d_hi += q4_shfl_xor(it, d_hi, 1);
            d_hi += q4_shfl_xor(it, d_hi, 2);
            if (tr == 0) {
                sD1[warp * JB + mi * 16 + g]     = d_lo;
                sD1[warp * JB + mi * 16 + g + 8] = d_hi;
            }
        }
        q4_sync(it);

        Q4_UNROLL
        for (int mi = 0; mi < 2; ++mi) {
            const int   lr_lo = mi * 16 + g;
            const int   lr_hi = lr_lo + 8;
            const float dt_lo = sD1[0 * JB + lr_lo] + sD1[1 * JB + lr_lo] + sD1[2 * JB + lr_lo] + sD1[3 * JB + lr_lo];
            const float dt_hi = sD1[0 * JB + lr_hi] + sD1[1 * JB + lr_hi] + sD1[2 * JB + lr_hi] + sD1[3 * JB + lr_hi];
            const float dl_lo = (sV1[lr_lo] - dt_lo) * bv1;
            const float dl_hi = (sV1[lr_hi] - dt_hi) * bv1;
            float       o_lo  = 0.0f;
            float       o_hi  = 0.0f;
            Q4_UNROLL
            for (int nj = 0; nj < 4; ++nj) {
                const int   c_lo = warp * 32 + nj * 8 + 2 * tr;
                const float k0   = sK1[c_lo];
                const float k1   = sK1[c_lo + 1];
                const float q0   = sQ1[c_lo];
                const float q1   = sQ1[c_lo + 1];
                m[mi][nj][0]     = q4_fma(k0, dl_lo, m[mi][nj][0]);
                m[mi][nj][1]     = q4_fma(k1, dl_lo, m[mi][nj][1]);
                m[mi][nj][2]     = q4_fma(k0, dl_hi, m[mi][nj][2]);
                m[mi][nj][3]     = q4_fma(k1, dl_hi, m[mi][nj][3]);
                o_lo             = q4_fma(m[mi][nj][0], q0, q4_fma(m[mi][nj][1], q1, o_lo));
                o_hi             = q4_fma(m[mi][nj][2], q0, q4_fma(m[mi][nj][3], q1, o_hi));
            }
            o_lo += q4_shfl_xor(it, o_lo, 1);
            o_lo += q4_shfl_xor(it, o_lo, 2);
            o_hi += q4_shfl_xor(it, o_hi, 1);
            o_hi += q4_shfl_xor(it, o_hi, 2);
            if (tr == 0) {
                sO1[warp * JB + lr_lo] = o_lo;
                sO1[warp * JB + lr_hi] = o_hi;
            }
        }
        q4_sync(it);

        if (tid < JB) {
            const float o_tot = sO1[0 * JB + tid] + sO1[1 * JB + tid] + sO1[2 * JB + tid] + sO1[3 * JB + tid];
            if ((a.fuse_out & 1u) != 0u) {
                reinterpret_cast<uint16_t *>(a.o)[(size_t) tl * (size_t) vd + (size_t) (h * S + j_base + tid)] =
                    q4_f32_to_bf16(scale * o_tot);
            } else {
                a.o[(size_t) tl * (size_t) vd + (size_t) (h * S + j_base + tid)] = scale * o_tot;
            }
        }
        }
    }

    Q4_UNROLL
    for (int mi = 0; mi < 2; ++mi) {
        const int r_lo = j_base + mi * 16 + g;
        const int r_hi = r_lo + 8;
        Q4_UNROLL
        for (int nj = 0; nj < 4; ++nj) {
            const int c_lo                       = warp * 32 + nj * 8 + 2 * tr;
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

// Fast vectorized 1-warp-per-(head, token) GDN output norm + sigmoid(z) gate for S == 128 (0 barriers, 0 smem).
// Grid: dim3(Hv, ceil(T / 8)), Block: 256 (8 warps).
template <int NT, bool BF16_IO = false>
Q4_DEV void q4k_gdn_out_fast(const q4_item & it, const q4a_gdn & a) {
    static_assert(NT == 256, "q4k_gdn_out_fast: NT = 256");
    if constexpr (Q4_WARP == 32) {
        constexpr int S = 128;
        const int     T = a.seq.step->T;
        const int     h = it.bx();
        const int     w = q4_warp_id(it);
        const int     l = q4_lane(it);
        const int     t = it.by() * (NT / 32) + w;
        if (t >= T) {
            return;
        }
        const int   vd = q4a_gdn_vd(a);
        const int   d0 = l * 4;
        const q4_u2 ou = q4_ld_u2(reinterpret_cast<const uint16_t *>(a.o) + (size_t) t * (size_t) vd + (size_t) h * S + d0);
        const q4_f4 ov{ q4_bf16_lo(ou.x), q4_bf16_hi(ou.x), q4_bf16_lo(ou.y), q4_bf16_hi(ou.y) };
        float       ss = q4_fma(ov.x, ov.x, q4_fma(ov.y, ov.y, q4_fma(ov.z, ov.z, ov.w * ov.w)));
        ss             = q4_warp_sum_fast(it, ss);
        const float iv = q4_rsqrtf_fast(ss / (float) S + a.eps);
        const q4_f4 nw = q4_ld_f4(a.norm_w + d0);
        q4_f4       zv;
        if constexpr (BF16_IO) {
            const q4_u2 zu = q4_ld_u2(reinterpret_cast<const uint16_t *>(a.z) + (size_t) t * (size_t) a.ld_z + (size_t) h * S + d0);
            zv             = q4_f4{ q4_bf16_lo(zu.x), q4_bf16_hi(zu.x), q4_bf16_lo(zu.y), q4_bf16_hi(zu.y) };
        } else {
            zv = q4_ld_f4(a.z + (size_t) t * (size_t) a.ld_z + (size_t) h * S + d0);
        }
        const float y0 = (ov.x * iv) * nw.x * q4_sigmoid_fast(zv.x);
        const float y1 = (ov.y * iv) * nw.y * q4_sigmoid_fast(zv.y);
        const float y2 = (ov.z * iv) * nw.z * q4_sigmoid_fast(zv.z);
        const float y3 = (ov.w * iv) * nw.w * q4_sigmoid_fast(zv.w);
        if constexpr (BF16_IO) {
            const uint32_t p0 = q4_pack_bf16x2_fast(y0, y1);
            const uint32_t p1 = q4_pack_bf16x2_fast(y2, y3);
            uint16_t *     yp = reinterpret_cast<uint16_t *>(a.y) + (size_t) t * (size_t) a.ld_y + (size_t) h * S + d0;
            *reinterpret_cast<uint64_t *>(yp) = ((uint64_t) p1 << 32) | (uint64_t) p0;
        } else {
            q4_st_f4(a.y + (size_t) t * (size_t) a.ld_y + (size_t) h * S + d0, q4_f4{ y0, y1, y2, y3 });
        }
    } else {
        (void) it;
        (void) a;
    }
}
