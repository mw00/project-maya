// Project Maya - qwen4moe
//
// gpu/q4k_gdn_fast.h - Ampere+ (sm_80+) BF16 Tensor Core Gated DeltaNet WY chunk prefill (S = 128, C = 64).
// Used in fast mode (--repeatable off); keeps the recurrent state M in FP32 registers across chunks while
// computing all 64x128 / 64x64 / 32x128 chunk GEMMs with m16n8k16 BF16 MMA. Uses only q4_gpu.h primitives.
#pragma once

#include "q4_gpu.h"
#include "q4a_gdn.h"

#include <cstdint>

constexpr size_t q4kf_gdn_wy_mat_lds   = 35840u;  // max(2*64*136*2, 2*64*65*4) + 768 = 35584 -> aligned 35840 B
constexpr size_t q4kf_gdn_wy_state_lds = 42752u;  // 8704 + 18432 + 10240 + 4608 + 512 = 42496 -> aligned 42752 B

// ----------------------------------------------------------------------------------------------------------------
// Part 1: q4k_gdn_wy_mat_tc<128> (grid (ceil(T/64), Hv), S == 128, C == 64)

template <int NT>
Q4_DEV void q4k_gdn_wy_mat_tc(const q4_item & it, unsigned char * lds, const q4a_gdn & a) {
    static_assert(NT == 128, "q4k_gdn_wy_mat_tc: NT = 128");
#if defined(Q4_CUDA_MMA_SM80)
    constexpr int C = 64, CP = 65, S = 128, STR128 = 136, STR64 = 72;
    const int     T  = a.seq.step->T;
    const int     c  = it.bx();
    const int     h  = it.by();
    const int     t0 = c * C;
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

    float * blk = a.wy + ((uint64_t) c * (uint64_t) Hv + (uint64_t) h) * q4a_gdn_wy_block(S);
    float * Wk  = blk;
    float * Uv  = blk + (size_t) C * S;
    float * Wq  = blk + (size_t) 2 * C * S;
    float * eG  = Wq + C * C;
    float * dC  = eG + C;

    if (tid < Cc) {
        const int r  = tid;
        float *   wq = Wq + r * C;
        wq[r]        = P[r * CP + r];
        float sr     = 0.0f;
        for (int s = r - 1; s >= 0; --s) {
            sr            = sr + gv[s + 1];
            const float D = q4_expf_fast(sr);
            wq[s]         = D * P[s * CP + r];
            P[r * CP + s] = (bv[r] * D) * P[r * CP + s];
            if (r == Cc - 1) {
                dC[s] = D;
            }
        }
        for (int s = r + 1; s < C; ++s) {
            wq[s] = 0.0f;
        }
        const float eg = q4_expf_fast(sr + gv[0]);
        eG[r]          = eg;
        bw[r]          = bv[r] * eg;
        if (r == Cc - 1) {
            dC[r] = 1.0f;
        }
    }
    q4_sync(it);

    // Solve TI = (I + A)^-1, unit lower triangular (zero upper triangle and >= Cc)
    for (int e = tid; e < C * CP; e += NT) {
        TI[e] = 0.0f;
    }
    q4_sync(it);
    if (tid < Cc) {
        const int col      = tid;
        TI[col * CP + col] = 1.0f;
        for (int r = col + 1; r < Cc; ++r) {
            float s_ = 0.0f;
            for (int s = col; s < r; ++s) {
                s_ = q4_fma(P[r * CP + s], TI[s * CP + col], s_);
            }
            TI[r * CP + col] = -s_;
        }
    }
    q4_sync(it);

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
    auto run_ti_x = [&](const float * src_x, const float * sc, float * dst) {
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
                    if (r_lo < Cc) {
                        dst[(size_t) r_lo * S + i_lo]     = o[mi][nj][0];
                        dst[(size_t) r_lo * S + i_lo + 1] = o[mi][nj][1];
                    }
                    if (r_hi < Cc) {
                        dst[(size_t) r_hi * S + i_lo]     = o[mi][nj][2];
                        dst[(size_t) r_hi * S + i_lo + 1] = o[mi][nj][3];
                    }
                }
            }
        }
        q4_sync(it);
    };

    run_ti_x(xk, bw, Wk);
    run_ti_x(xv, bv, Uv);
#else
    (void) it; (void) lds; (void) a;
#endif
}

// ----------------------------------------------------------------------------------------------------------------
// Part 2: q4k_gdn_wy_state_tc<128> (grid (Hv * 4), S == 128, C == 64; 32 state rows per CTA, FP32 M in registers)

template <int NT>
Q4_DEV void q4k_gdn_wy_state_tc(const q4_item & it, unsigned char * lds, const q4a_gdn & a) {
    static_assert(NT == 128, "q4k_gdn_wy_state_tc: NT = 128");
#if defined(Q4_CUDA_MMA_SM80)
    constexpr int C = 64, S = 128, J = 32, STR128 = 136, STR64 = 72, STR32 = 40;
    const int     T = a.seq.step->T;
    if (T <= 0) {
        return;
    }
    const int h    = it.bx() >> 2;
    const int j0   = (it.bx() & 3) * J;
    const int kh   = h % a.Hk;
    const int kd   = q4a_gdn_kd(a);
    const int vd   = q4a_gdn_vd(a);
    const int cd   = q4a_gdn_cd(a);
    const int tid  = it.tid();
    const int warp = tid >> 5;  // 0..3
    const int lane = tid & 31;
    const int g    = lane >> 2;
    const int tr   = lane & 3;

    // LDS carving (total 42496 B <= q4kf_gdn_wy_state_lds):
    uint16_t * sM   = reinterpret_cast<uint16_t *>(lds);        // [32][136] = 8704 B
    uint16_t * sW   = sM + J * STR128;                          // max([64][136], [128][72]) = 18432 B (9216 u16)
    float *    sU   = reinterpret_cast<float *>(sW + S * STR64);// [64][40]  = 10240 B
    uint16_t * sUT  = reinterpret_cast<uint16_t *>(sU + C * STR32); // [32][72] = 4608 B
    float *    sEG  = reinterpret_cast<float *>(sUT + J * STR64);   // [64] = 256 B
    float *    sDC  = sEG + C;                                      // [64] = 256 B

    // Load FP32 state M[j0..j0+31][0..127] into registers: warp w owns all 32 rows x cols [w*32 .. w*32+31]
    float * M_base = q4a_gdn_ssm(a, a.seq.step->slot) + (size_t) (h * S + j0) * S;
    float   m[2][4][4];
    Q4_UNROLL
    for (int mi = 0; mi < 2; ++mi) {
        const int r_lo = mi * 16 + g;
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

    for (int c = 0; c < nch; ++c) {
        const int     t0  = c * C;
        const int     Cc  = q4_min(C, T - t0);
        const float * blk = a.wy + ((uint64_t) c * (uint64_t) a.Hv + (uint64_t) h) * q4a_gdn_wy_block(S);
        const float * Wk  = blk;
        const float * Uv  = blk + (size_t) C * S;
        const float * Wq  = blk + (size_t) 2 * C * S;
        const float * eG  = Wq + C * C;
        const float * dC  = eG + C;
        const float * xk  = a.x + (size_t) t0 * cd + kd + kh * S;
        const float * xq  = a.x + (size_t) t0 * cd + kh * S;

        // 1. Pack M -> BF16 sM[32][136], stage Wk -> BF16 sW[64][136], load eG and dC
        Q4_UNROLL
        for (int mi = 0; mi < 2; ++mi) {
            const int r_lo = mi * 16 + g;
            const int r_hi = r_lo + 8;
            Q4_UNROLL
            for (int nj = 0; nj < 4; ++nj) {
                const int c_lo            = warp * 32 + nj * 8 + 2 * tr;
                sM[r_lo * STR128 + c_lo]     = q4_f32_to_bf16(m[mi][nj][0]);
                sM[r_lo * STR128 + c_lo + 1] = q4_f32_to_bf16(m[mi][nj][1]);
                sM[r_hi * STR128 + c_lo]     = q4_f32_to_bf16(m[mi][nj][2]);
                sM[r_hi * STR128 + c_lo + 1] = q4_f32_to_bf16(m[mi][nj][3]);
            }
        }
        for (int e = tid; e < C * (S / 8); e += NT) {
            const int r  = e >> 4;
            const int i8 = (e & 15) << 3;
            if (r < Cc) {
                const float * p  = Wk + (size_t) r * S + i8;
                const q4_f4   f0 = q4_ld_f4(p);
                const q4_f4   f1 = q4_ld_f4(p + 4);
                q4_st_u4(sW + r * STR128 + i8,
                         q4_u4{ q4_pack_bf16x2_fast(f0.x, f0.y), q4_pack_bf16x2_fast(f0.z, f0.w),
                                q4_pack_bf16x2_fast(f1.x, f1.y), q4_pack_bf16x2_fast(f1.z, f1.w) });
            } else {
                q4_st_u4(sW + r * STR128 + i8, q4_u4{ 0u, 0u, 0u, 0u });
            }
        }
        if (tid < C) {
            sEG[tid] = tid < Cc ? eG[tid] : 0.0f;
            sDC[tid] = tid < Cc ? dC[tid] : 0.0f;
        }
        q4_sync(it);

        // 2. dw = Wk @ sM^T -> u = Uv - dw -> sU[64][40] (FP32) and sUT[32][72] (BF16)
        float dw[4][4];
        Q4_UNROLL
        for (int nj = 0; nj < 4; ++nj) {
            dw[nj][0] = 0.0f; dw[nj][1] = 0.0f; dw[nj][2] = 0.0f; dw[nj][3] = 0.0f;
        }
        const int wr0 = warp * 16;
        Q4_UNROLL
        for (int k0 = 0; k0 < S; k0 += 16) {
            uint32_t wa[4], mb0[4], mb1[4];
            q4_ldmatrix4(wa, &sW[(wr0 + (lane & 15)) * STR128 + k0 + (lane >> 4) * 8]);
            q4_ldmatrix4(mb0, &sM[(0 + (lane & 15)) * STR128 + k0 + (lane >> 4) * 8]);
            q4_ldmatrix4(mb1, &sM[(16 + (lane & 15)) * STR128 + k0 + (lane >> 4) * 8]);
            q4_mma_bf16_m16n8k16(dw[0], wa, mb0[0], mb0[2]);
            q4_mma_bf16_m16n8k16(dw[1], wa, mb0[1], mb0[3]);
            q4_mma_bf16_m16n8k16(dw[2], wa, mb1[0], mb1[2]);
            q4_mma_bf16_m16n8k16(dw[3], wa, mb1[1], mb1[3]);
        }
        {
            const int r_lo = wr0 + g;
            const int r_hi = r_lo + 8;
            Q4_UNROLL
            for (int nj = 0; nj < 4; ++nj) {
                const int c_lo = nj * 8 + 2 * tr;
                const float u0 = r_lo < Cc ? (Uv[(size_t) r_lo * S + j0 + c_lo] - dw[nj][0]) : 0.0f;
                const float u1 = r_lo < Cc ? (Uv[(size_t) r_lo * S + j0 + c_lo + 1] - dw[nj][1]) : 0.0f;
                const float u2 = r_hi < Cc ? (Uv[(size_t) r_hi * S + j0 + c_lo] - dw[nj][2]) : 0.0f;
                const float u3 = r_hi < Cc ? (Uv[(size_t) r_hi * S + j0 + c_lo + 1] - dw[nj][3]) : 0.0f;
                sU[r_lo * STR32 + c_lo]     = u0;
                sU[r_lo * STR32 + c_lo + 1] = u1;
                sU[r_hi * STR32 + c_lo]     = u2;
                sU[r_hi * STR32 + c_lo + 1] = u3;
                sUT[c_lo * STR64 + r_lo]       = q4_f32_to_bf16(u0);
                sUT[(c_lo + 1) * STR64 + r_lo] = q4_f32_to_bf16(u1);
                sUT[c_lo * STR64 + r_hi]       = q4_f32_to_bf16(u2);
                sUT[(c_lo + 1) * STR64 + r_hi] = q4_f32_to_bf16(u3);
            }
        }
        q4_sync(it);

        // 3. Stage Q -> sW[64][136], compute yq = eG * (Q @ sM^T) in registers
        for (int e = tid; e < C * (S / 8); e += NT) {
            const int r  = e >> 4;
            const int i8 = (e & 15) << 3;
            if (r < Cc) {
                const float * p  = xq + (size_t) r * cd + i8;
                const q4_f4   f0 = q4_ld_f4(p);
                const q4_f4   f1 = q4_ld_f4(p + 4);
                q4_st_u4(sW + r * STR128 + i8,
                         q4_u4{ q4_pack_bf16x2_fast(f0.x, f0.y), q4_pack_bf16x2_fast(f0.z, f0.w),
                                q4_pack_bf16x2_fast(f1.x, f1.y), q4_pack_bf16x2_fast(f1.z, f1.w) });
            } else {
                q4_st_u4(sW + r * STR128 + i8, q4_u4{ 0u, 0u, 0u, 0u });
            }
        }
        q4_sync(it);

        float yq[4][4];
        Q4_UNROLL
        for (int nj = 0; nj < 4; ++nj) {
            yq[nj][0] = 0.0f; yq[nj][1] = 0.0f; yq[nj][2] = 0.0f; yq[nj][3] = 0.0f;
        }
        Q4_UNROLL
        for (int k0 = 0; k0 < S; k0 += 16) {
            uint32_t qa[4], mb0[4], mb1[4];
            q4_ldmatrix4(qa, &sW[(wr0 + (lane & 15)) * STR128 + k0 + (lane >> 4) * 8]);
            q4_ldmatrix4(mb0, &sM[(0 + (lane & 15)) * STR128 + k0 + (lane >> 4) * 8]);
            q4_ldmatrix4(mb1, &sM[(16 + (lane & 15)) * STR128 + k0 + (lane >> 4) * 8]);
            q4_mma_bf16_m16n8k16(yq[0], qa, mb0[0], mb0[2]);
            q4_mma_bf16_m16n8k16(yq[1], qa, mb0[1], mb0[3]);
            q4_mma_bf16_m16n8k16(yq[2], qa, mb1[0], mb1[2]);
            q4_mma_bf16_m16n8k16(yq[3], qa, mb1[1], mb1[3]);
        }
        {
            const float eg_lo = sEG[wr0 + g];
            const float eg_hi = sEG[wr0 + g + 8];
            Q4_UNROLL
            for (int nj = 0; nj < 4; ++nj) {
                yq[nj][0] = yq[nj][0] * eg_lo;
                yq[nj][1] = yq[nj][1] * eg_lo;
                yq[nj][2] = yq[nj][2] * eg_hi;
                yq[nj][3] = yq[nj][3] * eg_hi;
            }
        }
        q4_sync(it);

        // 4. Stage Wq[64][64] -> sW[64][72], compute o = scale * (yq + Wq @ u)
        for (int e = tid; e < C * (C / 8); e += NT) {
            const int r  = e >> 3;
            const int s8 = (e & 7) << 3;
            if (r < Cc) {
                const float * p  = Wq + (size_t) r * C + s8;
                const q4_f4   f0 = q4_ld_f4(p);
                const q4_f4   f1 = q4_ld_f4(p + 4);
                q4_st_u4(sW + r * STR64 + s8,
                         q4_u4{ q4_pack_bf16x2_fast(f0.x, f0.y), q4_pack_bf16x2_fast(f0.z, f0.w),
                                q4_pack_bf16x2_fast(f1.x, f1.y), q4_pack_bf16x2_fast(f1.z, f1.w) });
            } else {
                q4_st_u4(sW + r * STR64 + s8, q4_u4{ 0u, 0u, 0u, 0u });
            }
        }
        q4_sync(it);

        Q4_UNROLL
        for (int k0 = 0; k0 < C; k0 += 16) {
            uint32_t wqa[4], ub0[4], ub1[4];
            q4_ldmatrix4(wqa, &sW[(wr0 + (lane & 15)) * STR64 + k0 + (lane >> 4) * 8]);
            q4_ldmatrix4(ub0, &sUT[(0 + (lane & 15)) * STR64 + k0 + (lane >> 4) * 8]);
            q4_ldmatrix4(ub1, &sUT[(16 + (lane & 15)) * STR64 + k0 + (lane >> 4) * 8]);
            q4_mma_bf16_m16n8k16(yq[0], wqa, ub0[0], ub0[2]);
            q4_mma_bf16_m16n8k16(yq[1], wqa, ub0[1], ub0[3]);
            q4_mma_bf16_m16n8k16(yq[2], wqa, ub1[0], ub1[2]);
            q4_mma_bf16_m16n8k16(yq[3], wqa, ub1[1], ub1[3]);
        }
        {
            const int r_lo = wr0 + g;
            const int r_hi = r_lo + 8;
            Q4_UNROLL
            for (int nj = 0; nj < 4; ++nj) {
                const int c_lo = nj * 8 + 2 * tr;
                if (r_lo < Cc) {
                    a.o[(size_t) (t0 + r_lo) * (size_t) vd + (size_t) (h * S + j0 + c_lo)]     = scale * yq[nj][0];
                    a.o[(size_t) (t0 + r_lo) * (size_t) vd + (size_t) (h * S + j0 + c_lo + 1)] = scale * yq[nj][1];
                }
                if (r_hi < Cc) {
                    a.o[(size_t) (t0 + r_hi) * (size_t) vd + (size_t) (h * S + j0 + c_lo)]     = scale * yq[nj][2];
                    a.o[(size_t) (t0 + r_hi) * (size_t) vd + (size_t) (h * S + j0 + c_lo + 1)] = scale * yq[nj][3];
                }
            }
        }
        q4_sync(it);

        // 5. M = egl * M + (dC * u)^T @ K directly onto FP32 m[2][4][4]
        const float egl = sEG[Cc - 1];
        Q4_UNROLL
        for (int mi = 0; mi < 2; ++mi) {
            Q4_UNROLL
            for (int nj = 0; nj < 4; ++nj) {
                m[mi][nj][0] = m[mi][nj][0] * egl;
                m[mi][nj][1] = m[mi][nj][1] * egl;
                m[mi][nj][2] = m[mi][nj][2] * egl;
                m[mi][nj][3] = m[mi][nj][3] * egl;
            }
        }
        for (int e = tid; e < C * J; e += NT) {
            const int s            = e >> 5;
            const int j            = e & 31;
            sUT[j * STR64 + s]     = q4_f32_to_bf16(s < Cc ? (sDC[s] * sU[s * STR32 + j]) : 0.0f);
        }
        for (int e = tid; e < C * (S / 4); e += NT) {
            const int s  = e >> 5;
            const int i4 = (e & 31) << 2;
            if (s < Cc) {
                const q4_f4 kv = q4_ld_f4(xk + (size_t) s * cd + i4);
                sW[(i4 + 0) * STR64 + s] = q4_f32_to_bf16(kv.x);
                sW[(i4 + 1) * STR64 + s] = q4_f32_to_bf16(kv.y);
                sW[(i4 + 2) * STR64 + s] = q4_f32_to_bf16(kv.z);
                sW[(i4 + 3) * STR64 + s] = q4_f32_to_bf16(kv.w);
            } else {
                sW[(i4 + 0) * STR64 + s] = 0u;
                sW[(i4 + 1) * STR64 + s] = 0u;
                sW[(i4 + 2) * STR64 + s] = 0u;
                sW[(i4 + 3) * STR64 + s] = 0u;
            }
        }
        q4_sync(it);

        const int col0 = warp * 32;
        Q4_UNROLL
        for (int k0 = 0; k0 < C; k0 += 16) {
            uint32_t ua0[4], ua1[4], kb0[4], kb1[4];
            q4_ldmatrix4(ua0, &sUT[(0 + (lane & 15)) * STR64 + k0 + (lane >> 4) * 8]);
            q4_ldmatrix4(ua1, &sUT[(16 + (lane & 15)) * STR64 + k0 + (lane >> 4) * 8]);
            q4_ldmatrix4(kb0, &sW[(col0 + 0 + (lane & 15)) * STR64 + k0 + (lane >> 4) * 8]);
            q4_ldmatrix4(kb1, &sW[(col0 + 16 + (lane & 15)) * STR64 + k0 + (lane >> 4) * 8]);
            q4_mma_bf16_m16n8k16(m[0][0], ua0, kb0[0], kb0[2]);
            q4_mma_bf16_m16n8k16(m[0][1], ua0, kb0[1], kb0[3]);
            q4_mma_bf16_m16n8k16(m[0][2], ua0, kb1[0], kb1[2]);
            q4_mma_bf16_m16n8k16(m[0][3], ua0, kb1[1], kb1[3]);
            q4_mma_bf16_m16n8k16(m[1][0], ua1, kb0[0], kb0[2]);
            q4_mma_bf16_m16n8k16(m[1][1], ua1, kb0[1], kb0[3]);
            q4_mma_bf16_m16n8k16(m[1][2], ua1, kb1[0], kb1[2]);
            q4_mma_bf16_m16n8k16(m[1][3], ua1, kb1[1], kb1[3]);
        }
        q4_sync(it);
    }

    // Store final FP32 state M[j0..j0+31][0..127]
    Q4_UNROLL
    for (int mi = 0; mi < 2; ++mi) {
        const int r_lo = mi * 16 + g;
        const int r_hi = r_lo + 8;
        Q4_UNROLL
        for (int nj = 0; nj < 4; ++nj) {
            const int c_lo = warp * 32 + nj * 8 + 2 * tr;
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
