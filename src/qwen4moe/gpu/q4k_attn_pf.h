// Project Maya - qwen4moe
//
// gpu/q4k_attn_pf.h - tiled causal FP22 WMMA Flash Attention kernel for batched prompt reading on NVIDIA sm_70+.
//
// Geometry (hd = 256, grp = 8 GQA heads per KV head):
//   - One 256-thread (8-warp) CTA processes BQ = 4 tokens x grp = 8 heads = 32 query rows for one KV head g.
//   - Uses hi/lo FP16 split (hi = f16(v), lo = f16((v - hi) * 2048) -> ~22-bit mantissa) for Q, P, and (when
//     kv_type == F32) K and V. For Q8_0 / F16 KV, K and V are already exact in FP16 so K_lo = V_lo = 0 with zero
//     extra KV reads.
//   - Streams KV in tiles of BK = 32 cells:
//       1. Loads K_hi[32][256] (direct Q8_0 / F16 / F32 dequant, 1 thread per 32-element Q8_0 block) into KV_f16.
//       2. Split-K=2 FP22 WMMA QK^T across 8 warps -> wbuf[8][256] (plus K_lo pass for F32 KV).
//       3. Online softmax in FP32 (1 warp per 4 rows, warp-shuffle max & sum) -> FP22 P (P_hi + P_lo, scaled by
//          32768 for full FP16 dynamic range) + row_alpha[32].
//       4. Loads V_hi[32][256] into KV_f16.
//       5. 8-warp FP22 WMMA PV (reusing loaded V fragments in registers for P_hi and P_lo, plus V_lo pass for F32
//          KV) -> rescales and accumulates into per-thread registers o_reg[2][2][8] via wbuf[warp].
//   - Applies final o / l * sigmoid(gate) directly from registers (1 single launch, no part buffer, no merge).
//   - Handles dense layers (kp == 0, including M-RoPE pin mask), dense-causal QSA (n_sel == (rank + 1) / kp),
//     and sparse QSA fallback (n_sel < (rank + 1) / kp, e.g. context > 8K).

#pragma once

#include "q4_gpu.h"
#include "q4a_attn.h"
#include "q4k_attn.h"

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
#    include <mma.h>
#endif

#define Q4_ATTNPF_NT 256
#define Q4_ATTNPF_BQ 4
#define Q4_ATTNPF_GRP 8
#define Q4_ATTNPF_BM 32
#define Q4_ATTNPF_BK 32
#define Q4_ATTNPF_HD 256
#define Q4_ATTNPF_QSTR 264  // 256 + 8 halfs (16-byte aligned, bank-conflict-free)
#define Q4_ATTNPF_PSTR 40   // 32 + 8 halfs (16-byte aligned)

template <bool Q_SPLIT>
constexpr size_t q4k_attn_pf_lds() {
    // Q_hi[32][264] (+ Q_lo[32][264] if Q_SPLIT) + KV_f16[32][264] + P_hi[32][40] + P_lo[32][40] + wbuf + scalars
    constexpr int n_qkv = Q_SPLIT ? 3 : 2;
    return (size_t) (n_qkv * Q4_ATTNPF_BM * Q4_ATTNPF_QSTR + 2 * Q4_ATTNPF_BM * Q4_ATTNPF_PSTR) * sizeof(uint16_t) +
           (size_t) (8 * 256 + 3 * Q4_ATTNPF_BM) * sizeof(float) +
           (size_t) (Q4_ATTNPF_BK * 3 + Q4_ATTNPF_BQ * 3 + Q4_ATTNPF_BQ + 4) * sizeof(int32_t) +
           (size_t) (2 * Q4_ATTNPF_BK) * sizeof(void *) + 128u;
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700

Q4_DEV void q4k_attnpf_load_kv_row(uint16_t * dst_row, const uint8_t * src_row, uint32_t kt, int b) {
    // b in [0..7]: loads 32 elements [b*32 .. b*32+31] into dst_row + b*32
    __half * out = reinterpret_cast<__half *>(dst_row) + b * 32;
    if (!src_row) {
        const uint4 z  = make_uint4(0u, 0u, 0u, 0u);
        uint4 *     d4 = reinterpret_cast<uint4 *>(out);
        d4[0] = z;
        d4[1] = z;
        d4[2] = z;
        d4[3] = z;
        return;
    }
    if (kt == q4a_kv_q8_0) {
        const uint8_t * bp = src_row + b * 34;
        const uint16_t  dh = (uint16_t) (bp[0] | ((uint16_t) bp[1] << 8));
        const float     d  = __half2float(__ushort_as_half(dh));
        const int8_t *  q  = reinterpret_cast<const int8_t *>(bp + 2);
        __half2 *       o2 = reinterpret_cast<__half2 *>(out);
        Q4_UNROLL
        for (int j = 0; j < 16; ++j) {
            o2[j] = __floats2half2_rn((float) q[2 * j] * d, (float) q[2 * j + 1] * d);
        }
    } else if (kt == q4a_kv_f16) {
        const uint4 * s4 = reinterpret_cast<const uint4 *>(src_row + b * 64);
        uint4 *       d4 = reinterpret_cast<uint4 *>(out);
        d4[0] = s4[0];
        d4[1] = s4[1];
        d4[2] = s4[2];
        d4[3] = s4[3];
    } else {
        const float4 * s4 = reinterpret_cast<const float4 *>(src_row + b * 128);
        __half2 *      o2 = reinterpret_cast<__half2 *>(out);
        Q4_UNROLL
        for (int j = 0; j < 8; ++j) {
            const float4 v = s4[j];
            o2[2 * j]      = __floats2half2_rn(v.x, v.y);
            o2[2 * j + 1]  = __floats2half2_rn(v.z, v.w);
        }
    }
}

Q4_DEV void q4k_attnpf_load_kv_f32_lo(uint16_t * dst_row, const uint8_t * src_row, int b) {
    // Loads the FP22 residual lo = f16((v - f16(v)) * 2048.0f) for F32 KV rows
    __half * out = reinterpret_cast<__half *>(dst_row) + b * 32;
    if (!src_row) {
        const uint4 z  = make_uint4(0u, 0u, 0u, 0u);
        uint4 *     d4 = reinterpret_cast<uint4 *>(out);
        d4[0] = z;
        d4[1] = z;
        d4[2] = z;
        d4[3] = z;
        return;
    }
    const float4 * s4 = reinterpret_cast<const float4 *>(src_row + b * 128);
    __half2 *      o2 = reinterpret_cast<__half2 *>(out);
    Q4_UNROLL
    for (int j = 0; j < 8; ++j) {
        const float4 v   = s4[j];
        const __half h0  = __float2half_rn(v.x);
        const __half h1  = __float2half_rn(v.y);
        const __half h2  = __float2half_rn(v.z);
        const __half h3  = __float2half_rn(v.w);
        o2[2 * j]        = __floats2half2_rn((v.x - __half2float(h0)) * 2048.0f,
                                             (v.y - __half2float(h1)) * 2048.0f);
        o2[2 * j + 1]    = __floats2half2_rn((v.z - __half2float(h2)) * 2048.0f,
                                             (v.w - __half2float(h3)) * 2048.0f);
    }
}

#endif

template <int NT, bool Q_SPLIT>
Q4_DEV void q4k_attn_pf(const q4_item & it, unsigned char * lds, const q4a_attn & a) {
    static_assert(NT == Q4_ATTNPF_NT, "q4k_attn_pf: NT is 256");
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    using namespace nvcuda;
    const q4_step & st = *a.seq.step;
    const int       t0 = it.bx() * Q4_ATTNPF_BQ;
    if (t0 >= st.T) {
        return;
    }
    const int      g    = it.by();
    const int      tid  = it.tid();
    const int      warp = tid >> 5;
    const int      lane = tid & 31;
    const uint32_t kt   = a.kv.kv_type;
    const float    ninf = q4k_ninf();

    // Carve SMEM (16-byte aligned)
    unsigned char *  p      = lds;
    uint16_t *       Q_hi   = q4_lds_take<uint16_t>(p, (size_t) Q4_ATTNPF_BM * Q4_ATTNPF_QSTR);
    uint16_t *       Q_lo   = Q_SPLIT ? q4_lds_take<uint16_t>(p, (size_t) Q4_ATTNPF_BM * Q4_ATTNPF_QSTR) : nullptr;
    uint16_t *       KV_f16 = q4_lds_take<uint16_t>(p, (size_t) Q4_ATTNPF_BM * Q4_ATTNPF_QSTR);
    uint16_t *       P_hi   = q4_lds_take<uint16_t>(p, (size_t) Q4_ATTNPF_BM * Q4_ATTNPF_PSTR);
    uint16_t *       P_lo   = q4_lds_take<uint16_t>(p, (size_t) Q4_ATTNPF_BM * Q4_ATTNPF_PSTR);
    float *          wbuf   = q4_lds_take<float>(p, 8u * 256u);
    float *          row_m  = q4_lds_take<float>(p, Q4_ATTNPF_BM);
    float *          row_l  = q4_lds_take<float>(p, Q4_ATTNPF_BM);
    float *          row_a  = q4_lds_take<float>(p, Q4_ATTNPF_BM);
    const uint8_t ** kr     = q4_lds_take<const uint8_t *>(p, Q4_ATTNPF_BK);
    const uint8_t ** vr     = q4_lds_take<const uint8_t *>(p, Q4_ATTNPF_BK);
    int32_t *        cpos   = q4_lds_take<int32_t>(p, Q4_ATTNPF_BK * 3);
    int32_t *        qpos   = q4_lds_take<int32_t>(p, Q4_ATTNPF_BQ * 3);
    int32_t *        qrank  = q4_lds_take<int32_t>(p, Q4_ATTNPF_BQ);
    int32_t *        flags  = q4_lds_take<int32_t>(p, 4);

    // Load Q[32][256] into Q_hi + Q_lo (8 threads per row, 32 floats per thread via float4)
    {
        const int r   = tid >> 3;
        const int b   = tid & 7;
        const int q   = r >> 3;
        const int h   = g * Q4_ATTNPF_GRP + (r & 7);
        const int t   = t0 + q;
        __half2 * oh2 = reinterpret_cast<__half2 *>(Q_hi + r * Q4_ATTNPF_QSTR + b * 32);
        __half2 * ol2 = Q_SPLIT ? reinterpret_cast<__half2 *>(Q_lo + r * Q4_ATTNPF_QSTR + b * 32) : nullptr;
        if (t < st.T) {
            const float4 * s4 = reinterpret_cast<const float4 *>(
                a.q + ((int64_t) t * a.nh + h) * Q4_ATTNPF_HD + b * 32);
            Q4_UNROLL
            for (int j = 0; j < 8; ++j) {
                const float4 v  = s4[j];
                const __half h0 = __float2half_rn(v.x);
                const __half h1 = __float2half_rn(v.y);
                const __half h2 = __float2half_rn(v.z);
                const __half h3 = __float2half_rn(v.w);
                oh2[2 * j]      = __halves2half2(h0, h1);
                oh2[2 * j + 1]  = __halves2half2(h2, h3);
                if constexpr (Q_SPLIT) {
                    ol2[2 * j]     = __floats2half2_rn((v.x - __half2float(h0)) * 2048.0f,
                                                       (v.y - __half2float(h1)) * 2048.0f);
                    ol2[2 * j + 1] = __floats2half2_rn((v.z - __half2float(h2)) * 2048.0f,
                                                       (v.w - __half2float(h3)) * 2048.0f);
                }
            }
        } else {
            const uint4 z   = make_uint4(0u, 0u, 0u, 0u);
            uint4 *     dh4 = reinterpret_cast<uint4 *>(oh2);
            dh4[0] = z; dh4[1] = z; dh4[2] = z; dh4[3] = z;
            if constexpr (Q_SPLIT) {
                uint4 * dl4 = reinterpret_cast<uint4 *>(ol2);
                dl4[0] = z; dl4[1] = z; dl4[2] = z; dl4[3] = z;
            }
        }
    }

    if (tid < Q4_ATTNPF_BM) {
        row_m[tid] = ninf;
        row_l[tid] = 0.0f;
        row_a[tid] = 0.0f;
    }
    if (tid == 0) {
        flags[0] = 0;   // any_sparse
        flags[1] = -1;  // rank_max
    }
    q4_sync(it);

    if (tid < Q4_ATTNPF_BQ) {
        const int t = t0 + tid;
        if (t < st.T) {
            const int rk = st.n0 + t;
            qrank[tid]   = rk;
            if (a.kp == 0) {
                const int32_t * pin = q4a_pin(a.seq) + (int64_t) t * 4;
                qpos[tid * 3 + 0]   = pin[0];
                qpos[tid * 3 + 1]   = pin[1];
                qpos[tid * 3 + 2]   = pin[2];
            } else {
                if (a.n_sel[t] != (rk + 1) / a.kp) {
                    atomicOr(&flags[0], 1);
                }
            }
            atomicMax(&flags[1], rk);
        } else {
            qrank[tid] = -1;
        }
    }
    q4_sync(it);

    const int any_sparse = flags[0];
    const int rank_max   = flags[1];
    if (rank_max < 0) {
        return;
    }

    if (!any_sparse) {
        float o_reg[2][2][8];
        Q4_UNROLL
        for (int rm = 0; rm < 2; ++rm) {
            Q4_UNROLL
            for (int cn = 0; cn < 2; ++cn) {
                Q4_UNROLL
                for (int k = 0; k < 8; ++k) {
                    o_reg[rm][cn][k] = 0.0f;
                }
            }
        }

        const int qk_tile = warp & 3;           // 0..3 -> (rm, cn) in 2x2
        const int qk_rm   = qk_tile >> 1;       // 0..1
        const int qk_cn   = qk_tile & 1;        // 0..1
        const int qk_d0   = (warp >> 2) * 128;  // split-K=2: warps 0..3 -> 0..127, warps 4..7 -> 128..255

        for (int c0 = 0; c0 <= rank_max; c0 += Q4_ATTNPF_BK) {
            const int nc = (rank_max + 1 - c0) < Q4_ATTNPF_BK ? (rank_max + 1 - c0) : Q4_ATTNPF_BK;

            if (tid < Q4_ATTNPF_BK) {
                if (tid < nc) {
                    const int cell = c0 + tid;
                    kr[tid]        = q4a_k_row(a.kv, st.slot, cell, g);
                    vr[tid]        = q4a_v_row(a.kv, st.slot, cell, g);
                    if (a.kp == 0) {
                        const int32_t * cp = q4a_cell_pos(a.kv, st.slot, cell);
                        cpos[tid * 3 + 0]  = cp[0];
                        cpos[tid * 3 + 1]  = cp[1];
                        cpos[tid * 3 + 2]  = cp[2];
                    }
                } else {
                    kr[tid] = nullptr;
                    vr[tid] = nullptr;
                }
            }
            q4_sync(it);

            // 1. Load K_hi[32][256] into KV_f16
            q4k_attnpf_load_kv_row(KV_f16 + (tid >> 3) * Q4_ATTNPF_QSTR, kr[tid >> 3], kt, tid & 7);
            q4_sync(it);

            // 2. QK^T via split-K=2 WMMA -> wbuf[warp][256]
            {
                wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc_hi;
                wmma::fill_fragment(acc_hi, 0.0f);
                const __half * qah = reinterpret_cast<const __half *>(Q_hi + (qk_rm * 16) * Q4_ATTNPF_QSTR + qk_d0);
                const __half * kb  = reinterpret_cast<const __half *>(KV_f16 + (qk_cn * 16) * Q4_ATTNPF_QSTR + qk_d0);
                if constexpr (Q_SPLIT) {
                    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc_lo;
                    wmma::fill_fragment(acc_lo, 0.0f);
                    const __half * qal = reinterpret_cast<const __half *>(Q_lo + (qk_rm * 16) * Q4_ATTNPF_QSTR + qk_d0);
                    Q4_UNROLL
                    for (int dk = 0; dk < 128; dk += 16) {
                        wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> fa;
                        wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> fb;
                        wmma::load_matrix_sync(fb, kb + dk, Q4_ATTNPF_QSTR);
                        wmma::load_matrix_sync(fa, qah + dk, Q4_ATTNPF_QSTR);
                        wmma::mma_sync(acc_hi, fa, fb, acc_hi);
                        wmma::load_matrix_sync(fa, qal + dk, Q4_ATTNPF_QSTR);
                        wmma::mma_sync(acc_lo, fa, fb, acc_lo);
                    }
                    if (kt == q4a_kv_f32) {
                        q4_sync(it);
                        q4k_attnpf_load_kv_f32_lo(KV_f16 + (tid >> 3) * Q4_ATTNPF_QSTR, kr[tid >> 3], tid & 7);
                        q4_sync(it);
                        Q4_UNROLL
                        for (int dk = 0; dk < 128; dk += 16) {
                            wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> fa;
                            wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> fb;
                            wmma::load_matrix_sync(fa, qah + dk, Q4_ATTNPF_QSTR);
                            wmma::load_matrix_sync(fb, kb + dk, Q4_ATTNPF_QSTR);
                            wmma::mma_sync(acc_lo, fa, fb, acc_lo);
                        }
                    }
                    Q4_UNROLL
                    for (int t = 0; t < acc_hi.num_elements; ++t) {
                        acc_hi.x[t] = acc_hi.x[t] + acc_lo.x[t] * (1.0f / 2048.0f);
                    }
                } else {
                    Q4_UNROLL
                    for (int dk = 0; dk < 128; dk += 16) {
                        wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> fa;
                        wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> fb;
                        wmma::load_matrix_sync(fa, qah + dk, Q4_ATTNPF_QSTR);
                        wmma::load_matrix_sync(fb, kb + dk, Q4_ATTNPF_QSTR);
                        wmma::mma_sync(acc_hi, fa, fb, acc_hi);
                    }
                }
                wmma::store_matrix_sync(wbuf + warp * 256, acc_hi, 16, wmma::mem_row_major);
            }
            q4_sync(it);

            // 3. Load V_hi[32][256] into KV_f16 (K is no longer needed!)
            q4k_attnpf_load_kv_row(KV_f16 + (tid >> 3) * Q4_ATTNPF_QSTR, vr[tid >> 3], kt, tid & 7);

            // 4. Online softmax in FP32 -> FP22 P (P_hi + P_lo)
            {
                const int cell = c0 + lane;
                const int cp0  = (a.kp == 0 && lane < nc) ? cpos[lane * 3 + 0] : 0;
                const int cp1  = (a.kp == 0 && lane < nc) ? cpos[lane * 3 + 1] : 0;
                const int cp2  = (a.kp == 0 && lane < nc) ? cpos[lane * 3 + 2] : 0;

                Q4_UNROLL
                for (int ri = 0; ri < 4; ++ri) {
                    const int r  = warp * 4 + ri;
                    const int q  = r >> 3;
                    const int rk = qrank[q];
                    bool      ok = (lane < nc) && (cell <= rk);
                    if (ok && a.kp == 0) {
                        const int p0 = qpos[q * 3 + 0];
                        const int p1 = qpos[q * 3 + 1];
                        const int p2 = qpos[q * 3 + 2];
                        if (cp0 > p0 || (cp0 == p0 && (cp1 > p1 || (cp1 == p1 && cp2 > p2)))) {
                            ok = false;
                        }
                    }
                    float s = ninf;
                    if (ok) {
                        const int ti = ((r >> 4) << 1) | (lane >> 4);
                        const int lo = (r & 15) * 16 + (lane & 15);
                        s            = (wbuf[ti * 256 + lo] + wbuf[(ti + 4) * 256 + lo]) * a.scale;
                    }
                    float m_tile = s;
                    Q4_UNROLL
                    for (int off = 16; off >= 1; off >>= 1) {
                        m_tile = fmaxf(m_tile, q4_shfl_xor(it, m_tile, off));
                    }
                    const float m_old = row_m[r];
                    const float m_new = fmaxf(m_old, m_tile);
                    float       alpha = 0.0f;
                    float       pv    = 0.0f;
                    if (m_new > ninf) {
                        alpha = (m_old > ninf) ? expf(m_old - m_new) : 0.0f;
                        pv    = (s > ninf) ? expf(s - m_new) : 0.0f;
                    }
                    float l_tile = pv;
                    Q4_UNROLL
                    for (int off = 16; off >= 1; off >>= 1) {
                        l_tile += q4_shfl_xor(it, l_tile, off);
                    }
                    const float  ps = pv * 32768.0f;
                    const __half ph = __float2half_rn(ps);
                    const __half pl = __float2half_rn((ps - __half2float(ph)) * 2048.0f);
                    reinterpret_cast<__half *>(P_hi + r * Q4_ATTNPF_PSTR)[lane] = ph;
                    reinterpret_cast<__half *>(P_lo + r * Q4_ATTNPF_PSTR)[lane] = pl;
                    if (lane == 0) {
                        row_m[r] = m_new;
                        row_l[r] = row_l[r] * alpha + l_tile;
                        row_a[r] = alpha;
                    }
                }
            }
            q4_sync(it);

            // 5. FP22 PV via 8-warp WMMA: warp owns d = warp*32 .. warp*32+31 across all 32 rows
            {
                const int      d_base  = warp * 32;
                float *        wb      = wbuf + warp * 256;
                const __half * ph_base = reinterpret_cast<const __half *>(P_hi);
                const __half * pl_base = reinterpret_cast<const __half *>(P_lo);
                const __half * v_base  = reinterpret_cast<const __half *>(KV_f16);

                Q4_UNROLL
                for (int cn = 0; cn < 2; ++cn) {
                    wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> fb0, fb1;
                    wmma::load_matrix_sync(fb0, v_base + 0 * Q4_ATTNPF_QSTR + d_base + cn * 16, Q4_ATTNPF_QSTR);
                    wmma::load_matrix_sync(fb1, v_base + 16 * Q4_ATTNPF_QSTR + d_base + cn * 16, Q4_ATTNPF_QSTR);

                    Q4_UNROLL
                    for (int rm = 0; rm < 2; ++rm) {
                        wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> fa0, fa1;
                        wmma::fragment<wmma::accumulator, 16, 16, 16, float>                acc_hi, acc_lo;
                        wmma::fill_fragment(acc_hi, 0.0f);
                        wmma::fill_fragment(acc_lo, 0.0f);

                        wmma::load_matrix_sync(fa0, ph_base + (rm * 16) * Q4_ATTNPF_PSTR + 0, Q4_ATTNPF_PSTR);
                        wmma::load_matrix_sync(fa1, ph_base + (rm * 16) * Q4_ATTNPF_PSTR + 16, Q4_ATTNPF_PSTR);
                        wmma::mma_sync(acc_hi, fa0, fb0, acc_hi);
                        wmma::mma_sync(acc_hi, fa1, fb1, acc_hi);

                        wmma::load_matrix_sync(fa0, pl_base + (rm * 16) * Q4_ATTNPF_PSTR + 0, Q4_ATTNPF_PSTR);
                        wmma::load_matrix_sync(fa1, pl_base + (rm * 16) * Q4_ATTNPF_PSTR + 16, Q4_ATTNPF_PSTR);
                        wmma::mma_sync(acc_lo, fa0, fb0, acc_lo);
                        wmma::mma_sync(acc_lo, fa1, fb1, acc_lo);

                        Q4_UNROLL
                        for (int t = 0; t < acc_hi.num_elements; ++t) {
                            acc_hi.x[t] = (acc_hi.x[t] + acc_lo.x[t] * (1.0f / 2048.0f)) * (1.0f / 32768.0f);
                        }
                        wmma::store_matrix_sync(wb, acc_hi, 16, wmma::mem_row_major);
                        q4_sync(it);

                        Q4_UNROLL
                        for (int k = 0; k < 8; ++k) {
                            const int idx    = k * 32 + lane;
                            const int r      = rm * 16 + (idx >> 4);
                            o_reg[rm][cn][k] = o_reg[rm][cn][k] * row_a[r] + wb[idx];
                        }
                        q4_sync(it);
                    }
                }

                // For F32 KV, also fold P_hi * V_lo / (2048 * 32768)
                if (kt == q4a_kv_f32) {
                    q4_sync(it);
                    q4k_attnpf_load_kv_f32_lo(KV_f16 + (tid >> 3) * Q4_ATTNPF_QSTR, vr[tid >> 3], tid & 7);
                    q4_sync(it);

                    Q4_UNROLL
                    for (int cn = 0; cn < 2; ++cn) {
                        wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> fb0, fb1;
                        wmma::load_matrix_sync(fb0, v_base + 0 * Q4_ATTNPF_QSTR + d_base + cn * 16, Q4_ATTNPF_QSTR);
                        wmma::load_matrix_sync(fb1, v_base + 16 * Q4_ATTNPF_QSTR + d_base + cn * 16, Q4_ATTNPF_QSTR);

                        Q4_UNROLL
                        for (int rm = 0; rm < 2; ++rm) {
                            wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> fa0, fa1;
                            wmma::fragment<wmma::accumulator, 16, 16, 16, float>                acc_lo;
                            wmma::fill_fragment(acc_lo, 0.0f);

                            wmma::load_matrix_sync(fa0, ph_base + (rm * 16) * Q4_ATTNPF_PSTR + 0, Q4_ATTNPF_PSTR);
                            wmma::load_matrix_sync(fa1, ph_base + (rm * 16) * Q4_ATTNPF_PSTR + 16, Q4_ATTNPF_PSTR);
                            wmma::mma_sync(acc_lo, fa0, fb0, acc_lo);
                            wmma::mma_sync(acc_lo, fa1, fb1, acc_lo);

                            wmma::store_matrix_sync(wb, acc_lo, 16, wmma::mem_row_major);
                            q4_sync(it);

                            Q4_UNROLL
                            for (int k = 0; k < 8; ++k) {
                                const int idx     = k * 32 + lane;
                                o_reg[rm][cn][k] += wb[idx] * (1.0f / (2048.0f * 32768.0f));
                            }
                            q4_sync(it);
                        }
                    }
                }
            }
            q4_sync(it);
        }

        // 6. Finalize: att = o / l, out = att * sigmoid(gate)
        const int d_base = warp * 32;
        Q4_UNROLL
        for (int rm = 0; rm < 2; ++rm) {
            Q4_UNROLL
            for (int cn = 0; cn < 2; ++cn) {
                Q4_UNROLL
                for (int k = 0; k < 8; ++k) {
                    const int idx = k * 32 + lane;
                    const int r   = rm * 16 + (idx >> 4);
                    const int q   = r >> 3;
                    const int t   = t0 + q;
                    if (t < st.T) {
                        const int     h   = g * Q4_ATTNPF_GRP + (r & 7);
                        const int     d   = d_base + cn * 16 + (idx & 15);
                        const int64_t off = ((int64_t) t * a.nh + h) * Q4_ATTNPF_HD + d;
                        const float   att = o_reg[rm][cn][k] / row_l[r];
                        if (a.pregate) {
                            a.pregate[off] = att;
                        }
                        a.out[off] = att * q4x_sigmoid(a.gate[off]);
                    }
                }
            }
        }
        return;
    }

    // Sparse QSA fallback (kp > 0 and at least one token has n_sel < (rank + 1) / kp, i.e., context > 8K).
    const int kp = a.kp;
    for (int q = 0; q < Q4_ATTNPF_BQ; ++q) {
        const int t = t0 + q;
        if (t >= st.T) {
            break;
        }
        const int       rk     = st.n0 + t;
        const int       n_sel  = a.n_sel[t];
        const int       n_tail = (rk + 1) % kp;
        const int       n_kept = n_sel * kp + n_tail;
        const int32_t * pl     = a.pools + (int64_t) t * a.ld_pools;

        const int     h_loc = warp;
        const int     h     = g * Q4_ATTNPF_GRP + h_loc;
        float         qv[8], ov[8];
        const float * qsrc = a.q + ((int64_t) t * a.nh + h) * Q4_ATTNPF_HD;
        Q4_UNROLL
        for (int j = 0; j < 8; ++j) {
            qv[j] = qsrc[j * 32 + lane];
            ov[j] = 0.0f;
        }
        float m_cur = ninf;
        float l_cur = 0.0f;

        for (int e0 = 0; e0 < n_kept; e0 += Q4_ATTNPF_BK) {
            const int nc = (n_kept - e0) < Q4_ATTNPF_BK ? (n_kept - e0) : Q4_ATTNPF_BK;
            if (tid < Q4_ATTNPF_BK) {
                if (tid < nc) {
                    const int e    = e0 + tid;
                    const int cell = e < n_sel * kp ? pl[e / kp] * kp + e % kp
                                                    : rk + 1 - n_tail + (e - n_sel * kp);
                    kr[tid] = q4a_k_row(a.kv, st.slot, cell, g);
                    vr[tid] = q4a_v_row(a.kv, st.slot, cell, g);
                } else {
                    kr[tid] = nullptr;
                    vr[tid] = nullptr;
                }
            }
            q4_sync(it);

            q4k_attnpf_load_kv_row(KV_f16 + (tid >> 3) * Q4_ATTNPF_QSTR, kr[tid >> 3], kt, tid & 7);
            q4_sync(it);

            float scores[Q4_ATTNPF_BK];
            float m_tile = ninf;
            for (int c = 0; c < nc; ++c) {
                const __half * krow = reinterpret_cast<const __half *>(KV_f16 + c * Q4_ATTNPF_QSTR);
                float          dot  = 0.0f;
                Q4_UNROLL
                for (int j = 0; j < 8; ++j) {
                    dot = fmaf(qv[j], __half2float(krow[j * 32 + lane]), dot);
                }
                Q4_UNROLL
                for (int off = 16; off >= 1; off >>= 1) {
                    dot += q4_shfl_xor(it, dot, off);
                }
                const float sc = dot * a.scale;
                scores[c]      = sc;
                m_tile         = fmaxf(m_tile, sc);
            }

            q4_sync(it);
            q4k_attnpf_load_kv_row(KV_f16 + (tid >> 3) * Q4_ATTNPF_QSTR, vr[tid >> 3], kt, tid & 7);
            q4_sync(it);

            const float m_new = fmaxf(m_cur, m_tile);
            const float alpha = (m_cur > ninf) ? expf(m_cur - m_new) : 0.0f;
            Q4_UNROLL
            for (int j = 0; j < 8; ++j) {
                ov[j] *= alpha;
            }
            float l_tile = 0.0f;
            for (int c = 0; c < nc; ++c) {
                const float    w    = expf(scores[c] - m_new);
                l_tile             += w;
                const __half * vrow = reinterpret_cast<const __half *>(KV_f16 + c * Q4_ATTNPF_QSTR);
                Q4_UNROLL
                for (int j = 0; j < 8; ++j) {
                    ov[j] = fmaf(w, __half2float(vrow[j * 32 + lane]), ov[j]);
                }
            }
            m_cur = m_new;
            l_cur = l_cur * alpha + l_tile;
            q4_sync(it);
        }

        const int64_t base = ((int64_t) t * a.nh + h) * Q4_ATTNPF_HD;
        Q4_UNROLL
        for (int j = 0; j < 8; ++j) {
            const int   d   = j * 32 + lane;
            const float att = ov[j] / l_cur;
            if (a.pregate) {
                a.pregate[base + d] = att;
            }
            a.out[base + d] = att * q4x_sigmoid(a.gate[base + d]);
        }
    }
#else
    (void) it;
    (void) lds;
    (void) a;
#endif
}

bool q4g_attn_pf_supported(const q4a_attn & a);
void q4g_attn_pf(q4g_stream_t s, const q4a_attn & a);
void q4g_attn_pf_check();
