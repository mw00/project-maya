// SPDX-License-Identifier: LicenseRef-Maya-Attribution-1.0
// Project Maya - qwen4moe
//
// gpu/q4k_attn_p4.h - Pascal (sm_61..69) tiled FP32 Flash Attention kernel for batched prompt reading
// (hd = 256, grp = 8 GQA heads per KV head, kv_type in {Q8_0, F16, F32}).
//
// Geometry:
//   - NT = 256 (8 warps). One CTA processes BQ = 2 tokens x grp = 8 heads = 16 query rows for one KV head g.
//   - Each warp wid (0..7) owns 2 query rows (tok = wid >> 2, heads = (wid & 3)*2 + {0, 1}); its 32 lanes hold
//     8 head-dim elements each (d = lane + 32*k, k = 0..7) for both Q and O entirely in registers.
//   - Streams KV in tiles of BK = 16 cells into a single 16 KiB shared-memory buffer s_KV[16][256] (reused for
//     K then V; <= 18 KiB SMEM total -> >= 2 CTAs/SM on Pascal).
//   - Handles dense layers (kp == 0, including M-RoPE pin mask), dense-causal QSA (n_sel == (rank + 1) / kp),
//     and sparse QSA (context > 8K: each token scans its own selected pools + tail with 8x head reuse).
//   - Single launch: writes out = (o / l) * sigmoid(gate) (and pregate if set) directly from registers.
//
// Compiles as a no-op stub outside CUDA sm_61..69.

#pragma once

#include "q4_gpu.h"
#include "q4a_attn.h"
#include "q4k_attn.h"

#include <cstddef>
#include <cstdint>

constexpr int q4k_attn_p4_nt  = 256;
constexpr int q4k_attn_p4_bq  = 4;
constexpr int q4k_attn_p4_bk  = 16;
constexpr int q4k_attn_p4_grp = 8;
constexpr int q4k_attn_p4_hd  = 256;

Q4_HD size_t q4k_attn_p4_lds() {
    // s_KV[16][256] float (16384 B) + s_p[8][4][16] float (2048 B) + s_kr[16] + s_vr[16] ptrs (256 B) + s_cp[16*3]
    // + s_raw[16*272] (4352 B for coalesced uint4 Q8_0 staging)
    return (size_t) q4k_attn_p4_bk * (size_t) q4k_attn_p4_hd * sizeof(float) +
           8u * 4u * (size_t) q4k_attn_p4_bk * sizeof(float) +
           2u * (size_t) q4k_attn_p4_bk * sizeof(void *) + (size_t) q4k_attn_p4_bk * 3u * sizeof(int32_t) +
           (size_t) q4k_attn_p4_bk * 272u + 80u;
}

#if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 610 && __CUDA_ARCH__ < 700

static __device__ __forceinline__ void q4k_attnp4_load_tile(
    float * s_kv, uint8_t * s_raw, const uint8_t * const * rows, uint32_t kt, int tid) {
    // 256 threads load 16 rows x 256 floats:
    //   row = tid >> 4 (0..15), seg = tid & 15 (0..15 -> 16 elements starting at seg*16)
    const int             r   = tid >> 4;
    const int             seg = tid & 15;
    const int             d0  = seg << 4;
    float * const         dst = s_kv + r * 256 + d0;
    if (kt == q4a_kv_q8_0) {
        // Coalesced uint4 staging of all 16 Q8_0 rows (16 x 272 B = 272 x uint4, 16-byte aligned).
        uint4 * const raw4 = reinterpret_cast<uint4 *>(s_raw);
        for (int idx = tid; idx < 272; idx += q4k_attn_p4_nt) {
            const int             rr  = (idx * 3856) >> 16;  // exact idx / 17 for 0..271
            const int             c16 = idx - rr * 17;
            const uint8_t * const sp  = rows[rr];
            raw4[idx]                 = (sp != nullptr) ? reinterpret_cast<const uint4 *>(sp)[c16]
                                                        : make_uint4(0u, 0u, 0u, 0u);
        }
        __syncthreads();
        if (rows[r] == nullptr) {
            Q4_UNROLL for (int i = 0; i < 16; ++i) {
                dst[i] = 0.0f;
            }
            return;
        }
        const int        blk = seg >> 1;        // 0..7 (each Q8_0 block = 32 elems = 2 segs of 16)
        const int        hlf = (seg & 1) << 4;  // 0 or 16
        const uint8_t *  bp  = s_raw + r * 272 + blk * 34;
        const uint16_t * hp2 = reinterpret_cast<const uint16_t *>(bp);
        const float      sc  = q4_f16_to_f32(hp2[0]);
        const uint16_t * qp2 = reinterpret_cast<const uint16_t *>(bp + 2 + hlf);
        Q4_UNROLL for (int i = 0; i < 8; ++i) {
            const uint16_t v2 = qp2[i];
            dst[2 * i + 0]    = (float) (int8_t) (v2 & 0xffu) * sc;
            dst[2 * i + 1]    = (float) (int8_t) (v2 >> 8) * sc;
        }
        return;
    }
    const uint8_t * const src = rows[r];
    if (src == nullptr) {
        Q4_UNROLL for (int i = 0; i < 16; ++i) {
            dst[i] = 0.0f;
        }
        return;
    }
    if (kt == q4a_kv_f16) {
        const uint16_t * hp = reinterpret_cast<const uint16_t *>(src) + d0;
        Q4_UNROLL for (int i = 0; i < 16; ++i) {
            dst[i] = q4_f16_to_f32(hp[i]);
        }
    } else {
        const float4 * f4 = reinterpret_cast<const float4 *>(src + d0 * 4);
        Q4_UNROLL for (int i = 0; i < 4; ++i) {
            const float4 v = f4[i];
            dst[i * 4 + 0] = v.x;
            dst[i * 4 + 1] = v.y;
            dst[i * 4 + 2] = v.z;
            dst[i * 4 + 3] = v.w;
        }
    }
}

#endif  // CUDA sm_61..69

template <int NT>
Q4_DEV void q4k_attn_p4_pf(const q4_item & it, unsigned char * lds, const q4a_attn & a) {
    static_assert(NT == 256, "q4k_attn_p4_pf: requires NT == 256");
#if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 610 && __CUDA_ARCH__ < 700
    const q4_step & st = *a.seq.step;
    const int       t0 = it.bx() * q4k_attn_p4_bq;
    if (t0 >= st.T) {
        return;
    }
    const int g    = it.by();
    const int tid  = it.tid();
    const int wid  = tid >> 5;   // 0..7
    const int lane = tid & 31;   // 0..31

    const int      nt   = (st.T - t0) < q4k_attn_p4_bq ? (st.T - t0) : q4k_attn_p4_bq;
    const int      kp   = a.kp;
    const uint32_t kt   = a.kv.kv_type;
    const float    ninf = q4k_ninf();

    unsigned char *  p    = lds;
    float * const    s_kv = q4_lds_take<float>(p, (size_t) q4k_attn_p4_bk * 256u);
    float * const    s_p  = q4_lds_take<float>(p, 8u * 4u * (size_t) q4k_attn_p4_bk);
    const uint8_t ** s_kr  = q4_lds_take<const uint8_t *>(p, q4k_attn_p4_bk);
    const uint8_t ** s_vr  = q4_lds_take<const uint8_t *>(p, q4k_attn_p4_bk);
    int32_t * const  s_cp  = q4_lds_take<int32_t>(p, (size_t) q4k_attn_p4_bk * 3u);
    uint8_t * const  s_raw = reinterpret_cast<uint8_t *>(q4_lds_take<uint4>(p, (size_t) q4k_attn_p4_bk * 17u));

    // Check if all tokens in this BQ=4 CTA use dense causal attention (either kp == 0, or QSA selected all pools).
    bool dense_causal = true;
    int  max_rank     = 0;
    for (int i = 0; i < nt; ++i) {
        const int r = st.n0 + t0 + i;
        if (r > max_rank) {
            max_rank = r;
        }
        if (kp > 0) {
            const int n_full = (r + 1) / kp;
            if (a.n_sel[t0 + i] < n_full) {
                dense_causal = false;
            }
        }
    }

    if (dense_causal) {
        // Dense causal path: BQ=4 tokens x 8 heads = 32 query rows -> each warp owns 4 heads of 1 token.
        // Warp wid (0..7): lt = wid >> 1 (0..3), h0 = (wid & 1) << 2 (0 or 4), heads h0 + {0, 1, 2, 3}.
        const int  lt   = wid >> 1;
        const int  h0   = (wid & 1) << 2;
        const bool live = (lt < nt);
        const int  t    = t0 + (live ? lt : 0);
        const int  rank = st.n0 + t;

        int32_t pin0 = 0, pin1 = 0, pin2 = 0;
        if (kp == 0) {
            const int32_t * pin = q4a_pin(a.seq) + (int64_t) t * 4;
            pin0                = pin[0];
            pin1                = pin[1];
            pin2                = pin[2];
        }

        float q[4][8], o[4][8];
        Q4_UNROLL for (int ih = 0; ih < 4; ++ih) {
            const float * qsrc = a.q + ((int64_t) t * a.nh + (int64_t) g * 8 + h0 + ih) * 256;
            Q4_UNROLL for (int k = 0; k < 8; ++k) {
                const int d = k * 32 + lane;
                q[ih][k]    = live ? qsrc[d] * a.scale : 0.0f;
                o[ih][k]    = 0.0f;
            }
        }
        float mv[4] = {ninf, ninf, ninf, ninf};
        float lv[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float * const wp_smem = s_p + wid * (4 * q4k_attn_p4_bk);

        const int total_cells = max_rank + 1;
        for (int c0 = 0; c0 < total_cells; c0 += q4k_attn_p4_bk) {
            const int nc = (total_cells - c0) < q4k_attn_p4_bk ? (total_cells - c0) : q4k_attn_p4_bk;
            if (tid < q4k_attn_p4_bk) {
                if (tid < nc) {
                    const int cell = c0 + tid;
                    s_kr[tid]      = q4a_k_row(a.kv, st.slot, cell, g);
                    s_vr[tid]      = q4a_v_row(a.kv, st.slot, cell, g);
                    if (kp == 0) {
                        const int32_t * cp = q4a_cell_pos(a.kv, st.slot, cell);
                        s_cp[tid * 3 + 0]  = cp[0];
                        s_cp[tid * 3 + 1]  = cp[1];
                        s_cp[tid * 3 + 2]  = cp[2];
                    }
                } else {
                    s_kr[tid] = nullptr;
                    s_vr[tid] = nullptr;
                }
            }
            q4_sync(it);

            // Load K tile into s_kv[16][256]
            q4k_attnp4_load_tile(s_kv, s_raw, s_kr, kt, tid);
            q4_sync(it);

            // QK^T for all 4 heads per warp in 1 pass over s_kv; store probabilities in wp_smem[4][16] to avoid spills.
            float mx[4] = {ninf, ninf, ninf, ninf};
            Q4_UNROLL for (int j = 0; j < q4k_attn_p4_bk; ++j) {
                bool valid = live && (j < nc);
                if (valid) {
                    if (kp > 0) {
                        valid = (c0 + j) <= rank;
                    } else {
                        const int32_t cp0 = s_cp[j * 3 + 0];
                        const int32_t cp1 = s_cp[j * 3 + 1];
                        const int32_t cp2 = s_cp[j * 3 + 2];
                        const bool    msk = cp0 > pin0 || (cp0 == pin0 && (cp1 > pin1 || (cp1 == pin1 && cp2 > pin2)));
                        valid             = !msk;
                    }
                }
                if (valid) {
                    const float * kr = s_kv + j * 256;
                    float         d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
                    Q4_UNROLL for (int k = 0; k < 8; ++k) {
                        const float kv = kr[k * 32 + lane];
                        d0             = q4x_fma(q[0][k], kv, d0);
                        d1             = q4x_fma(q[1][k], kv, d1);
                        d2             = q4x_fma(q[2][k], kv, d2);
                        d3             = q4x_fma(q[3][k], kv, d3);
                    }
                    Q4_UNROLL for (int off = 16; off >= 1; off >>= 1) {
                        d0 += q4_shfl_xor(it, d0, off);
                        d1 += q4_shfl_xor(it, d1, off);
                        d2 += q4_shfl_xor(it, d2, off);
                        d3 += q4_shfl_xor(it, d3, off);
                    }
                    if (lane == 0) {
                        wp_smem[0 * q4k_attn_p4_bk + j] = d0;
                        wp_smem[1 * q4k_attn_p4_bk + j] = d1;
                        wp_smem[2 * q4k_attn_p4_bk + j] = d2;
                        wp_smem[3 * q4k_attn_p4_bk + j] = d3;
                    }
                    mx[0] = d0 > mx[0] ? d0 : mx[0];
                    mx[1] = d1 > mx[1] ? d1 : mx[1];
                    mx[2] = d2 > mx[2] ? d2 : mx[2];
                    mx[3] = d3 > mx[3] ? d3 : mx[3];
                } else if (lane == 0) {
                    wp_smem[0 * q4k_attn_p4_bk + j] = ninf;
                    wp_smem[1 * q4k_attn_p4_bk + j] = ninf;
                    wp_smem[2 * q4k_attn_p4_bk + j] = ninf;
                    wp_smem[3 * q4k_attn_p4_bk + j] = ninf;
                }
            }
            __syncwarp();

            // Online softmax update for each of the 4 heads (lanes 0..15 compute exp in parallel per head!)
            Q4_UNROLL for (int ih = 0; ih < 4; ++ih) {
                if (mx[ih] > ninf) {
                    const float mn = mx[ih] > mv[ih] ? mx[ih] : mv[ih];
                    const float fa = (mv[ih] > ninf) ? __expf(mv[ih] - mn) : 0.0f;
                    const float sc = (lane < q4k_attn_p4_bk) ? wp_smem[ih * q4k_attn_p4_bk + lane] : ninf;
                    const float ev = (lane < q4k_attn_p4_bk && sc > ninf) ? __expf(sc - mn) : 0.0f;
                    if (lane < q4k_attn_p4_bk) {
                        wp_smem[ih * q4k_attn_p4_bk + lane] = ev;
                    }
                    float sum = ev;
                    Q4_UNROLL for (int off = 8; off >= 1; off >>= 1) {
                        sum += q4_shfl_xor(it, sum, off);
                    }
                    sum = q4_shfl(it, sum, 0);
                    Q4_UNROLL for (int k = 0; k < 8; ++k) {
                        o[ih][k] *= fa;
                    }
                    lv[ih] = q4x_fma(lv[ih], fa, sum);
                    mv[ih] = mn;
                } else if (lane < q4k_attn_p4_bk) {
                    wp_smem[ih * q4k_attn_p4_bk + lane] = 0.0f;
                }
            }

            q4_sync(it);
            // Load V tile into s_kv[16][256]
            q4k_attnp4_load_tile(s_kv, s_raw, s_vr, kt, tid);
            q4_sync(it);

            // PV accumulate for all 4 heads in 1 pass over s_kv
            if (live) {
                Q4_UNROLL for (int j = 0; j < q4k_attn_p4_bk; ++j) {
                    if (j < nc) {
                        const float   w0 = wp_smem[0 * q4k_attn_p4_bk + j];
                        const float   w1 = wp_smem[1 * q4k_attn_p4_bk + j];
                        const float   w2 = wp_smem[2 * q4k_attn_p4_bk + j];
                        const float   w3 = wp_smem[3 * q4k_attn_p4_bk + j];
                        const float * vr = s_kv + j * 256;
                        Q4_UNROLL for (int k = 0; k < 8; ++k) {
                            const float vv = vr[k * 32 + lane];
                            o[0][k]        = q4x_fma(w0, vv, o[0][k]);
                            o[1][k]        = q4x_fma(w1, vv, o[1][k]);
                            o[2][k]        = q4x_fma(w2, vv, o[2][k]);
                            o[3][k]        = q4x_fma(w3, vv, o[3][k]);
                        }
                    }
                }
            }
            q4_sync(it);
        }

        if (live) {
            Q4_UNROLL for (int ih = 0; ih < 4; ++ih) {
                const float   inv_l = 1.0f / lv[ih];
                const int64_t row   = ((int64_t) t * a.nh + (int64_t) g * 8 + h0 + ih) * 256;
                Q4_UNROLL for (int k = 0; k < 8; ++k) {
                    const int   d   = k * 32 + lane;
                    const float att = o[ih][k] * inv_l;
                    if (a.pregate != nullptr) {
                        a.pregate[row + d] = att;
                    }
                    a.out[row + d] = att * q4x_sigmoid(a.gate[row + d]);
                }
            }
        }
        return;
    }

    // Sparse QSA fallback (context > 8K): process each token in the BQ pair sequentially with all 8 warps = 8 heads
    // sharing every K and V load in s_kv[16][256] (8x KV reuse across GQA heads).
    for (int lt = 0; lt < nt; ++lt) {
        const int       t      = t0 + lt;
        const int       rank   = st.n0 + t;
        const int       n_sel  = a.n_sel[t];
        const int       n_tail = (rank + 1) % kp;
        const int       n_kept = n_sel * kp + n_tail;
        const int32_t * pools  = a.pools + (int64_t) t * a.ld_pools;

        const int     h    = wid;  // 0..7
        const float * qsrc = a.q + ((int64_t) t * a.nh + (int64_t) g * 8 + h) * 256;
        float         qv[8], ov[8];
        Q4_UNROLL for (int k = 0; k < 8; ++k) {
            qv[k] = qsrc[k * 32 + lane] * a.scale;
            ov[k] = 0.0f;
        }
        float mv = ninf, lv = 0.0f;

        for (int e0 = 0; e0 < n_kept; e0 += q4k_attn_p4_bk) {
            const int nc = (n_kept - e0) < q4k_attn_p4_bk ? (n_kept - e0) : q4k_attn_p4_bk;
            if (tid < q4k_attn_p4_bk) {
                if (tid < nc) {
                    const int e    = e0 + tid;
                    const int cell = (e < n_sel * kp) ? (pools[e / kp] * kp + e % kp) : (rank + 1 - n_tail + (e - n_sel * kp));
                    s_kr[tid]      = q4a_k_row(a.kv, st.slot, cell, g);
                    s_vr[tid]      = q4a_v_row(a.kv, st.slot, cell, g);
                } else {
                    s_kr[tid] = nullptr;
                    s_vr[tid] = nullptr;
                }
            }
            q4_sync(it);

            q4k_attnp4_load_tile(s_kv, s_raw, s_kr, kt, tid);
            q4_sync(it);

            float sc[q4k_attn_p4_bk];
            float mx = ninf;
            Q4_UNROLL for (int j = 0; j < q4k_attn_p4_bk; ++j) {
                if (j < nc) {
                    const float * kr = s_kv + j * 256;
                    float         d  = 0.0f;
                    Q4_UNROLL for (int k = 0; k < 8; ++k) {
                        d = q4x_fma(qv[k], kr[k * 32 + lane], d);
                    }
                    Q4_UNROLL for (int off = 16; off >= 1; off >>= 1) {
                        d += q4_shfl_xor(it, d, off);
                    }
                    sc[j] = d;
                    mx    = d > mx ? d : mx;
                } else {
                    sc[j] = ninf;
                }
            }

            float pv[q4k_attn_p4_bk];
            const float mn  = mx > mv ? mx : mv;
            const float fa  = (mv > ninf) ? __expf(mv - mn) : 0.0f;
            float       sum = 0.0f;
            Q4_UNROLL for (int j = 0; j < q4k_attn_p4_bk; ++j) {
                const float e = (j < nc) ? __expf(sc[j] - mn) : 0.0f;
                pv[j]         = e;
                sum += e;
            }
            Q4_UNROLL for (int k = 0; k < 8; ++k) {
                ov[k] *= fa;
            }
            lv = q4x_fma(lv, fa, sum);
            mv = mn;

            q4_sync(it);
            q4k_attnp4_load_tile(s_kv, s_raw, s_vr, kt, tid);
            q4_sync(it);

            Q4_UNROLL for (int j = 0; j < q4k_attn_p4_bk; ++j) {
                if (j < nc) {
                    const float   wv = pv[j];
                    const float * vr = s_kv + j * 256;
                    Q4_UNROLL for (int k = 0; k < 8; ++k) {
                        ov[k] = q4x_fma(wv, vr[k * 32 + lane], ov[k]);
                    }
                }
            }
            q4_sync(it);
        }

        const float   inv_l = 1.0f / lv;
        const int64_t row   = ((int64_t) t * a.nh + (int64_t) g * 8 + h) * 256;
        Q4_UNROLL for (int k = 0; k < 8; ++k) {
            const int   d   = k * 32 + lane;
            const float att = ov[k] * inv_l;
            if (a.pregate != nullptr) {
                a.pregate[row + d] = att;
            }
            a.out[row + d] = att * q4x_sigmoid(a.gate[row + d]);
        }
    }
#else
    (void) it;
    (void) lds;
    (void) a;
#endif
}
