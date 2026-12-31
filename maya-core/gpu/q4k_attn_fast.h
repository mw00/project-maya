// Project Maya - Maya-Core
//
// gpu/q4k_attn_fast.h - fast decode kernels for split-K GQA attention (hd = 256, grp <= 8, T = 1) and MoE router
// (ne = 256, n_groups <= 1, T = 1). Decodes each K and V row once across all grp query heads (8x less KV global
// reads/decodes than per-head loops) and keeps per-head output accumulators in registers. Portable across sub-group
// widths 16, 32 and 64 using q4_sum16 / q4_max16 / q4m_pick16.
//
#pragma once

#include "q4_gpu.h"
#include "q4a_attn.h"
#include "q4a_moe.h"
#include "q4k_attn.h"
#include "q4k_gemvf.h"
#include "q4k_moe.h"

#include <cstdint>

constexpr int q4k_attn_fast_nt    = 256;
#if defined(Q4_GPU_CUDA) || (defined(Q4_GPU_HIP) && !defined(Q4_GPU_EMU))
constexpr int q4k_attn_fast_chunk = 16;
#else
constexpr int q4k_attn_fast_chunk = 32;  // the split the SYCL verify windows reproduce
#endif

Q4A_HD int32_t q4k_attn_fast_ns(int32_t n_kept, int32_t slots_max = q4a_attn_slots) {
    if (n_kept <= 0) {
        return 0;
    }
    const int32_t nc = (n_kept + q4k_attn_fast_chunk - 1) / q4k_attn_fast_chunk;
    return nc < slots_max ? nc : slots_max;
}

Q4A_HD uint64_t q4k_attn_fast_lds(int32_t grp) {
    return q4k_al16((uint64_t) grp * 256u * 4u) + q4k_al16(8u * 256u * 4u) +
           q4k_al16((uint64_t) grp * 32u * 4u) + q4k_al16(32u * 4u) +
           2u * q4k_al16(32u * sizeof(void *)) + q4k_al16(6u * (uint64_t) grp * 4u);
}

template <int NT, int GRP_C = 0, uint32_t KT_C = 0xffffffffu>
Q4_DEV void q4k_attn_fast(const q4_item & it, unsigned char * lds, const q4a_attn & a) {
    static_assert(NT == 256, "q4k_attn_fast: NT is 256");
    const q4_step & st = *a.seq.step;
    const int       t  = it.bz();
    if (t >= st.T) {
        return;
    }
    const int rank      = st.n0 + t;
    const int n_kept    = q4k_attn_kept(a, t, rank);
    const int slots_max = a.fast_slots > 0 ? a.fast_slots : q4a_attn_slots;
    const int ns        = q4k_attn_fast_ns(n_kept, slots_max);
    const int s         = it.bx();
    if (s >= ns) {
        return;
    }
    const int       g        = it.by();
    const int       grp      = GRP_C > 0 ? GRP_C : (a.nh / a.kv.nkv);
    const int       tid      = it.tid();
    const int       g16      = q4_group16(it);
    const int       l16      = q4_lane16(it);
    const int       n_chunks = (n_kept + q4k_attn_fast_chunk - 1) / q4k_attn_fast_chunk;
    const int       kp       = a.kp;
    const int       n_sel    = kp > 0 ? a.n_sel[t] : 0;
    const int32_t * pools    = kp > 0 ? a.pools + (int64_t) t * a.ld_pools : nullptr;
    const int       n_tail   = kp > 0 ? (rank + 1) % kp : 0;
    const uint32_t  kt       = KT_C != 0xffffffffu ? KT_C : a.kv.kv_type;
    const float     ninf     = q4k_ninf();

    unsigned char *  p  = lds;
    float *          qs = q4_lds_take<float>(p, (size_t) grp * 256u);
#if defined(Q4_GPU_HIP)
    constexpr bool hip_q8_g8 = (GRP_C == 8 && KT_C == q4a_kv_q8_0);
    constexpr bool cu_q8_g8  = false;
#elif defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU)
    constexpr bool hip_q8_g8 = false;
    constexpr bool cu_q8_g8  = (GRP_C == 8 && KT_C == q4a_kv_q8_0 && q4k_attn_fast_chunk == 16);
#else
    constexpr bool hip_q8_g8 = false;
    constexpr bool cu_q8_g8  = false;
#endif
    constexpr bool dir_q8_g8 = hip_q8_g8 || cu_q8_g8;
    float *          ks = dir_q8_g8 ? nullptr : q4_lds_take<float>(p, 8u * 256u);
    float *          xs = q4_lds_take<float>(p, (size_t) grp * 32u);
    int *            cl = q4_lds_take<int>(p, 32u);
    const uint8_t ** kr = dir_q8_g8 ? nullptr : q4_lds_take<const uint8_t *>(p, 32u);
    const uint8_t ** vr = dir_q8_g8 ? nullptr : q4_lds_take<const uint8_t *>(p, 32u);
    float *          hv = q4_lds_take<float>(p, (size_t) 6 * (size_t) grp);
    float *ms = hv, *ls = hv + grp, *mc = hv + 2 * grp, *fa = hv + 4 * grp, *fb = hv + 5 * grp;

    const float * qsrc = a.q + ((int64_t) t * a.nh + (int64_t) g * grp) * 256;
    float         o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
    float         o4 = 0.0f, o5 = 0.0f, o6 = 0.0f, o7 = 0.0f;
    float         ov_gen[8];
    if constexpr (GRP_C == 8) {
        Q4_UNROLL
        for (int h = 0; h < 8; ++h) {
            qs[h * 256 + tid] = qsrc[h * 256 + tid];
        }
    } else {
        Q4_UNROLL
        for (int h = 0; h < 8; ++h) {
            ov_gen[h] = 0.0f;
            if (h < grp) {
                qs[h * 256 + tid] = qsrc[h * 256 + tid];
            }
        }
    }
    if (tid < grp) {
        ms[tid] = ninf;
        ls[tid] = 0.0f;
    }
    const int32_t * pin  = q4a_pin(a.seq) + (int64_t) t * 4;
    bool            have = false;

    for (int c = s; c < n_chunks; c += ns) {
        const int e0 = c * q4k_attn_fast_chunk;
        const int nc = n_kept - e0 < q4k_attn_fast_chunk ? n_kept - e0 : q4k_attn_fast_chunk;
        if (tid < 32) {
            int cell = -1;
            if (tid < nc) {
                const int e = e0 + tid;
                if (kp > 0) {
                    cell = e < n_sel * kp ? pools[e / kp] * kp + e % kp : rank + 1 - n_tail + (e - n_sel * kp);
                } else {
                    const int32_t * cp     = q4a_cell_pos(a.kv, st.slot, e);
                    const bool      masked = cp[0] > pin[0] ||
                                        (cp[0] == pin[0] && (cp[1] > pin[1] || (cp[1] == pin[1] && cp[2] > pin[2])));
                    cell = masked ? -1 : e;
                }
            }
            cl[tid] = cell;
            if constexpr (!dir_q8_g8) {
                kr[tid] = cell >= 0 ? q4a_k_row(a.kv, st.slot, cell, g) : nullptr;
                vr[tid] = cell >= 0 ? q4a_v_row(a.kv, st.slot, cell, g) : nullptr;
            }
        }
        q4_sync(it);

        // Q.K
        if constexpr (cu_q8_g8) {
            // 0-ULP bit-exact 16-group direct Q8_0 Q.K: all 16 keys in 1 pass, zero ks SMEM, zero intermediate barriers.
            // Keep q4_sum16 warp-uniform across both 16-lane halves of every 32-lane warp.
            const int jj   = g16;
            const int cell = (jj < nc) ? cl[jj] : -1;
            float     kv[16];
            if (cell >= 0) {
                const int       b_id  = l16 >> 1;
                const int       sub16 = (l16 & 1) * 16;
                const uint8_t * bp    = q4a_k_row(a.kv, st.slot, cell, g) + (size_t) b_id * 34u;
                const float     d     = q4_f16_to_f32(*reinterpret_cast<const uint16_t *>(bp));
                Q4_UNROLL
                for (int m = 0; m < 4; ++m) {
                    const uint32_t qw = q4q_ld32h(bp + 2 + sub16 + 4 * m);
                    kv[4 * m + 0]     = (float) (int) (int8_t) (qw & 0xffu) * d;
                    kv[4 * m + 1]     = (float) (int) (int8_t) ((qw >> 8) & 0xffu) * d;
                    kv[4 * m + 2]     = (float) (int) (int8_t) ((qw >> 16) & 0xffu) * d;
                    kv[4 * m + 3]     = (float) (int) (int8_t) (qw >> 24) * d;
                }
            }
            const int eoff = l16 * 16;
            Q4_UNROLL
            for (int h = 0; h < 8; ++h) {
                float acc = 0.0f;
                if (cell >= 0) {
                    const float * qp = qs + h * 256 + eoff;
                    Q4_UNROLL
                    for (int m = 0; m < 4; ++m) {
                        const q4f_w4 q4 = q4f_ld16(qp + 4 * m);
                        acc = q4_fma(q4_as_f32(q4.v[0]), kv[4 * m + 0],
                                     q4_fma(q4_as_f32(q4.v[1]), kv[4 * m + 1],
                                            q4_fma(q4_as_f32(q4.v[2]), kv[4 * m + 2],
                                                   q4_fma(q4_as_f32(q4.v[3]), kv[4 * m + 3], acc))));
                    }
                }
                const float dv = q4_sum16(it, acc);
                if (l16 == 0) {
                    xs[h * 32 + jj] = (cell >= 0) ? (dv * a.scale) : ninf;
                }
            }
            q4_sync(it);
        } else if constexpr (hip_q8_g8) {
            // Wave-level direct Q8_0 Q.K: 8 waves process 8 keys in parallel (4 rounds for 32 keys),
            // each lane reads 8 int8s (64-bit load) + f16 scale directly from global KV and dots all 8 heads
            // with zero ks LDS and zero intermediate CTA barriers.
            const int w32  = tid >> 5;
            const int lane = tid & 31;
            const int b_id = lane >> 2;
            const int sub8 = (lane & 3) * 8;
            const int eoff = b_id * 32 + sub8;
            constexpr int n_r4 = (q4k_attn_fast_chunk + 7) / 8;
            Q4_UNROLL
            for (int r4 = 0; r4 < n_r4; ++r4) {
                const int jj = r4 * 8 + w32;
                if (jj < nc) {
                    const int cell = cl[jj];
                    if (cell >= 0) {
                        const uint8_t * krow = q4a_k_row(a.kv, st.slot, cell, g);
                        const uint8_t * bp   = krow + (size_t) b_id * 34u;
                        const float     d    = q4_f16_to_f32(*reinterpret_cast<const uint16_t *>(bp));
                        const uint32_t  qw0  = q4q_ld32h(bp + 2 + sub8);
                        const uint32_t  qw1  = q4q_ld32h(bp + 6 + sub8);
                        const float     k0   = (float) (int) (int8_t) (qw0 & 0xffu);
                        const float     k1   = (float) (int) (int8_t) ((qw0 >> 8) & 0xffu);
                        const float     k2   = (float) (int) (int8_t) ((qw0 >> 16) & 0xffu);
                        const float     k3   = (float) (int) (int8_t) (qw0 >> 24);
                        const float     k4   = (float) (int) (int8_t) (qw1 & 0xffu);
                        const float     k5   = (float) (int) (int8_t) ((qw1 >> 8) & 0xffu);
                        const float     k6   = (float) (int) (int8_t) ((qw1 >> 16) & 0xffu);
                        const float     k7   = (float) (int) (int8_t) (qw1 >> 24);
                        Q4_UNROLL
                        for (int h = 0; h < 8; ++h) {
                            const float * qp  = qs + h * 256 + eoff;
                            const q4f_w4  q03 = q4f_ld16(qp);
                            const q4f_w4  q47 = q4f_ld16(qp + 4);
                            float         s_  = q4_fma(k0, q4_as_f32(q03.v[0]),
                                                       q4_fma(k1, q4_as_f32(q03.v[1]),
                                                              q4_fma(k2, q4_as_f32(q03.v[2]),
                                                                     k3 * q4_as_f32(q03.v[3]))));
                            s_                = q4_fma(k4, q4_as_f32(q47.v[0]),
                                                       q4_fma(k5, q4_as_f32(q47.v[1]),
                                                              q4_fma(k6, q4_as_f32(q47.v[2]),
                                                                     q4_fma(k7, q4_as_f32(q47.v[3]), s_))));
                            float dv          = q4_sum16(it, s_ * d);
                            dv                = dv + q4_shfl_xor(it, dv, 16);
                            if (lane == 0) {
                                xs[h * 32 + jj] = dv * a.scale;
                            }
                        }
                    } else if (lane == 0) {
                        Q4_UNROLL
                        for (int h = 0; h < 8; ++h) {
                            xs[h * 32 + jj] = ninf;
                        }
                    }
                } else if (lane == 0) {
                    Q4_UNROLL
                    for (int h = 0; h < 8; ++h) {
                        xs[h * 32 + jj] = ninf;
                    }
                }
            }
            q4_sync(it);
        } else {
            for (int jj0 = 0; jj0 < nc; jj0 += 8) {
                Q4_UNROLL
                for (int k = 0; k < 8; ++k) {
                    const int jj = jj0 + k;
                    float     kv = 0.0f;
                    if (jj < nc && cl[jj] >= 0) {
                        if constexpr (KT_C != 0xffffffffu) {
                            kv = q4k_kv_val<KT_C>(kr[jj], tid);
                        } else {
                            kv = q4k_kv_get(kt, kr[jj], tid);
                        }
                    }
                    ks[k * 256 + tid] = kv;
                }
                q4_sync(it);
                for (int u = g16; u < grp * 8; u += 16) {
                    const int  h   = u >> 3;
                    const int  k   = u & 7;
                    const int  jj  = jj0 + k;
                    const bool on  = jj < nc && cl[jj] >= 0;
                    float      acc = 0.0f;
                    if (on) {
                        const float * qp  = qs + h * 256 + l16 * 16;
                        const float * kp_ = ks + k * 256 + l16 * 16;
                        Q4_UNROLL
                        for (int m = 0; m < 4; ++m) {
                            const q4f_w4 q4 = q4f_ld16(qp + 4 * m);
                            const q4f_w4 k4 = q4f_ld16(kp_ + 4 * m);
                            acc = q4_fma(q4_as_f32(q4.v[0]), q4_as_f32(k4.v[0]),
                                         q4_fma(q4_as_f32(q4.v[1]), q4_as_f32(k4.v[1]),
                                                q4_fma(q4_as_f32(q4.v[2]), q4_as_f32(k4.v[2]),
                                                       q4_fma(q4_as_f32(q4.v[3]), q4_as_f32(k4.v[3]), acc))));
                        }
                    }
                    const float d = q4_sum16(it, acc);
                    if (l16 == 0 && jj < nc) {
                        xs[h * 32 + jj] = on ? d * a.scale : ninf;
                    }
                }
                q4_sync(it);
            }
            if (tid < grp * 32 && (tid & 31) >= nc) {
                xs[tid] = ninf;
            }
            q4_sync(it);
        }

        // per-head chunk max
        {
            const int h = g16;
            float     m = ninf;
            if (h < grp) {
                if constexpr (q4k_attn_fast_chunk <= 16) {
                    m = xs[h * 32 + l16];
                } else {
                    m = q4_max(xs[h * 32 + l16], xs[h * 32 + l16 + 16]);
                }
            }
            m = q4_max16(it, m);
            if (h < grp && l16 == 0) {
                mc[h] = m;
            }
        }
        q4_sync(it);
        if (!(mc[0] > ninf)) {
            continue;
        }
        if (tid < grp * 32) {
#if defined(Q4_GPU_CUDA) || (defined(Q4_GPU_HIP) && !defined(Q4_GPU_EMU))
            xs[tid] = cl[tid & 31] >= 0 ? __expf(xs[tid] - mc[tid >> 5]) : 0.0f;
#else
            xs[tid] = cl[tid & 31] >= 0 ? q4x_expf(xs[tid] - mc[tid >> 5]) : 0.0f;
#endif
        }
        q4_sync(it);
        {
            const int   h  = g16;
            const float lc = q4_vsum16(it, xs + (h < grp ? h : 0) * 32, h < grp ? nc : 0);
            if (h < grp && l16 == 0) {
                if (!have) {
                    ms[h] = mc[h];
                    ls[h] = lc;
                } else {
                    const float m2  = q4_max(ms[h], mc[h]);
#if defined(Q4_GPU_CUDA) || (defined(Q4_GPU_HIP) && !defined(Q4_GPU_EMU))
                    const float fa_ = __expf(ms[h] - m2);
                    const float fb_ = __expf(mc[h] - m2);
#else
                    const float fa_ = q4x_expf(ms[h] - m2);
                    const float fb_ = q4x_expf(mc[h] - m2);
#endif
                    ls[h]           = q4x_fma(lc, fb_, ls[h] * fa_);
                    ms[h]           = m2;
                    fa[h]           = fa_;
                    fb[h]           = fb_;
                }
            }
        }
        q4_sync(it);

        // P.V: decode vr[jj][tid] ONCE and accumulate all grp heads in scalar registers (0 spills, bit-exact!)
        if constexpr (GRP_C == 8) {
            float p0 = 0.0f, p1 = 0.0f, p2 = 0.0f, p3 = 0.0f;
            float p4 = 0.0f, p5 = 0.0f, p6 = 0.0f, p7 = 0.0f;
            for (int jj = 0; jj < nc; ++jj) {
                const int cell = cl[jj];
                if (cell >= 0) {
                    float vv;
                    if constexpr (dir_q8_g8) {
                        const uint8_t * bp = q4a_v_row(a.kv, st.slot, cell, g) + (size_t) (tid >> 5) * 34u;
                        vv = q4_f16_to_f32(*reinterpret_cast<const uint16_t *>(bp)) * (float) (int) (int8_t) bp[2 + (tid & 31)];
                    } else if constexpr (KT_C != 0xffffffffu) {
                        vv = q4k_kv_val<KT_C>(vr[jj], tid);
                    } else {
                        vv = q4k_kv_get(kt, vr[jj], tid);
                    }
                    p0 = q4_fma(xs[0 * 32 + jj], vv, p0);
                    p1 = q4_fma(xs[1 * 32 + jj], vv, p1);
                    p2 = q4_fma(xs[2 * 32 + jj], vv, p2);
                    p3 = q4_fma(xs[3 * 32 + jj], vv, p3);
                    p4 = q4_fma(xs[4 * 32 + jj], vv, p4);
                    p5 = q4_fma(xs[5 * 32 + jj], vv, p5);
                    p6 = q4_fma(xs[6 * 32 + jj], vv, p6);
                    p7 = q4_fma(xs[7 * 32 + jj], vv, p7);
                }
            }
            if (have) {
                o0 = q4_fma(p0, fb[0], o0 * fa[0]); o1 = q4_fma(p1, fb[1], o1 * fa[1]);
                o2 = q4_fma(p2, fb[2], o2 * fa[2]); o3 = q4_fma(p3, fb[3], o3 * fa[3]);
                o4 = q4_fma(p4, fb[4], o4 * fa[4]); o5 = q4_fma(p5, fb[5], o5 * fa[5]);
                o6 = q4_fma(p6, fb[6], o6 * fa[6]); o7 = q4_fma(p7, fb[7], o7 * fa[7]);
            } else {
                o0 = p0; o1 = p1; o2 = p2; o3 = p3;
                o4 = p4; o5 = p5; o6 = p6; o7 = p7;
            }
        } else {
            float pv[8];
            Q4_UNROLL
            for (int h = 0; h < 8; ++h) {
                pv[h] = 0.0f;
            }
            for (int jj = 0; jj < nc; ++jj) {
                if (cl[jj] >= 0) {
                    const float vv = q4k_kv_get(kt, vr[jj], tid);
                    Q4_UNROLL
                    for (int h = 0; h < 8; ++h) {
                        if (h < grp) {
                            pv[h] = q4_fma(xs[h * 32 + jj], vv, pv[h]);
                        }
                    }
                }
            }
            Q4_UNROLL
            for (int h = 0; h < 8; ++h) {
                if (h < grp) {
                    ov_gen[h] = have ? q4_fma(pv[h], fb[h], ov_gen[h] * fa[h]) : pv[h];
                }
            }
        }
        have = true;
        q4_sync(it);
    }

    if constexpr (GRP_C == 8) {
        const int64_t b0 = ((int64_t) t * a.nh + (int64_t) (g * 8)) * slots_max;
        a.part[(b0 + 0 * slots_max + s) * (256 + 2) + tid] = o0;
        a.part[(b0 + 1 * slots_max + s) * (256 + 2) + tid] = o1;
        a.part[(b0 + 2 * slots_max + s) * (256 + 2) + tid] = o2;
        a.part[(b0 + 3 * slots_max + s) * (256 + 2) + tid] = o3;
        a.part[(b0 + 4 * slots_max + s) * (256 + 2) + tid] = o4;
        a.part[(b0 + 5 * slots_max + s) * (256 + 2) + tid] = o5;
        a.part[(b0 + 6 * slots_max + s) * (256 + 2) + tid] = o6;
        a.part[(b0 + 7 * slots_max + s) * (256 + 2) + tid] = o7;
    } else {
        Q4_UNROLL
        for (int h = 0; h < 8; ++h) {
            if (h < grp) {
                a.part[(((int64_t) t * a.nh + (int64_t) (g * grp + h)) * slots_max + s) * (256 + 2) + tid] = ov_gen[h];
            }
        }
    }
    if (tid < grp) {
        float * pp = a.part + (((int64_t) t * a.nh + (int64_t) (g * grp + tid)) * slots_max + s) * (256 + 2);
        pp[256]    = ms[tid];
        pp[257]    = ls[tid];
    }
}

template <int NT>
Q4_DEV void q4k_attn_fast_merge(const q4_item & it, unsigned char * lds, const q4a_attn & a) {
    const q4_step & st = *a.seq.step;
    const int       t  = it.by();
    if (t >= st.T) {
        return;
    }
    const int     h         = it.bx();
    const int     tid       = it.tid();
    const int     slots_max = a.fast_slots > 0 ? a.fast_slots : q4a_attn_slots;
    const int     ns        = q4k_attn_fast_ns(q4k_attn_kept(a, t, st.n0 + t), slots_max);
    const float * base      = a.part + ((int64_t) t * a.nh + (int64_t) h) * slots_max * (256 + 2);
    float *       wv   = reinterpret_cast<float *>(lds);
    float         m    = q4k_ninf();
    for (int s = 0; s < ns; ++s) {
        m = q4_max(m, base[(int64_t) s * (256 + 2) + 256]);
    }
    if (tid < ns) {
#if defined(Q4_GPU_CUDA) || (defined(Q4_GPU_HIP) && !defined(Q4_GPU_EMU))
        wv[tid] = __expf(base[(int64_t) tid * (256 + 2) + 256] - m);
#else
        wv[tid] = q4x_expf(base[(int64_t) tid * (256 + 2) + 256] - m);
#endif
    }
    q4_sync(it);
    float l = 0.0f;
    for (int s = 0; s < ns; ++s) {
        l = q4x_fma(base[(int64_t) s * (256 + 2) + 257], wv[s], l);
    }
    float o = 0.0f;
    for (int s = 0; s < ns; ++s) {
        o = q4x_fma(base[(int64_t) s * (256 + 2) + tid], wv[s], o);
    }
    const int64_t row = ((int64_t) t * a.nh + (int64_t) h) * 256;
    const float   att = o / l;
    if (a.pregate) {
        a.pregate[row + tid] = att;
    }
#if defined(Q4_GPU_CUDA) || (defined(Q4_GPU_HIP) && !defined(Q4_GPU_EMU))
    a.out[row + tid] = att * (1.0f / (1.0f + __expf(-a.gate[row + tid])));
#else
    a.out[row + tid] = att * q4x_sigmoid(a.gate[row + tid]);
#endif
}

// ----------------------------------------------------------------------------------------------------------------
// fast T = 1 MoE router (ne = 256, n_groups <= 1, k0 <= 16): 1 barrier per top-k slot, register-resident pm

template <int NT>
Q4_DEV void q4k_router_fast(const q4_item & it, unsigned char * lds, const q4a_router & a) {
    static_assert(NT == 256, "q4k_router_fast: NT is 256");
    float *   p    = q4_lds_take<float>(lds, 256u);
    int32_t * psel = q4_lds_take<int32_t>(lds, 16u);
    float *   redf = q4_lds_take<float>(lds, 16u);
    int32_t * redi = q4_lds_take<int32_t>(lds, 16u);

    const int   t    = it.bx();
    if (t >= a.T) {
        return;
    }
    const int   tid  = it.tid();
    const int   g16  = q4_group16(it);
    const int   l16  = q4_lane16(it);
    const int   k_il = a.k_il > 0 ? a.k_il : a.k0;
    const float lv   = a.logits[(int64_t) t * a.ne + tid];

    const float mx16 = q4_max16(it, lv);
    if (l16 == 0) {
        redf[g16] = mx16;
    }
    q4_sync(it);
    float mx = redf[0];
    Q4_UNROLL
    for (int k = 1; k < 16; ++k) {
        mx = q4_max(mx, redf[k]);
    }
    const float ev  = q4x_expf(lv - mx);
    const float s16 = q4_sum16(it, ev);
    if (l16 == 0) {
        redf[g16] = s16;
    }
    q4_sync(it);
    float sum = redf[0];
    Q4_UNROLL
    for (int k = 1; k < 16; ++k) {
        sum = sum + redf[k];
    }
    const float pv   = ev * (1.0f / sum);
    p[tid]           = pv;
    float       pm_v = pv;

    for (int j = 0; j < a.k0; ++j) {
        q4m_pick c;
        c.v = pm_v;
        c.i = tid;
        c   = q4m_pick16(it, c);
        if (l16 == 0) {
            redf[g16] = c.v;
            redi[g16] = c.i;
        }
        q4_sync(it);
        q4m_pick best;
        best.v = redf[0];
        best.i = redi[0];
        Q4_UNROLL
        for (int k = 1; k < 16; ++k) {
            q4m_pick o;
            o.v  = redf[k];
            o.i  = redi[k];
            best = q4m_pick_better(best, o);
        }
        if (tid == best.i) {
            pm_v = q4_neg_inf();
        }
        if (tid == 0) {
            psel[j]                         = best.i;
            a.sel[(int64_t) t * a.k0 + j]   = best.i;
        }
    }
    q4_sync(it);

    float sp = p[psel[0]];
    float c2 = 0.0f;
    for (int j = 1; j < a.k0; ++j) {
        const float wv  = p[psel[j]];
        const float tt  = sp + wv;
        const float z   = tt - sp;
        const float err = (sp - (tt - z)) + (wv - z);
        c2              = c2 + err;
        sp              = tt;
    }
    const float wclamp = fmaxf(sp + c2, q4m_weight_sum_floor);
    if (tid < a.k0) {
        a.wts[(int64_t) t * a.k0 + tid] = p[psel[tid]] / wclamp;
    }
    if (a.counts != nullptr && tid < k_il && tid < a.k0) {
        q4_atomic_add(&a.counts[psel[tid]], 1);
    }
    if (tid == 0) {
        a.sg[t] = q4x_sigmoid(a.sg_logit[t]);
    }
}

inline bool q4g_attn_fast_supported(const q4a_attn & a) {
    return a.seq.T_cap >= 1 && a.seq.T_cap <= 8 && a.seq.T_cap <= q4a_attn_ta && a.kv.hd == 256 && a.kv.nkv > 0 &&
           a.nh > 0 && (a.nh % a.kv.nkv) == 0 && (a.nh / a.kv.nkv) <= 8;
}

inline bool q4g_router_fast_supported(const q4a_router & a) {
    return a.T >= 1 && a.T <= 8 && a.ne == 256 && a.k0 >= 1 && a.k0 <= 16 && a.n_groups <= 1;
}

#if defined(Q4_GPU_CUDA) || (defined(Q4_GPU_HIP) && !defined(Q4_GPU_EMU))
inline bool q4g_attn_prep_fast_supported(const q4a_attn_prep & a) {
    return a.seq.T_cap >= 1 && a.seq.T_cap <= 8 && a.kv.hd == 256 && a.kv.kv_type == q4a_kv_q8_0 &&
           (a.idim == 0 || a.idim == 128) && (a.n_rot == 0 || a.n_rot == 64 || a.n_rot == 128 || a.n_rot == 256);
}
inline bool q4g_qsa_score_fast_supported(const q4a_qsa_sel & a) {
    return a.seq.T_cap >= 1 && a.seq.T_cap <= 8 && a.idim == 128 && a.ih == 4 && a.kv.kv_type == q4a_kv_q8_0;
}
void q4g_attn_prep_fast(q4g_stream_t s, const q4a_attn_prep & a);
void q4g_qsa_score_fast(q4g_stream_t s, const q4a_qsa_sel & a, int32_t max_pools, int n_cu = 0);
inline bool q4g_qsa_pool_fast_supported(const q4a_qsa_pool & a) {
    return a.seq.T_cap >= 1 && a.seq.T_cap <= 8 && a.idim == 128 && a.kv.kv_type == q4a_kv_q8_0 &&
           (a.n_rot == 0 || a.n_rot == 64 || a.n_rot == 128 || a.n_rot == 256);
}
void q4g_qsa_pool_fast(q4g_stream_t s, const q4a_qsa_pool & a, int pools_cap);
#endif

// Single-WG multi-token logit-select router (MAYA_Q4_GPU_KERNELS2): 8 tokens per 256-thread WG (one 32-lane
// sub-group per token, portable wave32 and wave64), zero LDS, zero barriers, vectorized 16-byte loads of 8
// logits/lane, top-k selected directly on logits, expf evaluated only on the k0 picks.
template <int NT>
Q4_DEV void q4k_router_v2(const q4_item & it, const q4a_router & a) {
    static_assert(NT == 32 || NT == 256, "q4k_router_v2: NT is 32 or 256");
    const int  tid    = it.tid();
    const int  g32    = tid >> 5;
    const int  lane32 = tid & 31;
    const int  t      = it.bx() * (NT / 32) + g32;
    const bool live   = t < a.T;
    const int  k_il   = a.k_il > 0 ? a.k_il : a.k0;
    const int  ld     = a.ld > 0 ? a.ld : a.ne;

    float lv[8];
    if (live) {
        const float * row = a.logits + (int64_t) t * ld;
        const bool    a16 = ((uintptr_t) row & 15u) == 0u;
        if (a16) {
            const q4f_w4 u0 = q4f_ld16(row + 4 * lane32);
            const q4f_w4 u1 = q4f_ld16(row + 128 + 4 * lane32);
            lv[0] = q4_as_f32(u0.v[0]); lv[1] = q4_as_f32(u0.v[1]);
            lv[2] = q4_as_f32(u0.v[2]); lv[3] = q4_as_f32(u0.v[3]);
            lv[4] = q4_as_f32(u1.v[0]); lv[5] = q4_as_f32(u1.v[1]);
            lv[6] = q4_as_f32(u1.v[2]); lv[7] = q4_as_f32(u1.v[3]);
        } else {
            const float * p0 = row + 4 * lane32;
            const float * p1 = row + 128 + 4 * lane32;
            lv[0] = p0[0]; lv[1] = p0[1]; lv[2] = p0[2]; lv[3] = p0[3];
            lv[4] = p1[0]; lv[5] = p1[1]; lv[6] = p1[2]; lv[7] = p1[3];
        }
    } else {
        Q4_UNROLL
        for (int k = 0; k < 8; ++k) {
            lv[k] = q4_neg_inf();
        }
    }

    int32_t my_sel   = 0;
    float   my_logit = q4_neg_inf();
    float   max_l    = q4_neg_inf();
    for (int j = 0; j < a.k0; ++j) {
        q4m_pick best;
        best.v = lv[0];
        best.i = 4 * lane32;
        Q4_UNROLL
        for (int k = 1; k < 4; ++k) {
            q4m_pick o;
            o.v  = lv[k];
            o.i  = 4 * lane32 + k;
            best = q4m_pick_better(best, o);
        }
        Q4_UNROLL
        for (int k = 0; k < 4; ++k) {
            q4m_pick o;
            o.v  = lv[4 + k];
            o.i  = 128 + 4 * lane32 + k;
            best = q4m_pick_better(best, o);
        }
        Q4_UNROLL
        for (int off = 16; off >= 1; off >>= 1) {
            q4m_pick o;
            o.v  = q4_shfl_xor(it, best.v, off);
            o.i  = q4_shfl_xor(it, best.i, off);
            best = q4m_pick_better(best, o);
        }
        if (j == 0) {
            max_l = best.v;
        }
        const int bi  = best.i;
        const int hit = (bi < 128) ? (((bi >> 2) == lane32) ? (bi & 3) : -1)
                                   : ((((bi - 128) >> 2) == lane32) ? (4 + (bi & 3)) : -1);
        Q4_UNROLL
        for (int k = 0; k < 8; ++k) {
            if (k == hit) {
                lv[k] = q4_neg_inf();
            }
        }
        if (lane32 == j) {
            my_sel   = bi;
            my_logit = best.v;
        }
    }

    const float my_w   = (live && lane32 < a.k0) ? q4x_expf(my_logit - max_l) : 0.0f;
    const float wsum   = q4_sum16(it, lane32 < 16 ? my_w : 0.0f);
    const float wclamp = q4_max(wsum, q4m_weight_sum_floor);

    if (live && lane32 < a.k0) {
        a.wts[(int64_t) t * a.k0 + lane32] = my_w / wclamp;
        a.sel[(int64_t) t * a.k0 + lane32] = my_sel;
    }
    if (live && a.counts != nullptr && lane32 < k_il && lane32 < a.k0) {
        q4_atomic_add(&a.counts[my_sel], 1);
    }
    if (live && lane32 == 0) {
        a.sg[t] = q4x_sigmoid(a.sg_logit[t]);
    }
}

// Fast 1-token-per-CTA 256-thread bitonic top-8 logit-select router for small T (T <= 8, ne == 256, k0 <= 8):
// 8 warps sort 32 logits each in parallel -> 64 candidates in 512 B SMEM -> 2-warp bitonic merge -> 1-warp merge.
// Mathematically bit-identical to q4k_router_v2 under the q4m_pick_better total order.
Q4_DEV void q4k_router_v2_top8(const q4_item & it, unsigned char * lds, const q4a_router & a) {
    const int t = it.bx();
    if (t >= a.T) {
        return;
    }
    const int       tid  = it.tid();
    const int       wid  = tid >> 5;
    const int       lane = tid & 31;
    const int       k_il = a.k_il > 0 ? a.k_il : a.k0;
    const int       ld   = a.ld > 0 ? a.ld : a.ne;
    float * const   sm_v = q4_lds_take<float>(lds, 64);
    int32_t * const sm_i = q4_lds_take<int32_t>(lds, 64);

    q4m_pick p;
    p.v = a.logits[(int64_t) t * ld + tid];
    p.i = tid;

    auto bstep = [&](int stride, bool want_desc) {
        q4m_pick o;
        o.v = q4_shfl_xor(it, p.v, stride);
        o.i = q4_shfl_xor(it, p.i, stride);
        // Branchless strict total order identical to q4m_pick_better(p, o).
        const bool o_better = (o.v > p.v) | ((!(o.v < p.v)) & (o.i < p.i));
        const bool take_hi  = (((lane & stride) == 0) == want_desc);
        const bool do_swap  = (o_better == take_hi);
        p.v                 = do_swap ? o.v : p.v;
        p.i                 = do_swap ? o.i : p.i;
    };

    // Stage 1: 8 warps bitonic-sort 32 elements each in descending q4m_pick_better order (15 steps)
    bstep(1, (lane & 2) == 0);
    bstep(2, (lane & 4) == 0);
    bstep(1, (lane & 4) == 0);
    bstep(4, (lane & 8) == 0);
    bstep(2, (lane & 8) == 0);
    bstep(1, (lane & 8) == 0);
    bstep(8, (lane & 16) == 0);
    bstep(4, (lane & 16) == 0);
    bstep(2, (lane & 16) == 0);
    bstep(1, (lane & 16) == 0);
    bstep(16, true);
    bstep(8, true);
    bstep(4, true);
    bstep(2, true);
    bstep(1, true);

    if (lane < 8) {
        const int dst = wid * 8 + ((wid & 1) ? (7 - lane) : lane);
        sm_v[dst]     = p.v;
        sm_i[dst]     = p.i;
    }
    q4_sync(it);

    // Stage 2: 2 warps merge 32 candidates each (pairs of [desc 8, asc 8] are already 16-bitonic -> 9 steps)
    if (wid < 2) {
        const int src = wid * 32 + lane;
        p.v           = sm_v[src];
        p.i           = sm_i[src];
        const bool d16 = (lane & 16) == 0;
        bstep(8, d16);
        bstep(4, d16);
        bstep(2, d16);
        bstep(1, d16);
        bstep(16, true);
        bstep(8, true);
        bstep(4, true);
        bstep(2, true);
        bstep(1, true);
        if (lane < 8) {
            const int dst = (wid == 0) ? lane : (32 + (7 - lane));
            sm_v[dst]     = p.v;
            sm_i[dst]     = p.i;
        }
    }
    q4_sync(it);

    // Stage 3: warp 0 merges 16 candidates ([desc 8, asc 8] -> 4 steps) and writes weights
    if (wid == 0) {
        if (lane < 16) {
            const int src = (lane < 8) ? lane : (32 + (lane - 8));
            p.v           = sm_v[src];
            p.i           = sm_i[src];
        } else {
            p.v = q4_neg_inf();
            p.i = 256 + lane;
        }
        bstep(8, true);
        bstep(4, true);
        bstep(2, true);
        bstep(1, true);

        const float max_l  = q4_shfl(it, p.v, 0);
        const float my_w   = (lane < a.k0) ? q4x_expf(p.v - max_l) : 0.0f;
        const float wsum   = q4_sum16(it, lane < 16 ? my_w : 0.0f);
        const float wclamp = q4_max(wsum, q4m_weight_sum_floor);

        if (lane < a.k0) {
            a.wts[(int64_t) t * a.k0 + lane] = my_w / wclamp;
            a.sel[(int64_t) t * a.k0 + lane] = p.i;
        }
        if (a.counts != nullptr && lane < k_il && lane < a.k0) {
            q4_atomic_add(&a.counts[p.i], 1);
        }
        if (lane == 0) {
            a.sg[t] = q4x_sigmoid(a.sg_logit[t]);
        }
    }
}

inline bool q4g_router_v2_supported(const q4a_router & a) {
    return a.T >= 1 && a.ne == 256 && a.k0 >= 1 && a.k0 <= 16 && a.n_groups <= 1;
}

void q4g_attn_fast(q4g_stream_t s, const q4a_attn & a);
void q4g_router_fast(q4g_stream_t s, const q4a_router & a);
void q4g_router_v2(q4g_stream_t s, const q4a_router & a);
void q4g_attn_fast_check();
