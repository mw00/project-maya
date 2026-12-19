// Project Maya - qwen4moe
//
// q4m_attn.metal - the Metal entry points of attention and its selection (gpu/q4k_attn.h, gpu/q4k_qsa.h;
// docs/qwen4moe/GPU_DESIGN.md 4.8), the twins of gpu/q4g_attn.cu and gpu/q4g_qsa.cu (the canonical kernels).

#include "q4_metal.h"  // first: the shared headers below need its limits
#include "../gpu/q4k_qsa.h"

constant constexpr int q4m_attn_nt      = 256;  // gpu/q4g_attn.cu's q4g_attn_nt
constant constexpr int q4m_qsa_pool_nt  = 64;   // gpu/q4g_qsa.cu's q4g_qsa_pool_nt
constant constexpr int q4m_qsa_score_nt = 256;  // gpu/q4g_qsa.cu's q4g_qsa_score_nt
constant constexpr int q4m_qsa_topk_nt  = 512;  // gpu/q4g_qsa.cu's q4g_qsa_topk_nt

// q4k_attn's work-group on an Apple GPU (MAYA_Q4M_ATTN, on by default): the same grid, partial slots, group-local
// layout and arithmetic, with the two inner loops arranged so that each K and V value is read once for several query
// heads of its kv head (grp = nh/nkv). q4k_attn gives a 16-group one (head, entry) dot at a time and a thread one
// (head, column) chain at a time, so each value is read grp times. Here:
//   - the dots: a 16-group per (entry, block of HD heads); lane l runs q4k_kv_dot_t's fma chain over its segments
//     for the block's heads at once (one load of each K value for all of them, 8 loads ahead), then q4_sum16 per
//     head;
//   - the V products: a thread per (column d, block of HV heads); the chunk's V values of that column are loaded VU
//     at a time ahead of their fma steps, and each head's chain runs over the entries in ascending order; a masked
//     entry's step is skipped by a select (its row pointers name the token's own row, so every load is valid);
//   - the rows and group-local arrays have explicit address spaces (device, threadgroup) instead of generic pointers.
// Every dot, chain and sum is the one q4k_attn computes, in the same order, so the partials have the same bits; the
// maxima, exponentials, chunk sums and the fold between chunks are q4k_attn's own lines. On the M4 Max (GPU
// timestamps): 233 us a call for q4k_attn's body in Qwen4-35B-A3B's decode (F16 KV, 58 to 121 kept entries), 50 us
// here; at the model's shapes alone (grp 8, hd 256, one chunk of 64 entries a work-group), 340 to 425 us against 45
// to 87, from 64 to 2048 kept entries.
using q4m_drow = const device uint8_t *;  // a K or V row of the pages

// A KV value as its bits (loads only) and as FP32 (q4k_kv_val's arithmetic: F16 widened by q4_f16_to_f32, Q8_0 as
// (float) q * d, F32 as it is), so a batch of loads goes out before the decodes. F32: the bits; F16: the bits; Q8_0:
// the block's F16 scale | the quant byte << 16.
template <uint32_t KT> inline uint32_t q4m_kv_load(q4m_drow row, int e) {
    if constexpr (KT == q4a_kv_f16) {
        return ((const device uint16_t *) row)[e];
    } else if constexpr (KT == q4a_kv_q8_0) {
        q4m_drow b = row + (e >> 5) * 34;
        return (uint32_t) b[0] | ((uint32_t) b[1] << 8) | ((uint32_t) b[2 + (e & 31)] << 16);
    } else {
        return ((const device uint32_t *) row)[e];
    }
}

template <uint32_t KT> inline float q4m_kv_dec(uint32_t r) {
    if constexpr (KT == q4a_kv_f16) {
        return q4_f16_to_f32((uint16_t) r);
    } else if constexpr (KT == q4a_kv_q8_0) {
        return (float) (int8_t) (uint8_t) (r >> 16) * q4_f16_to_f32((uint16_t) (r & 0xffffu));
    } else {
        return q4_as_f32(r);
    }
}

// q4_vsum16 over group-local memory (the same order and arithmetic)
inline float q4m_vsum16_tg(const q4_item & it, const threadgroup float * a, int k) {
    const int lr  = q4_seg_len(k);
    float     acc = 0.0f;
    for (int s = q4_lane16(it); s * lr < k; s += 16) {
        const int e1 = s * lr + lr < k ? s * lr + lr : k;
        for (int e = s * lr; e < e1; ++e) {
            acc = acc + a[e];
        }
    }
    return q4_sum16(it, acc);
}

template <int NT, uint32_t KT, int HD, int HV, int VU>
inline void q4m_attn_body(const q4_item & it, unsigned char * lds, const q4a_attn & a) {
    static_assert(NT % 64 == 0, "q4m_attn: NT");
    static_assert(64 % VU == 0, "q4m_attn: VU divides a chunk (the V loads stay inside the 64 row pointers)");
    constexpr int KU = 8;  // K values loaded ahead per lane
    const q4_step & st = *a.seq.step;
    const int       y  = it.bz(), t = a.t0 + y;
    if (t >= st.T) {
        return;
    }
    const int rank   = st.n0 + t;
    const int n_kept = q4k_attn_kept(a, t, rank);
    const int ns     = q4a_attn_ns(n_kept);
    const int s      = it.bx();
    if (s >= ns) {
        return;
    }
    const int   g = it.by(), hd = a.kv.hd, grp = a.nh / a.kv.nkv, tid = it.tid(), l16 = q4_lane16(it);
    const int   n_chunks = (n_kept + q4a_attn_chunk - 1) / q4a_attn_chunk;
    const int   kp = a.kp, n_sel = kp > 0 ? a.n_sel[t] : 0, n_tail = kp > 0 ? (rank + 1) % kp : 0;
    const float ninf = q4k_ninf();
    const int   lr   = q4_seg_len(hd);       // q4k_kv_dot_t's segment length for k = hd
    const int   nbd  = (grp + HD - 1) / HD;  // head blocks of the dots
    const int   nbv  = (grp + HV - 1) / HV;  // head blocks of the V products

    // q4k_attn's carving (q4k_attn_lds), with the address spaces named
    unsigned char *        p  = lds;
    threadgroup float *    qs = (threadgroup float *) q4_lds_take<float>(p, (size_t) grp * hd);
    threadgroup float *    os = (threadgroup float *) q4_lds_take<float>(p, (size_t) grp * hd);
    threadgroup float *    xs = (threadgroup float *) q4_lds_take<float>(p, (size_t) grp * 64);
    threadgroup int *      cl = (threadgroup int *) q4_lds_take<int>(p, 64);
    threadgroup q4m_drow * kr = (threadgroup q4m_drow *) q4_lds_take<const uint8_t *>(p, 64);
    threadgroup q4m_drow * vr = (threadgroup q4m_drow *) q4_lds_take<const uint8_t *>(p, 64);
    threadgroup float *    hv = (threadgroup float *) q4_lds_take<float>(p, (size_t) 6 * grp);
    threadgroup float *ms = hv, *ls = hv + grp, *mc = hv + 2 * grp, *fa = hv + 4 * grp, *fb = hv + 5 * grp;

    const device float * qsrc = (const device float *) (a.q + ((int64_t) t * a.nh + (int64_t) g * grp) * hd);
    for (int i = tid; i < grp * hd; i += NT) {
        qs[i] = qsrc[i];
        os[i] = 0.0f;
    }
    for (int h = tid; h < grp; h += NT) {
        ms[h] = ninf;
        ls[h] = 0.0f;
    }
    const device int32_t * pools = (const device int32_t *) a.pools;
    const int32_t *        pin   = q4a_pin(a.seq) + (int64_t) t * 4;
    bool                   have  = false;
    for (int c = s; c < n_chunks; c += ns) {
        const int e0 = c * q4a_attn_chunk;
        const int nc = n_kept - e0 < q4a_attn_chunk ? n_kept - e0 : q4a_attn_chunk;
        for (int jj = tid; jj < 64; jj += NT) {
            int cell = -1;
            if (jj < nc) {
                const int e = e0 + jj;
                if (kp > 0) {
                    cell = e < n_sel * kp ? pools[(int64_t) t * a.ld_pools + e / kp] * kp + e % kp
                                          : rank + 1 - n_tail + (e - n_sel * kp);
                } else {
                    const int32_t * cp = q4a_cell_pos(a.kv, st.slot, e);
                    const bool      masked =
                        cp[0] > pin[0] || (cp[0] == pin[0] && (cp[1] > pin[1] || (cp[1] == pin[1] && cp[2] > pin[2])));
                    cell = masked ? -1 : e;
                }
            }
            cl[jj] = cell;  // a masked or missing entry reads the token's own row (written by q4k_attn_prep), unused
            kr[jj] = (q4m_drow) q4a_k_row(a.kv, st.slot, cell >= 0 ? cell : rank, g);
            vr[jj] = (q4m_drow) q4a_v_row(a.kv, st.slot, cell >= 0 ? cell : rank, g);
        }
        q4_sync(it);
        // x_j = dot(q_h, k_j)*scale for the (entry, head block) tasks of the chunk's entries rounded up to 16, one task
        // per 16-group at a time (the two 16-groups of a sub-group take the same number of tasks: their shuffles run
        // in step); the other entries are -inf
        const int nc16 = (nc + 15) & ~15;
        for (int u = q4_group16(it); u < nc16 * nbd; u += NT / 16) {
            const int      jj  = u % nc16, h0 = (u / nc16) * HD;
            const bool     on  = jj < nc && cl[jj] >= 0;
            const q4m_drow row = kr[jj];
            const int      k   = on ? hd : 0;
            int            qo[HD];
            float          acc[HD];
            Q4_UNROLL
            for (int b = 0; b < HD; ++b) {
                qo[b]  = (h0 + b < grp ? h0 + b : grp - 1) * hd;
                acc[b] = 0.0f;
            }
            for (int sg = l16; sg * lr < k; sg += 16) {
                const int e1 = sg * lr + lr < k ? sg * lr + lr : k;
                for (int ea = sg * lr; ea < e1; ea += KU) {
                    // a short last batch loads element ea again and leaves those steps out
                    const int nk = e1 - ea < KU ? e1 - ea : KU;
                    uint32_t  kb[KU];
                    Q4_UNROLL
                    for (int w = 0; w < KU; ++w) {
                        kb[w] = q4m_kv_load<KT>(row, w < nk ? ea + w : ea);
                    }
                    Q4_UNROLL
                    for (int w = 0; w < KU; ++w) {
                        const float kv = q4m_kv_dec<KT>(kb[w]);
                        const int   ew = w < nk ? ea + w : ea;
                        Q4_UNROLL
                        for (int b = 0; b < HD; ++b) {
                            const float f = q4x_fma(qs[qo[b] + ew], kv, acc[b]);
                            acc[b]        = w < nk ? f : acc[b];
                        }
                    }
                }
            }
            Q4_UNROLL
            for (int b = 0; b < HD; ++b) {
                const float d = q4_sum16(it, acc[b]);
                if (l16 == 0 && h0 + b < grp) {
                    xs[(h0 + b) * 64 + jj] = on ? d * a.scale : ninf;
                }
            }
        }
        for (int i = tid; i < grp * 64; i += NT) {
            if ((i & 63) >= nc16) {
                xs[i] = ninf;
            }
        }
        q4_sync(it);
        for (int h0 = 0; h0 < grp; h0 += NT / 16) {
            const int h = h0 + q4_group16(it);
            float     m = ninf;
            if (h < grp) {
                for (int jj = l16; jj < 64; jj += 16) {
                    m = q4_max(m, xs[h * 64 + jj]);
                }
            }
            m = q4_max16(it, m);
            if (h < grp && l16 == 0) {
                mc[h] = m;
            }
        }
        q4_sync(it);
        if (!(mc[0] > ninf)) {  // every entry of the chunk masked (dense layers only): nothing to fold
            continue;
        }
        for (int i = tid; i < grp * 64; i += NT) {
            xs[i] = cl[i & 63] >= 0 ? q4x_expf(xs[i] - mc[i >> 6]) : 0.0f;
        }
        q4_sync(it);
        for (int h0 = 0; h0 < grp; h0 += NT / 16) {
            const int   h  = h0 + q4_group16(it);
            const float lc = q4m_vsum16_tg(it, xs + (h < grp ? h : 0) * 64, h < grp ? nc : 0);
            if (h < grp && l16 == 0) {
                if (!have) {
                    ms[h] = mc[h];
                    ls[h] = lc;
                } else {
                    const float m2 = q4_max(ms[h], mc[h]);
                    const float fa_ = q4x_expf(ms[h] - m2), fb_ = q4x_expf(mc[h] - m2);
                    ls[h]           = q4x_fma(lc, fb_, ls[h] * fa_);
                    ms[h]           = m2;
                    fa[h]           = fa_;
                    fb[h]           = fb_;
                }
            }
        }
        q4_sync(it);
        // o[h][d] = the chunk's entries in order, fma(e_j, v_j[d], acc), masked entries skipped: (column, head block)
        // tasks
        for (int u = tid; u < hd * nbv; u += NT) {
            const int d = u % hd, h0 = (u / hd) * HV;
            int       xo[HV];
            float     acc[HV];
            Q4_UNROLL
            for (int b = 0; b < HV; ++b) {
                xo[b]  = (h0 + b < grp ? h0 + b : grp - 1) * 64;
                acc[b] = 0.0f;
            }
            for (int j0 = 0; j0 < nc; j0 += VU) {
                uint32_t vb[VU];
                Q4_UNROLL
                for (int w = 0; w < VU; ++w) {
                    vb[w] = q4m_kv_load<KT>(vr[j0 + w], d);
                }
                Q4_UNROLL
                for (int w = 0; w < VU; ++w) {
                    const float v  = q4m_kv_dec<KT>(vb[w]);
                    const bool  ok = j0 + w < nc && cl[j0 + w] >= 0;
                    Q4_UNROLL
                    for (int b = 0; b < HV; ++b) {
                        const float f = q4x_fma(xs[xo[b] + j0 + w], v, acc[b]);
                        acc[b]        = ok ? f : acc[b];
                    }
                }
            }
            Q4_UNROLL
            for (int b = 0; b < HV; ++b) {
                if (h0 + b < grp) {
                    const int i = (h0 + b) * hd + d;
                    os[i]       = have ? q4x_fma(acc[b], fb[h0 + b], os[i] * fa[h0 + b]) : acc[b];
                }
            }
        }
        have = true;
        q4_sync(it);
    }
    device float * part = (device float *) a.part;
    for (int i = tid; i < grp * hd; i += NT) {
        const int h = i / hd, d = i - h * hd;
        part[(((int64_t) y * a.nh + g * grp + h) * q4a_attn_slots + s) * (hd + 2) + d] = os[i];
    }
    for (int h = tid; h < grp; h += NT) {
        device float * pp = part + (((int64_t) y * a.nh + g * grp + h) * q4a_attn_slots + s) * (hd + 2);
        pp[hd]            = ms[h];
        pp[hd + 1]        = ls[h];
    }
}

template <int NT, int HD, int HV, int VU>
inline void q4m_attn_kt(const q4_item & it, unsigned char * lds, const q4a_attn & a) {
    if (a.kv.kv_type == q4a_kv_f16) {
        q4m_attn_body<NT, q4a_kv_f16, HD, HV, VU>(it, lds, a);
    } else if (a.kv.kv_type == q4a_kv_q8_0) {
        q4m_attn_body<NT, q4a_kv_q8_0, HD, HV, VU>(it, lds, a);
    } else {
        q4m_attn_body<NT, q4a_kv_f32, HD, HV, VU>(it, lds, a);
    }
}

Q4M_ENTRY(q4m_attn_prep, q4m_attn_nt, q4a_attn_prep, q4k_attn_prep<q4m_attn_nt>)
Q4M_ENTRY(q4m_attn, q4m_attn_nt, q4a_attn, q4m_attn_kt<q4m_attn_nt, 8, 8, 16>)
Q4M_ENTRY(q4m_attn_canon, q4m_attn_nt, q4a_attn, q4k_attn<q4m_attn_nt>)  // MAYA_Q4M_ATTN=0
Q4M_ENTRY(q4m_attn_merge, q4m_attn_nt, q4a_attn, q4k_attn_merge<q4m_attn_nt>)

Q4M_ENTRY(q4m_qsa_pool, q4m_qsa_pool_nt, q4a_qsa_pool, q4k_qsa_pool<q4m_qsa_pool_nt>)
Q4M_ENTRY(q4m_qsa_tail, q4m_qsa_pool_nt, q4a_qsa_pool, q4k_qsa_tail<q4m_qsa_pool_nt>)
Q4M_ENTRY(q4m_qsa_score, q4m_qsa_score_nt, q4a_qsa_sel, q4k_qsa_score<q4m_qsa_score_nt>)
Q4M_ENTRY(q4m_qsa_topk, q4m_qsa_topk_nt, q4a_qsa_sel, q4k_qsa_topk<q4m_qsa_topk_nt>)
