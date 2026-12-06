// Project Maya - qwen4moe
//
// gpu/q4k_qsa.h - the QSA indexer kernel bodies (docs/qwen4moe/GPU_DESIGN.md 4.8.3, 4.8.5, 4.8.6):
//   q4k_qsa_pool<64>    the pools a step completes: members summed in order, *(1/kp), RMSNorm, *idx_k_norm, RoPE at
//                       the pool's row, the pooled key written in the KV type;
//   q4k_qsa_tail<64>    the step's raw keys into the per-sequence state: every cell's whole-cell row (ka) and the
//                       unfinished pool, in the KV type;
//   q4k_qsa_score<256>  scores of the visible pools of one token: sum over heads of max(q_h . k_p, 0)*wgt;
//   q4k_qsa_topk<512>   the n_top best by (score descending, pool ascending): radix select on the order-preserving
//                       key of the score (11, 11 and 10 bits), the picks written ascending.
// Canonical arithmetic (5.3, 5.4) and exact integer selection: the bits do not depend on the device. The CPU twins
// are tests/qwen4moe/gpu/q4c_attn.h.
//
// Architecture: llama.cpp PR 33626 (MIT): build_qsa_sel (qwen4exp.cpp), ggml_lightning_indexer, ggml_top_k, the
// indexer cache of llama-memory-hybrid-idx.cpp; the reference arithmetic is q4_ref.cpp's attn_layer.

#pragma once

#include "q4k_attn.h"

#include <cstdint>

// ----------------------------------------------------------------------------------------------------------------
// q4k_qsa_pool, q4k_qsa_tail (4.8.3)

template <int NT> Q4_DEV void q4k_qsa_pool(const q4_item & it, unsigned char * lds, const q4a_qsa_pool & a) {
    static_assert(NT % 64 == 0, "q4k_qsa_pool: NT");
    const q4_step & st = *a.seq.step;
    const int       p0 = st.pool0 + it.bx() * (NT / 16);
    if (p0 >= st.n_pools) {
        return;
    }
    const int      g = q4_group16(it), l = q4_lane16(it), n = a.idim, kp = a.kp;
    const int      p  = p0 + g;
    const bool     on = p < st.n_pools;
    const uint32_t kt = a.kv.kv_type;
    float *        acc = reinterpret_cast<float *>(lds) + g * 2 * n;
    float *        mb  = acc + n;
    for (int m = 0; m < kp; ++m) {
        const int c = p * kp + m;
        if (on) {
            if (c < st.n0) {
                const uint8_t * row = q4a_pool_raw_key(a.st, st.slot, c % kp, kt, n);
                for (int i = l; i < n; i += 16) {
                    mb[i] = q4k_kv_get(kt, row, i);
                }
            } else {
                const float * src = a.kraw + (int64_t) (c - st.n0) * a.ldk;
                for (int i = l; i < n; i += 16) {
                    mb[i] = src[i];
                }
            }
        }
        q4_sync(it);
        if (on && c >= st.n0) {
            q4k_kv_round(it, mb, kt, n);
        }
        q4_sync(it);
        if (on) {
            for (int i = l; i < n; i += 16) {
                acc[i] = m == 0 ? mb[i] : acc[i] + mb[i];
            }
        }
        q4_sync(it);
    }
    if (on) {
        const float inv_kp = 1.0f / (float) kp;
        for (int i = l; i < n; i += 16) {
            acc[i] = acc[i] * inv_kp;
        }
    }
    q4_sync(it);
    q4k_norm_rope16(it, acc, n, on, a.eps, a.k_norm,
                    a.n_rot > 0 ? q4a_rope_pool_rows(a.seq) + (int64_t) (p - st.pool0) * a.n_rot : nullptr, a.n_rot);
    if (on) {
        q4k_kv_store(it, acc, q4a_pool_key(a.kv, st.slot, p, kp, n), kt, n);
    }
}

template <int NT> Q4_DEV void q4k_qsa_tail(const q4_item & it, unsigned char * lds, const q4a_qsa_pool & a) {
    const q4_step & st = *a.seq.step;
    const int       c1 = st.n0 + st.T;
    const int       c0 = st.n_pools * a.kp > st.n0 ? st.n_pools * a.kp : st.n0;
    const int       g = q4_group16(it), l = q4_lane16(it), n = a.idim;
    float *         buf = reinterpret_cast<float *>(lds) + g * n;
    // every cell of the step: its whole-cell row (docs/qwen4moe/STATE.md 2, when the backend keeps them), then the
    // cells that completed no pool yet into the unfinished block
    for (int cb = st.n0; cb < c1; cb += NT / 16) {
        const int  c  = cb + g;
        const bool on = c < c1;
        if (on) {
            const float * src = a.kraw + (int64_t) (c - st.n0) * a.ldk;
            for (int i = l; i < n; i += 16) {
                buf[i] = src[i];
            }
        }
        q4_sync(it);
#if defined(Q4_GPU_CUDA)
        const uint64_t rbytes = q4a_kv_row_bytes(a.kv.kv_type, n);
        uint8_t *      dst_ka = (on && a.ka.base != nullptr) ? q4a_state_at(a.ka, st.slot) + (uint64_t) c * rbytes : nullptr;
        uint8_t *      dst_pl = (on && c >= c0) ? q4a_pool_raw_key(a.st, st.slot, c % a.kp, a.kv.kv_type, n) : nullptr;
        if (dst_ka != nullptr) {
            q4k_kv_store(it, buf, dst_ka, a.kv.kv_type, n);
            if (dst_pl != nullptr) {
                for (uint64_t bi = (uint64_t) l; bi < rbytes; bi += 16u) {
                    dst_pl[bi] = dst_ka[bi];
                }
            }
        } else if (dst_pl != nullptr) {
            q4k_kv_store(it, buf, dst_pl, a.kv.kv_type, n);
        }
        q4_sync(it);
#else
        if (on && a.ka.base != nullptr) {
            q4k_kv_store(it, buf, q4a_state_at(a.ka, st.slot) + (uint64_t) c * q4a_kv_row_bytes(a.kv.kv_type, n),
                         a.kv.kv_type, n);
        }
        q4_sync(it);
        if (on && c >= c0) {
            q4k_kv_store(it, buf, q4a_pool_raw_key(a.st, st.slot, c % a.kp, a.kv.kv_type, n), a.kv.kv_type, n);
        }
        q4_sync(it);
#endif
    }
}

// ----------------------------------------------------------------------------------------------------------------
// q4k_qsa_score (4.8.5)

template <int NT> Q4_DEV void q4k_qsa_score(const q4_item & it, unsigned char * lds, const q4a_qsa_sel & a) {
    static_assert(NT % 64 == 0 && NT / 16 * 4 == 64, "q4k_qsa_score: 64 pools per work-group");
    const q4_step & st = *a.seq.step;
    const int       y  = it.by(), t = a.t0 + y;
    if (t >= st.T) {
        return;
    }
    const int pad   = q4a_kpool_pad(st.n_pools);
    const int pbase = it.bx() * 64;
    if (pbase >= pad) {
        return;
    }
    const int      nv = q4a_pools_visible(st.n_pools, st.n0 + t, a.kp);
    const int      ni = a.ih * a.idim;
    const uint32_t kt = a.kv.kv_type;
    float *        qs = reinterpret_cast<float *>(lds);
    for (int i = it.tid(); i < ni; i += NT) {
        qs[i] = a.iq[(int64_t) t * ni + i];
    }
    q4_sync(it);
    float * row = a.score + (int64_t) y * a.ld_score;
    for (int j = 0; j < 4; ++j) {
        if (pbase + j >= nv) {  // no 16-group has a visible pool in this round (the same for the whole group)
            for (int i = it.tid(); i < 16; i += NT) {
                const int p = pbase + i * 4 + j;
                if (p < pad) {
                    row[p] = q4k_ninf();
                }
            }
            continue;
        }
        const int       p   = pbase + q4_group16(it) * 4 + j;
        const bool      vis = p < nv;
        const uint8_t * key = vis ? q4a_pool_key(a.kv, st.slot, p, a.kp, a.idim) : nullptr;
        float           s   = 0.0f;
        for (int h = 0; h < a.ih; ++h) {
            const float d = q4k_kv_dot(it, qs + h * a.idim, key, kt, vis ? a.idim : 0);
            const float w = q4_max(d, 0.0f) * a.wgt;
            s             = s + w;
        }
        if (q4_lane16(it) == 0) {
            if (vis) {
                row[p] = s + 0.0f;
            } else if (p < pad) {
                row[p] = q4k_ninf();
            }
        }
    }
}

#if defined(Q4_GPU_CUDA)
template <int NT> Q4_DEV void q4k_qsa_score_cu(const q4_item & it, unsigned char * lds, const q4a_qsa_sel & a) {
    static_assert(NT == 256, "q4k_qsa_score_cu: NT is 256 (16 pools per work-group)");
    const q4_step & st = *a.seq.step;
    const int       y  = it.by(), t = a.t0 + y;
    if (t >= st.T) {
        return;
    }
    const int pad   = q4a_kpool_pad(st.n_pools);
    const int pbase = it.bx() * 16;
    if (pbase >= pad) {
        return;
    }
    const int      nv = q4a_pools_visible(st.n_pools, st.n0 + t, a.kp);
    const int      ni = a.ih * a.idim;
    const uint32_t kt = a.kv.kv_type;
    float *        qs = reinterpret_cast<float *>(lds);
    for (int i = it.tid(); i < ni; i += NT) {
        qs[i] = a.iq[(int64_t) t * ni + i];
    }
    q4_sync(it);
    float *    row = a.score + (int64_t) y * a.ld_score;
    const int  p   = pbase + q4_group16(it);
    const int  l   = q4_lane16(it);
    const bool vis = p < nv;
    const uint8_t * key = vis ? q4a_pool_key(a.kv, st.slot, p, a.kp, a.idim) : nullptr;
    float           s   = 0.0f;
    if (kt == q4a_kv_q8_0 && a.idim == 128 && a.ih == 4) {
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        if (vis) {
            const uint8_t * bp  = key + (l >> 2) * 34;
            const float     d   = q4_f16_to_f32((uint16_t) (bp[0] | (bp[1] << 8)));
            const int       off = (l & 3) * 8;
            const int       e0  = 8 * l;
            Q4_UNROLL
            for (int k = 0; k < 8; ++k) {
                const float kvv = (float) (int8_t) bp[2 + off + k] * d;
                a0 = q4x_fma(qs[e0 + k], kvv, a0);
                a1 = q4x_fma(qs[128 + e0 + k], kvv, a1);
                a2 = q4x_fma(qs[256 + e0 + k], kvv, a2);
                a3 = q4x_fma(qs[384 + e0 + k], kvv, a3);
            }
        }
        const float d0 = q4_sum16(it, a0);
        const float d1 = q4_sum16(it, a1);
        const float d2 = q4_sum16(it, a2);
        const float d3 = q4_sum16(it, a3);
        s = (q4_max(d0, 0.0f) * a.wgt) + (q4_max(d1, 0.0f) * a.wgt);
        s = s + (q4_max(d2, 0.0f) * a.wgt);
        s = s + (q4_max(d3, 0.0f) * a.wgt);
    } else {
        for (int h = 0; h < a.ih; ++h) {
            const float d = q4k_kv_dot(it, qs + h * a.idim, key, kt, vis ? a.idim : 0);
            const float w = q4_max(d, 0.0f) * a.wgt;
            s             = s + w;
        }
    }
    if (l == 0) {
        if (vis) {
            row[p] = s + 0.0f;
        } else if (p < pad) {
            row[p] = q4k_ninf();
        }
    }
}
#endif

// ----------------------------------------------------------------------------------------------------------------
// q4k_qsa_topk (4.8.6)

// the order-preserving key of a score: a larger score has a larger key (scores are s + 0, never -0)
Q4_DEV uint32_t q4k_score_key(float s) {
    const uint32_t u = q4_as_u32(s);
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

constexpr int q4k_topk_lds = q4a_topk_bins * 4 + (512 + 32) * 4 + 16;  // histogram, scan, the picked bin

template <int NT> Q4_DEV void q4k_qsa_topk(const q4_item & it, unsigned char * lds, const q4a_qsa_sel & a) {
    static_assert(NT == 512, "q4k_qsa_topk: NT = 512 (4 histogram bins per thread)");
    const q4_step & st = *a.seq.step;
    const int       y  = it.bx(), t = a.t0 + y;
    if (t >= st.T) {
        return;
    }
    const int     tid   = it.tid();
    const int     nv    = q4a_pools_visible(st.n_pools, st.n0 + t, a.kp);
    const int     n_top = q4a_qsa_n_top(st.n_pools, a.top_k, a.kp);
    const float * row   = a.score + (int64_t) y * a.ld_score;
    int32_t *     out   = a.pools + (int64_t) t * a.ld_pools;
    if (nv <= n_top) {
        for (int p = tid; p < nv; p += NT) {
            out[p] = p;
        }
        if (tid == 0) {
            a.n_sel[t] = nv;
        }
        return;
    }
    unsigned char * lp   = lds;
    unsigned *      hist = q4_lds_take<unsigned>(lp, q4a_topk_bins);
    int *           scan = q4_lds_take<int>(lp, NT + NT / 16);
    int *           sh   = q4_lds_take<int>(lp, 4);
    constexpr int   per  = q4a_topk_bins / NT;

    uint32_t prefix = 0, pmask = 0;
    int      need = n_top;
    for (int pass = 0; pass < 3; ++pass) {
        const int      shift = pass == 0 ? 21 : pass == 1 ? 10 : 0;
        const uint32_t bmask = pass == 2 ? 0x3ffu : 0x7ffu;
        for (int i = tid; i < q4a_topk_bins; i += NT) {
            hist[i] = 0u;
        }
        q4_sync(it);
        for (int p = tid; p < nv; p += NT) {
            const uint32_t key = q4k_score_key(row[p]);
            if ((key & pmask) == prefix) {
                q4_atomic_add(&hist[(key >> shift) & bmask], 1u);
            }
        }
        q4_sync(it);
        int loc = 0;
        for (int b = 0; b < per; ++b) {
            loc += (int) hist[tid * per + b];
        }
        // suffix sums: the scan over the reversed thread order gives thread i the count of bins >= i*per
        int run = q4k_scan_incl<NT>(it, scan, loc, NT - 1 - tid) - loc;  // the bins above this thread's
        for (int b = per - 1; b >= 0; --b) {
            const int cnt = (int) hist[tid * per + b];
            if (run < need && need <= run + cnt) {
                sh[0] = tid * per + b;
                sh[1] = run;
            }
            run += cnt;
        }
        q4_sync(it);
        need -= sh[1];
        prefix |= (uint32_t) sh[0] << shift;
        pmask |= bmask << shift;
        q4_sync(it);
    }
    // the picks: keys above the k-th, then that key's pools by ascending index up to `need`; each thread takes a
    // contiguous range of pools, so the ranges' prefix counts give the ascending output positions
    const uint32_t kth = prefix;
    const int      rng = (nv + NT - 1) / NT;
    const int      pa = tid * rng < nv ? tid * rng : nv, pb = pa + rng < nv ? pa + rng : nv;
    int            n_eq = 0;
    for (int p = pa; p < pb; ++p) {
        n_eq += q4k_score_key(row[p]) == kth ? 1 : 0;
    }
    const int eq0 = q4k_scan_incl<NT>(it, scan, n_eq) - n_eq;
    int       n_take = 0, eqr = eq0;
    for (int p = pa; p < pb; ++p) {
        const uint32_t key = q4k_score_key(row[p]);
        n_take += key > kth || (key == kth && eqr < need) ? 1 : 0;
        eqr += key == kth ? 1 : 0;
    }
    int w = q4k_scan_incl<NT>(it, scan, n_take) - n_take;
    eqr   = eq0;
    for (int p = pa; p < pb; ++p) {
        const uint32_t key = q4k_score_key(row[p]);
        if (key > kth || (key == kth && eqr < need)) {
            out[w++] = p;
        }
        eqr += key == kth ? 1 : 0;
    }
    if (tid == 0) {
        a.n_sel[t] = n_top;
    }
}

// host: the launchers' shape checks (q4::error); they return the group-local bytes
inline bool q4k_qsa_type_ok(uint32_t kt, int idim) {
    return kt == q4a_kv_f32 || kt == q4a_kv_f16 || (kt == q4a_kv_q8_0 && idim % 32 == 0);
}

inline uint64_t q4k_qsa_pool_check(const q4a_qsa_pool & a, int pools_cap) {
    const uint64_t lds = 4u * 2u * (uint64_t) a.idim * 4u;  // 4 groups of 16 (NT = 64), member and sum rows
    if (!q4k_qsa_type_ok(a.kv.kv_type, a.idim) || a.kp < 1 || a.idim <= 0 || a.n_rot < 0 || a.n_rot > a.idim ||
        a.n_rot % 2 != 0 || lds > Q4_LDS_MAX || pools_cap < 0) {
        throw q4::error("qsa_pool: bad shape (kp " + std::to_string(a.kp) + ", idim " + std::to_string(a.idim) +
                        ", KV type " + std::to_string(a.kv.kv_type) + ")");
    }
    return lds;
}

inline uint64_t q4k_qsa_sel_check(const q4a_qsa_sel & a, int max_pools, int ta) {
    const uint64_t lds = (uint64_t) a.ih * (uint64_t) a.idim * 4u;
    if (!q4k_qsa_type_ok(a.kv.kv_type, a.idim) || a.kp < 1 || a.top_k < a.kp || a.ih <= 0 || a.idim <= 0 ||
        lds > Q4_LDS_MAX || ta < 1 || ta > q4a_attn_ta || max_pools < 0 || a.ld_score < q4a_kpool_pad(max_pools) ||
        a.ld_pools < q4a_qsa_n_top(max_pools, a.top_k, a.kp) || a.seq.T_cap <= 0) {
        throw q4::error("qsa_select: bad shape (ih " + std::to_string(a.ih) + ", idim " + std::to_string(a.idim) +
                        ", kp " + std::to_string(a.kp) + ", top_k " + std::to_string(a.top_k) + ", max_pools " +
                        std::to_string(max_pools) + ")");
    }
    return lds;
}

// the launchers (gpu/q4g_qsa.cu; sycl/q4s_qsa.cpp). q4*_qsa_pool: q4k_qsa_pool on (ceil(pools_cap/4)) when
// pools_cap > 0 (the most pools a step can complete), then q4k_qsa_tail on (1). q4*_qsa_select: per sub-batch
// t0 = 0, ta, ... < T_cap (ta <= 32): q4k_qsa_score on (ceil(kpool_pad(max_pools)/64), n), then q4k_qsa_topk on
// (n); max_pools >= the record's n_pools sizes the score grid; a.t0 is set by the launcher.
#if defined(Q4_GPU_SYCL)
void q4s_qsa_pool(sycl::queue & q, const q4a_qsa_pool & a, int pools_cap);
void q4s_qsa_select(sycl::queue & q, const q4a_qsa_sel & a, int max_pools, int ta = q4a_attn_ta);
void q4s_qsa_check(sycl::queue & q);
#else
void q4g_qsa_pool(q4g_stream_t s, const q4a_qsa_pool & a, int pools_cap);
void q4g_qsa_select(q4g_stream_t s, const q4a_qsa_sel & a, int max_pools, int ta = q4a_attn_ta);
void q4g_qsa_check();
#endif
