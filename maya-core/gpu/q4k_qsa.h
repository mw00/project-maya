// Project Maya - Maya-Core
//
// gpu/q4k_qsa.h - the QSA indexer kernel bodies (docs/maya-core/GPU_DESIGN.md 4.8.3, 4.8.5, 4.8.6):
//   q4k_qsa_pool<64>    the pools a step completes: members summed in order, *(1/kp), RMSNorm, *idx_k_norm, RoPE at
//                       the pool's row, the pooled key written in the KV type;
//   q4k_qsa_tail<64>    the step's raw keys into the per-sequence state: every cell's whole-cell row (ka) and the
//                       unfinished pool, in the KV type;
//   q4k_qsa_score<256>  scores of the visible pools of one token: sum over heads of max(q_h . k_p, 0)*wgt;
//   q4k_qsa_topk<512>   the n_top best by (score descending, pool ascending): radix select on the order-preserving
//                       key of the score (11, 11 and 10 bits), the picks written ascending.
// Canonical arithmetic (5.3, 5.4) and exact integer selection: the bits do not depend on the device. The CPU twins
// are tests/maya-core/gpu/q4c_attn.h.
//
// Architecture: llama.cpp PR 33626 (MIT): build_qsa_sel (qwen4exp.cpp), ggml_lightning_indexer, ggml_top_k, the
// indexer cache of llama-memory-hybrid-idx.cpp; the reference arithmetic is q4_ref.cpp's attn_layer.

#pragma once

#include "q4k_attn.h"

#if defined(Q4_GPU_HIP)
#    include "q4k_amd_mma.h"
typedef uint32_t q4_qsa_v4u __attribute__((ext_vector_type(4)));
typedef float    q4_qsa_f4 __attribute__((ext_vector_type(4)));
#endif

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
    const int       c1      = st.n0 + st.T;
    const int       c0      = st.n_pools * a.kp > st.n0 ? st.n_pools * a.kp : st.n0;
    const int       c_prev1 = c1 - 1;
    const int       c_prev0 = (c_prev1 / a.kp) * a.kp;
    const int       g = q4_group16(it), l = q4_lane16(it), n = a.idim;
    float *         buf = reinterpret_cast<float *>(lds) + g * n;
    // every cell of the step: its whole-cell row (docs/maya-core/STATE.md 2, when the backend keeps them), then the
    // cells that completed no pool yet into the unfinished block
    for (int cb = st.n0 + it.bx() * (NT / 16); cb < c1; cb += it.nbx() * (NT / 16)) {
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
        uint8_t *      dst_sp = (on && a.st.snap_prev != nullptr && st.T >= 2 && c >= c_prev0 && c < c_prev1)
                                    ? (q4a_state_snap_prev(a.st) + (uint64_t) (c - c_prev0) * rbytes)
                                    : nullptr;
        if (dst_ka != nullptr) {
            q4k_kv_store(it, buf, dst_ka, a.kv.kv_type, n);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 600 && __CUDA_ARCH__ < 700
            if (dst_pl != nullptr) {
                q4k_kv_store(it, buf, dst_pl, a.kv.kv_type, n);
            }
            if (dst_sp != nullptr) {
                q4k_kv_store(it, buf, dst_sp, a.kv.kv_type, n);
            }
#else
            if (dst_pl != nullptr) {
                for (uint64_t bi = (uint64_t) l; bi < rbytes; bi += 16u) {
                    dst_pl[bi] = dst_ka[bi];
                }
            }
            if (dst_sp != nullptr) {
                for (uint64_t bi = (uint64_t) l; bi < rbytes; bi += 16u) {
                    dst_sp[bi] = dst_ka[bi];
                }
            }
#endif
        } else {
            if (dst_pl != nullptr) {
                q4k_kv_store(it, buf, dst_pl, a.kv.kv_type, n);
            }
            if (dst_sp != nullptr) {
                q4k_kv_store(it, buf, dst_sp, a.kv.kv_type, n);
            }
        }
        q4_sync(it);
#else
        if (on && a.ka.base != nullptr) {
            q4k_kv_store(it, buf, q4a_state_at(a.ka, st.slot) + (uint64_t) c * q4a_kv_row_bytes(a.kv.kv_type, n),
                         a.kv.kv_type, n);
        }
        if (on && c >= c0) {
            q4k_kv_store(it, buf, q4a_pool_raw_key(a.st, st.slot, c % a.kp, a.kv.kv_type, n), a.kv.kv_type, n);
        }
        if (on && a.st.snap_prev != nullptr && st.T >= 2 && c >= c_prev0 && c < c_prev1) {
            q4k_kv_store(it, buf, q4a_state_snap_prev(a.st) + (uint64_t) (c - c_prev0) * q4a_kv_row_bytes(a.kv.kv_type, n),
                         a.kv.kv_type, n);
        }
        q4_sync(it);
#endif
    }
    // Multi-turn / resumed step: when c_prev0 < st.n0, the leading cells [c_prev0, st.n0) of the unfinished pool at
    // c_prev1 = st.n0 + st.T - 1 were already stored in a.st by an earlier step and are untouched by the loop above.
    if (a.st.snap_prev != nullptr && st.T >= 2 && c_prev0 < st.n0 && it.bx() == 0) {
        const uint64_t rbytes = q4a_kv_row_bytes(a.kv.kv_type, n);
        const int      n_pre  = st.n0 - c_prev0;
        for (int m = g; m < n_pre; m += NT / 16) {
            const uint8_t * src = q4a_pool_raw_key(a.st, st.slot, m, a.kv.kv_type, n);
            uint8_t *       dst = q4a_state_snap_prev(a.st) + (uint64_t) m * rbytes;
            for (uint64_t bi = (uint64_t) l; bi < rbytes; bi += 16u) {
                dst[bi] = src[bi];
            }
        }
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


// ----------------------------------------------------------------------------------------------------------------
// Ampere (sm_80+) Tensor-Core QSA indexer score and fast top-k (prefill fast path, repeatable off)

#define Q4_QSA_TC_BM   32
#define Q4_QSA_TC_BN   64
#define Q4_QSA_TC_KSTR 136  // 128 + 8 halfs: 16-byte aligned and ldmatrix bank-conflict-free

template <bool Q_SPLIT, bool K_Q8>
Q4_HD size_t q4k_qsa_score_tc_lds() {
    const size_t k_halfs = (size_t) Q4_QSA_TC_BN * Q4_QSA_TC_KSTR;
    const size_t q_halfs = (size_t) (Q_SPLIT ? 2 : 1) * Q4_QSA_TC_BM * Q4_QSA_TC_KSTR;
    const size_t h_bytes = (((k_halfs + q_halfs) * sizeof(uint16_t) + 15u) & ~(size_t) 15u);
    const size_t d_floats = K_Q8 ? (size_t) Q4_QSA_TC_BN * 4u : 0u;
    const size_t f_bytes = ((((size_t) Q4_QSA_TC_BM + d_floats) * sizeof(float) + 15u) & ~(size_t) 15u);
    return h_bytes + f_bytes + 64u;
}

Q4_HD size_t q4k_qsa_topk_fast_lds() {
    // 4096 keys (16 KB) + 8 warps * 256 bins (8 KB) + scan (256+16 ints) + sh (4 ints)
    return 4096u * sizeof(uint32_t) + 8u * 256u * sizeof(uint32_t) + (256u + 16u + 4u) * sizeof(int32_t) + 64u;
}

#if (defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700) || defined(Q4_MMA_AMD_WMMA)

Q4_DEV int q4k_qsa_expo(float amax) {
    const uint32_t u  = q4_as_u32(amax);
    const int      be = (int) ((u >> 23) & 0xffu);
    if (be == 0 || be == 255) {
        return 0;
    }
    int e = (be - 127) - 4;
    if (e < -110) {
        e = -110;
    }
    if (e > 110) {
        e = 110;
    }
    return e;
}

Q4_DEV float q4k_qsa_pow2(int e) {
    const uint32_t u = (uint32_t) (e + 127) << 23;
    return q4_as_f32(u);
}

#endif

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700

#if __CUDA_ARCH__ >= 750
Q4_DEV uint32_t q4k_qsa_smem_u32(const void * p) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}

Q4_DEV void q4k_qsa_ldmatrix_x4(uint32_t & r0, uint32_t & r1, uint32_t & r2, uint32_t & r3, const void * smem_ptr) {
    const uint32_t addr = q4k_qsa_smem_u32(smem_ptr);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
                 : "r"(addr));
}

Q4_DEV void q4k_qsa_mma_m16n8k16(float & d0, float & d1, float & d2, float & d3,
                                 uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                 uint32_t b0, uint32_t b1,
                                 float c0, float c1, float c2, float c3) {
#if __CUDA_ARCH__ >= 800
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                 "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
                 : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "f"(c0), "f"(c1), "f"(c2), "f"(c3));
#else
    float t0, t1, t2, t3;
    asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 "
                 "{%0, %1, %2, %3}, {%4, %5}, {%6}, {%7, %8, %9, %10};\n"
                 : "=f"(t0), "=f"(t1), "=f"(t2), "=f"(t3)
                 : "r"(a0), "r"(a1), "r"(b0), "f"(c0), "f"(c1), "f"(c2), "f"(c3));
    asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 "
                 "{%0, %1, %2, %3}, {%4, %5}, {%6}, {%7, %8, %9, %10};\n"
                 : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
                 : "r"(a2), "r"(a3), "r"(b1), "f"(t0), "f"(t1), "f"(t2), "f"(t3));
#endif
}
#elif __CUDA_ARCH__ >= 700 && __CUDA_ARCH__ < 750
Q4_DEV void q4k_qsa_mma_v70_m8n8k4(float & d0, float & d1, float & d2, float & d3,
                                   float & d4, float & d5, float & d6, float & d7,
                                   uint32_t a0, uint32_t a1, uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 "
                 "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, {%0,%1,%2,%3,%4,%5,%6,%7};\n"
                 : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3), "+f"(d4), "+f"(d5), "+f"(d6), "+f"(d7)
                 : "r"(a0), "r"(a1), "r"(b0), "r"(b1));
}
#endif

template <bool FAST_Q8 = false>
Q4_DEV void q4k_qsa_load_k_blk(uint16_t * dst, float * dst_d, const uint8_t * src_row, uint32_t kt, int p_loc,
                               int b) {
    __half * out = reinterpret_cast<__half *>(dst) + b * 32;
    if (!src_row) {
        const uint4 z  = make_uint4(0u, 0u, 0u, 0u);
        uint4 *     d4 = reinterpret_cast<uint4 *>(out);
        d4[0] = z; d4[1] = z; d4[2] = z; d4[3] = z;
        if (dst_d != nullptr) {
            dst_d[b * Q4_QSA_TC_BN + p_loc] = 0.0f;
        }
        return;
    }
    if (kt == q4a_kv_q8_0) {
        if constexpr (FAST_Q8) {
            const uint16_t * bp16 = reinterpret_cast<const uint16_t *>(src_row + b * 34);
            if (dst_d != nullptr) {
                dst_d[b * Q4_QSA_TC_BN + p_loc] = __half2float(__ushort_as_half(bp16[0]));
            }
            __half2 *     o2    = reinterpret_cast<__half2 *>(out);
            const __half2 c1152 = __float2half2_rn(1152.0f);
            Q4_UNROLL
            for (int j = 0; j < 16; ++j) {
                const uint32_t u  = (uint32_t) bp16[1 + j] ^ 0x8080u;
                const uint32_t hb = __byte_perm(u, 0x0064u, 0x4140u);
                o2[j]             = __hsub2(*reinterpret_cast<const __half2 *>(&hb), c1152);
            }
        } else {
            const uint8_t * bp = src_row + b * 34;
            const uint16_t  dh = (uint16_t) (bp[0] | ((uint16_t) bp[1] << 8));
            if (dst_d != nullptr) {
                dst_d[b * Q4_QSA_TC_BN + p_loc] = __half2float(__ushort_as_half(dh));
            }
            const int8_t * q  = reinterpret_cast<const int8_t *>(bp + 2);
            __half2 *      o2 = reinterpret_cast<__half2 *>(out);
            Q4_UNROLL
            for (int j = 0; j < 16; ++j) {
                o2[j] = __floats2half2_rn((float) q[2 * j], (float) q[2 * j + 1]);
            }
        }
    } else if (kt == q4a_kv_f16) {
        const uint4 * s4 = reinterpret_cast<const uint4 *>(src_row + b * 64);
        uint4 *       d4 = reinterpret_cast<uint4 *>(out);
        d4[0] = s4[0]; d4[1] = s4[1]; d4[2] = s4[2]; d4[3] = s4[3];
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

#elif defined(Q4_MMA_AMD_WMMA)

Q4_DEV void q4k_qsa_amd_load_k_blk(uint16_t * dst, float * dst_d, const uint8_t * src_row, uint32_t kt, int p_loc,
                                   int b) {
    uint16_t * out = dst + b * 32;
    if (!src_row) {
        const q4_qsa_v4u z  = {0u, 0u, 0u, 0u};
        q4_qsa_v4u *     d4 = reinterpret_cast<q4_qsa_v4u *>(out);
        d4[0] = z; d4[1] = z; d4[2] = z; d4[3] = z;
        if (dst_d != nullptr) {
            dst_d[b * Q4_QSA_TC_BN + p_loc] = 0.0f;
        }
        return;
    }
    if (kt == q4a_kv_q8_0) {
        const uint16_t * bp16 = reinterpret_cast<const uint16_t *>(src_row + b * 34);
        if (dst_d != nullptr) {
            dst_d[b * Q4_QSA_TC_BN + p_loc] = q4_f16_to_f32(bp16[0]);
        }
        uint32_t * o2 = reinterpret_cast<uint32_t *>(out);
        Q4_UNROLL
        for (int j = 0; j < 16; ++j) {
            const uint16_t p  = bp16[1 + j];
            const int      x0 = (int) (int8_t) (p & 0xffu);
            const int      x1 = (int) (int8_t) (p >> 8);
            o2[j]             = q4p_pack_h2_amd((float) x0, (float) x1);
        }
    } else if (kt == q4a_kv_f16) {
        const q4_qsa_v4u * s4 = reinterpret_cast<const q4_qsa_v4u *>(src_row + b * 64);
        q4_qsa_v4u *       d4 = reinterpret_cast<q4_qsa_v4u *>(out);
        d4[0] = s4[0]; d4[1] = s4[1]; d4[2] = s4[2]; d4[3] = s4[3];
    } else {
        const float * s  = reinterpret_cast<const float *>(src_row + b * 128);
        uint32_t *    o2 = reinterpret_cast<uint32_t *>(out);
        Q4_UNROLL
        for (int j = 0; j < 16; ++j) {
            o2[j] = q4p_pack_h2_amd(s[2 * j], s[2 * j + 1]);
        }
    }
}

#endif  // __CUDA_ARCH__ >= 800 || Q4_MMA_AMD_WMMA

template <int NT, bool Q_SPLIT, bool K_Q8>
Q4_DEV void q4k_qsa_score_tc(const q4_item & it, unsigned char * lds, const q4a_qsa_sel & a) {
    static_assert(NT == 256, "q4k_qsa_score_tc: NT = 256");
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
    const q4_step & st     = *a.seq.step;
    const int       y0     = it.by() * Q4_QSA_TC_BM;
    const int       t0     = a.t0 + y0;
    const int       t_last = q4_min(st.T, t0 + Q4_QSA_TC_BM) - 1;
    if (t0 >= st.T || t_last < t0) {
        return;
    }
    const int pad   = q4a_kpool_pad(st.n_pools);
    const int pbase = it.bx() * Q4_QSA_TC_BN;
    if (pbase >= pad) {
        return;
    }
    const int nv_max = q4a_pools_visible(st.n_pools, st.n0 + t_last, a.kp);
    const int n_top  = q4a_qsa_n_top(st.n_pools, a.top_k, a.kp);
    if (nv_max <= n_top || pbase >= nv_max) {
        return;
    }

    const int      tid  = it.tid();
    const int      warp = tid >> 5;
    const int      lane = tid & 31;
    const int      idim = a.idim;
    if (idim < 32 || idim > 128 || (idim & 31) != 0) {
        return;
    }
    const uint32_t kt   = a.kv.kv_type;

    unsigned char * lp     = lds;
    uint16_t *      smK    = q4_lds_take<uint16_t>(lp, (size_t) Q4_QSA_TC_BN * Q4_QSA_TC_KSTR);
    uint16_t *      smQ_hi = q4_lds_take<uint16_t>(lp, (size_t) Q4_QSA_TC_BM * Q4_QSA_TC_KSTR);
    uint16_t *      smQ_lo = Q_SPLIT ? q4_lds_take<uint16_t>(lp, (size_t) Q4_QSA_TC_BM * Q4_QSA_TC_KSTR) : nullptr;
    float *         q_inv  = q4_lds_take<float>(lp, Q4_QSA_TC_BM);
    float *         smKd   = K_Q8 ? q4_lds_take<float>(lp, (size_t) Q4_QSA_TC_BN * 4u) : nullptr;

    // Stage K[64][idim] once for all ih heads
    const int n_kblks = idim / 32;
    for (int e = tid; e < Q4_QSA_TC_BN * n_kblks; e += NT) {
        const int       p_loc   = e / n_kblks;
        const int       b       = e - p_loc * n_kblks;
        const int       p       = pbase + p_loc;
        const uint8_t * src_row = p < nv_max ? q4a_pool_key(a.kv, st.slot, p, a.kp, idim) : nullptr;
        q4k_qsa_load_k_blk<false>(smK + (size_t) p_loc * Q4_QSA_TC_KSTR, smKd, src_row, kt, p_loc, b);
    }

    const int w_m = warp >> 2;  // 0..1 -> 16 tokens
    const int w_n = warp & 3;   // 0..3 -> 16 pools
    const int y_m = w_m * 16;
    const int p_n = w_n * 16;

    float s_acc[2][4];
    Q4_UNROLL
    for (int nt = 0; nt < 2; ++nt) {
        Q4_UNROLL
        for (int i = 0; i < 4; ++i) {
            s_acc[nt][i] = 0.0f;
        }
    }

    // Wait for smK before first h (also syncs inside h loop)
    for (int h = 0; h < a.ih; ++h) {
        // Load Q_h[32][idim]: 8 threads per token (seg = 0..7 -> 16 elements each when idim=128)
        {
            const int r   = tid >> 3;
            const int seg = tid & 7;
            const int t   = t0 + r;
            float     qv[16];
            float     amax = 0.0f;
            if (t < st.T && seg * 16 < idim) {
                const float4 * s4 = reinterpret_cast<const float4 *>(
                    a.iq + ((int64_t) t * a.ih + h) * idim + seg * 16);
                Q4_UNROLL
                for (int j = 0; j < 4; ++j) {
                    const float4 v  = s4[j];
                    qv[4 * j + 0]   = v.x;
                    qv[4 * j + 1]   = v.y;
                    qv[4 * j + 2]   = v.z;
                    qv[4 * j + 3]   = v.w;
                    amax = fmaxf(amax, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
                }
            } else {
                Q4_UNROLL
                for (int j = 0; j < 16; ++j) {
                    qv[j] = 0.0f;
                }
            }
            amax = fmaxf(amax, q4_shfl_xor(it, amax, 1));
            amax = fmaxf(amax, q4_shfl_xor(it, amax, 2));
            amax = fmaxf(amax, q4_shfl_xor(it, amax, 4));
            const int   e     = q4k_qsa_expo(amax);
            const float scale = q4k_qsa_pow2(-e);
            if (seg == 0) {
                q_inv[r] = q4k_qsa_pow2(e);
            }
            if (seg * 16 < idim) {
                __half2 * oh2 = reinterpret_cast<__half2 *>(smQ_hi + (size_t) r * Q4_QSA_TC_KSTR + seg * 16);
                __half2 * ol2 = Q_SPLIT ? reinterpret_cast<__half2 *>(smQ_lo + (size_t) r * Q4_QSA_TC_KSTR + seg * 16)
                                        : nullptr;
                Q4_UNROLL
                for (int j = 0; j < 8; ++j) {
                    const float  v0 = qv[2 * j] * scale;
                    const float  v1 = qv[2 * j + 1] * scale;
                    const __half h0 = __float2half_rn(v0);
                    const __half h1 = __float2half_rn(v1);
                    oh2[j]          = __halves2half2(h0, h1);
                    if constexpr (Q_SPLIT) {
                        ol2[j] = __floats2half2_rn((v0 - __half2float(h0)) * 2048.0f,
                                                   (v1 - __half2float(h1)) * 2048.0f);
                    }
                }
            }
        }
        q4_sync(it);

        const int row_a = y_m + (lane & 15);
        const int col_a = (lane >> 4) * 8;
        const int row_b = p_n + ((lane >> 4) * 8) + (lane & 7);
        const int col_b = ((lane >> 3) & 1) * 8;

        float d_tot[2][4];
        Q4_UNROLL
        for (int nt = 0; nt < 2; ++nt) {
            Q4_UNROLL
            for (int i = 0; i < 4; ++i) {
                d_tot[nt][i] = 0.0f;
            }
        }

        if constexpr (K_Q8) {
            for (int b = 0; b < n_kblks; ++b) {
                float b_hi[2][4], b_lo[2][4];
                Q4_UNROLL
                for (int nt = 0; nt < 2; ++nt) {
                    Q4_UNROLL
                    for (int i = 0; i < 4; ++i) {
                        b_hi[nt][i] = 0.0f;
                        b_lo[nt][i] = 0.0f;
                    }
                }
                Q4_UNROLL
                for (int sub = 0; sub < 2; ++sub) {
                    const int ks = b * 32 + sub * 16;
                    uint32_t  ah0, ah1, ah2, ah3, b0, b1, b2, b3;
                    q4k_qsa_ldmatrix_x4(ah0, ah1, ah2, ah3, smQ_hi + (size_t) row_a * Q4_QSA_TC_KSTR + ks + col_a);
                    q4k_qsa_ldmatrix_x4(b0, b1, b2, b3, smK + (size_t) row_b * Q4_QSA_TC_KSTR + ks + col_b);
                    q4k_qsa_mma_m16n8k16(b_hi[0][0], b_hi[0][1], b_hi[0][2], b_hi[0][3], ah0, ah1, ah2, ah3, b0, b1,
                                         b_hi[0][0], b_hi[0][1], b_hi[0][2], b_hi[0][3]);
                    q4k_qsa_mma_m16n8k16(b_hi[1][0], b_hi[1][1], b_hi[1][2], b_hi[1][3], ah0, ah1, ah2, ah3, b2, b3,
                                         b_hi[1][0], b_hi[1][1], b_hi[1][2], b_hi[1][3]);
                    if constexpr (Q_SPLIT) {
                        uint32_t al0, al1, al2, al3;
                        q4k_qsa_ldmatrix_x4(al0, al1, al2, al3,
                                            smQ_lo + (size_t) row_a * Q4_QSA_TC_KSTR + ks + col_a);
                        q4k_qsa_mma_m16n8k16(b_lo[0][0], b_lo[0][1], b_lo[0][2], b_lo[0][3], al0, al1, al2, al3, b0,
                                             b1, b_lo[0][0], b_lo[0][1], b_lo[0][2], b_lo[0][3]);
                        q4k_qsa_mma_m16n8k16(b_lo[1][0], b_lo[1][1], b_lo[1][2], b_lo[1][3], al0, al1, al2, al3, b2,
                                             b3, b_lo[1][0], b_lo[1][1], b_lo[1][2], b_lo[1][3]);
                    }
                }
                const int b_off = b * Q4_QSA_TC_BN + p_n;
                Q4_UNROLL
                for (int nt = 0; nt < 2; ++nt) {
                    const int   c_loc = b_off + nt * 8 + (lane & 3) * 2;
                    const float dk0   = smKd[c_loc];
                    const float dk1   = smKd[c_loc + 1];
                    float       d0 = b_hi[nt][0], d1 = b_hi[nt][1], d2 = b_hi[nt][2], d3 = b_hi[nt][3];
                    if constexpr (Q_SPLIT) {
                        d0 = d0 + b_lo[nt][0] * (1.0f / 2048.0f);
                        d1 = d1 + b_lo[nt][1] * (1.0f / 2048.0f);
                        d2 = d2 + b_lo[nt][2] * (1.0f / 2048.0f);
                        d3 = d3 + b_lo[nt][3] * (1.0f / 2048.0f);
                    }
                    d_tot[nt][0] = d_tot[nt][0] + d0 * dk0;
                    d_tot[nt][1] = d_tot[nt][1] + d1 * dk1;
                    d_tot[nt][2] = d_tot[nt][2] + d2 * dk0;
                    d_tot[nt][3] = d_tot[nt][3] + d3 * dk1;
                }
            }
        } else {
            float d_hi[2][4], d_lo[2][4];
            Q4_UNROLL
            for (int nt = 0; nt < 2; ++nt) {
                Q4_UNROLL
                for (int i = 0; i < 4; ++i) {
                    d_hi[nt][i] = 0.0f;
                    d_lo[nt][i] = 0.0f;
                }
            }
            for (int ks = 0; ks < idim; ks += 16) {
                uint32_t ah0, ah1, ah2, ah3, b0, b1, b2, b3;
                q4k_qsa_ldmatrix_x4(ah0, ah1, ah2, ah3, smQ_hi + (size_t) row_a * Q4_QSA_TC_KSTR + ks + col_a);
                q4k_qsa_ldmatrix_x4(b0, b1, b2, b3, smK + (size_t) row_b * Q4_QSA_TC_KSTR + ks + col_b);
                q4k_qsa_mma_m16n8k16(d_hi[0][0], d_hi[0][1], d_hi[0][2], d_hi[0][3], ah0, ah1, ah2, ah3, b0, b1,
                                     d_hi[0][0], d_hi[0][1], d_hi[0][2], d_hi[0][3]);
                q4k_qsa_mma_m16n8k16(d_hi[1][0], d_hi[1][1], d_hi[1][2], d_hi[1][3], ah0, ah1, ah2, ah3, b2, b3,
                                     d_hi[1][0], d_hi[1][1], d_hi[1][2], d_hi[1][3]);
                if constexpr (Q_SPLIT) {
                    uint32_t al0, al1, al2, al3;
                    q4k_qsa_ldmatrix_x4(al0, al1, al2, al3, smQ_lo + (size_t) row_a * Q4_QSA_TC_KSTR + ks + col_a);
                    q4k_qsa_mma_m16n8k16(d_lo[0][0], d_lo[0][1], d_lo[0][2], d_lo[0][3], al0, al1, al2, al3, b0, b1,
                                         d_lo[0][0], d_lo[0][1], d_lo[0][2], d_lo[0][3]);
                    q4k_qsa_mma_m16n8k16(d_lo[1][0], d_lo[1][1], d_lo[1][2], d_lo[1][3], al0, al1, al2, al3, b2, b3,
                                         d_lo[1][0], d_lo[1][1], d_lo[1][2], d_lo[1][3]);
                }
            }
            Q4_UNROLL
            for (int nt = 0; nt < 2; ++nt) {
                Q4_UNROLL
                for (int i = 0; i < 4; ++i) {
                    d_tot[nt][i] = d_hi[nt][i];
                    if constexpr (Q_SPLIT) {
                        d_tot[nt][i] = d_tot[nt][i] + d_lo[nt][i] * (1.0f / 2048.0f);
                    }
                }
            }
        }

        const float inv0 = q_inv[y_m + (lane >> 2)];
        const float inv1 = q_inv[y_m + (lane >> 2) + 8];
        Q4_UNROLL
        for (int nt = 0; nt < 2; ++nt) {
            s_acc[nt][0] = s_acc[nt][0] + q4_max(d_tot[nt][0] * inv0, 0.0f) * a.wgt;
            s_acc[nt][1] = s_acc[nt][1] + q4_max(d_tot[nt][1] * inv0, 0.0f) * a.wgt;
            s_acc[nt][2] = s_acc[nt][2] + q4_max(d_tot[nt][2] * inv1, 0.0f) * a.wgt;
            s_acc[nt][3] = s_acc[nt][3] + q4_max(d_tot[nt][3] * inv1, 0.0f) * a.wgt;
        }
        q4_sync(it);
    }

    const int r0   = y_m + (lane >> 2);
    const int r1   = r0 + 8;
    const int t_r0 = t0 + r0;
    const int t_r1 = t0 + r1;
    const int nv0  = t_r0 < st.T ? q4a_pools_visible(st.n_pools, st.n0 + t_r0, a.kp) : 0;
    const int nv1  = t_r1 < st.T ? q4a_pools_visible(st.n_pools, st.n0 + t_r1, a.kp) : 0;
    float *   row0 = a.score + (int64_t) (y0 + r0) * a.ld_score;
    float *   row1 = a.score + (int64_t) (y0 + r1) * a.ld_score;
    Q4_UNROLL
    for (int nt = 0; nt < 2; ++nt) {
        const int c0 = pbase + p_n + nt * 8 + (lane & 3) * 2;
        if (c0 < nv0) {
            row0[c0] = s_acc[nt][0] + 0.0f;
        }
        if (c0 + 1 < nv0) {
            row0[c0 + 1] = s_acc[nt][1] + 0.0f;
        }
        if (c0 < nv1) {
            row1[c0] = s_acc[nt][2] + 0.0f;
        }
        if (c0 + 1 < nv1) {
            row1[c0 + 1] = s_acc[nt][3] + 0.0f;
        }
    }
#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700 && __CUDA_ARCH__ < 750
    const q4_step & st     = *a.seq.step;
    const int       y0     = it.by() * Q4_QSA_TC_BM;
    const int       t0     = a.t0 + y0;
    const int       t_last = q4_min(st.T, t0 + Q4_QSA_TC_BM) - 1;
    if (t0 >= st.T || t_last < t0) {
        return;
    }
    const int pad   = q4a_kpool_pad(st.n_pools);
    const int pbase = it.bx() * Q4_QSA_TC_BN;
    if (pbase >= pad) {
        return;
    }
    const int nv_max = q4a_pools_visible(st.n_pools, st.n0 + t_last, a.kp);
    const int n_top  = q4a_qsa_n_top(st.n_pools, a.top_k, a.kp);
    if (nv_max <= n_top || pbase >= nv_max) {
        return;
    }

    const int      tid  = it.tid();
    const int      warp = tid >> 5;
    const int      lane = tid & 31;
    const int      idim = a.idim;
    if (idim < 32 || idim > 128 || (idim & 31) != 0) {
        return;
    }
    const uint32_t kt   = a.kv.kv_type;

    unsigned char * lp     = lds;
    uint16_t *      smK    = q4_lds_take<uint16_t>(lp, (size_t) Q4_QSA_TC_BN * Q4_QSA_TC_KSTR);
    uint16_t *      smQ_hi = q4_lds_take<uint16_t>(lp, (size_t) Q4_QSA_TC_BM * Q4_QSA_TC_KSTR);
    uint16_t *      smQ_lo = Q_SPLIT ? q4_lds_take<uint16_t>(lp, (size_t) Q4_QSA_TC_BM * Q4_QSA_TC_KSTR) : nullptr;
    float *         q_inv  = q4_lds_take<float>(lp, Q4_QSA_TC_BM);
    float *         smKd   = K_Q8 ? q4_lds_take<float>(lp, (size_t) Q4_QSA_TC_BN * 4u) : nullptr;

    const int n_kblks = idim / 32;
    for (int e = tid; e < Q4_QSA_TC_BN * n_kblks; e += NT) {
        const int       p_loc   = e / n_kblks;
        const int       b       = e - p_loc * n_kblks;
        const int       p       = pbase + p_loc;
        const uint8_t * src_row = p < nv_max ? q4a_pool_key(a.kv, st.slot, p, a.kp, idim) : nullptr;
        q4k_qsa_load_k_blk<true>(smK + (size_t) p_loc * Q4_QSA_TC_KSTR, smKd, src_row, kt, p_loc, b);
    }

    const int w_m       = warp >> 2;
    const int w_n       = warp & 3;
    const int y_m       = w_m * 16;
    const int p_n       = w_n * 16;
    const int a_row_off = (lane & 3) + ((lane & 16) ? 4 : 0) + ((lane & 4) ? 8 : 0);
    const int b_row_off = (lane & 3) + ((lane & 16) ? 4 : 0) + ((lane & 8) ? 8 : 0);
    const int d_r       = (lane & 1) + ((lane & 16) ? 4 : 0) + ((lane & 4) ? 8 : 0);
    const int d_c       = ((lane & 2) ? 2 : 0) + ((lane & 8) ? 8 : 0);

    float s_acc[8];
    Q4_UNROLL
    for (int i = 0; i < 8; ++i) {
        s_acc[i] = 0.0f;
    }

    for (int h = 0; h < a.ih; ++h) {
        {
            const int r   = tid >> 3;
            const int seg = tid & 7;
            const int t   = t0 + r;
            float     qv[16];
            float     amax = 0.0f;
            if (t < st.T && seg * 16 < idim) {
                const float4 * s4 = reinterpret_cast<const float4 *>(
                    a.iq + ((int64_t) t * a.ih + h) * idim + seg * 16);
                Q4_UNROLL
                for (int j = 0; j < 4; ++j) {
                    const float4 v = s4[j];
                    qv[4 * j + 0]  = v.x;
                    qv[4 * j + 1]  = v.y;
                    qv[4 * j + 2]  = v.z;
                    qv[4 * j + 3]  = v.w;
                    amax = fmaxf(amax, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
                }
            } else {
                Q4_UNROLL
                for (int j = 0; j < 16; ++j) {
                    qv[j] = 0.0f;
                }
            }
            amax = fmaxf(amax, q4_shfl_xor(it, amax, 1));
            amax = fmaxf(amax, q4_shfl_xor(it, amax, 2));
            amax = fmaxf(amax, q4_shfl_xor(it, amax, 4));
            const int   e     = q4k_qsa_expo(amax);
            const float scale = q4k_qsa_pow2(-e);
            if (seg == 0) {
                q_inv[r] = q4k_qsa_pow2(e);
            }
            if (seg * 16 < idim) {
                __half2 * oh2 = reinterpret_cast<__half2 *>(smQ_hi + (size_t) r * Q4_QSA_TC_KSTR + seg * 16);
                __half2 * ol2 = Q_SPLIT ? reinterpret_cast<__half2 *>(smQ_lo + (size_t) r * Q4_QSA_TC_KSTR + seg * 16)
                                        : nullptr;
                Q4_UNROLL
                for (int j = 0; j < 8; ++j) {
                    const float  v0 = qv[2 * j] * scale;
                    const float  v1 = qv[2 * j + 1] * scale;
                    const __half h0 = __float2half_rn(v0);
                    const __half h1 = __float2half_rn(v1);
                    oh2[j]          = __halves2half2(h0, h1);
                    if constexpr (Q_SPLIT) {
                        ol2[j] = __floats2half2_rn((v0 - __half2float(h0)) * 2048.0f,
                                                   (v1 - __half2float(h1)) * 2048.0f);
                    }
                }
            }
        }
        q4_sync(it);

        float d_tot[8];
        Q4_UNROLL
        for (int i = 0; i < 8; ++i) {
            d_tot[i] = 0.0f;
        }
        const uint16_t * qa_hi = smQ_hi + (size_t) (y_m + a_row_off) * Q4_QSA_TC_KSTR;
        const uint16_t * qa_lo = Q_SPLIT ? (smQ_lo + (size_t) (y_m + a_row_off) * Q4_QSA_TC_KSTR) : nullptr;
        const uint16_t * kb    = smK + (size_t) (p_n + b_row_off) * Q4_QSA_TC_KSTR;

        if constexpr (K_Q8) {
            for (int b = 0; b < n_kblks; ++b) {
                float b_hi[8], b_lo[8];
                Q4_UNROLL
                for (int i = 0; i < 8; ++i) {
                    b_hi[i] = 0.0f;
                    b_lo[i] = 0.0f;
                }
                Q4_UNROLL
                for (int ks = b * 32; ks < (b + 1) * 32; ks += 8) {
                    const uint4 ah = *reinterpret_cast<const uint4 *>(qa_hi + ks);
                    const uint4 bk = *reinterpret_cast<const uint4 *>(kb + ks);
                    q4k_qsa_mma_v70_m8n8k4(b_hi[0], b_hi[1], b_hi[2], b_hi[3], b_hi[4], b_hi[5], b_hi[6], b_hi[7],
                                           ah.x, ah.y, bk.x, bk.y);
                    q4k_qsa_mma_v70_m8n8k4(b_hi[0], b_hi[1], b_hi[2], b_hi[3], b_hi[4], b_hi[5], b_hi[6], b_hi[7],
                                           ah.z, ah.w, bk.z, bk.w);
                    if constexpr (Q_SPLIT) {
                        const uint4 al = *reinterpret_cast<const uint4 *>(qa_lo + ks);
                        q4k_qsa_mma_v70_m8n8k4(b_lo[0], b_lo[1], b_lo[2], b_lo[3], b_lo[4], b_lo[5], b_lo[6], b_lo[7],
                                               al.x, al.y, bk.x, bk.y);
                        q4k_qsa_mma_v70_m8n8k4(b_lo[0], b_lo[1], b_lo[2], b_lo[3], b_lo[4], b_lo[5], b_lo[6], b_lo[7],
                                               al.z, al.w, bk.z, bk.w);
                    }
                }
                const int   b_off = b * Q4_QSA_TC_BN + p_n + d_c;
                const float dk0   = smKd[b_off + 0];
                const float dk1   = smKd[b_off + 1];
                const float dk4   = smKd[b_off + 4];
                const float dk5   = smKd[b_off + 5];
                if constexpr (Q_SPLIT) {
                    Q4_UNROLL
                    for (int i = 0; i < 8; ++i) {
                        b_hi[i] = b_hi[i] + b_lo[i] * (1.0f / 2048.0f);
                    }
                }
                d_tot[0] = d_tot[0] + b_hi[0] * dk0;
                d_tot[1] = d_tot[1] + b_hi[1] * dk1;
                d_tot[2] = d_tot[2] + b_hi[2] * dk0;
                d_tot[3] = d_tot[3] + b_hi[3] * dk1;
                d_tot[4] = d_tot[4] + b_hi[4] * dk4;
                d_tot[5] = d_tot[5] + b_hi[5] * dk5;
                d_tot[6] = d_tot[6] + b_hi[6] * dk4;
                d_tot[7] = d_tot[7] + b_hi[7] * dk5;
            }
        } else {
            float d_lo[8];
            Q4_UNROLL
            for (int i = 0; i < 8; ++i) {
                d_lo[i] = 0.0f;
            }
            for (int ks = 0; ks < idim; ks += 8) {
                const uint4 ah = *reinterpret_cast<const uint4 *>(qa_hi + ks);
                const uint4 bk = *reinterpret_cast<const uint4 *>(kb + ks);
                q4k_qsa_mma_v70_m8n8k4(d_tot[0], d_tot[1], d_tot[2], d_tot[3], d_tot[4], d_tot[5], d_tot[6], d_tot[7],
                                       ah.x, ah.y, bk.x, bk.y);
                q4k_qsa_mma_v70_m8n8k4(d_tot[0], d_tot[1], d_tot[2], d_tot[3], d_tot[4], d_tot[5], d_tot[6], d_tot[7],
                                       ah.z, ah.w, bk.z, bk.w);
                if constexpr (Q_SPLIT) {
                    const uint4 al = *reinterpret_cast<const uint4 *>(qa_lo + ks);
                    q4k_qsa_mma_v70_m8n8k4(d_lo[0], d_lo[1], d_lo[2], d_lo[3], d_lo[4], d_lo[5], d_lo[6], d_lo[7],
                                           al.x, al.y, bk.x, bk.y);
                    q4k_qsa_mma_v70_m8n8k4(d_lo[0], d_lo[1], d_lo[2], d_lo[3], d_lo[4], d_lo[5], d_lo[6], d_lo[7],
                                           al.z, al.w, bk.z, bk.w);
                }
            }
            if constexpr (Q_SPLIT) {
                Q4_UNROLL
                for (int i = 0; i < 8; ++i) {
                    d_tot[i] = d_tot[i] + d_lo[i] * (1.0f / 2048.0f);
                }
            }
        }

        const float inv0 = q_inv[y_m + d_r];
        const float inv2 = q_inv[y_m + d_r + 2];
        s_acc[0]         = s_acc[0] + q4_max(d_tot[0] * inv0, 0.0f) * a.wgt;
        s_acc[1]         = s_acc[1] + q4_max(d_tot[1] * inv0, 0.0f) * a.wgt;
        s_acc[2]         = s_acc[2] + q4_max(d_tot[2] * inv2, 0.0f) * a.wgt;
        s_acc[3]         = s_acc[3] + q4_max(d_tot[3] * inv2, 0.0f) * a.wgt;
        s_acc[4]         = s_acc[4] + q4_max(d_tot[4] * inv0, 0.0f) * a.wgt;
        s_acc[5]         = s_acc[5] + q4_max(d_tot[5] * inv0, 0.0f) * a.wgt;
        s_acc[6]         = s_acc[6] + q4_max(d_tot[6] * inv2, 0.0f) * a.wgt;
        s_acc[7]         = s_acc[7] + q4_max(d_tot[7] * inv2, 0.0f) * a.wgt;
        q4_sync(it);
    }

    const int r0   = y_m + d_r;
    const int r2   = r0 + 2;
    const int t_r0 = t0 + r0;
    const int t_r2 = t0 + r2;
    const int nv0  = t_r0 < st.T ? q4a_pools_visible(st.n_pools, st.n0 + t_r0, a.kp) : 0;
    const int nv2  = t_r2 < st.T ? q4a_pools_visible(st.n_pools, st.n0 + t_r2, a.kp) : 0;
    float *   row0 = a.score + (int64_t) (y0 + r0) * a.ld_score;
    float *   row2 = a.score + (int64_t) (y0 + r2) * a.ld_score;
    const int c0   = pbase + p_n + d_c;
    if (c0 + 0 < nv0) { row0[c0 + 0] = s_acc[0] + 0.0f; }
    if (c0 + 1 < nv0) { row0[c0 + 1] = s_acc[1] + 0.0f; }
    if (c0 + 4 < nv0) { row0[c0 + 4] = s_acc[4] + 0.0f; }
    if (c0 + 5 < nv0) { row0[c0 + 5] = s_acc[5] + 0.0f; }
    if (c0 + 0 < nv2) { row2[c0 + 0] = s_acc[2] + 0.0f; }
    if (c0 + 1 < nv2) { row2[c0 + 1] = s_acc[3] + 0.0f; }
    if (c0 + 4 < nv2) { row2[c0 + 4] = s_acc[6] + 0.0f; }
    if (c0 + 5 < nv2) { row2[c0 + 5] = s_acc[7] + 0.0f; }
#elif defined(Q4_MMA_AMD_WMMA)
    const q4_step & st     = *a.seq.step;
    const int       y0     = it.by() * Q4_QSA_TC_BM;
    const int       t0     = a.t0 + y0;
    const int       t_last = q4_min(st.T, t0 + Q4_QSA_TC_BM) - 1;
    if (t0 >= st.T || t_last < t0) {
        return;
    }
    const int pad   = q4a_kpool_pad(st.n_pools);
    const int pbase = it.bx() * Q4_QSA_TC_BN;
    if (pbase >= pad) {
        return;
    }
    const int nv_max = q4a_pools_visible(st.n_pools, st.n0 + t_last, a.kp);
    const int n_top  = q4a_qsa_n_top(st.n_pools, a.top_k, a.kp);
    if (nv_max <= n_top || pbase >= nv_max) {
        return;
    }

    const int      tid  = it.tid();
    const int      warp = tid >> 5;
    const int      lane = tid & 31;
    const int      row  = lane & 15;
    const int      hi   = lane >> 4;
    const int      idim = a.idim;
    if (idim < 32 || idim > 128 || (idim & 31) != 0) {
        return;
    }
    const uint32_t kt   = a.kv.kv_type;

    unsigned char * lp     = lds;
    uint16_t *      smK    = q4_lds_take<uint16_t>(lp, (size_t) Q4_QSA_TC_BN * Q4_QSA_TC_KSTR);
    uint16_t *      smQ_hi = q4_lds_take<uint16_t>(lp, (size_t) Q4_QSA_TC_BM * Q4_QSA_TC_KSTR);
    uint16_t *      smQ_lo = Q_SPLIT ? q4_lds_take<uint16_t>(lp, (size_t) Q4_QSA_TC_BM * Q4_QSA_TC_KSTR) : nullptr;
    float *         q_inv  = q4_lds_take<float>(lp, Q4_QSA_TC_BM);
    float *         smKd   = K_Q8 ? q4_lds_take<float>(lp, (size_t) Q4_QSA_TC_BN * 4u) : nullptr;

    // Stage K[64][idim] once for all ih heads
    const int n_kblks = idim / 32;
    for (int e = tid; e < Q4_QSA_TC_BN * n_kblks; e += NT) {
        const int       p_loc   = e / n_kblks;
        const int       b       = e - p_loc * n_kblks;
        const int       p       = pbase + p_loc;
        const uint8_t * src_row = p < nv_max ? q4a_pool_key(a.kv, st.slot, p, a.kp, idim) : nullptr;
        q4k_qsa_amd_load_k_blk(smK + (size_t) p_loc * Q4_QSA_TC_KSTR, smKd, src_row, kt, p_loc, b);
    }

    const int  w_m   = warp >> 2;  // 0..1 -> 16 tokens
    const int  w_n   = warp & 3;   // 0..3 -> 16 pools
    const int  y_m   = w_m * 16;
    const int  p_n   = w_n * 16;
    q4_wmma_f8 s_acc = q4_wmma_f8{};

    for (int h = 0; h < a.ih; ++h) {
        // Load Q_h[32][idim]: 8 threads per token (seg = 0..7 -> 16 elements each when idim=128)
        {
            const int r    = tid >> 3;
            const int seg  = tid & 7;
            const int t    = t0 + r;
            float     qv[16];
            float     amax = 0.0f;
            if (t < st.T && seg * 16 < idim) {
                const q4_qsa_f4 * s4 = reinterpret_cast<const q4_qsa_f4 *>(
                    a.iq + ((int64_t) t * a.ih + h) * idim + seg * 16);
                Q4_UNROLL
                for (int j = 0; j < 4; ++j) {
                    const q4_qsa_f4 v = s4[j];
                    qv[4 * j + 0]     = v[0];
                    qv[4 * j + 1]     = v[1];
                    qv[4 * j + 2]     = v[2];
                    qv[4 * j + 3]     = v[3];
                    amax = q4_max(amax, q4_max(q4_max(q4_fabsf(v[0]), q4_fabsf(v[1])),
                                               q4_max(q4_fabsf(v[2]), q4_fabsf(v[3]))));
                }
            } else {
                Q4_UNROLL
                for (int j = 0; j < 16; ++j) {
                    qv[j] = 0.0f;
                }
            }
            amax              = q4_max(amax, q4_shfl_xor(it, amax, 1));
            amax              = q4_max(amax, q4_shfl_xor(it, amax, 2));
            amax              = q4_max(amax, q4_shfl_xor(it, amax, 4));
            const int   e     = q4k_qsa_expo(amax);
            const float scale = q4k_qsa_pow2(-e);
            if (seg == 0) {
                q_inv[r] = q4k_qsa_pow2(e);
            }
            if (seg * 16 < idim) {
                uint32_t * oh2 = reinterpret_cast<uint32_t *>(smQ_hi + (size_t) r * Q4_QSA_TC_KSTR + seg * 16);
                uint32_t * ol2 = Q_SPLIT ? reinterpret_cast<uint32_t *>(smQ_lo + (size_t) r * Q4_QSA_TC_KSTR + seg * 16)
                                         : nullptr;
                Q4_UNROLL
                for (int j = 0; j < 8; ++j) {
                    const float    v0 = qv[2 * j] * scale;
                    const float    v1 = qv[2 * j + 1] * scale;
                    const _Float16 h0 = (_Float16) v0;
                    const _Float16 h1 = (_Float16) v1;
                    const q4_amd_h2 hv = {h0, h1};
                    oh2[j]             = __builtin_bit_cast(uint32_t, hv);
                    if constexpr (Q_SPLIT) {
                        ol2[j] = q4p_pack_h2_amd((v0 - (float) h0) * 2048.0f, (v1 - (float) h1) * 2048.0f);
                    }
                }
            }
        }
        q4_sync(it);

        q4_wmma_f8 d_tot = q4_wmma_f8{};
        const int  q_row = y_m + row;
        const int  k_row = p_n + row;

        if constexpr (K_Q8) {
            for (int b = 0; b < n_kblks; ++b) {
                q4_wmma_f8 b_hi = q4_wmma_f8{};
                q4_wmma_f8 b_lo = q4_wmma_f8{};
                Q4_UNROLL
                for (int sub = 0; sub < 2; ++sub) {
                    const int          ks = b * 32 + sub * 16;
                    const q4_wmma_frag fb = q4p_frag_str(smK, k_row, Q4_QSA_TC_KSTR, ks, hi);
                    b_hi                  = q4p_mma_fast(q4p_frag_str(smQ_hi, q_row, Q4_QSA_TC_KSTR, ks, hi), fb, b_hi);
                    if constexpr (Q_SPLIT) {
                        b_lo = q4p_mma_fast(q4p_frag_str(smQ_lo, q_row, Q4_QSA_TC_KSTR, ks, hi), fb, b_lo);
                    }
                }
                const float dk = smKd[b * Q4_QSA_TC_BN + k_row];
                Q4_UNROLL
                for (int i = 0; i < 8; ++i) {
                    float d = b_hi[i];
                    if constexpr (Q_SPLIT) {
                        d = d + b_lo[i] * (1.0f / 2048.0f);
                    }
                    d_tot[i] = d_tot[i] + d * dk;
                }
            }
        } else {
            q4_wmma_f8 d_lo = q4_wmma_f8{};
            for (int ks = 0; ks < idim; ks += 16) {
                const q4_wmma_frag fb = q4p_frag_str(smK, k_row, Q4_QSA_TC_KSTR, ks, hi);
                d_tot                 = q4p_mma_fast(q4p_frag_str(smQ_hi, q_row, Q4_QSA_TC_KSTR, ks, hi), fb, d_tot);
                if constexpr (Q_SPLIT) {
                    d_lo = q4p_mma_fast(q4p_frag_str(smQ_lo, q_row, Q4_QSA_TC_KSTR, ks, hi), fb, d_lo);
                }
            }
            if constexpr (Q_SPLIT) {
                Q4_UNROLL
                for (int i = 0; i < 8; ++i) {
                    d_tot[i] = d_tot[i] + d_lo[i] * (1.0f / 2048.0f);
                }
            }
        }

        Q4_UNROLL
        for (int i = 0; i < 8; ++i) {
            const float inv = q_inv[y_m + q4p_mma_row(i, hi)];
            s_acc[i]        = s_acc[i] + q4_max(d_tot[i] * inv, 0.0f) * a.wgt;
        }
        q4_sync(it);
    }

    const int c = pbase + p_n + row;
    Q4_UNROLL
    for (int i = 0; i < 8; ++i) {
        const int r  = y_m + q4p_mma_row(i, hi);
        const int tr = t0 + r;
        if (tr < st.T) {
            const int nv = q4a_pools_visible(st.n_pools, st.n0 + tr, a.kp);
            if (c < nv) {
                a.score[(int64_t) (y0 + r) * a.ld_score + c] = s_acc[i] + 0.0f;
            }
        }
    }
#else
    (void) it;
    (void) lds;
    (void) a;
#endif
}

template <int NT>
Q4_DEV void q4k_qsa_topk_fast(const q4_item & it, unsigned char * lds, const q4a_qsa_sel & a) {
    static_assert(NT == 256, "q4k_qsa_topk_fast: NT = 256");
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

    unsigned char * lp = lds;
    if (nv <= 4096) {
        uint32_t * s_keys = q4_lds_take<uint32_t>(lp, 4096u);
        uint32_t * wh     = q4_lds_take<uint32_t>(lp, 8u * 256u);
        int *      scan   = q4_lds_take<int>(lp, NT + NT / 16);
        int *      sh     = q4_lds_take<int>(lp, 4);

        for (int p = tid; p < nv; p += NT) {
            s_keys[p] = q4k_score_key(row[p]);
        }
        q4_sync(it);

        const int rng    = (nv + NT - 1) / NT;  // <= 16
        const int pa     = tid * rng < nv ? tid * rng : nv;
        const int pb     = pa + rng < nv ? pa + rng : nv;
        const int my_cnt = pb - pa;
        uint32_t  rk[16];
        for (int j = 0; j < my_cnt; ++j) {
            rk[j] = s_keys[pa + j];
        }

        const int w      = tid >> 5;
        uint32_t  prefix = 0u, pmask = 0u;
        int       need   = n_top;
        uint32_t  alive  = (1u << my_cnt) - 1u;

        Q4_UNROLL
        for (int pass = 0; pass < 4; ++pass) {
            const int shift = 24 - pass * 8;
            for (int i = tid; i < 8 * 256; i += NT) {
                wh[i] = 0u;
            }
            q4_sync(it);
            for (int j = 0; j < my_cnt; ++j) {
                if (alive & (1u << j)) {
                    if ((rk[j] & pmask) == prefix) {
                        q4_atomic_add(&wh[(w << 8) | ((rk[j] >> shift) & 0xffu)], 1u);
                    } else {
                        alive &= ~(1u << j);
                    }
                }
            }
            q4_sync(it);
            int cnt = 0;
            Q4_UNROLL
            for (int ww = 0; ww < 8; ++ww) {
                cnt += (int) wh[(ww << 8) | tid];
            }
            const int run = q4k_scan_incl<NT>(it, scan, cnt, NT - 1 - tid) - cnt;
            if (run < need && need <= run + cnt) {
                sh[0] = tid;
                sh[1] = run;
            }
            q4_sync(it);
            need -= sh[1];
            prefix |= (uint32_t) sh[0] << shift;
            pmask |= 0xffu << shift;
            q4_sync(it);
        }

        const uint32_t kth  = prefix;
        int            n_eq = 0, n_gt = 0;
        for (int j = 0; j < my_cnt; ++j) {
            if (rk[j] == kth) {
                ++n_eq;
            } else if (rk[j] > kth) {
                ++n_gt;
            }
        }
        const int eq0    = q4k_scan_incl<NT>(it, scan, n_eq) - n_eq;
        int       n_take = n_gt;
        int       eqr    = eq0;
        for (int j = 0; j < my_cnt; ++j) {
            if (rk[j] == kth) {
                if (eqr < need) {
                    ++n_take;
                }
                ++eqr;
            }
        }
        int widx = q4k_scan_incl<NT>(it, scan, n_take) - n_take;
        eqr      = eq0;
        for (int j = 0; j < my_cnt; ++j) {
            if (rk[j] > kth || (rk[j] == kth && eqr < need)) {
                out[widx++] = pa + j;
            }
            if (rk[j] == kth) {
                ++eqr;
            }
        }
        if (tid == 0) {
            a.n_sel[t] = n_top;
        }
        return;
    }

    // H29a: Exact 1-pass sample-quantile cutoff + SMEM compaction fast path for nv > 4096 (128K-440K QSA prefill).
    // Fits completely inside q4k_qsa_topk_fast_lds() (2048 keys + 2048 indices + 2048 hist + scan + sh <= 25.2 KB).
    // Falls through seamlessly to the 3-pass global radix fallback if >2048 candidates pass tau (e.g. massive ties).
    if (n_top <= 512) {
        unsigned char * lp_q  = lds;
        uint32_t *      ck    = q4_lds_take<uint32_t>(lp_q, 2048u);
        int *           ci    = q4_lds_take<int>(lp_q, 2048u);
        unsigned *      qhist = q4_lds_take<unsigned>(lp_q, q4a_topk_bins);
        int *           qscan = q4_lds_take<int>(lp_q, NT + NT / 16);
        int *           qsh   = q4_lds_take<int>(lp_q, 4);

        // 1. Sample 256 evenly spaced keys into ck[0..255] and bitonic-sort descending in SMEM.
        const int sp = (int) (((int64_t) tid * (int64_t) nv) / (int64_t) NT);
        ck[tid]      = q4k_score_key(row[sp]);
        q4_sync(it);
        for (int k = 2; k <= NT; k <<= 1) {
            for (int j = k >> 1; j > 0; j >>= 1) {
                const int ixj = tid ^ j;
                if (ixj > tid) {
                    const bool     desc = ((tid & k) == 0);
                    const uint32_t a_v  = ck[tid];
                    const uint32_t b_v  = ck[ixj];
                    if (desc ? (a_v < b_v) : (a_v > b_v)) {
                        ck[tid] = b_v;
                        ck[ixj] = a_v;
                    }
                }
                q4_sync(it);
            }
        }
        const int exp_s = (int) (((int64_t) n_top * (int64_t) NT + (int64_t) nv - 1) / (int64_t) nv);
        const int srank = (exp_s + 28 < NT) ? (exp_s + 28) : (NT - 1);
        const uint32_t tau = ck[srank];
        q4_sync(it);

        // 2. Single global pass over row[0..nv-1] in contiguous ascending pool order to count candidates >= tau.
        const int rng = (nv + NT - 1) / NT;
        const int pa  = tid * rng < nv ? tid * rng : nv;
        const int pb  = pa + rng < nv ? pa + rng : nv;
        int n_ge = 0;
        for (int p = pa; p < pb; ++p) {
            n_ge += (q4k_score_key(row[p]) >= tau) ? 1 : 0;
        }
        const int w_off = q4k_scan_incl<NT>(it, qscan, n_ge) - n_ge;
        if (tid == NT - 1) {
            qsh[0] = w_off + n_ge;
        }
        q4_sync(it);
        const int tot_ge = qsh[0];
        if (tot_ge >= n_top && tot_ge <= 2048) {
            // 3. Compact exact ascending-pool candidates into SMEM (ck, ci).
            int w = w_off;
            for (int p = pa; p < pb; ++p) {
                const uint32_t key = q4k_score_key(row[p]);
                if (key >= tau) {
                    ck[w] = key;
                    ci[w] = p;
                    ++w;
                }
            }
            q4_sync(it);

            // 4. Exact 3-pass 2048-bin radix select purely in SMEM over tot_ge <= 2048 candidates (0 global reads).
            constexpr int per  = q4a_topk_bins / NT;
            uint32_t prefix = 0u, pmask = 0u;
            int      need = n_top;
            for (int pass = 0; pass < 3; ++pass) {
                const int      shift = pass == 0 ? 21 : pass == 1 ? 10 : 0;
                const uint32_t bmask = pass == 2 ? 0x3ffu : 0x7ffu;
                for (int i = tid; i < q4a_topk_bins; i += NT) {
                    qhist[i] = 0u;
                }
                q4_sync(it);
                for (int i = tid; i < tot_ge; i += NT) {
                    const uint32_t key = ck[i];
                    if ((key & pmask) == prefix) {
                        q4_atomic_add(&qhist[(key >> shift) & bmask], 1u);
                    }
                }
                q4_sync(it);
                int loc = 0;
                for (int b = 0; b < per; ++b) {
                    loc += (int) qhist[tid * per + b];
                }
                int run = q4k_scan_incl<NT>(it, qscan, loc, NT - 1 - tid) - loc;
                for (int b = per - 1; b >= 0; --b) {
                    const int cnt = (int) qhist[tid * per + b];
                    if (run < need && need <= run + cnt) {
                        qsh[0] = tid * per + b;
                        qsh[1] = run;
                    }
                    run += cnt;
                }
                q4_sync(it);
                need -= qsh[1];
                prefix |= (uint32_t) qsh[0] << shift;
                pmask |= bmask << shift;
                q4_sync(it);
            }
            const uint32_t kth  = prefix;
            const int      crng = (tot_ge + NT - 1) / NT;
            const int      ca   = tid * crng < tot_ge ? tid * crng : tot_ge;
            const int      cb   = ca + crng < tot_ge ? ca + crng : tot_ge;
            int            n_eq = 0;
            for (int i = ca; i < cb; ++i) {
                n_eq += (ck[i] == kth) ? 1 : 0;
            }
            const int eq0    = q4k_scan_incl<NT>(it, qscan, n_eq) - n_eq;
            int       n_take = 0, eqr = eq0;
            for (int i = ca; i < cb; ++i) {
                const uint32_t key = ck[i];
                n_take += (key > kth || (key == kth && eqr < need)) ? 1 : 0;
                eqr += (key == kth) ? 1 : 0;
            }
            int widx = q4k_scan_incl<NT>(it, qscan, n_take) - n_take;
            eqr      = eq0;
            for (int i = ca; i < cb; ++i) {
                const uint32_t key = ck[i];
                if (key > kth || (key == kth && eqr < need)) {
                    out[widx++] = ci[i];
                }
                eqr += (key == kth) ? 1 : 0;
            }
            if (tid == 0) {
                a.n_sel[t] = n_top;
            }
            return;
        }
        q4_sync(it);
    }

    // nv > 4096 fallback: 3-pass 2048-bin radix select in SMEM (per = 8 bins/thread)
    unsigned *    hist = q4_lds_take<unsigned>(lp, q4a_topk_bins);
    int *         scan = q4_lds_take<int>(lp, NT + NT / 16);
    int *         sh   = q4_lds_take<int>(lp, 4);
    constexpr int per  = q4a_topk_bins / NT;

    uint32_t prefix = 0u, pmask = 0u;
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
        int run = q4k_scan_incl<NT>(it, scan, loc, NT - 1 - tid) - loc;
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
    const uint32_t kth = prefix;
    const int      rng = (nv + NT - 1) / NT;
    const int      pa = tid * rng < nv ? tid * rng : nv, pb = pa + rng < nv ? pa + rng : nv;
    int            n_eq = 0;
    for (int p = pa; p < pb; ++p) {
        n_eq += q4k_score_key(row[p]) == kth ? 1 : 0;
    }
    const int eq0    = q4k_scan_incl<NT>(it, scan, n_eq) - n_eq;
    int       n_take = 0, eqr = eq0;
    for (int p = pa; p < pb; ++p) {
        const uint32_t key = q4k_score_key(row[p]);
        n_take += key > kth || (key == kth && eqr < need) ? 1 : 0;
        eqr += key == kth ? 1 : 0;
    }
    int widx = q4k_scan_incl<NT>(it, scan, n_take) - n_take;
    eqr      = eq0;
    for (int p = pa; p < pb; ++p) {
        const uint32_t key = q4k_score_key(row[p]);
        if (key > kth || (key == kth && eqr < need)) {
            out[widx++] = p;
        }
        eqr += key == kth ? 1 : 0;
    }
    if (tid == 0) {
        a.n_sel[t] = n_top;
    }
}

#if !defined(__METAL_VERSION__)  // the host side: the Metal compiler reads only the kernels above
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
bool q4g_qsa_tc_supported(const q4a_qsa_sel & a, bool kernels2 = false);
void q4g_qsa_select_pf(q4g_stream_t s, const q4a_qsa_sel & a, int max_pools, float * score_buf, int ta_buf);
void q4g_qsa_check();
#endif
#endif  // !__METAL_VERSION__
