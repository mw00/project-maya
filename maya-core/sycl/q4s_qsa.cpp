// Project Maya - Maya-Core
//
// q4s_qsa.cpp - the SYCL launchers of the QSA indexer kernels (gpu/q4k_qsa.h, docs/maya-core/GPU_DESIGN.md 4.8.3,
// 4.8.5, 4.8.6): the same bodies as gpu/q4g_qsa.cu, under icpx -fsycl. Kernels are submitted to q (asynchronous); a
// bad shape throws q4::error before anything is submitted; q4s_qsa_check(q) checks every instance (rule R4).

#include "../gpu/q4k_qsa.h"

namespace {

constexpr int q4s_qsa_pool_nt      = 64;
constexpr int q4s_qsa_score_nt     = 256;
constexpr int q4s_qsa_topk_nt      = 512;
constexpr int q4s_qsa_topk_fast_nt = 256;
constexpr int q4s_qsa_b8_bt        = 8;

struct q4s_qsa_b8_args {
    q4a_qsa_sel a;
    int32_t     n_tok;
};

// Bit-identical batched QSA scorer for Q8_0 KV, idim == 128, ih == 4:
// Reads each pool's 136-byte Q8_0 key ONCE into registers and scores up to 8 tokens x 4 heads (32x fewer VRAM reads).
template <int NT> inline void q4s_qsa_score_b8_body(const q4_item & it, unsigned char * lds, const q4s_qsa_b8_args & ba) {
    const q4a_qsa_sel & a  = ba.a;
    const q4_step &     st = *a.seq.step;
    const int           y0 = it.by() * q4s_qsa_b8_bt;
    if (y0 >= ba.n_tok || a.t0 + y0 >= st.T) {
        return;
    }
    const int pad   = q4a_kpool_pad(st.n_pools);
    const int pbase = it.bx() * 16;
    if (pbase >= pad) {
        return;
    }
    const int tid = it.tid();
    int       nt  = ba.n_tok - y0;
    const int rem = st.T - (a.t0 + y0);
    if (rem < nt) {
        nt = rem;
    }
    if (nt > q4s_qsa_b8_bt) {
        nt = q4s_qsa_b8_bt;
    }

    float *   qs     = q4_lds_take<float>(lds, (size_t) q4s_qsa_b8_bt * 512u);
    int32_t * nv_arr = q4_lds_take<int32_t>(lds, (size_t) q4s_qsa_b8_bt);
    for (int bt = 0; bt < nt; ++bt) {
        const int     t   = a.t0 + y0 + bt;
        const float * src = a.iq + (int64_t) t * 512;
        float *       dst = qs + (size_t) bt * 512u;
        dst[tid]          = src[tid];
        dst[tid + 256]    = src[tid + 256];
    }
    if (tid < nt) {
        nv_arr[tid] = q4a_pools_visible(st.n_pools, st.n0 + a.t0 + y0 + tid, a.kp);
    }
    q4_sync(it);

    const int p      = pbase + q4_group16(it);
    const int l      = q4_lane16(it);
    const int max_nv = nv_arr[nt - 1];
    float     kv[8];
    if (p < max_nv) {
        const uint8_t * key = q4a_pool_key(a.kv, st.slot, p, a.kp, 128);
        const uint8_t * bp  = key + (l >> 2) * 34;
        const float     d   = q4_f16_to_f32((uint16_t) (bp[0] | (bp[1] << 8)));
        const int       off = (l & 3) * 8;
        Q4_UNROLL
        for (int k = 0; k < 8; ++k) {
            kv[k] = (float) (int8_t) bp[2 + off + k] * d;
        }
    }
    const int e0 = 8 * l;
    for (int bt = 0; bt < nt; ++bt) {
        float *    row = a.score + (int64_t) (y0 + bt) * a.ld_score;
        const bool vis = p < nv_arr[bt];
        float      a0  = 0.0f;
        float      a1  = 0.0f;
        float      a2  = 0.0f;
        float      a3  = 0.0f;
        if (vis) {
            const float * qt = qs + (size_t) bt * 512u;
            Q4_UNROLL
            for (int k = 0; k < 8; ++k) {
                const float kvv = kv[k];
                a0              = q4x_fma(qt[e0 + k], kvv, a0);
                a1              = q4x_fma(qt[128 + e0 + k], kvv, a1);
                a2              = q4x_fma(qt[256 + e0 + k], kvv, a2);
                a3              = q4x_fma(qt[384 + e0 + k], kvv, a3);
            }
        }
        const float d0 = q4_sum16(it, a0);
        const float d1 = q4_sum16(it, a1);
        const float d2 = q4_sum16(it, a2);
        const float d3 = q4_sum16(it, a3);
        if (l == 0) {
            if (vis) {
                float s = (q4_max(d0, 0.0f) * a.wgt) + (q4_max(d1, 0.0f) * a.wgt);
                s       = s + (q4_max(d2, 0.0f) * a.wgt);
                s       = s + (q4_max(d3, 0.0f) * a.wgt);
                row[p]  = s + 0.0f;
            } else if (p < pad) {
                row[p] = q4k_ninf();
            }
        }
    }
}

}  // namespace

template <int NT> class q4s_k_qsa_pool;
template <int NT> class q4s_k_qsa_tail;
template <int NT> class q4s_k_qsa_score;
template <int NT> class q4s_k_qsa_score_b8;
template <int NT> class q4s_k_qsa_topk;
template <int NT> class q4s_k_qsa_topk_fast;

void q4s_qsa_pool(sycl::queue & q, const q4a_qsa_pool & a, int pools_cap) {
    const uint64_t lds = q4k_qsa_pool_check(a, pools_cap);
    if (pools_cap > 0) {
        q.submit([&](sycl::handler & h) {
            q4s_lds_acc l(q4s_lds_size((size_t) lds), h);
            h.parallel_for<q4s_k_qsa_pool<q4s_qsa_pool_nt>>(
                q4s_range((size_t) ((pools_cap + 3) / 4), 1, 1, q4s_qsa_pool_nt),
                [=](sycl::nd_item<3> ndi) Q4S_KERNEL(q4s_qsa_pool_nt) {
                    q4k_qsa_pool<q4s_qsa_pool_nt>(q4_item(ndi), q4s_lds_ptr(l), a);
                });
        });
    }
    const size_t tail_gx = (size_t) ((a.seq.T_cap + 3) / 4);
    q.submit([&](sycl::handler & h) {
        q4s_lds_acc l(q4s_lds_size((size_t) (lds / 2)), h);
        h.parallel_for<q4s_k_qsa_tail<q4s_qsa_pool_nt>>(
            q4s_range(tail_gx > 0u ? tail_gx : 1u, 1, 1, q4s_qsa_pool_nt),
            [=](sycl::nd_item<3> ndi) Q4S_KERNEL(q4s_qsa_pool_nt) {
                q4k_qsa_tail<q4s_qsa_pool_nt>(q4_item(ndi), q4s_lds_ptr(l), a);
            });
    });
}

namespace {

void q4s_qsa_select_impl(sycl::queue & q, const q4a_qsa_sel & a0, int max_pools, int ta, float * score_buf,
                         bool fast_topk) {
    const uint64_t lds    = q4k_qsa_sel_check(a0, max_pools, q4a_attn_ta);
    const bool     use_b8 = (a0.kv.kv_type == q4a_kv_q8_0 && a0.idim == 128 && a0.ih == 4);
    const size_t   gx     = (size_t) (q4a_kpool_pad(max_pools) / 64);
    const size_t   gx_b8  = (size_t) ((q4a_kpool_pad(max_pools) + 15) / 16);
    const size_t   lds_b8 = (size_t) q4s_qsa_b8_bt * 512u * sizeof(float) + (size_t) q4s_qsa_b8_bt * sizeof(int32_t) + 64u;
    const size_t   tk_lds = q4k_qsa_topk_fast_lds();
    const bool     use_ft =
        fast_topk && ((size_t) q.get_device().get_info<sycl::info::device::local_mem_size>() >= tk_lds);
    float * const sb = score_buf != nullptr ? score_buf : a0.score;
    for (int t0 = 0; t0 < a0.seq.T_cap; t0 += ta) {
        q4a_qsa_sel a = a0;
        const int   n = a0.seq.T_cap - t0 < ta ? a0.seq.T_cap - t0 : ta;
        a.t0          = t0;
        a.score       = sb;
        if (use_b8) {
            q4s_qsa_b8_args ba{a, n};
            const size_t    gy = (size_t) ((n + q4s_qsa_b8_bt - 1) / q4s_qsa_b8_bt);
            q.submit([&](sycl::handler & h) {
                q4s_lds_acc l(q4s_lds_size(lds_b8), h);
                h.parallel_for<q4s_k_qsa_score_b8<q4s_qsa_score_nt>>(
                    q4s_range(gx_b8, gy, 1, q4s_qsa_score_nt), [=](sycl::nd_item<3> ndi) Q4S_KERNEL(q4s_qsa_score_nt) {
                        q4s_qsa_score_b8_body<q4s_qsa_score_nt>(q4_item(ndi), q4s_lds_ptr(l), ba);
                    });
            });
        } else {
            q.submit([&](sycl::handler & h) {
                q4s_lds_acc l(q4s_lds_size((size_t) lds), h);
                h.parallel_for<q4s_k_qsa_score<q4s_qsa_score_nt>>(
                    q4s_range(gx, (size_t) n, 1, q4s_qsa_score_nt),
                    [=](sycl::nd_item<3> ndi) Q4S_KERNEL(q4s_qsa_score_nt) {
                        q4k_qsa_score<q4s_qsa_score_nt>(q4_item(ndi), q4s_lds_ptr(l), a);
                    });
            });
        }
        if (use_ft) {
            q.submit([&](sycl::handler & h) {
                q4s_lds_acc l(q4s_lds_size(tk_lds), h);
                h.parallel_for<q4s_k_qsa_topk_fast<q4s_qsa_topk_fast_nt>>(
                    q4s_range((size_t) n, 1, 1, q4s_qsa_topk_fast_nt),
                    [=](sycl::nd_item<3> ndi) Q4S_KERNEL(q4s_qsa_topk_fast_nt) {
                        q4k_qsa_topk_fast<q4s_qsa_topk_fast_nt>(q4_item(ndi), q4s_lds_ptr(l), a);
                    });
            });
        } else {
            q.submit([&](sycl::handler & h) {
                q4s_lds_acc l(q4s_lds_size((size_t) q4k_topk_lds), h);
                h.parallel_for<q4s_k_qsa_topk<q4s_qsa_topk_nt>>(
                    q4s_range((size_t) n, 1, 1, q4s_qsa_topk_nt), [=](sycl::nd_item<3> ndi) Q4S_KERNEL(q4s_qsa_topk_nt) {
                        q4k_qsa_topk<q4s_qsa_topk_nt>(q4_item(ndi), q4s_lds_ptr(l), a);
                    });
            });
        }
    }
}

}  // namespace

void q4s_qsa_select(sycl::queue & q, const q4a_qsa_sel & a0, int max_pools, int ta) {
    (void) q4k_qsa_sel_check(a0, max_pools, ta);
    q4s_qsa_select_impl(q, a0, max_pools, ta, nullptr, false);
}

void q4s_qsa_select_pf(sycl::queue & q, const q4a_qsa_sel & a0, int max_pools, float * score_buf, int ta_buf) {
    const int ta = (score_buf != nullptr && ta_buf >= q4a_attn_ta) ? (ta_buf & ~7) : q4a_attn_ta;
    q4s_qsa_select_impl(q, a0, max_pools, ta > 0 ? ta : q4a_attn_ta,
                        (score_buf != nullptr && ta_buf >= q4a_attn_ta) ? score_buf : nullptr, true);
}

void q4s_qsa_check(sycl::queue & q) {
    q4s_check_kernel<q4s_k_qsa_pool<q4s_qsa_pool_nt>>(q, q4s_qsa_pool_nt, "q4k_qsa_pool<64>");
    q4s_check_kernel<q4s_k_qsa_tail<q4s_qsa_pool_nt>>(q, q4s_qsa_pool_nt, "q4k_qsa_tail<64>");
    q4s_check_kernel<q4s_k_qsa_score<q4s_qsa_score_nt>>(q, q4s_qsa_score_nt, "q4k_qsa_score<256>");
    q4s_check_kernel<q4s_k_qsa_score_b8<q4s_qsa_score_nt>>(q, q4s_qsa_score_nt, "q4s_qsa_score_b8<256>");
    q4s_check_kernel<q4s_k_qsa_topk<q4s_qsa_topk_nt>>(q, q4s_qsa_topk_nt, "q4k_qsa_topk<512>");
    q4s_check_kernel<q4s_k_qsa_topk_fast<q4s_qsa_topk_fast_nt>>(q, q4s_qsa_topk_fast_nt, "q4k_qsa_topk_fast<256>");
}
