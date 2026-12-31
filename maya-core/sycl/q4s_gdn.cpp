// Project Maya - Maya-Core
//
// q4s_gdn.cpp - the SYCL launchers of the gated DeltaNet kernels (gpu/q4k_gdn.h, docs/maya-core/GPU_DESIGN.md 4.9): the
// same bodies as gpu/q4g_gdn.cu, under icpx -fsycl, with the same grids:
//
//   void q4s_gdn_conv(sycl::queue & q, const q4a_gdn & a);
//   void q4s_gdn_prep(sycl::queue & q, const q4a_gdn & a);
//   void q4s_gdn_scan(sycl::queue & q, const q4a_gdn & a);
//   void q4s_gdn_wy(sycl::queue & q, const q4a_gdn & a);    two kernels: the chunk matrices, then the state
//   void q4s_gdn_out(sycl::queue & q, const q4a_gdn & a);
//   void q4s_gdn_check(sycl::queue & q);                    at context creation (rule R4): every instance
//
// The kernels are submitted to q (asynchronous; the WY pair relies on an in-order queue or on q's own ordering of the
// two submissions: the second depends on the first through its event). A bad shape throws q4::error before anything
// is submitted. Every kernel carries Q4S_KERNEL(NT) (sub-group Q4_SYCL_SG, work-group NT, no optional aspect).

#include "../gpu/q4k_gdn.h"

#include <algorithm>
#include <string>

// the kernels' names: q4s_gdn_check looks them up
template <int NT> class q4s_k_gdn_conv;
template <int NT> class q4s_k_gdn_prep;
template <int NT> class q4s_k_gdn_out;
template <int NT, int R> class q4s_k_gdn_scan;
template <int NT, int R> class q4s_k_gdn_scan_fast;
template <int NT, int C> class q4s_k_gdn_wy_mat;
template <int NT, int R, int C> class q4s_k_gdn_wy_state;

namespace {

constexpr int q4s_gdn_nt = Q4K_GDN_NT;
constexpr int q4s_gdn_c  = Q4A_GDN_WY_C;

size_t q4s_gdn_cdiv(int64_t n, int64_t d) {
    return (size_t) ((n + d - 1) / d);
}

// Batched-SLM + sub-group-shuffle GDN scan (BT = 16 tokens staged per barrier -> 32x fewer work-group barriers and
// zero SLM round-trips for the 16-lane dot reductions; requires a.st.win == nullptr).
template <int NT, int R>
inline void q4s_gdn_scan_fast_body(const q4_item & it, unsigned char * lds, const q4a_gdn & a) {
    constexpr int S  = 16 * R;
    constexpr int BT = 16;
    constexpr int RW = NT / 16;
    const int     T  = a.seq.step->T;
    if (T <= 0) {
        return;
    }
    const int tid = it.tid();
    const int g   = q4_group16(it);
    const int l   = q4_lane16(it);
    const int r0  = it.bx() * RW;
    const int row = r0 + g;
    const int h   = r0 / S;
    const int j   = row - h * S;
    const int kh  = h % a.Hk;
    const int kd  = q4a_gdn_kd(a);
    const int vd  = q4a_gdn_vd(a);
    const int cd  = q4a_gdn_cd(a);

    float * M = q4a_gdn_ssm(a, a.seq.step->slot) + (size_t) row * (size_t) S + (size_t) l * (size_t) R;
    float   m[R];
    Q4_UNROLL
    for (int e = 0; e < R; ++e) {
        m[e] = M[e];
    }
    float * sm_kq = q4_lds_take<float>(lds, (size_t) BT * (size_t) (2 * S));
    float * sm_v  = q4_lds_take<float>(lds, (size_t) BT * (size_t) RW);
    float * sm_gb = q4_lds_take<float>(lds, (size_t) (2 * BT));

    const float scale = 1.0f / q4_sqrtf((float) S);
    const int   j0    = r0 - h * S;
    for (int t0 = 0; t0 < T; t0 += BT) {
        const int bt = (T - t0) < BT ? (T - t0) : BT;
        for (int idx = tid; idx < bt * (2 * S); idx += NT) {
            const int     dt = idx / (2 * S);
            const int     e  = idx - dt * (2 * S);
            const float * xt = a.x + (size_t) (t0 + dt) * (size_t) cd;
            sm_kq[idx]       = e < S ? xt[kd + kh * S + e] : xt[kh * S + e - S];
        }
        if (tid < bt * RW) {
            const int dt = tid / RW;
            const int jj = tid - dt * RW;
            sm_v[tid]    = a.x[(size_t) (t0 + dt) * (size_t) cd + (size_t) (2 * kd + h * S + j0 + jj)];
        }
        if (tid < bt) {
            sm_gb[tid]      = q4x_expf(a.g[(size_t) (t0 + tid) * (size_t) a.Hv + (size_t) h]);
            sm_gb[BT + tid] = a.beta[(size_t) (t0 + tid) * (size_t) a.Hv + (size_t) h];
        }
        q4_sync(it);

        for (int dt = 0; dt < bt; ++dt) {
            const float * kk  = sm_kq + (size_t) dt * (size_t) (2 * S) + (size_t) l * (size_t) R;
            const float * qq  = kk + S;
            const float   eg  = sm_gb[dt];
            const float   btv = sm_gb[BT + dt];
            const float   vj  = sm_v[dt * RW + g];
            float         acc = 0.0f;
            Q4_UNROLL
            for (int e = 0; e < R; ++e) {
                m[e] = m[e] * eg;
                acc  = q4x_fma(m[e], kk[e], acc);
            }
            const float d     = q4_sum16(it, acc);
            const float delta = (vj - d) * btv;
            acc               = 0.0f;
            Q4_UNROLL
            for (int e = 0; e < R; ++e) {
                m[e] = m[e] + kk[e] * delta;
                acc  = q4x_fma(m[e], qq[e], acc);
            }
            const float ov = q4_sum16(it, acc);
            if (l == 0) {
                a.o[(size_t) (t0 + dt) * (size_t) vd + (size_t) (h * S + j)] = ov * scale;
            }
        }
        q4_sync(it);
    }
    Q4_UNROLL
    for (int e = 0; e < R; ++e) {
        M[e] = m[e];
    }
}

template <int NT, int R> void q4s_gdn_scan_fast_t(sycl::queue & q, const q4a_gdn & a) {
    constexpr size_t S         = (size_t) (16 * R);
    constexpr size_t lds_bytes = (16u * 2u * S + 16u * (size_t) (NT / 16) + 32u) * sizeof(float) + 64u;
    const size_t     gx        = q4s_gdn_cdiv((int64_t) a.Hv * a.S, NT / 16);
    q.submit([&](sycl::handler & h) {
        q4s_lds_acc lds(q4s_lds_size(lds_bytes), h);
        h.parallel_for<q4s_k_gdn_scan_fast<NT, R>>(q4s_range(gx, 1, 1, NT), [=](sycl::nd_item<3> ndi) Q4S_KERNEL(NT) {
            q4s_gdn_scan_fast_body<NT, R>(q4_item(ndi), q4s_lds_ptr(lds), a);
        });
    });
}

template <int NT, int R> sycl::event q4s_gdn_scan_t(sycl::queue & q, const q4a_gdn & a) {
    const size_t gx = q4s_gdn_cdiv((int64_t) a.Hv * a.S, NT / 16);
    return q.submit([&](sycl::handler & h) {
        q4s_lds_acc lds(q4s_lds_size(q4k_gdn_scan_lds_bytes(a.S)), h);
        h.parallel_for<q4s_k_gdn_scan<NT, R>>(q4s_range(gx, 1, 1, NT), [=](sycl::nd_item<3> ndi) Q4S_KERNEL(NT) {
            q4k_gdn_scan<NT, R>(q4_item(ndi), q4s_lds_ptr(lds), a);
        });
    });
}

template <int NT, int R, int C> void q4s_gdn_wy_state_t(sycl::queue & q, const q4a_gdn & a, sycl::event dep) {
    const size_t gx = q4s_gdn_cdiv((int64_t) a.Hv * a.S, NT / 16);
    q.submit([&](sycl::handler & h) {
        h.depends_on(dep);
        q4s_lds_acc lds(q4s_lds_size(q4k_gdn_wy_state_lds_bytes(a.S)), h);
        h.parallel_for<q4s_k_gdn_wy_state<NT, R, C>>(q4s_range(gx, 1, 1, NT),
                                                      [=](sycl::nd_item<3> ndi) Q4S_KERNEL(NT) {
                                                          q4k_gdn_wy_state<NT, R, C>(q4_item(ndi), q4s_lds_ptr(lds), a);
                                                      });
    });
}

}  // namespace

void q4s_gdn_conv(sycl::queue & q, const q4a_gdn & a) {
    q4a_check_gdn(a, "conv");
    constexpr int NT = q4s_gdn_nt;
    const size_t  gx = q4s_gdn_cdiv(q4a_gdn_cd(a), NT);
    const size_t  gy = q4s_gdn_cdiv(a.seq.T_cap, Q4K_GDN_CONV_TT);
    q.submit([&](sycl::handler & h) {
        q4s_lds_acc lds(q4s_lds_size(0), h);
        h.parallel_for<q4s_k_gdn_conv<NT>>(q4s_range(gx, gy, 1, NT), [=](sycl::nd_item<3> ndi) Q4S_KERNEL(NT) {
            q4k_gdn_conv<NT>(q4_item(ndi), q4s_lds_ptr(lds), a);
        });
    });
}

void q4s_gdn_prep(sycl::queue & q, const q4a_gdn & a) {
    q4a_check_gdn(a, "prep");
    constexpr int NT = q4s_gdn_nt;
    const size_t  gx = std::max(q4s_gdn_cdiv(2 * a.Hk, NT / 16), q4s_gdn_cdiv(a.Hv, NT));
    const size_t  gy = (size_t) a.seq.T_cap;
    q.submit([&](sycl::handler & h) {
        q4s_lds_acc lds(q4s_lds_size(0), h);
        h.parallel_for<q4s_k_gdn_prep<NT>>(q4s_range(gx, gy, 1, NT), [=](sycl::nd_item<3> ndi) Q4S_KERNEL(NT) {
            q4k_gdn_prep<NT>(q4_item(ndi), q4s_lds_ptr(lds), a);
        });
    });
}

void q4s_gdn_scan(sycl::queue & q, const q4a_gdn & a) {
    q4a_check_gdn(a, "scan");
    switch (a.S) {
        case 16: q4s_gdn_scan_t<q4s_gdn_nt, 1>(q, a); break;
        case 32: q4s_gdn_scan_t<q4s_gdn_nt, 2>(q, a); break;
        case 64: q4s_gdn_scan_t<q4s_gdn_nt, 4>(q, a); break;
        case 128: q4s_gdn_scan_t<q4s_gdn_nt, 8>(q, a); break;
        default: q4s_gdn_scan_t<q4s_gdn_nt, 16>(q, a); break;  // 256 (q4a_check_gdn)
    }
}

void q4s_gdn_scan_fast(sycl::queue & q, const q4a_gdn & a) {
    q4a_check_gdn(a, "scan");
    if (a.st.win != nullptr || a.S > 128) {
        q4s_gdn_scan(q, a);
        return;
    }
    switch (a.S) {
        case 16: q4s_gdn_scan_fast_t<q4s_gdn_nt, 1>(q, a); break;
        case 32: q4s_gdn_scan_fast_t<q4s_gdn_nt, 2>(q, a); break;
        case 64: q4s_gdn_scan_fast_t<q4s_gdn_nt, 4>(q, a); break;
        default: q4s_gdn_scan_fast_t<q4s_gdn_nt, 8>(q, a); break;  // 128
    }
}

void q4s_gdn_wy(sycl::queue & q, const q4a_gdn & a) {
    q4a_check_gdn(a, "wy");
    constexpr int     NT  = q4s_gdn_nt;
    constexpr int     C   = q4s_gdn_c;
    const size_t      gx  = q4s_gdn_cdiv(a.seq.T_cap, C);
    const size_t      gy  = (size_t) a.Hv;
    const sycl::event dep = q.submit([&](sycl::handler & h) {
        q4s_lds_acc lds(q4s_lds_size(q4k_gdn_wy_mat_lds_bytes()), h);
        h.parallel_for<q4s_k_gdn_wy_mat<NT, C>>(q4s_range(gx, gy, 1, NT), [=](sycl::nd_item<3> ndi) Q4S_KERNEL(NT) {
            q4k_gdn_wy_mat<NT, C>(q4_item(ndi), q4s_lds_ptr(lds), a);
        });
    });
    switch (a.S) {
        case 16: q4s_gdn_wy_state_t<NT, 1, C>(q, a, dep); break;
        case 32: q4s_gdn_wy_state_t<NT, 2, C>(q, a, dep); break;
        case 64: q4s_gdn_wy_state_t<NT, 4, C>(q, a, dep); break;
        default: q4s_gdn_wy_state_t<NT, 8, C>(q, a, dep); break;  // 128 (q4a_check_gdn)
    }
}

void q4s_gdn_out(sycl::queue & q, const q4a_gdn & a) {
    q4a_check_gdn(a, "out");
    constexpr int NT = q4s_gdn_nt;
    const size_t  gx = q4s_gdn_cdiv(a.Hv, NT / 16);
    const size_t  gy = (size_t) a.seq.T_cap;
    q.submit([&](sycl::handler & h) {
        q4s_lds_acc lds(q4s_lds_size(0), h);
        h.parallel_for<q4s_k_gdn_out<NT>>(q4s_range(gx, gy, 1, NT), [=](sycl::nd_item<3> ndi) Q4S_KERNEL(NT) {
            q4k_gdn_out<NT>(q4_item(ndi), q4s_lds_ptr(lds), a);
        });
    });
}

void q4s_gdn_check(sycl::queue & q) {
    constexpr int NT = q4s_gdn_nt;
    constexpr int C  = q4s_gdn_c;
    q4s_check_kernel<q4s_k_gdn_conv<NT>>(q, NT, "q4k_gdn_conv<256>");
    q4s_check_kernel<q4s_k_gdn_prep<NT>>(q, NT, "q4k_gdn_prep<256>");
    q4s_check_kernel<q4s_k_gdn_out<NT>>(q, NT, "q4k_gdn_out<256>");
    q4s_check_kernel<q4s_k_gdn_scan<NT, 1>>(q, NT, "q4k_gdn_scan<256, 1>");
    q4s_check_kernel<q4s_k_gdn_scan<NT, 2>>(q, NT, "q4k_gdn_scan<256, 2>");
    q4s_check_kernel<q4s_k_gdn_scan<NT, 4>>(q, NT, "q4k_gdn_scan<256, 4>");
    q4s_check_kernel<q4s_k_gdn_scan<NT, 8>>(q, NT, "q4k_gdn_scan<256, 8>");
    q4s_check_kernel<q4s_k_gdn_scan<NT, 16>>(q, NT, "q4k_gdn_scan<256, 16>");
    q4s_check_kernel<q4s_k_gdn_scan_fast<NT, 1>>(q, NT, "q4s_gdn_scan_fast<256, 1>");
    q4s_check_kernel<q4s_k_gdn_scan_fast<NT, 2>>(q, NT, "q4s_gdn_scan_fast<256, 2>");
    q4s_check_kernel<q4s_k_gdn_scan_fast<NT, 4>>(q, NT, "q4s_gdn_scan_fast<256, 4>");
    q4s_check_kernel<q4s_k_gdn_scan_fast<NT, 8>>(q, NT, "q4s_gdn_scan_fast<256, 8>");
    q4s_check_kernel<q4s_k_gdn_wy_mat<NT, C>>(q, NT, "q4k_gdn_wy_mat<256, 64>");
    q4s_check_kernel<q4s_k_gdn_wy_state<NT, 1, C>>(q, NT, "q4k_gdn_wy_state<256, 1, 64>");
    q4s_check_kernel<q4s_k_gdn_wy_state<NT, 2, C>>(q, NT, "q4k_gdn_wy_state<256, 2, 64>");
    q4s_check_kernel<q4s_k_gdn_wy_state<NT, 4, C>>(q, NT, "q4k_gdn_wy_state<256, 4, 64>");
    q4s_check_kernel<q4s_k_gdn_wy_state<NT, 8, C>>(q, NT, "q4k_gdn_wy_state<256, 8, 64>");
}
