// Project Maya - qwen4moe
//
// q4s_gdn.cpp - the SYCL launchers of the gated DeltaNet kernels (gpu/q4k_gdn.h, docs/qwen4moe/GPU_DESIGN.md 4.9): the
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
template <int NT, int C> class q4s_k_gdn_wy_mat;
template <int NT, int R, int C> class q4s_k_gdn_wy_state;

namespace {

constexpr int q4s_gdn_nt = Q4K_GDN_NT;
constexpr int q4s_gdn_c  = Q4A_GDN_WY_C;

size_t q4s_gdn_cdiv(int64_t n, int64_t d) {
    return (size_t) ((n + d - 1) / d);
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
    q4s_check_kernel<q4s_k_gdn_wy_mat<NT, C>>(q, NT, "q4k_gdn_wy_mat<256, 64>");
    q4s_check_kernel<q4s_k_gdn_wy_state<NT, 1, C>>(q, NT, "q4k_gdn_wy_state<256, 1, 64>");
    q4s_check_kernel<q4s_k_gdn_wy_state<NT, 2, C>>(q, NT, "q4k_gdn_wy_state<256, 2, 64>");
    q4s_check_kernel<q4s_k_gdn_wy_state<NT, 4, C>>(q, NT, "q4k_gdn_wy_state<256, 4, 64>");
    q4s_check_kernel<q4s_k_gdn_wy_state<NT, 8, C>>(q, NT, "q4k_gdn_wy_state<256, 8, 64>");
}
