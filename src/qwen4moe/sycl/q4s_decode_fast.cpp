// Project Maya - qwen4moe
//
// sycl/q4s_decode_fast.cpp - SYCL launchers for the portable T = 1..8 fast decode kernels:
//   - fast RMSNorm, fused HC combine + RMSNorm, coalesced Q4_K HC up-mix (gpu/q4k_hcfast.h)
//   - fused GDN conv+prep + float4 scan + gated RMSNorm out (gpu/q4k_gdn_fast.h)
//   - GQA split-K fast decode attention + fast MoE router (gpu/q4k_attn_fast.h)
//   - fused routed-expert gate+up+SwiGLU + zero-quant Q4_K routed experts (gpu/q4k_moefast.h)

#include "q4s_decode_fast.h"

#include "../gpu/q4k_gemvf.h"

// Satisfy the unused CUDA/HIP launcher declarations at the bottom of the portable gpu/q4k_*fast.h headers
// without modifying shared gpu/ headers.
using q4g_stream_t = void *;
inline bool q4g_moevf_supported(uint32_t type, uint64_t row_bytes) {
    return q4s_moevf_supported(type, row_bytes);
}

#include "../gpu/q4k_attn_fast.h"
#include "../gpu/q4k_gdn_fast.h"
#include "../gpu/q4k_hcfast.h"
#include "../gpu/q4k_moefast.h"

template <int NT> class q4s_k_norm_fast;
template <int NT> class q4s_k_hc_combine_norm;
template <int NT, int TC> class q4s_k_hc_up_mix_q4k;
template <int NT> class q4s_k_gdn_conv_prep_t1;
template <int NT> class q4s_k_gdn_scan_t1;
template <int NT> class q4s_k_gdn_out_t1;
template <int NT, int GRP_C, uint32_t KT_C> class q4s_k_attn_fast;
template <int NT> class q4s_k_attn_fast_merge;
template <int NT> class q4s_k_router_fast;
template <int NT, uint32_t TYPE, int P> class q4s_k_moevf_gu_swiglu;
template <int G32> class q4s_k_moef_q4k_up;
template <int G32> class q4s_k_moef_q4k_down;

namespace {

template <int TC> void launch_hc_up_mix_q4k(sycl::queue & q, const q4a_hc_mix & a, size_t gx, size_t lds_bytes) {
    q.submit([&](sycl::handler & h) {
        q4s_lds_acc lds(q4s_lds_size(lds_bytes), h);
        h.parallel_for<q4s_k_hc_up_mix_q4k<q4k_hcfast_nt, TC>>(
            q4s_range(gx, 1, 1, q4k_hcfast_nt), [=](sycl::nd_item<3> ndi) Q4S_KERNEL(q4k_hcfast_nt) {
                q4k_hc_up_mix_q4k<q4k_hcfast_nt, TC>(q4_item(ndi), q4s_lds_ptr(lds), a);
            });
    });
}

template <int GRP_C, uint32_t KT_C> void launch_attn_fast_t(sycl::queue & q, const q4a_attn & a, size_t lds_bytes) {
    q.submit([&](sycl::handler & h) {
        q4s_lds_acc lds(q4s_lds_size(lds_bytes), h);
        h.parallel_for<q4s_k_attn_fast<q4k_attn_fast_nt, GRP_C, KT_C>>(
            q4s_range((size_t) q4a_attn_slots, (size_t) a.kv.nkv, (size_t) a.seq.T_cap, q4k_attn_fast_nt),
            [=](sycl::nd_item<3> ndi) Q4S_KERNEL(q4k_attn_fast_nt) {
                q4k_attn_fast<q4k_attn_fast_nt, GRP_C, KT_C>(q4_item(ndi), q4s_lds_ptr(lds), a);
            });
    });
}

template <uint32_t TYPE, int P>
void launch_moef_gu_t(sycl::queue & q, const q4a_moevf & g, const q4_wdesc & up, size_t gx, size_t gy,
                      size_t lds_bytes) {
    q.submit([&](sycl::handler & h) {
        q4s_lds_acc lds(q4s_lds_size(lds_bytes), h);
        h.parallel_for<q4s_k_moevf_gu_swiglu<Q4_GEMV_NT, TYPE, P>>(
            q4s_range(gx, gy, 1, Q4_GEMV_NT), [=](sycl::nd_item<3> ndi) Q4S_KERNEL(Q4_GEMV_NT) {
                q4k_moevf_gu_swiglu<Q4_GEMV_NT, TYPE, P>(q4_item(ndi), q4s_lds_ptr(lds), g, up);
            });
    });
}

template <int G32> void launch_moef_q4k_up_t(sycl::queue & q, const q4a_moe & a, size_t gx, size_t gy) {
    q.submit([&](sycl::handler & h) {
        q4s_lds_acc lds(q4s_lds_size(32u * sizeof(float)), h);
        h.parallel_for<q4s_k_moef_q4k_up<G32>>(q4s_range(gx, gy, 1, Q4_GEMV_NT),
                                               [=](sycl::nd_item<3> ndi) Q4S_KERNEL(Q4_GEMV_NT) {
                                                   q4k_moef_q4k_up<G32>(q4_item(ndi), q4s_lds_ptr(lds), a);
                                               });
    });
}

template <int G32> void launch_moef_q4k_down_t(sycl::queue & q, const q4a_moe & a, size_t gx, size_t gy) {
    q.submit([&](sycl::handler & h) {
        q4s_lds_acc lds(q4s_lds_size(16u * sizeof(float)), h);
        h.parallel_for<q4s_k_moef_q4k_down<G32>>(q4s_range(gx, gy, 1, Q4_GEMV_NT),
                                                 [=](sycl::nd_item<3> ndi) Q4S_KERNEL(Q4_GEMV_NT) {
                                                     q4k_moef_q4k_down<G32>(q4_item(ndi), q4s_lds_ptr(lds), a);
                                                 });
    });
}

}  // namespace

bool q4s_norm_fast_supported(const q4a_norm & a) {
    return a.rows > 0 && a.n >= 256 && (a.n % 4) == 0 && a.rope == nullptr && a.z == nullptr && a.post == 1.0f &&
           a.x != nullptr && a.y != nullptr;
}

void q4s_norm_fast(sycl::queue & q, const q4a_norm & a) {
    q4a_check_norm(a);
    if (a.rows == 0) {
        return;
    }
    q.submit([&](sycl::handler & h) {
        q4s_lds_acc lds(q4s_lds_size(16u * sizeof(float)), h);
        h.parallel_for<q4s_k_norm_fast<q4k_hcfast_nt>>(q4s_range((size_t) a.rows, 1, 1, q4k_hcfast_nt),
                                                       [=](sycl::nd_item<3> ndi) Q4S_KERNEL(q4k_hcfast_nt) {
                                                           q4k_norm_fast<q4k_hcfast_nt>(q4_item(ndi), q4s_lds_ptr(lds),
                                                                                        a);
                                                       });
    });
}

bool q4s_hc_combine_norm_supported(const q4a_hc_combine & c, const q4a_norm & n) {
    return c.T >= 1 && c.hc >= 1 && c.hc <= 64 && c.n_embd >= 4 && c.n_embd <= 2048 && (c.n_embd % 4) == 0 &&
           n.n == c.n_embd && n.rows == c.T * c.hc && c.ldr == c.hc * c.n_embd && n.x == c.res && n.ldx == c.n_embd &&
           n.rope == nullptr && n.z == nullptr && n.post == 1.0f && c.res != nullptr && c.blk != nullptr &&
           c.inject != nullptr && n.y != nullptr;
}

void q4s_hc_combine_norm(sycl::queue & q, const q4a_hc_combine & c, const q4a_norm & n) {
    q4a_check_hc_combine(c);
    q4a_check_norm(n);
    q.submit([&](sycl::handler & h) {
        q4s_lds_acc lds(q4s_lds_size(16u * sizeof(float)), h);
        h.parallel_for<q4s_k_hc_combine_norm<q4k_hcfast_nt>>(
            q4s_range((size_t) n.rows, 1, 1, q4k_hcfast_nt), [=](sycl::nd_item<3> ndi) Q4S_KERNEL(q4k_hcfast_nt) {
                q4k_hc_combine_norm<q4k_hcfast_nt>(q4_item(ndi), q4s_lds_ptr(lds), c, n);
            });
    });
}

bool q4s_hc_up_mix_q4k_supported(const q4a_hc_mix & a) { return q4g_hc_up_mix_q4k_supported(a); }

void q4s_hc_up_mix_q4k(sycl::queue & q, const q4a_hc_mix & a) {
    q4a_check_hc_mix(a);
    const int    tc  = a.T <= 1 ? 1 : (a.T <= 2 ? 2 : (a.T <= 4 ? 4 : 8));
    const size_t gx  = (size_t) ((a.n_embd + 7) / 8);
    const size_t lds = (size_t) (tc * 256 + 16 * tc * a.hc) * sizeof(float);
    switch (tc) {
        case 1: launch_hc_up_mix_q4k<1>(q, a, gx, lds); break;
        case 2: launch_hc_up_mix_q4k<2>(q, a, gx, lds); break;
        case 4: launch_hc_up_mix_q4k<4>(q, a, gx, lds); break;
        default: launch_hc_up_mix_q4k<8>(q, a, gx, lds); break;
    }
}

bool q4s_gdn_fast_supported(const q4a_gdn & a) { return q4g_gdn_fast_supported(a); }

void q4s_gdn_step_t1(sycl::queue & q, const q4a_gdn & a) {
    q4a_check_gdn(a, "conv");
    q4a_check_gdn(a, "scan");
    q4a_check_gdn(a, "out");
    q.submit([&](sycl::handler & h) {
        q4s_lds_acc lds(q4s_lds_size(16u * sizeof(float)), h);
        h.parallel_for<q4s_k_gdn_conv_prep_t1<q4k_gdn_fast_nt>>(
            q4s_range((size_t) (q4a_gdn_cd(a) / q4k_gdn_fast_nt), 1, 1, q4k_gdn_fast_nt),
            [=](sycl::nd_item<3> ndi) Q4S_KERNEL(q4k_gdn_fast_nt) {
                q4k_gdn_conv_prep_t1<q4k_gdn_fast_nt>(q4_item(ndi), q4s_lds_ptr(lds), a);
            });
    });
    q.submit([&](sycl::handler & h) {
        q4s_lds_acc lds(q4s_lds_size(256u * sizeof(float)), h);
        h.parallel_for<q4s_k_gdn_scan_t1<q4k_gdn_fast_nt>>(
            q4s_range((size_t) (a.Hv * 8), 1, 1, q4k_gdn_fast_nt),
            [=](sycl::nd_item<3> ndi) Q4S_KERNEL(q4k_gdn_fast_nt) {
                q4k_gdn_scan_t1<q4k_gdn_fast_nt>(q4_item(ndi), q4s_lds_ptr(lds), a);
            });
    });
    q.submit([&](sycl::handler & h) {
        q4s_lds_acc lds(q4s_lds_size(16u * sizeof(float)), h);
        h.parallel_for<q4s_k_gdn_out_t1<q4k_gdn_fast_nt>>(
            q4s_range((size_t) (a.Hv / 2), (size_t) a.seq.T_cap, 1, q4k_gdn_fast_nt),
            [=](sycl::nd_item<3> ndi) Q4S_KERNEL(q4k_gdn_fast_nt) {
                q4k_gdn_out_t1<q4k_gdn_fast_nt>(q4_item(ndi), q4s_lds_ptr(lds), a);
            });
    });
}

bool q4s_attn_fast_supported(const q4a_attn & a) { return q4g_attn_fast_supported(a); }

void q4s_attn_fast(sycl::queue & q, const q4a_attn & a0) {
    (void) q4k_attn_args_check(a0, a0.seq.T_cap);
    q4a_attn     a   = a0;
    a.t0             = 0;
    const int    grp = a.nh / a.kv.nkv;
    const size_t lds = (size_t) q4k_attn_fast_lds(grp);
    if (grp == 8 && a.kv.kv_type == q4a_kv_q8_0) {
        launch_attn_fast_t<8, q4a_kv_q8_0>(q, a, lds);
    } else if (grp == 8 && a.kv.kv_type == q4a_kv_f16) {
        launch_attn_fast_t<8, q4a_kv_f16>(q, a, lds);
    } else if (grp == 8 && a.kv.kv_type == q4a_kv_f32) {
        launch_attn_fast_t<8, q4a_kv_f32>(q, a, lds);
    } else {
        launch_attn_fast_t<0, 0xffffffffu>(q, a, lds);
    }
    q.submit([&](sycl::handler & h) {
        q4s_lds_acc lds_m(q4s_lds_size((size_t) (q4a_attn_slots * 4)), h);
        h.parallel_for<q4s_k_attn_fast_merge<q4k_attn_fast_nt>>(
            q4s_range((size_t) a.nh, (size_t) a.seq.T_cap, 1, q4k_attn_fast_nt),
            [=](sycl::nd_item<3> ndi) Q4S_KERNEL(q4k_attn_fast_nt) {
                q4k_attn_fast_merge<q4k_attn_fast_nt>(q4_item(ndi), q4s_lds_ptr(lds_m), a);
            });
    });
}

bool q4s_router_fast_supported(const q4a_router & a) { return q4g_router_fast_supported(a); }

void q4s_router_fast(sycl::queue & q, const q4a_router & a) {
    q4a_check_router(a);
    const size_t lds = (256u + 16u + 16u + 16u) * sizeof(float);
    q.submit([&](sycl::handler & h) {
        q4s_lds_acc l(q4s_lds_size(lds), h);
        h.parallel_for<q4s_k_router_fast<q4k_attn_fast_nt>>(q4s_range((size_t) a.T, 1, 1, q4k_attn_fast_nt),
                                                            [=](sycl::nd_item<3> ndi) Q4S_KERNEL(q4k_attn_fast_nt) {
                                                                q4k_router_fast<q4k_attn_fast_nt>(q4_item(ndi),
                                                                                                  q4s_lds_ptr(l), a);
                                                            });
    });
}

bool q4s_moef_gu_supported(uint32_t type, uint64_t row_bytes) { return q4g_moef_gu_supported(type, row_bytes); }

void q4s_moef_gu_swiglu(sycl::queue & q, const q4a_moevf & g, const q4_wdesc & up, int prec) {
    q4f_moe_check(g, prec, "moevf_rows");
    const size_t gx  = (size_t) ((g.mm.w.n_out + 15) / 16);
    const size_t gy  = (size_t) (g.mm.T * g.k_il);
    const size_t lds = (size_t) q4f_moe_lds(g.mm.w.row_bytes);
    switch (g.mm.w.type) {
#define Q4_CASE(T)                                                   case q4::T_##T:                                                      if (prec == 2) {                                                     launch_moef_gu_t<q4::T_##T, 2>(q, g, up, gx, gy, lds);         } else {                                                             launch_moef_gu_t<q4::T_##T, 1>(q, g, up, gx, gy, lds);         }                                                                break;
        Q4_MOEF_TYPES(Q4_CASE)
#undef Q4_CASE
        default: throw q4::error("q4s_moef_gu_swiglu: unsupported type");
    }
}

bool q4s_moef_q4k_up_supported(const q4a_moe & a) { return q4g_moef_q4k_up_supported(a); }

void q4s_moef_q4k_up(sycl::queue & q, const q4a_moe & a) {
    const int    nb  = a.n_embd / 256;
    const int    g32 = nb >= 4 ? 4 : (nb >= 2 ? 2 : 1);
    const int    rpb = 8 / g32;
    const size_t gx  = (size_t) ((a.n_ff + rpb - 1) / rpb);
    const size_t gy  = (size_t) (a.T * a.k_il);
    if (g32 == 1) {
        launch_moef_q4k_up_t<1>(q, a, gx, gy);
    } else if (g32 == 2) {
        launch_moef_q4k_up_t<2>(q, a, gx, gy);
    } else {
        launch_moef_q4k_up_t<4>(q, a, gx, gy);
    }
}

bool q4s_moef_q4k_down_supported(const q4a_moe & a) { return q4g_moef_q4k_down_supported(a); }

void q4s_moef_q4k_down(sycl::queue & q, const q4a_moe & a) {
    const int    nb  = a.n_ff / 256;
    const int    g32 = nb >= 4 ? 4 : (nb >= 2 ? 2 : 1);
    const int    rpb = 8 / g32;
    const size_t gx  = (size_t) ((a.n_embd + rpb - 1) / rpb);
    const size_t gy  = (size_t) a.T;
    if (g32 == 1) {
        launch_moef_q4k_down_t<1>(q, a, gx, gy);
    } else if (g32 == 2) {
        launch_moef_q4k_down_t<2>(q, a, gx, gy);
    } else {
        launch_moef_q4k_down_t<4>(q, a, gx, gy);
    }
}

void q4s_decode_fast_check(sycl::queue & q) {
    q4s_check_kernel<q4s_k_norm_fast<q4k_hcfast_nt>>(q, q4k_hcfast_nt, "q4k_norm_fast<256>");
    q4s_check_kernel<q4s_k_hc_combine_norm<q4k_hcfast_nt>>(q, q4k_hcfast_nt, "q4k_hc_combine_norm<256>");
    q4s_check_kernel<q4s_k_hc_up_mix_q4k<q4k_hcfast_nt, 1>>(q, q4k_hcfast_nt, "q4k_hc_up_mix_q4k<256, 1>");
    q4s_check_kernel<q4s_k_hc_up_mix_q4k<q4k_hcfast_nt, 2>>(q, q4k_hcfast_nt, "q4k_hc_up_mix_q4k<256, 2>");
    q4s_check_kernel<q4s_k_hc_up_mix_q4k<q4k_hcfast_nt, 4>>(q, q4k_hcfast_nt, "q4k_hc_up_mix_q4k<256, 4>");
    q4s_check_kernel<q4s_k_hc_up_mix_q4k<q4k_hcfast_nt, 8>>(q, q4k_hcfast_nt, "q4k_hc_up_mix_q4k<256, 8>");
    q4s_check_kernel<q4s_k_gdn_conv_prep_t1<q4k_gdn_fast_nt>>(q, q4k_gdn_fast_nt, "q4k_gdn_conv_prep_t1<256>");
    q4s_check_kernel<q4s_k_gdn_scan_t1<q4k_gdn_fast_nt>>(q, q4k_gdn_fast_nt, "q4k_gdn_scan_t1<256>");
    q4s_check_kernel<q4s_k_gdn_out_t1<q4k_gdn_fast_nt>>(q, q4k_gdn_fast_nt, "q4k_gdn_out_t1<256>");
    q4s_check_kernel<q4s_k_attn_fast<q4k_attn_fast_nt, 0, 0xffffffffu>>(q, q4k_attn_fast_nt, "q4k_attn_fast<256>");
    q4s_check_kernel<q4s_k_attn_fast<q4k_attn_fast_nt, 8, q4a_kv_q8_0>>(q, q4k_attn_fast_nt,
                                                                        "q4k_attn_fast<256, 8, q8_0>");
    q4s_check_kernel<q4s_k_attn_fast<q4k_attn_fast_nt, 8, q4a_kv_f16>>(q, q4k_attn_fast_nt,
                                                                       "q4k_attn_fast<256, 8, f16>");
    q4s_check_kernel<q4s_k_attn_fast<q4k_attn_fast_nt, 8, q4a_kv_f32>>(q, q4k_attn_fast_nt,
                                                                       "q4k_attn_fast<256, 8, f32>");
    q4s_check_kernel<q4s_k_attn_fast_merge<q4k_attn_fast_nt>>(q, q4k_attn_fast_nt, "q4k_attn_fast_merge<256>");
    q4s_check_kernel<q4s_k_router_fast<q4k_attn_fast_nt>>(q, q4k_attn_fast_nt, "q4k_router_fast<256>");
#define Q4_CASE(T)                                                                                                      q4s_check_kernel<q4s_k_moevf_gu_swiglu<Q4_GEMV_NT, q4::T_##T, 1>>(q, Q4_GEMV_NT,                                                                                                      "q4k_moevf_gu_swiglu<256, " #T ", 1>");           q4s_check_kernel<q4s_k_moevf_gu_swiglu<Q4_GEMV_NT, q4::T_##T, 2>>(q, Q4_GEMV_NT,                                                                                                      "q4k_moevf_gu_swiglu<256, " #T ", 2>");
    Q4_MOEF_TYPES(Q4_CASE)
#undef Q4_CASE
    q4s_check_kernel<q4s_k_moef_q4k_up<1>>(q, Q4_GEMV_NT, "q4k_moef_q4k_up<1>");
    q4s_check_kernel<q4s_k_moef_q4k_up<2>>(q, Q4_GEMV_NT, "q4k_moef_q4k_up<2>");
    q4s_check_kernel<q4s_k_moef_q4k_up<4>>(q, Q4_GEMV_NT, "q4k_moef_q4k_up<4>");
    q4s_check_kernel<q4s_k_moef_q4k_down<1>>(q, Q4_GEMV_NT, "q4k_moef_q4k_down<1>");
    q4s_check_kernel<q4s_k_moef_q4k_down<2>>(q, Q4_GEMV_NT, "q4k_moef_q4k_down<2>");
    q4s_check_kernel<q4s_k_moef_q4k_down<4>>(q, Q4_GEMV_NT, "q4k_moef_q4k_down<4>");
}
