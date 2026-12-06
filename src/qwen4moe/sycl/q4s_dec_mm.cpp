// Project Maya - qwen4moe
//
// sycl/q4s_dec_mm.cpp - SYCL launchers for coalesced T = 1..8 exact FP32 dense decode GEMVs and fused
// shared-expert gate+up+SwiGLU (gpu/q4k_dec_mm.h).

#include "q4s_dec_mm.h"

using q4g_stream_t = void *;

#include "../gpu/q4k_dec_mm.h"

template <int G32, int TC> class q4s_k_dec_f32;
template <int G32, int TC> class q4s_k_dec_f32_multi;
template <int G32, int TC> class q4s_k_dec_bf16;
template <int G32, int TC> class q4s_k_dec_bf16_multi;
template <int G32, int TC> class q4s_k_dec_q4k;
template <int G32, int TC> class q4s_k_dec_q4k_multi;
template <int G32, int TC> class q4s_k_dec_q5k;
template <int G32, int TC> class q4s_k_dec_q5k_multi;
template <int G32, int TC> class q4s_k_dec_q8_0;
template <int G32, int TC> class q4s_k_shexp_gu_swiglu_q5k;

namespace {

template <int G32, int TC> void launch_dec_f32(sycl::queue & q, const q4a_mm & a, size_t grid, size_t lds_bytes) {
    q.submit([&](sycl::handler & h) {
        q4s_lds_acc lds(q4s_lds_size(lds_bytes), h);
        h.parallel_for<q4s_k_dec_f32<G32, TC>>(q4s_range(grid, 1, 1, q4k_dec_nt),
                                               [=](sycl::nd_item<3> ndi) Q4S_KERNEL(q4k_dec_nt) {
                                                   q4k_dec_f32<G32, TC>(q4_item(ndi), q4s_lds_ptr(lds), a, 0);
                                               });
    });
}

template <int G32, int TC>
void launch_dec_f32_multi(sycl::queue & q, const q4a_mm & a, const q4a_mm & b, const q4a_mm & c, int s0, int s1,
                          size_t grid, size_t lds_bytes) {
    q.submit([&](sycl::handler & h) {
        q4s_lds_acc lds(q4s_lds_size(lds_bytes), h);
        h.parallel_for<q4s_k_dec_f32_multi<G32, TC>>(
            q4s_range(grid, 1, 1, q4k_dec_nt), [=](sycl::nd_item<3> ndi) Q4S_KERNEL(q4k_dec_nt) {
                q4k_dec_f32_multi<G32, TC>(q4_item(ndi), q4s_lds_ptr(lds), a, b, c, s0, s1);
            });
    });
}

template <int G32, int TC> void launch_dec_bf16(sycl::queue & q, const q4a_mm & a, size_t grid, size_t lds_bytes) {
    q.submit([&](sycl::handler & h) {
        q4s_lds_acc lds(q4s_lds_size(lds_bytes), h);
        h.parallel_for<q4s_k_dec_bf16<G32, TC>>(q4s_range(grid, 1, 1, q4k_dec_nt),
                                                [=](sycl::nd_item<3> ndi) Q4S_KERNEL(q4k_dec_nt) {
                                                    q4k_dec_bf16<G32, TC>(q4_item(ndi), q4s_lds_ptr(lds), a, 0);
                                                });
    });
}

template <int G32, int TC>
void launch_dec_bf16_multi(sycl::queue & q, const q4a_mm & a, const q4a_mm & b, const q4a_mm & c, int s0, int s1,
                           size_t grid, size_t lds_bytes) {
    q.submit([&](sycl::handler & h) {
        q4s_lds_acc lds(q4s_lds_size(lds_bytes), h);
        h.parallel_for<q4s_k_dec_bf16_multi<G32, TC>>(
            q4s_range(grid, 1, 1, q4k_dec_nt), [=](sycl::nd_item<3> ndi) Q4S_KERNEL(q4k_dec_nt) {
                q4k_dec_bf16_multi<G32, TC>(q4_item(ndi), q4s_lds_ptr(lds), a, b, c, s0, s1);
            });
    });
}

template <int G32, int TC> void launch_dec_q4k(sycl::queue & q, const q4a_mm & a, size_t grid, size_t lds_bytes) {
    q.submit([&](sycl::handler & h) {
        q4s_lds_acc lds(q4s_lds_size(lds_bytes), h);
        h.parallel_for<q4s_k_dec_q4k<G32, TC>>(q4s_range(grid, 1, 1, q4k_dec_nt),
                                               [=](sycl::nd_item<3> ndi) Q4S_KERNEL(q4k_dec_nt) {
                                                   q4k_dec_q4k<G32, TC>(q4_item(ndi), q4s_lds_ptr(lds), a, 0);
                                               });
    });
}

template <int G32, int TC>
void launch_dec_q4k_multi(sycl::queue & q, const q4a_mm & a, const q4a_mm & b, const q4a_mm & c, int s0, int s1,
                          size_t grid, size_t lds_bytes) {
    q.submit([&](sycl::handler & h) {
        q4s_lds_acc lds(q4s_lds_size(lds_bytes), h);
        h.parallel_for<q4s_k_dec_q4k_multi<G32, TC>>(
            q4s_range(grid, 1, 1, q4k_dec_nt), [=](sycl::nd_item<3> ndi) Q4S_KERNEL(q4k_dec_nt) {
                q4k_dec_q4k_multi<G32, TC>(q4_item(ndi), q4s_lds_ptr(lds), a, b, c, s0, s1);
            });
    });
}

template <int G32, int TC> void launch_dec_q5k(sycl::queue & q, const q4a_mm & a, size_t grid, size_t lds_bytes) {
    q.submit([&](sycl::handler & h) {
        q4s_lds_acc lds(q4s_lds_size(lds_bytes), h);
        h.parallel_for<q4s_k_dec_q5k<G32, TC>>(q4s_range(grid, 1, 1, q4k_dec_nt),
                                               [=](sycl::nd_item<3> ndi) Q4S_KERNEL(q4k_dec_nt) {
                                                   q4k_dec_q5k<G32, TC>(q4_item(ndi), q4s_lds_ptr(lds), a, 0);
                                               });
    });
}

template <int G32, int TC>
void launch_dec_q5k_multi(sycl::queue & q, const q4a_mm & a, const q4a_mm & b, const q4a_mm & c, int s0, int s1,
                          size_t grid, size_t lds_bytes) {
    q.submit([&](sycl::handler & h) {
        q4s_lds_acc lds(q4s_lds_size(lds_bytes), h);
        h.parallel_for<q4s_k_dec_q5k_multi<G32, TC>>(
            q4s_range(grid, 1, 1, q4k_dec_nt), [=](sycl::nd_item<3> ndi) Q4S_KERNEL(q4k_dec_nt) {
                q4k_dec_q5k_multi<G32, TC>(q4_item(ndi), q4s_lds_ptr(lds), a, b, c, s0, s1);
            });
    });
}

template <int G32, int TC> void launch_dec_q8_0(sycl::queue & q, const q4a_mm & a, size_t grid, size_t lds_bytes) {
    q.submit([&](sycl::handler & h) {
        q4s_lds_acc lds(q4s_lds_size(lds_bytes), h);
        h.parallel_for<q4s_k_dec_q8_0<G32, TC>>(q4s_range(grid, 1, 1, q4k_dec_nt),
                                                [=](sycl::nd_item<3> ndi) Q4S_KERNEL(q4k_dec_nt) {
                                                    q4k_dec_q8_0<G32, TC>(q4_item(ndi), q4s_lds_ptr(lds), a);
                                                });
    });
}

template <int G32, int TC>
void launch_shexp_q5k(sycl::queue & q, const q4a_mm & gate, const q4a_mm & up, float * y, size_t grid,
                      size_t lds_bytes) {
    q.submit([&](sycl::handler & h) {
        q4s_lds_acc lds(q4s_lds_size(lds_bytes), h);
        h.parallel_for<q4s_k_shexp_gu_swiglu_q5k<G32, TC>>(
            q4s_range(grid, 1, 1, q4k_dec_nt), [=](sycl::nd_item<3> ndi) Q4S_KERNEL(q4k_dec_nt) {
                q4k_shexp_gu_swiglu_q5k<G32, TC>(q4_item(ndi), q4s_lds_ptr(lds), gate, up, y);
            });
    });
}

}  // namespace

bool q4s_dec_mm_supported(const q4a_mm & a) { return q4g_dec_mm_supported(a); }

void q4s_dec_mm(sycl::queue & q, const q4a_mm & a) {
    q4a_check_mm(a, "gemv");
    const int    tc  = q4_gemv_tc(a.T);
    const size_t lds = (size_t) (16 * tc) * sizeof(float);
    if (a.w.type == q4::T_F32) {
        const int    g32  = a.w.n_out >= 2048 ? 1 : 4;
        const int    rpb  = 8 / g32;
        const size_t grid = (size_t) ((a.w.n_out + rpb - 1) / rpb);
#define Q4S_DF32(TC)                                             if (g32 == 1) {                                                  launch_dec_f32<1, TC>(q, a, grid, lds);                  } else {                                                         launch_dec_f32<4, TC>(q, a, grid, lds);                  }
        switch (tc) {
            case 1: Q4S_DF32(1); break;
            case 2: Q4S_DF32(2); break;
            case 4: Q4S_DF32(4); break;
            default: Q4S_DF32(8); break;
        }
#undef Q4S_DF32
    } else if (a.w.type == q4::T_BF16) {
        const int    g32  = a.w.n_out >= 2048 ? 1 : 4;
        const int    rpb  = 8 / g32;
        const size_t grid = (size_t) ((a.w.n_out + rpb - 1) / rpb);
#define Q4S_DBF16(TC)                                            if (g32 == 1) {                                                  launch_dec_bf16<1, TC>(q, a, grid, lds);                 } else {                                                         launch_dec_bf16<4, TC>(q, a, grid, lds);                 }
        switch (tc) {
            case 1: Q4S_DBF16(1); break;
            case 2: Q4S_DBF16(2); break;
            case 4: Q4S_DBF16(4); break;
            default: Q4S_DBF16(8); break;
        }
#undef Q4S_DBF16
    } else if (a.w.type == q4::T_Q4_K) {
        const int    nb   = a.w.n_in / 256;
        const int    g32  = a.w.n_out >= 4096 ? 1 : (nb >= 4 ? 4 : (nb >= 2 ? 2 : 1));
        const int    rpb  = 8 / g32;
        const size_t grid = (size_t) ((a.w.n_out + rpb - 1) / rpb);
        const size_t qlds = (g32 == 1 ? (size_t) (256 * tc) : (size_t) (16 * tc)) * sizeof(float);
#define Q4S_DQ4K(TC)                                             if (g32 == 1) {                                                  launch_dec_q4k<1, TC>(q, a, grid, qlds);                 } else if (g32 == 2) {                                           launch_dec_q4k<2, TC>(q, a, grid, qlds);                 } else {                                                         launch_dec_q4k<4, TC>(q, a, grid, qlds);                 }
        switch (tc) {
            case 1: Q4S_DQ4K(1); break;
            case 2: Q4S_DQ4K(2); break;
            case 4: Q4S_DQ4K(4); break;
            default: Q4S_DQ4K(8); break;
        }
#undef Q4S_DQ4K
    } else if (a.w.type == q4::T_Q5_K) {
        const int    nb   = a.w.n_in / 256;
        const int    g32  = a.w.n_out >= 4096 ? 1 : (nb >= 4 ? 4 : (nb >= 2 ? 2 : 1));
        const int    rpb  = 8 / g32;
        const size_t grid = (size_t) ((a.w.n_out + rpb - 1) / rpb);
#define Q4S_DQ5K(TC)                                             if (g32 == 1) {                                                  launch_dec_q5k<1, TC>(q, a, grid, lds);                  } else if (g32 == 2) {                                           launch_dec_q5k<2, TC>(q, a, grid, lds);                  } else {                                                         launch_dec_q5k<4, TC>(q, a, grid, lds);                  }
        switch (tc) {
            case 1: Q4S_DQ5K(1); break;
            case 2: Q4S_DQ5K(2); break;
            case 4: Q4S_DQ5K(4); break;
            default: Q4S_DQ5K(8); break;
        }
#undef Q4S_DQ5K
    } else if (a.w.type == q4::T_Q8_0) {
        const size_t grid = (size_t) a.w.n_out;
        switch (tc) {
            case 1: launch_dec_q8_0<8, 1>(q, a, grid, lds); break;
            case 2: launch_dec_q8_0<8, 2>(q, a, grid, lds); break;
            case 4: launch_dec_q8_0<8, 4>(q, a, grid, lds); break;
            default: launch_dec_q8_0<8, 8>(q, a, grid, lds); break;
        }
    } else {
        throw q4::error("q4s_dec_mm: unsupported type");
    }
}

bool q4s_dec_mm_multi_supported(const q4a_mm * a, int n) { return q4g_dec_mm_multi_supported(a, n); }

void q4s_dec_mm_multi(sycl::queue & q, const q4a_mm * a, int n) {
    q4a_mm b[3]    = {};
    int    tot_out = 0;
    for (int i = 0; i < n; ++i) {
        q4a_check_mm(a[i], "gemv");
        b[i]     = a[i];
        tot_out += a[i].w.n_out;
    }
    const uint32_t ty  = a[0].w.type;
    const int      tc  = q4_gemv_tc(a[0].T);
    const size_t   lds = (size_t) (16 * tc) * sizeof(float);
    if (ty == q4::T_F32) {
        const int    g32  = tot_out >= 2048 ? 1 : 4;
        const int    rpb  = 8 / g32;
        const int    s0   = (b[0].w.n_out + rpb - 1) / rpb;
        const int    s1   = (b[1].w.n_out + rpb - 1) / rpb;
        const int    s2   = n == 3 ? (b[2].w.n_out + rpb - 1) / rpb : 0;
        const size_t grid = (size_t) (s0 + s1 + s2);
#define Q4S_DM_F32(TC)                                                              if (g32 == 1) {                                                                     launch_dec_f32_multi<1, TC>(q, b[0], b[1], b[2], s0, s1, grid, lds);        } else {                                                                            launch_dec_f32_multi<4, TC>(q, b[0], b[1], b[2], s0, s1, grid, lds);        }
        switch (tc) {
            case 1: Q4S_DM_F32(1); break;
            case 2: Q4S_DM_F32(2); break;
            case 4: Q4S_DM_F32(4); break;
            default: Q4S_DM_F32(8); break;
        }
#undef Q4S_DM_F32
    } else if (ty == q4::T_BF16) {
        const int    g32  = tot_out >= 2048 ? 1 : 4;
        const int    rpb  = 8 / g32;
        const int    s0   = (b[0].w.n_out + rpb - 1) / rpb;
        const int    s1   = (b[1].w.n_out + rpb - 1) / rpb;
        const int    s2   = n == 3 ? (b[2].w.n_out + rpb - 1) / rpb : 0;
        const size_t grid = (size_t) (s0 + s1 + s2);
#define Q4S_DM_BF16(TC)                                                             if (g32 == 1) {                                                                     launch_dec_bf16_multi<1, TC>(q, b[0], b[1], b[2], s0, s1, grid, lds);       } else {                                                                            launch_dec_bf16_multi<4, TC>(q, b[0], b[1], b[2], s0, s1, grid, lds);       }
        switch (tc) {
            case 1: Q4S_DM_BF16(1); break;
            case 2: Q4S_DM_BF16(2); break;
            case 4: Q4S_DM_BF16(4); break;
            default: Q4S_DM_BF16(8); break;
        }
#undef Q4S_DM_BF16
    } else if (ty == q4::T_Q4_K) {
        const int    nb   = a[0].w.n_in / 256;
        const int    g32  = tot_out >= 4096 ? 1 : (nb >= 4 ? 4 : (nb >= 2 ? 2 : 1));
        const int    rpb  = 8 / g32;
        const int    s0   = (b[0].w.n_out + rpb - 1) / rpb;
        const int    s1   = (b[1].w.n_out + rpb - 1) / rpb;
        const int    s2   = n == 3 ? (b[2].w.n_out + rpb - 1) / rpb : 0;
        const size_t grid = (size_t) (s0 + s1 + s2);
        const size_t qlds = (g32 == 1 ? (size_t) (256 * tc) : (size_t) (16 * tc)) * sizeof(float);
#define Q4S_DM_Q4K(TC)                                                              if (g32 == 1) {                                                                     launch_dec_q4k_multi<1, TC>(q, b[0], b[1], b[2], s0, s1, grid, qlds);       } else if (g32 == 2) {                                                              launch_dec_q4k_multi<2, TC>(q, b[0], b[1], b[2], s0, s1, grid, qlds);       } else {                                                                            launch_dec_q4k_multi<4, TC>(q, b[0], b[1], b[2], s0, s1, grid, qlds);       }
        switch (tc) {
            case 1: Q4S_DM_Q4K(1); break;
            case 2: Q4S_DM_Q4K(2); break;
            case 4: Q4S_DM_Q4K(4); break;
            default: Q4S_DM_Q4K(8); break;
        }
#undef Q4S_DM_Q4K
    } else if (ty == q4::T_Q5_K) {
        const int    nb   = a[0].w.n_in / 256;
        const int    g32  = tot_out >= 4096 ? 1 : (nb >= 4 ? 4 : (nb >= 2 ? 2 : 1));
        const int    rpb  = 8 / g32;
        const int    s0   = (b[0].w.n_out + rpb - 1) / rpb;
        const int    s1   = (b[1].w.n_out + rpb - 1) / rpb;
        const int    s2   = n == 3 ? (b[2].w.n_out + rpb - 1) / rpb : 0;
        const size_t grid = (size_t) (s0 + s1 + s2);
#define Q4S_DM_Q5K(TC)                                                              if (g32 == 1) {                                                                     launch_dec_q5k_multi<1, TC>(q, b[0], b[1], b[2], s0, s1, grid, lds);        } else if (g32 == 2) {                                                              launch_dec_q5k_multi<2, TC>(q, b[0], b[1], b[2], s0, s1, grid, lds);        } else {                                                                            launch_dec_q5k_multi<4, TC>(q, b[0], b[1], b[2], s0, s1, grid, lds);        }
        switch (tc) {
            case 1: Q4S_DM_Q5K(1); break;
            case 2: Q4S_DM_Q5K(2); break;
            case 4: Q4S_DM_Q5K(4); break;
            default: Q4S_DM_Q5K(8); break;
        }
#undef Q4S_DM_Q5K
    } else {
        throw q4::error("q4s_dec_mm_multi: unsupported type");
    }
}

bool q4s_shexp_gu_swiglu_supported(const q4a_mm & gate, const q4a_mm & up, const float * y) {
    return q4g_shexp_gu_swiglu_supported(gate, up, y);
}

void q4s_shexp_gu_swiglu(sycl::queue & q, const q4a_mm & gate, const q4a_mm & up, float * y) {
    q4a_check_mm(gate, "gemv");
    q4a_check_mm(up, "gemv");
    const int    tc   = q4_gemv_tc(gate.T);
    const int    rpb  = 2;
    const size_t grid = (size_t) ((gate.w.n_out + rpb - 1) / rpb);
    const size_t lds  = (size_t) (32 * tc) * sizeof(float);
    switch (tc) {
        case 1: launch_shexp_q5k<4, 1>(q, gate, up, y, grid, lds); break;
        case 2: launch_shexp_q5k<4, 2>(q, gate, up, y, grid, lds); break;
        case 4: launch_shexp_q5k<4, 4>(q, gate, up, y, grid, lds); break;
        default: launch_shexp_q5k<4, 8>(q, gate, up, y, grid, lds); break;
    }
}

void q4s_dec_mm_check(sycl::queue & q) {
#define Q4S_DEC_CHK_TC(K, G, NAME)                                          q4s_check_kernel<K<G, 1>>(q, q4k_dec_nt, NAME "<" #G ", 1>");           q4s_check_kernel<K<G, 2>>(q, q4k_dec_nt, NAME "<" #G ", 2>");           q4s_check_kernel<K<G, 4>>(q, q4k_dec_nt, NAME "<" #G ", 4>");           q4s_check_kernel<K<G, 8>>(q, q4k_dec_nt, NAME "<" #G ", 8>");
    Q4S_DEC_CHK_TC(q4s_k_dec_f32, 1, "q4k_dec_f32")
    Q4S_DEC_CHK_TC(q4s_k_dec_f32, 4, "q4k_dec_f32")
    Q4S_DEC_CHK_TC(q4s_k_dec_f32_multi, 1, "q4k_dec_f32_multi")
    Q4S_DEC_CHK_TC(q4s_k_dec_f32_multi, 4, "q4k_dec_f32_multi")
    Q4S_DEC_CHK_TC(q4s_k_dec_bf16, 1, "q4k_dec_bf16")
    Q4S_DEC_CHK_TC(q4s_k_dec_bf16, 4, "q4k_dec_bf16")
    Q4S_DEC_CHK_TC(q4s_k_dec_bf16_multi, 1, "q4k_dec_bf16_multi")
    Q4S_DEC_CHK_TC(q4s_k_dec_bf16_multi, 4, "q4k_dec_bf16_multi")
    Q4S_DEC_CHK_TC(q4s_k_dec_q4k, 1, "q4k_dec_q4k")
    Q4S_DEC_CHK_TC(q4s_k_dec_q4k, 2, "q4k_dec_q4k")
    Q4S_DEC_CHK_TC(q4s_k_dec_q4k, 4, "q4k_dec_q4k")
    Q4S_DEC_CHK_TC(q4s_k_dec_q4k_multi, 1, "q4k_dec_q4k_multi")
    Q4S_DEC_CHK_TC(q4s_k_dec_q4k_multi, 2, "q4k_dec_q4k_multi")
    Q4S_DEC_CHK_TC(q4s_k_dec_q4k_multi, 4, "q4k_dec_q4k_multi")
    Q4S_DEC_CHK_TC(q4s_k_dec_q5k, 1, "q4k_dec_q5k")
    Q4S_DEC_CHK_TC(q4s_k_dec_q5k, 2, "q4k_dec_q5k")
    Q4S_DEC_CHK_TC(q4s_k_dec_q5k, 4, "q4k_dec_q5k")
    Q4S_DEC_CHK_TC(q4s_k_dec_q5k_multi, 1, "q4k_dec_q5k_multi")
    Q4S_DEC_CHK_TC(q4s_k_dec_q5k_multi, 2, "q4k_dec_q5k_multi")
    Q4S_DEC_CHK_TC(q4s_k_dec_q5k_multi, 4, "q4k_dec_q5k_multi")
    Q4S_DEC_CHK_TC(q4s_k_dec_q8_0, 8, "q4k_dec_q8_0")
    Q4S_DEC_CHK_TC(q4s_k_shexp_gu_swiglu_q5k, 4, "q4k_shexp_gu_swiglu_q5k")
#undef Q4S_DEC_CHK_TC
}
