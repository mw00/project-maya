// SPDX-License-Identifier: Apache-2.0
// Spec: docs/maya-core/spec/backend-table.md
// Project Maya - Maya-Core
//
// gpu/q4g_gemvp.cu - the CUDA / HIP / emulation entry point and launcher of two or three independent fast GEMVs in
// one grid (gpu/q4k_gemvp.h).
//
//   void q4g_gemv_multi(q4g_stream_t s, const q4a_mm * a, int n, int prec)
//        n = 2 or 3 plain projections that share the weight type, n_in, T and the activation rows; each keeps its own
//        plan, so different row counts (q, k, v) and strided outputs are fine. Grid: the sum of the plans'.
//   void q4g_gemv_multi_check()   at context creation (rule R4): every instance runs NT threads on this device
//
// A bad set (q4g_mm_multi_supported / q4f_check) throws q4::error before anything is queued.
//
#include "q4k_gemvp.h"

#include <string>

template <int NT, uint32_t TYPE, int TC, int P>
__global__ void Q4_CUDA_LB(NT, 1) q4k_gemvm_entry(const q4a_gemvf a, const q4a_gemvf b, const q4a_gemvf c, int s0,
                                                     int s1) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_gemvm<NT, TYPE, TC, P>(q4_item(), lds, a, b, c, s0, s1);
}

#if (defined(Q4_GPU_CUDA) || defined(Q4_GPU_HIP)) && !defined(Q4_GPU_EMU)
template <int NT, uint32_t TYPE, int P, int TC>
__global__ void Q4_CUDA_LB(NT, 8) q4k_gemvm_direct_entry(const q4a_mm a, const q4a_mm b, const q4a_mm c, int s0,
                                                            int s1) {
    const q4_item it;
    const int     bx = it.bx();
    if (bx < s0) {
        q4k_gemvf_direct<NT, TYPE, P, TC, 1>(it, a, 0);
    } else if (bx < s0 + s1) {
        q4k_gemvf_direct<NT, TYPE, P, TC, 1>(it, b, s0);
    } else {
        q4k_gemvf_direct<NT, TYPE, P, TC, 1>(it, c, s0 + s1);
    }
}
template <int NT, int P, int TC = 1>
__global__ void Q4_CUDA_LB(NT, 8) q4k_gemvm_direct_q8_r2_entry(const q4a_mm a, const q4a_mm b, const q4a_mm c, int s0,
                                                                 int s1) {
    const q4_item it;
    const int     bx = it.bx();
    if (bx < s0) {
        q4k_gemvf_direct_q8_r2<NT, P, TC>(it, a, 0);
    } else if (bx < s0 + s1) {
        q4k_gemvf_direct_q8_r2<NT, P, TC>(it, b, s0);
    } else {
        q4k_gemvf_direct_q8_r2<NT, P, TC>(it, c, s0 + s1);
    }
}
template <int NT, int P, int G>
__global__ void Q4_CUDA_LB(NT, 8)
q4k_gemvm_direct_q6k_r4_entry(const q4a_mm a, const q4a_mm b, const q4a_mm c, const q4a_mm d, int s0, int s1, int s2) {
    const q4_item it;
    const int     bx = it.bx();
    if (bx < s0) {
        q4k_gemvf_direct_q6k_r4<NT, P, G>(it, a, 0);
    } else if (bx < s0 + s1) {
        q4k_gemvf_direct_q6k_r4<NT, P, G>(it, b, s0);
    } else if (bx < s0 + s1 + s2) {
        q4k_gemvf_direct_q6k_r4<NT, P, G>(it, c, s0 + s1);
    } else {
        q4k_gemvf_direct_q6k_r4<NT, P, G>(it, d, s0 + s1 + s2);
    }
}
template <int NT, int P, int TC, int G>
__global__ void Q4_CUDA_LB(NT, 8)
q4k_gemvm_direct_q6k_r2_entry(const q4a_mm a, const q4a_mm b, const q4a_mm c, const q4a_mm d, int s0, int s1, int s2) {
    const q4_item it;
    const int     bx = it.bx();
    if (bx < s0) {
        q4k_gemvf_direct_q6k_r2<NT, P, TC, G>(it, a, 0);
    } else if (bx < s0 + s1) {
        q4k_gemvf_direct_q6k_r2<NT, P, TC, G>(it, b, s0);
    } else if (bx < s0 + s1 + s2) {
        q4k_gemvf_direct_q6k_r2<NT, P, TC, G>(it, c, s0 + s1);
    } else {
        q4k_gemvf_direct_q6k_r2<NT, P, TC, G>(it, d, s0 + s1 + s2);
    }
}
template <int NT, int P, int TC, int G>
__global__ void Q4_CUDA_LB(NT, 4)
q4k_gemvm_direct_q6k_r2_lds_entry(const q4a_mm a, const q4a_mm b, const q4a_mm c, const q4a_mm d, int s0, int s1, int s2) {
    const q4_item it;
    const int     bx = it.bx();
    if (bx < s0) {
        q4k_gemvf_direct_q6k_r2_lds<NT, P, TC, G>(it, a, 0);
    } else if (bx < s0 + s1) {
        q4k_gemvf_direct_q6k_r2_lds<NT, P, TC, G>(it, b, s0);
    } else if (bx < s0 + s1 + s2) {
        q4k_gemvf_direct_q6k_r2_lds<NT, P, TC, G>(it, c, s0 + s1);
    } else {
        q4k_gemvf_direct_q6k_r2_lds<NT, P, TC, G>(it, d, s0 + s1 + s2);
    }
}

namespace {
struct q4g_gemvp_caps_t {
    int n_cu      = 0;
    int warp_size = 32;
};

q4g_gemvp_caps_t q4g_gemvp_dev_caps() {
    int dev = 0;
    if (Q4G(GetDevice)(&dev) != Q4G(Success) || dev < 0 || dev >= 64) {
        return {};
    }
    static q4g_gemvp_caps_t cache[64] = {};
    if (cache[dev].n_cu > 0) {
        return cache[dev];
    }
    q4g_device_prop_t p{};
    q4g_gemvp_caps_t  c{};
    if (Q4G(GetDeviceProperties)(&p, dev) == Q4G(Success)) {
        c.n_cu      = p.multiProcessorCount > 0 ? p.multiProcessorCount : 40;
        c.warp_size = p.warpSize > 0 ? p.warpSize : 32;
    } else {
        (void) Q4G(GetLastError)();
        c.n_cu      = 40;
        c.warp_size = 32;
    }
    cache[dev] = c;
    return c;
}
}  // namespace
#endif

namespace {

template <uint32_t TYPE, int P>
void q4g_gemvm_t(q4g_stream_t s, const q4a_gemvf & a, const q4a_gemvf & b, const q4a_gemvf & c, int lds, int s0,
                 int s1, int grid) {
    void (*k)(const q4a_gemvf, const q4a_gemvf, const q4a_gemvf, int, int) = nullptr;
    switch (q4_gemv_tc(a.mm.T)) {
        case 1: k = &q4k_gemvm_entry<Q4_GEMV_NT, TYPE, 1, P>; break;
        case 2: k = &q4k_gemvm_entry<Q4_GEMV_NT, TYPE, 2, P>; break;
        case 4: k = &q4k_gemvm_entry<Q4_GEMV_NT, TYPE, 4, P>; break;
        default: k = &q4k_gemvm_entry<Q4_GEMV_NT, TYPE, 8, P>; break;
    }
    Q4_LAUNCH(k, dim3((unsigned) grid), dim3((unsigned) Q4_GEMV_NT), (size_t) lds, s, a, b, c, s0, s1);
}

q4a_gemvf q4g_gemvm_args(const q4a_mm & a, const q4f_plan & p) {
    q4a_gemvf g{};
    g.mm    = a;
    g.G     = p.G;
    g.nck   = p.nck;
    g.stage = p.stage;
    g.tpw   = p.tpw;
    return g;
}

}  // namespace

void q4g_gemv_multi(q4g_stream_t s, const q4a_mm * a, int n, int prec, int scale_cu) {
    if (!q4g_mm_multi_supported(a, n)) {
        throw q4::error("q4g_gemv_multi: the projections must share one type, n_in, T and the input rows, with a "
                        "plain epilogue and distinct outputs");
    }
#if (defined(Q4_GPU_CUDA) || defined(Q4_GPU_HIP)) && !defined(Q4_GPU_EMU)
    const bool mdirect_shape =
        (a[0].w.type == q4::T_Q8_0) ? ((a[0].w.n_in % 32) == 0 && a[0].w.n_in >= 512)
                                    : ((a[0].w.n_in % 256) == 0);
    if (a[0].T >= 1 && a[0].T <= 8 && mdirect_shape &&
        (a[0].w.type == q4::T_Q4_K || a[0].w.type == q4::T_Q5_K || a[0].w.type == q4::T_Q6_K ||
         a[0].w.type == q4::T_Q8_0)) {
        int total_rows = 0;
        int sp[4]      = {0, 0, 0, 0};
        for (int i = 0; i < n; ++i) {
            q4f_check(a[i], prec, "gemv_multi");
            total_rows += a[i].w.n_out;
            sp[i] = (a[i].w.n_out + 3) / 4;
        }
        if (a[0].w.type == q4::T_Q6_K && total_rows >= 512) {
            const int              tc     = q4_gemv_tc(a[0].T);
            const q4a_mm           b2     = n >= 3 ? a[2] : q4a_mm{};
            const q4a_mm           b3     = n == 4 ? a[3] : q4a_mm{};
            const q4g_gemvp_caps_t dc     = q4g_gemvp_dev_caps();
            const bool             g2_q6k = q4f_q6k_use_g2(total_rows, a[0].w.n_in, scale_cu, dc.n_cu, dc.warp_size);
            if (tc == 1) {
                if (a[0].w.n_in <= 16384) {
                    const int  rpb   = g2_q6k ? 8 : 16;
                    int        s4[4] = {0, 0, 0, 0};
                    for (int i = 0; i < n; ++i) s4[i] = (a[i].w.n_out + rpb - 1) / rpb;
                    const unsigned gr = (unsigned) (s4[0] + s4[1] + s4[2] + s4[3]);
                    auto * k4 = g2_q6k
                        ? (prec == 2 ? &q4k_gemvm_direct_q6k_r4_entry<64, 2, 2> : &q4k_gemvm_direct_q6k_r4_entry<64, 1, 2>)
                        : (prec == 2 ? &q4k_gemvm_direct_q6k_r4_entry<64, 2, 1> : &q4k_gemvm_direct_q6k_r4_entry<64, 1, 1>);
                    Q4_LAUNCH(k4, dim3(gr), dim3(64u), 0u, s, a[0], a[1], b2, b3, s4[0], s4[1], s4[2]);
                } else {
                    const int  rpb   = g2_q6k ? 4 : 8;
                    int        s4[4] = {0, 0, 0, 0};
                    for (int i = 0; i < n; ++i) s4[i] = (a[i].w.n_out + rpb - 1) / rpb;
                    const unsigned gr = (unsigned) (s4[0] + s4[1] + s4[2] + s4[3]);
                    auto * k2 = g2_q6k
                        ? (prec == 2 ? &q4k_gemvm_direct_q6k_r2_entry<64, 2, 1, 2> : &q4k_gemvm_direct_q6k_r2_entry<64, 1, 1, 2>)
                        : (prec == 2 ? &q4k_gemvm_direct_q6k_r2_entry<64, 2, 1, 1> : &q4k_gemvm_direct_q6k_r2_entry<64, 1, 1, 1>);
                    Q4_LAUNCH(k2, dim3(gr), dim3(64u), 0u, s, a[0], a[1], b2, b3, s4[0], s4[1], s4[2]);
                }
                Q4G_CHECK(Q4G(GetLastError)());
                return;
            } else {
                const int  rpb   = g2_q6k ? 8 : 16;
                int        s4[4] = {0, 0, 0, 0};
                for (int i = 0; i < n; ++i) s4[i] = (a[i].w.n_out + rpb - 1) / rpb;
                const unsigned gr = (unsigned) (s4[0] + s4[1] + s4[2] + s4[3]);
                void (*kl)(const q4a_mm, const q4a_mm, const q4a_mm, const q4a_mm, int, int, int) = nullptr;
                if (tc == 2) {
                    kl = g2_q6k
                        ? (prec == 2 ? &q4k_gemvm_direct_q6k_r2_lds_entry<128, 2, 2, 2> : &q4k_gemvm_direct_q6k_r2_lds_entry<128, 1, 2, 2>)
                        : (prec == 2 ? &q4k_gemvm_direct_q6k_r2_lds_entry<128, 2, 2, 1> : &q4k_gemvm_direct_q6k_r2_lds_entry<128, 1, 2, 1>);
                } else if (tc == 4) {
                    kl = g2_q6k
                        ? (prec == 2 ? &q4k_gemvm_direct_q6k_r2_lds_entry<128, 2, 4, 2> : &q4k_gemvm_direct_q6k_r2_lds_entry<128, 1, 4, 2>)
                        : (prec == 2 ? &q4k_gemvm_direct_q6k_r2_lds_entry<128, 2, 4, 1> : &q4k_gemvm_direct_q6k_r2_lds_entry<128, 1, 4, 1>);
                } else {
                    kl = g2_q6k
                        ? (prec == 2 ? &q4k_gemvm_direct_q6k_r2_lds_entry<128, 2, 8, 2> : &q4k_gemvm_direct_q6k_r2_lds_entry<128, 1, 8, 2>)
                        : (prec == 2 ? &q4k_gemvm_direct_q6k_r2_lds_entry<128, 2, 8, 1> : &q4k_gemvm_direct_q6k_r2_lds_entry<128, 1, 8, 1>);
                }
                Q4_LAUNCH(kl, dim3(gr), dim3(128u), 0u, s, a[0], a[1], b2, b3, s4[0], s4[1], s4[2]);
                Q4G_CHECK(Q4G(GetLastError)());
                return;
            }
        }
        if (n <= 3 && total_rows >= 512) {
            const int    tc = q4_gemv_tc(a[0].T);
            const q4a_mm b2 = n == 3 ? a[2] : q4a_mm{};
            if (a[0].w.type == q4::T_Q8_0) {
                int sp2[3] = {0, 0, 0};
                for (int i = 0; i < n; ++i) sp2[i] = (a[i].w.n_out + 7) / 8;
                const unsigned grid2 = (unsigned) (sp2[0] + sp2[1] + sp2[2]);
                void (*km2)(const q4a_mm, const q4a_mm, const q4a_mm, int, int) = nullptr;
                if (tc == 1) {
                    km2 = prec == 2 ? &q4k_gemvm_direct_q8_r2_entry<64, 2, 1> : &q4k_gemvm_direct_q8_r2_entry<64, 1, 1>;
                } else if (tc == 2) {
                    km2 = prec == 2 ? &q4k_gemvm_direct_q8_r2_entry<64, 2, 2> : &q4k_gemvm_direct_q8_r2_entry<64, 1, 2>;
                } else if (tc == 4) {
                    km2 = prec == 2 ? &q4k_gemvm_direct_q8_r2_entry<64, 2, 4> : &q4k_gemvm_direct_q8_r2_entry<64, 1, 4>;
                } else {
                    km2 = prec == 2 ? &q4k_gemvm_direct_q8_r2_entry<64, 2, 8> : &q4k_gemvm_direct_q8_r2_entry<64, 1, 8>;
                }
                Q4_LAUNCH(km2, dim3(grid2), dim3(64u), 0u, s, a[0], a[1], b2, sp2[0], sp2[1]);
                Q4G_CHECK(Q4G(GetLastError)());
                return;
            }
            const unsigned grid = (unsigned) (sp[0] + sp[1] + sp[2]);
            void (*k)(const q4a_mm, const q4a_mm, const q4a_mm, int, int) = nullptr;
#define Q4_MDIRECT_PICK(T)                                                                                  \
    case q4::T_##T:                                                                                         \
        if (tc == 1) {                                                                                      \
            k = prec == 2 ? &q4k_gemvm_direct_entry<64, q4::T_##T, 2, 1>                                    \
                          : &q4k_gemvm_direct_entry<64, q4::T_##T, 1, 1>;                                   \
        } else if (tc == 2) {                                                                               \
            k = prec == 2 ? &q4k_gemvm_direct_entry<64, q4::T_##T, 2, 2>                                    \
                          : &q4k_gemvm_direct_entry<64, q4::T_##T, 1, 2>;                                   \
        } else if (tc == 4) {                                                                               \
            k = prec == 2 ? &q4k_gemvm_direct_entry<64, q4::T_##T, 2, 4>                                    \
                          : &q4k_gemvm_direct_entry<64, q4::T_##T, 1, 4>;                                   \
        } else {                                                                                            \
            k = prec == 2 ? &q4k_gemvm_direct_entry<64, q4::T_##T, 2, 8>                                    \
                          : &q4k_gemvm_direct_entry<64, q4::T_##T, 1, 8>;                                   \
        }                                                                                                   \
        break;
            switch (a[0].w.type) {
                Q4_MDIRECT_PICK(Q4_K)
                Q4_MDIRECT_PICK(Q5_K)
                Q4_MDIRECT_PICK(Q6_K)
                Q4_MDIRECT_PICK(Q8_0)
                default: break;
            }
#undef Q4_MDIRECT_PICK
            Q4_LAUNCH(k, dim3(grid), dim3(64u), 0u, s, a[0], a[1], b2, sp[0], sp[1]);
            Q4G_CHECK(Q4G(GetLastError)());
            return;
        }
    }
#endif
    if (n == 4) {
        q4g_gemv_multi(s, a, 2, prec, scale_cu);
        q4g_gemv_multi(s, a + 2, 2, prec, scale_cu);
        return;
    }
    q4f_plan p[3] = {};
    q4a_gemvf g[3] = {};
    int       lds = 0, split[3] = {0, 0, 0}, grid = 0;
    for (int i = 0; i < n; ++i) {
        p[i] = q4f_plan_of(a[i], q4_gemv_tc(a[i].T), 0, 0, 0, scale_cu);
        q4f_check(a[i], prec, "gemv_multi", &p[i]);
        g[i] = q4g_gemvm_args(a[i], p[i]);
        lds  = p[i].lds > lds ? p[i].lds : lds;
        split[i] = p[i].grid;
        grid += p[i].grid;
    }
    if (grid <= 0) {
        throw q4::error("q4g_gemv_multi: the projections have no work-groups");
    }
    switch (a[0].w.type) {
#define Q4_CASE(T)                                                                                              \
    case q4::T_##T:                                                                                             \
        prec == 2 ? q4g_gemvm_t<q4::T_##T, 2>(s, g[0], g[1], g[2], lds, split[0], split[1], grid)              \
                  : q4g_gemvm_t<q4::T_##T, 1>(s, g[0], g[1], g[2], lds, split[0], split[1], grid);             \
        break;
        Q4_WFTYPES(Q4_CASE)
#undef Q4_CASE
#define Q4_CASE(T)                                                                                              \
    case q4::T_##T: q4g_gemvm_t<q4::T_##T, 1>(s, g[0], g[1], g[2], lds, split[0], split[1], grid); break;
        Q4_WFFLOATS(Q4_CASE)
#undef Q4_CASE
        default: throw q4::error("q4g_gemv_multi: no fast GEMV for this type");
    }
    Q4G_CHECK(Q4G(GetLastError)());
}

void q4g_gemv_multi_check() {
#define Q4_CHECK_TC(T, TC, P)                                                                                    \
    q4g_check_kernel(&q4k_gemvm_entry<Q4_GEMV_NT, q4::T_##T, TC, P>, Q4_GEMV_NT,                                 \
                     "q4k_gemvm<256, " #T ", " #TC ", " #P ">");
#define Q4_CASE(T)                                                                                               \
    Q4_CHECK_TC(T, 1, 1) Q4_CHECK_TC(T, 2, 1) Q4_CHECK_TC(T, 4, 1) Q4_CHECK_TC(T, 8, 1)                          \
    Q4_CHECK_TC(T, 1, 2) Q4_CHECK_TC(T, 2, 2) Q4_CHECK_TC(T, 4, 2) Q4_CHECK_TC(T, 8, 2)
    Q4_WFTYPES(Q4_CASE)
#undef Q4_CASE
#define Q4_CASE(T) Q4_CHECK_TC(T, 1, 1) Q4_CHECK_TC(T, 2, 1) Q4_CHECK_TC(T, 4, 1) Q4_CHECK_TC(T, 8, 1)
    Q4_WFFLOATS(Q4_CASE)
#undef Q4_CASE
#undef Q4_CHECK_TC
#if (defined(Q4_GPU_CUDA) || defined(Q4_GPU_HIP)) && !defined(Q4_GPU_EMU)
#define Q4_CHECK_MDIRECT(T, P, TC)                                                                               \
    q4g_check_kernel(&q4k_gemvm_direct_entry<64, q4::T_##T, P, TC>, 64,                                          \
                     "q4k_gemvm_direct<64, " #T ", " #P ", " #TC ">");
#define Q4_CHECK_MDIRECT_T(T)                                                                                    \
    Q4_CHECK_MDIRECT(T, 1, 1) Q4_CHECK_MDIRECT(T, 1, 2) Q4_CHECK_MDIRECT(T, 1, 4) Q4_CHECK_MDIRECT(T, 1, 8)      \
    Q4_CHECK_MDIRECT(T, 2, 1) Q4_CHECK_MDIRECT(T, 2, 2) Q4_CHECK_MDIRECT(T, 2, 4) Q4_CHECK_MDIRECT(T, 2, 8)
    Q4_CHECK_MDIRECT_T(Q4_K)
    Q4_CHECK_MDIRECT_T(Q5_K)
    Q4_CHECK_MDIRECT_T(Q6_K)
    Q4_CHECK_MDIRECT_T(Q8_0)
#undef Q4_CHECK_MDIRECT_T
#undef Q4_CHECK_MDIRECT
    q4g_check_kernel(&q4k_gemvm_direct_q6k_r4_entry<64, 1, 1>, 64, "q4k_gemvm_direct_q6k_r4<64, 1, 1>");
    q4g_check_kernel(&q4k_gemvm_direct_q6k_r4_entry<64, 2, 1>, 64, "q4k_gemvm_direct_q6k_r4<64, 2, 1>");
    q4g_check_kernel(&q4k_gemvm_direct_q6k_r4_entry<64, 1, 2>, 64, "q4k_gemvm_direct_q6k_r4<64, 1, 2>");
    q4g_check_kernel(&q4k_gemvm_direct_q6k_r4_entry<64, 2, 2>, 64, "q4k_gemvm_direct_q6k_r4<64, 2, 2>");
    q4g_check_kernel(&q4k_gemvm_direct_q6k_r2_entry<64, 1, 1, 1>, 64, "q4k_gemvm_direct_q6k_r2<64, 1, 1, 1>");
    q4g_check_kernel(&q4k_gemvm_direct_q6k_r2_entry<64, 2, 1, 1>, 64, "q4k_gemvm_direct_q6k_r2<64, 2, 1, 1>");
    q4g_check_kernel(&q4k_gemvm_direct_q6k_r2_entry<64, 1, 1, 2>, 64, "q4k_gemvm_direct_q6k_r2<64, 1, 1, 2>");
    q4g_check_kernel(&q4k_gemvm_direct_q6k_r2_entry<64, 2, 1, 2>, 64, "q4k_gemvm_direct_q6k_r2<64, 2, 1, 2>");
    q4g_check_kernel(&q4k_gemvm_direct_q6k_r2_lds_entry<128, 1, 2, 1>, 128, "q4k_gemvm_direct_q6k_r2_lds<128, 1, 2, 1>");
    q4g_check_kernel(&q4k_gemvm_direct_q6k_r2_lds_entry<128, 2, 2, 1>, 128, "q4k_gemvm_direct_q6k_r2_lds<128, 2, 2, 1>");
    q4g_check_kernel(&q4k_gemvm_direct_q6k_r2_lds_entry<128, 1, 4, 1>, 128, "q4k_gemvm_direct_q6k_r2_lds<128, 1, 4, 1>");
    q4g_check_kernel(&q4k_gemvm_direct_q6k_r2_lds_entry<128, 2, 4, 1>, 128, "q4k_gemvm_direct_q6k_r2_lds<128, 2, 4, 1>");
    q4g_check_kernel(&q4k_gemvm_direct_q6k_r2_lds_entry<128, 1, 8, 1>, 128, "q4k_gemvm_direct_q6k_r2_lds<128, 1, 8, 1>");
    q4g_check_kernel(&q4k_gemvm_direct_q6k_r2_lds_entry<128, 2, 8, 1>, 128, "q4k_gemvm_direct_q6k_r2_lds<128, 2, 8, 1>");
    q4g_check_kernel(&q4k_gemvm_direct_q6k_r2_lds_entry<128, 1, 2, 2>, 128, "q4k_gemvm_direct_q6k_r2_lds<128, 1, 2, 2>");
    q4g_check_kernel(&q4k_gemvm_direct_q6k_r2_lds_entry<128, 2, 2, 2>, 128, "q4k_gemvm_direct_q6k_r2_lds<128, 2, 2, 2>");
    q4g_check_kernel(&q4k_gemvm_direct_q6k_r2_lds_entry<128, 1, 4, 2>, 128, "q4k_gemvm_direct_q6k_r2_lds<128, 1, 4, 2>");
    q4g_check_kernel(&q4k_gemvm_direct_q6k_r2_lds_entry<128, 2, 4, 2>, 128, "q4k_gemvm_direct_q6k_r2_lds<128, 2, 4, 2>");
    q4g_check_kernel(&q4k_gemvm_direct_q6k_r2_lds_entry<128, 1, 8, 2>, 128, "q4k_gemvm_direct_q6k_r2_lds<128, 1, 8, 2>");
    q4g_check_kernel(&q4k_gemvm_direct_q6k_r2_lds_entry<128, 2, 8, 2>, 128, "q4k_gemvm_direct_q6k_r2_lds<128, 2, 8, 2>");
    q4g_check_kernel(&q4k_gemvm_direct_q8_r2_entry<64, 1, 1>, 64, "q4k_gemvm_direct_q8_r2<64, 1, 1>");
    q4g_check_kernel(&q4k_gemvm_direct_q8_r2_entry<64, 2, 1>, 64, "q4k_gemvm_direct_q8_r2<64, 2, 1>");
    q4g_check_kernel(&q4k_gemvm_direct_q8_r2_entry<64, 1, 2>, 64, "q4k_gemvm_direct_q8_r2<64, 1, 2>");
    q4g_check_kernel(&q4k_gemvm_direct_q8_r2_entry<64, 2, 2>, 64, "q4k_gemvm_direct_q8_r2<64, 2, 2>");
    q4g_check_kernel(&q4k_gemvm_direct_q8_r2_entry<64, 1, 4>, 64, "q4k_gemvm_direct_q8_r2<64, 1, 4>");
    q4g_check_kernel(&q4k_gemvm_direct_q8_r2_entry<64, 2, 4>, 64, "q4k_gemvm_direct_q8_r2<64, 2, 4>");
    q4g_check_kernel(&q4k_gemvm_direct_q8_r2_entry<64, 1, 8>, 64, "q4k_gemvm_direct_q8_r2<64, 1, 8>");
    q4g_check_kernel(&q4k_gemvm_direct_q8_r2_entry<64, 2, 8>, 64, "q4k_gemvm_direct_q8_r2<64, 2, 8>");
#endif
}
