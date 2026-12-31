// Project Maya - Maya-Core
//
// q4s_gemvf.cpp - the SYCL launchers of the fast GEMV family (gpu/q4k_gemvf.h); the twin of gpu/q4g_gemvf.cu, the same
// bodies, plans and checks.

#include "../gpu/q4k_gemvf.h"

#include <string>

template <int NT, uint32_t TYPE, int TC, int P> class q4s_k_gemvf;
template <int NT, int P> class q4s_k_quantf;
template <int NT, uint32_t TYPE, int P, bool DOWN> class q4s_k_moevf;

namespace {

template <int NT, uint32_t TYPE, int TC, int P>
void q4s_gemvf_tc(sycl::queue & q, const q4a_gemvf & g, int lds_bytes, int grid) {
    q.submit([&](sycl::handler & h) {
        q4s_lds_acc lds(q4s_lds_size((size_t) lds_bytes), h);
        h.parallel_for<q4s_k_gemvf<NT, TYPE, TC, P>>(
            q4s_range((size_t) grid, 1, 1, NT),
            [=](sycl::nd_item<3> ndi) Q4S_KERNEL(NT) { q4k_gemvf<NT, TYPE, TC, P>(q4_item(ndi), q4s_lds_ptr(lds), g); });
    });
}

template <uint32_t TYPE, int P> void q4s_gemvf_t(sycl::queue & q, const q4a_gemvf & g, int lds, int grid) {
    switch (q4_gemv_tc(g.mm.T)) {
        case 1: q4s_gemvf_tc<Q4_GEMV_NT, TYPE, 1, P>(q, g, lds, grid); break;
        case 2: q4s_gemvf_tc<Q4_GEMV_NT, TYPE, 2, P>(q, g, lds, grid); break;
        case 4: q4s_gemvf_tc<Q4_GEMV_NT, TYPE, 4, P>(q, g, lds, grid); break;
        default: q4s_gemvf_tc<Q4_GEMV_NT, TYPE, 8, P>(q, g, lds, grid); break;
    }
}

template <int P> void q4s_quantf_p(sycl::queue & q, const q4a_mm & a) {
    const size_t nb   = (size_t) (a.w.n_in / 32);
    const size_t rows = Q4_GEMV_NT / 16;
    q.submit([&](sycl::handler & h) {
        q4s_lds_acc lds(q4s_lds_size(0), h);
        h.parallel_for<q4s_k_quantf<Q4_GEMV_NT, P>>(
            q4s_range((nb + rows - 1) / rows, (size_t) a.T, 1, Q4_GEMV_NT),
            [=](sycl::nd_item<3> ndi) Q4S_KERNEL(Q4_GEMV_NT) {
                q4k_quantf<Q4_GEMV_NT, P>(q4_item(ndi), q4s_lds_ptr(lds), a);
            });
    });
}

template <int NT, uint32_t TYPE, int P, bool DOWN> void q4s_moevf_tc(sycl::queue & q, const q4a_moevf & g, int lds_bytes) {
    const size_t gx = (size_t) ((g.mm.w.n_out + 15) / 16);
    const size_t gy = DOWN ? (size_t) g.mm.T : (size_t) (g.mm.T * g.k_il);
    q.submit([&](sycl::handler & h) {
        q4s_lds_acc lds(q4s_lds_size((size_t) lds_bytes), h);
        h.parallel_for<q4s_k_moevf<NT, TYPE, P, DOWN>>(
            q4s_range(gx, gy, 1, NT), [=](sycl::nd_item<3> ndi) Q4S_KERNEL(NT) {
                q4k_moevf_body<NT, TYPE, P, DOWN>(q4_item(ndi), q4s_lds_ptr(lds), g);
            });
    });
}

template <uint32_t TYPE, int P> void q4s_moevf_pp(sycl::queue & q, const q4a_moevf & g, int lds, bool down) {
    if (down) {
        q4s_moevf_tc<Q4_GEMV_NT, TYPE, P, true>(q, g, lds);
    } else {
        q4s_moevf_tc<Q4_GEMV_NT, TYPE, P, false>(q, g, lds);
    }
}

template <bool DOWN> void q4s_moevf_one(sycl::queue & q, const q4a_moevf & g, int prec) {
    const int lds = q4f_moe_lds(g.mm.w.row_bytes);
    switch (g.mm.w.type) {
#define Q4_CASE(T)                                                                                                \
    case q4::T_##T:                                                                                               \
        prec == 2 ? q4s_moevf_pp<q4::T_##T, 2>(q, g, lds, DOWN) : q4s_moevf_pp<q4::T_##T, 1>(q, g, lds, DOWN);     \
        break;
        Q4_WFTYPES(Q4_CASE)
#undef Q4_CASE
#define Q4_CASE(T)                              \
    case q4::T_##T:                             \
        q4s_moevf_pp<q4::T_##T, 1>(q, g, lds, DOWN); \
        break;
        Q4_WFFLOATS(Q4_CASE)
#undef Q4_CASE
        default:
            throw q4::error("q4s_moevf: no fast GEMV for type " + std::to_string(g.mm.w.type));
    }
}

}  // namespace

bool q4s_moevf_supported(uint32_t type, uint64_t row_bytes) {
    return q4f_has(type) && 16u * row_bytes <= (uint64_t) q4f_budget;
}

void q4s_moevf_rows(sycl::queue & q, const q4a_moevf & a, int prec) {
    q4f_moe_check(a, prec, "moevf_rows");
    q4s_moevf_one<false>(q, a, prec);
}

void q4s_moevf_down(sycl::queue & q, const q4a_moevf & a, int prec) {
    q4f_moe_check(a, prec, "moevf_down");
    q4s_moevf_one<true>(q, a, prec);
}

bool q4s_gemv_fast_supported(uint32_t type) {
    return q4f_has(type);
}

void q4s_gemv_fast(sycl::queue & q, const q4a_mm & a, int prec, int force_g, int force_nck) {
    q4f_check(a, prec, "gemv_fast");
    const int tc = q4_gemv_tc(a.T);
    q4f_plan  p  = q4f_plan_of(a, tc, force_g, force_nck);
    if (!q4s_slm_fits(q, (size_t) p.lds) && force_g == 0 && force_nck == 0) {
        // Dynamic SLM cap (#1927): shrink group count G gracefully until the staged tile fits.
        for (int try_g = p.G >> 1; try_g >= 1; try_g >>= 1) {
            const q4f_plan cand = q4f_plan_of(a, tc, try_g, 1);
            p                   = cand;
            if (q4s_slm_fits(q, (size_t) p.lds)) {
                break;
            }
        }
    }
    q4f_check(a, prec, "gemv_fast", &p);
    if (a.w.n_out == 0) {
        return;
    }
    q4a_gemvf g;
    g.mm    = a;
    g.G     = p.G;
    g.nck   = p.nck;
    g.stage = p.stage;
    g.tpw   = p.tpw;
    switch (a.w.type) {
#define Q4_CASE(T)                                                                                         \
    case q4::T_##T:                                                                                        \
        prec == 2 ? q4s_gemvf_t<q4::T_##T, 2>(q, g, p.lds, p.grid) : q4s_gemvf_t<q4::T_##T, 1>(q, g, p.lds, p.grid);      \
        break;
        Q4_WFTYPES(Q4_CASE)
#undef Q4_CASE
#define Q4_CASE(T)                                 \
    case q4::T_##T:                                \
        q4s_gemvf_t<q4::T_##T, 1>(q, g, p.lds, p.grid);    \
        break;
        Q4_WFFLOATS(Q4_CASE)
#undef Q4_CASE
        default:
            throw q4::error("q4s_gemv_fast: no fast GEMV for type " + std::to_string(a.w.type));
    }
}

void q4s_quant_fast(sycl::queue & q, const q4a_mm & a, int prec) {
    q4f_check(a, prec, "quant_fast");
    if (prec == 2) {
        q4s_quantf_p<2>(q, a);
    } else {
        q4s_quantf_p<1>(q, a);
    }
}

void q4s_gemv_fast_check(sycl::queue & q) {
#define Q4_CHECK_TC(T, TC, P)                                                                         \
    q4s_check_kernel<q4s_k_gemvf<Q4_GEMV_NT, q4::T_##T, TC, P>>(q, Q4_GEMV_NT,                        \
                                                                "q4k_gemvf<256, " #T ", " #TC ", " #P ">");
#define Q4_CASE(T)                                                                              \
    Q4_CHECK_TC(T, 1, 1) Q4_CHECK_TC(T, 2, 1) Q4_CHECK_TC(T, 4, 1) Q4_CHECK_TC(T, 8, 1)         \
    Q4_CHECK_TC(T, 1, 2) Q4_CHECK_TC(T, 2, 2) Q4_CHECK_TC(T, 4, 2) Q4_CHECK_TC(T, 8, 2)
    Q4_WFTYPES(Q4_CASE)
#undef Q4_CASE
#define Q4_CASE(T) Q4_CHECK_TC(T, 1, 1) Q4_CHECK_TC(T, 2, 1) Q4_CHECK_TC(T, 4, 1) Q4_CHECK_TC(T, 8, 1)
    Q4_WFFLOATS(Q4_CASE)
#undef Q4_CASE
#undef Q4_CHECK_TC
    q4s_check_kernel<q4s_k_quantf<Q4_GEMV_NT, 1>>(q, Q4_GEMV_NT, "q4k_quantf<256, 1>");
    q4s_check_kernel<q4s_k_quantf<Q4_GEMV_NT, 2>>(q, Q4_GEMV_NT, "q4k_quantf<256, 2>");
}

void q4s_moevf_check(sycl::queue & q) {
#define Q4_CHECK_MOE(T, P, DOWN)                                                                          \
    q4s_check_kernel<q4s_k_moevf<Q4_GEMV_NT, q4::T_##T, P, DOWN>>(q, Q4_GEMV_NT,                         \
                                                                  "q4k_moevf<256, " #T ", " #P ", " #DOWN ">");
#define Q4_CASE(T) Q4_CHECK_MOE(T, 1, false) Q4_CHECK_MOE(T, 2, false) Q4_CHECK_MOE(T, 1, true) Q4_CHECK_MOE(T, 2, true)
    Q4_WFTYPES(Q4_CASE)
#undef Q4_CASE
#define Q4_CASE(T) Q4_CHECK_MOE(T, 1, false) Q4_CHECK_MOE(T, 1, true)
    Q4_WFFLOATS(Q4_CASE)
#undef Q4_CASE
#undef Q4_CHECK_MOE
}
