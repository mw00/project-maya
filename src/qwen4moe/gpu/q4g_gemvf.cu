// Project Maya - qwen4moe
//
// q4g_gemvf.cu - the CUDA / HIP / emulation entry points and launchers of the fast GEMV family (gpu/q4k_gemvf.h). The
// SYCL twin is sycl/q4s_gemvf.cpp.
//
//   void q4g_gemv_fast(q4g_stream_t s, const q4a_mm & a, int prec, int force_g = 0, int force_nck = 0)
//        the types of Q4_WFTYPES (x = the rows of q4g_quant_fast at precision prec) and Q4_WFFLOATS (FP32 x);
//        T = 1 to 8; force_g / force_nck pin the plan (tests)
//   void q4g_quant_fast(q4g_stream_t s, const q4a_mm & a, int prec)   the activation rows of x (T up to 65535)
//   bool q4g_gemv_fast_supported(uint32_t type)
//   void q4g_gemv_fast_check()   at context creation (rule R4): every instance runs NT threads on this device
//
// A bad launch (q4f_check) throws q4::error before anything is queued. Grid: the plan's (one tile of 16 / G rows per
// work-group), NT = 256, the plan's group-local memory (at most 16 KB of staging plus the partial sums).

#include "q4k_gemvf.h"

#include <string>

template <int NT, uint32_t TYPE, int TC, int P>
__global__ void Q4_LAUNCH_BOUNDS(NT) q4k_gemvf_entry(const q4a_gemvf a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_gemvf<NT, TYPE, TC, P>(q4_item(), lds, a);
}

template <int NT, uint32_t TYPE, int P, bool DOWN>
__global__ void Q4_LAUNCH_BOUNDS(NT) q4k_moevf_entry(const q4a_moevf a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_moevf_body<NT, TYPE, P, DOWN>(q4_item(), lds, a);
}

template <int NT, int P> __global__ void Q4_LAUNCH_BOUNDS(NT) q4k_quantf_entry(const q4a_mm a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_quantf<NT, P>(q4_item(), lds, a);
}

#if defined(Q4_GPU_CUDA)
template <int NT, uint32_t TYPE, int P, int TC>
__global__ void Q4_LAUNCH_BOUNDS(NT) q4k_gemvf_direct_entry(const q4a_mm a) {
    q4k_gemvf_direct<NT, TYPE, P, TC>(q4_item(), a);
}
#endif

namespace {

template <uint32_t TYPE, int P> void q4g_gemvf_t(q4g_stream_t s, const q4a_gemvf & g, int lds, int grid) {
    void (*k)(const q4a_gemvf) = nullptr;
    switch (q4_gemv_tc(g.mm.T)) {
        case 1: k = &q4k_gemvf_entry<Q4_GEMV_NT, TYPE, 1, P>; break;
        case 2: k = &q4k_gemvf_entry<Q4_GEMV_NT, TYPE, 2, P>; break;
        case 4: k = &q4k_gemvf_entry<Q4_GEMV_NT, TYPE, 4, P>; break;
        default: k = &q4k_gemvf_entry<Q4_GEMV_NT, TYPE, 8, P>; break;
    }
    Q4_LAUNCH(k, dim3((unsigned) grid), dim3((unsigned) Q4_GEMV_NT), (size_t) lds, s, g);
}

}  // namespace

bool q4g_gemv_fast_supported(uint32_t type) {
    return q4f_has(type);
}

// the routed experts at T <= 8 (q4k_gemvf.h, q4a_moevf): one launch per pass
namespace {

using moevf_k = void (*)(const q4a_moevf);

template <uint32_t TYPE, int P, bool DOWN> void q4g_moevf_t(q4g_stream_t s, const q4a_moevf & g) {
    moevf_k k = &q4k_moevf_entry<Q4_GEMV_NT, TYPE, P, DOWN>;
    // the rows pass: one work-group per (tile, slot, token); the down pass: per (tile, token), the slots inside
    const unsigned gy = DOWN ? (unsigned) g.mm.T : (unsigned) (g.mm.T * g.k_il);
    const dim3 grid((unsigned) ((g.mm.w.n_out + 15) / 16), gy, 1u);
    Q4_LAUNCH(k, grid, dim3((unsigned) Q4_GEMV_NT), (size_t) q4f_moe_lds(g.mm.w.row_bytes), s, g);
}

template <uint32_t TYPE, int P> void q4g_moevf_pp(q4g_stream_t s, const q4a_moevf & g, bool down) {
    if (down) {
        q4g_moevf_t<TYPE, P, true>(s, g);
    } else {
        q4g_moevf_t<TYPE, P, false>(s, g);
    }
}

template <bool DOWN> void q4g_moevf_one(q4g_stream_t s, const q4a_moevf & g, int prec) {
    switch (g.mm.w.type) {
#define Q4_CASE(T)                                                                                                \
    case q4::T_##T:                                                                                               \
        prec == 2 ? q4g_moevf_pp<q4::T_##T, 2>(s, g, DOWN) : q4g_moevf_pp<q4::T_##T, 1>(s, g, DOWN);               \
        break;
        Q4_WFTYPES(Q4_CASE)
#undef Q4_CASE
#define Q4_CASE(T)                              \
    case q4::T_##T:                             \
        q4g_moevf_pp<q4::T_##T, 1>(s, g, DOWN); \
        break;
        Q4_WFFLOATS(Q4_CASE)
#undef Q4_CASE
        default:
            throw q4::error("q4g_moevf: no fast GEMV for type " + std::to_string(g.mm.w.type));
    }
    Q4G_CHECK(Q4G(GetLastError)());
}

}  // namespace

void q4g_moevf_rows(q4g_stream_t s, const q4a_moevf & a, int prec) {
    q4f_moe_check(a, prec, "moevf_rows");
    q4g_moevf_one<false>(s, a, prec);
}

void q4g_moevf_down(q4g_stream_t s, const q4a_moevf & a, int prec) {
    q4f_moe_check(a, prec, "moevf_down");
    q4g_moevf_one<true>(s, a, prec);
}

bool q4g_moevf_supported(uint32_t type, uint64_t row_bytes) {
    return q4f_has(type) && 16u * row_bytes <= (uint64_t) q4f_budget;
}

void q4g_gemv_fast(q4g_stream_t s, const q4a_mm & a, int prec, int force_g, int force_nck, int scale_cu) {
    q4f_check(a, prec, "gemv_fast");
    q4f_plan p = q4f_plan_of(a, q4_gemv_tc(a.T), force_g, force_nck, 0, scale_cu);
#if defined(Q4_GPU_HIP)
    // RDNA: use the whole row in one item when halving the rows per work-group makes it fit. The default plan chunks
    // first; on gfx1151 that needlessly repeats the staging barriers of every 2048-value projection.
    if (force_g == 0 && force_nck == 0 && p.nck > 1 && p.G < 16) {
        const q4f_plan whole = q4f_plan_of(a, q4_gemv_tc(a.T), 2 * p.G, 1);
        if (whole.stage <= (int) q4f_budget) {
            p = whole;
        }
    }
#endif
    q4f_check(a, prec, "gemv_fast", &p);
    if (a.w.n_out == 0) {
        return;
    }
#if defined(Q4_GPU_CUDA)
    if (force_g == 0 && force_nck == 0 && a.T >= 1 && a.T <= 4 && a.w.n_out >= 512 && (a.w.n_in % 256) == 0 &&
        (a.w.type == q4::T_Q4_K || a.w.type == q4::T_Q5_K || a.w.type == q4::T_Q6_K || a.w.type == q4::T_Q8_0)) {
        const unsigned grid = (unsigned) ((a.w.n_out + 3) / 4);
        const int      tc   = q4_gemv_tc(a.T);
        void (*k)(const q4a_mm) = nullptr;
#define Q4_DIRECT_PICK(T)                                                                                   \
    case q4::T_##T:                                                                                         \
        if (tc == 1) {                                                                                      \
            k = prec == 2 ? &q4k_gemvf_direct_entry<64, q4::T_##T, 2, 1>                                    \
                          : &q4k_gemvf_direct_entry<64, q4::T_##T, 1, 1>;                                   \
        } else if (tc == 2) {                                                                               \
            k = prec == 2 ? &q4k_gemvf_direct_entry<64, q4::T_##T, 2, 2>                                    \
                          : &q4k_gemvf_direct_entry<64, q4::T_##T, 1, 2>;                                   \
        } else {                                                                                            \
            k = prec == 2 ? &q4k_gemvf_direct_entry<64, q4::T_##T, 2, 4>                                    \
                          : &q4k_gemvf_direct_entry<64, q4::T_##T, 1, 4>;                                   \
        }                                                                                                   \
        break;
        switch (a.w.type) {
            Q4_DIRECT_PICK(Q4_K)
            Q4_DIRECT_PICK(Q5_K)
            Q4_DIRECT_PICK(Q6_K)
            Q4_DIRECT_PICK(Q8_0)
            default: break;
        }
#undef Q4_DIRECT_PICK
        Q4_LAUNCH(k, dim3(grid), dim3(64u), 0u, s, a);
        Q4G_CHECK(Q4G(GetLastError)());
        return;
    }
#endif
    q4a_gemvf g;
    g.mm    = a;
    g.G     = p.G;
    g.nck   = p.nck;
    g.stage = p.stage;
    g.tpw   = p.tpw;
    switch (a.w.type) {
#define Q4_CASE(T)                                                                                         \
    case q4::T_##T:                                                                                        \
        prec == 2 ? q4g_gemvf_t<q4::T_##T, 2>(s, g, p.lds, p.grid) : q4g_gemvf_t<q4::T_##T, 1>(s, g, p.lds, p.grid);      \
        break;
        Q4_WFTYPES(Q4_CASE)
#undef Q4_CASE
#define Q4_CASE(T)                                 \
    case q4::T_##T:                                \
        q4g_gemvf_t<q4::T_##T, 1>(s, g, p.lds, p.grid);    \
        break;
        Q4_WFFLOATS(Q4_CASE)
#undef Q4_CASE
        default:
            throw q4::error("q4g_gemv_fast: no fast GEMV for type " + std::to_string(a.w.type));
    }
    Q4G_CHECK(Q4G(GetLastError)());
}

void q4g_quant_fast(q4g_stream_t s, const q4a_mm & a, int prec) {
    q4f_check(a, prec, "quant_fast");
    const int  nb   = a.w.n_in / 32;
    const int  rows = Q4_GEMV_NT / 16;
    const dim3 grid((unsigned) ((nb + rows - 1) / rows), (unsigned) a.T, 1u);
    void (*k)(const q4a_mm) = prec == 2 ? &q4k_quantf_entry<Q4_GEMV_NT, 2> : &q4k_quantf_entry<Q4_GEMV_NT, 1>;
    Q4_LAUNCH(k, grid, dim3((unsigned) Q4_GEMV_NT), 0, s, a);
    Q4G_CHECK(Q4G(GetLastError)());
}

void q4g_moevf_check() {
#define Q4_CHECK_MOE(T, P, DOWN)                                                                         \
    q4g_check_kernel(&q4k_moevf_entry<Q4_GEMV_NT, q4::T_##T, P, DOWN>, Q4_GEMV_NT,                        \
                     "q4k_moevf<256, " #T ", " #P ", " #DOWN ">");
#define Q4_CASE(T) Q4_CHECK_MOE(T, 1, false) Q4_CHECK_MOE(T, 2, false) Q4_CHECK_MOE(T, 1, true) Q4_CHECK_MOE(T, 2, true)
    Q4_WFTYPES(Q4_CASE)
    Q4_WFFLOATS(Q4_CASE)
#undef Q4_CASE
#undef Q4_CHECK_MOE
}

void q4g_gemv_fast_check() {
#define Q4_CHECK_TC(T, TC, P)                                                                   \
    q4g_check_kernel(&q4k_gemvf_entry<Q4_GEMV_NT, q4::T_##T, TC, P>, Q4_GEMV_NT,                \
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
    q4g_check_kernel(&q4k_quantf_entry<Q4_GEMV_NT, 1>, Q4_GEMV_NT, "q4k_quantf<256, 1>");
    q4g_check_kernel(&q4k_quantf_entry<Q4_GEMV_NT, 2>, Q4_GEMV_NT, "q4k_quantf<256, 2>");
#if defined(Q4_GPU_CUDA)
#define Q4_CHECK_DIRECT(T, P, TC)                                                                              \
    q4g_check_kernel(&q4k_gemvf_direct_entry<64, q4::T_##T, P, TC>, 64,                                        \
                     "q4k_gemvf_direct<64, " #T ", " #P ", " #TC ">");
#define Q4_CHECK_DIRECT_T(T)                                                                                   \
    Q4_CHECK_DIRECT(T, 1, 1) Q4_CHECK_DIRECT(T, 1, 2) Q4_CHECK_DIRECT(T, 1, 4)                                 \
    Q4_CHECK_DIRECT(T, 2, 1) Q4_CHECK_DIRECT(T, 2, 2) Q4_CHECK_DIRECT(T, 2, 4)
    Q4_CHECK_DIRECT_T(Q4_K)
    Q4_CHECK_DIRECT_T(Q5_K)
    Q4_CHECK_DIRECT_T(Q6_K)
    Q4_CHECK_DIRECT_T(Q8_0)
#undef Q4_CHECK_DIRECT_T
#undef Q4_CHECK_DIRECT
#endif
}
