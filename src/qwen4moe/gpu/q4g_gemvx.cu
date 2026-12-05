// Project Maya - qwen4moe
//
// gpu/q4g_gemvx.cu - the CUDA / HIP / emulation entry points and launcher of the exact fast GEMV (gpu/q4k_gemvx.h).
//
//   void q4g_gemv_exact(q4g_stream_t s, const q4a_mm & a, int force_g = 0, int force_nck = 0)
//        T = 1 to 8, a type of Q4_XTYPES, FP32 x directly (no quantised activation rows); force_g / force_nck pin the
//        plan (tests)
//   bool q4g_gemv_exact_supported(uint32_t type)
//   void q4g_gemv_exact_check()   at context creation (rule R4): every instance runs NT threads on this device
//
// A bad launch (q4x_check) throws q4::error before anything is queued. Grid and group-local memory: the plan's
// (q4f_plan_of), one tile of 16 / G rows per work-group, NT = 256.

#include "q4k_gemvx.h"

#include <string>

template <int NT, uint32_t TYPE, int TC>
__global__ void Q4_LAUNCH_BOUNDS(NT) q4k_gemvx_entry(const q4a_gemvf a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_gemvx<NT, TYPE, TC>(q4_item(), lds, a);
}

template <int NT, int G32>
__global__ void Q4_LAUNCH_BOUNDS(NT) q4k_gemvx_q6k_t1_entry(const q4a_mm a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_gemvx_q6k_t1<NT, G32>(q4_item(), lds, a);
}

template <int NT, int G32>
__global__ void Q4_LAUNCH_BOUNDS(NT) q4k_gemvx_q4k_t1_entry(const q4a_mm a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_gemvx_q4k_t1<NT, G32>(q4_item(), lds, a);
}

template <int NT, int G32>
__global__ void Q4_LAUNCH_BOUNDS(NT) q4k_gemvx_q8_0_t1_entry(const q4a_mm a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_gemvx_q8_0_t1<NT, G32>(q4_item(), lds, a);
}

namespace {

template <uint32_t TYPE> void q4g_gemvx_t(q4g_stream_t s, const q4a_gemvf & g, int lds, int grid) {
    void (*k)(const q4a_gemvf) = nullptr;
    switch (q4_gemv_tc(g.mm.T)) {
        case 1: k = &q4k_gemvx_entry<Q4_GEMV_NT, TYPE, 1>; break;
        case 2: k = &q4k_gemvx_entry<Q4_GEMV_NT, TYPE, 2>; break;
        case 4: k = &q4k_gemvx_entry<Q4_GEMV_NT, TYPE, 4>; break;
        default: k = &q4k_gemvx_entry<Q4_GEMV_NT, TYPE, 8>; break;
    }
    Q4_LAUNCH(k, dim3((unsigned) grid), dim3((unsigned) Q4_GEMV_NT), (size_t) lds, s, g);
}

}  // namespace

bool q4g_gemv_exact_supported(uint32_t type) {
    return q4x_has(type);
}

void q4g_gemv_exact(q4g_stream_t s, const q4a_mm & a, int force_g, int force_nck) {
    const q4f_plan p = q4f_plan_of(a, q4_gemv_tc(a.T), force_g, force_nck);
    q4x_check(a, "gemvx", &p);
    if (a.w.n_out == 0) {
        return;
    }
    if (force_g == 0 && force_nck == 0 && a.w.type == q4::T_Q6_K && a.T == 1 && a.w.n_in <= 8192 &&
        a.w.n_in % 256 == 0) {
        const int    nb   = a.w.n_in / 256;
        const int    g32  = a.w.n_out >= 4096 ? 1 : (nb >= 4 ? 4 : (nb >= 2 ? 2 : 1));
        const int    rpb  = 8 / g32;
        const int    grid = (a.w.n_out + rpb - 1) / rpb;
        const size_t lds  = (size_t) (a.w.n_in + 16) * sizeof(float);
        void (*k)(const q4a_mm) = g32 == 1 ? &q4k_gemvx_q6k_t1_entry<Q4_GEMV_NT, 1>
                                : g32 == 2 ? &q4k_gemvx_q6k_t1_entry<Q4_GEMV_NT, 2>
                                           : &q4k_gemvx_q6k_t1_entry<Q4_GEMV_NT, 4>;
        Q4_LAUNCH(k, dim3((unsigned) grid), dim3((unsigned) Q4_GEMV_NT), lds, s, a);
        Q4G_CHECK(Q4G(GetLastError)());
        return;
    }
    if (force_g == 0 && force_nck == 0 && a.w.type == q4::T_Q4_K && a.T == 1 && a.w.n_in <= 8192 &&
        a.w.n_in % 256 == 0) {
        const int    nb   = a.w.n_in / 256;
        const int    g32  = a.w.n_out >= 4096 ? 1 : (nb >= 4 ? 4 : (nb >= 2 ? 2 : 1));
        const int    rpb  = 8 / g32;
        const int    grid = (a.w.n_out + rpb - 1) / rpb;
        const size_t lds  = (size_t) (a.w.n_in + 16) * sizeof(float);
        void (*k)(const q4a_mm) = g32 == 1 ? &q4k_gemvx_q4k_t1_entry<Q4_GEMV_NT, 1>
                                : g32 == 2 ? &q4k_gemvx_q4k_t1_entry<Q4_GEMV_NT, 2>
                                           : &q4k_gemvx_q4k_t1_entry<Q4_GEMV_NT, 4>;
        Q4_LAUNCH(k, dim3((unsigned) grid), dim3((unsigned) Q4_GEMV_NT), lds, s, a);
        Q4G_CHECK(Q4G(GetLastError)());
        return;
    }
    if (force_g == 0 && force_nck == 0 && a.w.type == q4::T_Q8_0 && a.T == 1 && a.w.n_in <= 8192 &&
        a.w.n_in % 32 == 0) {
        const int    nb   = a.w.n_in / 32;
        const int    g32  = (a.w.n_out <= 256 && nb >= 8) ? 8 : (a.w.n_out < 4096 && nb >= 4 ? 4 : 1);
        const int    rpb  = 8 / g32;
        const int    grid = (a.w.n_out + rpb - 1) / rpb;
        const size_t lds  = (size_t) (a.w.n_in + 16) * sizeof(float);
        void (*k)(const q4a_mm) = g32 == 1 ? &q4k_gemvx_q8_0_t1_entry<Q4_GEMV_NT, 1>
                                : g32 == 4 ? &q4k_gemvx_q8_0_t1_entry<Q4_GEMV_NT, 4>
                                           : &q4k_gemvx_q8_0_t1_entry<Q4_GEMV_NT, 8>;
        Q4_LAUNCH(k, dim3((unsigned) grid), dim3((unsigned) Q4_GEMV_NT), lds, s, a);
        Q4G_CHECK(Q4G(GetLastError)());
        return;
    }
    q4a_gemvf g;
    g.mm    = a;
    g.G     = p.G;
    g.nck   = p.nck;
    g.stage = p.stage;
    g.tpw   = p.tpw;
    switch (a.w.type) {
#define Q4_CASE(T) case q4::T_##T: q4g_gemvx_t<q4::T_##T>(s, g, p.lds, p.grid); break;
        Q4_XTYPES(Q4_CASE)
#undef Q4_CASE
        default:
            throw q4::error("q4g_gemv_exact: no exact fast GEMV for type " + std::to_string(a.w.type));
    }
    Q4G_CHECK(Q4G(GetLastError)());
}

void q4g_gemv_exact_check() {
    q4g_check_kernel(&q4k_gemvx_q6k_t1_entry<Q4_GEMV_NT, 1>, Q4_GEMV_NT, "q4k_gemvx_q6k_t1<256, 1>");
    q4g_check_kernel(&q4k_gemvx_q6k_t1_entry<Q4_GEMV_NT, 2>, Q4_GEMV_NT, "q4k_gemvx_q6k_t1<256, 2>");
    q4g_check_kernel(&q4k_gemvx_q6k_t1_entry<Q4_GEMV_NT, 4>, Q4_GEMV_NT, "q4k_gemvx_q6k_t1<256, 4>");
    q4g_check_kernel(&q4k_gemvx_q4k_t1_entry<Q4_GEMV_NT, 1>, Q4_GEMV_NT, "q4k_gemvx_q4k_t1<256, 1>");
    q4g_check_kernel(&q4k_gemvx_q4k_t1_entry<Q4_GEMV_NT, 2>, Q4_GEMV_NT, "q4k_gemvx_q4k_t1<256, 2>");
    q4g_check_kernel(&q4k_gemvx_q4k_t1_entry<Q4_GEMV_NT, 4>, Q4_GEMV_NT, "q4k_gemvx_q4k_t1<256, 4>");
    q4g_check_kernel(&q4k_gemvx_q8_0_t1_entry<Q4_GEMV_NT, 1>, Q4_GEMV_NT, "q4k_gemvx_q8_0_t1<256, 1>");
    q4g_check_kernel(&q4k_gemvx_q8_0_t1_entry<Q4_GEMV_NT, 4>, Q4_GEMV_NT, "q4k_gemvx_q8_0_t1<256, 4>");
    q4g_check_kernel(&q4k_gemvx_q8_0_t1_entry<Q4_GEMV_NT, 8>, Q4_GEMV_NT, "q4k_gemvx_q8_0_t1<256, 8>");
#define Q4_CHECK_TC(T, TC)                                                                      \
    q4g_check_kernel(&q4k_gemvx_entry<Q4_GEMV_NT, q4::T_##T, TC>, Q4_GEMV_NT,                  \
                     "q4k_gemvx<256, " #T ", " #TC ">");
#define Q4_CASE(T) Q4_CHECK_TC(T, 1) Q4_CHECK_TC(T, 2) Q4_CHECK_TC(T, 4) Q4_CHECK_TC(T, 8)
    Q4_XTYPES(Q4_CASE)
#undef Q4_CASE
#undef Q4_CHECK_TC
}
