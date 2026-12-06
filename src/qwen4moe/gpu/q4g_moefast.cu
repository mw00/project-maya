// Project Maya - qwen4moe
//
// gpu/q4g_moefast.cu - CUDA / HIP / emulation launchers for fused routed-expert gate+up+SwiGLU (gpu/q4k_moefast.h).
//
#include "q4k_moefast.h"

template <int NT, uint32_t TYPE, int P>
__global__ void Q4_LAUNCH_BOUNDS(NT) q4k_moevf_gu_swiglu_entry(const q4a_moevf g, const q4_wdesc up) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_moevf_gu_swiglu<NT, TYPE, P>(q4_item(), lds, g, up);
}

#if defined(Q4_GPU_CUDA)
template <int NT, uint32_t TYPE, int P>
__global__ void Q4_LAUNCH_BOUNDS(NT) q4k_moevf_gu_swiglu_cu_entry(const q4a_moevf g, const q4_wdesc up) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_moevf_gu_swiglu_cu<NT, TYPE, P>(q4_item(), lds, g, up);
}

template <int NT, uint32_t TYPE, int P>
__global__ void Q4_LAUNCH_BOUNDS(NT) q4k_moevf_down_cu_entry(const q4a_moevf g) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_moevf_down_cu<NT, TYPE, P>(q4_item(), lds, g);
}
#endif

void q4g_moef_gu_swiglu(q4g_stream_t s, const q4a_moevf & g, const q4_wdesc & up, int prec) {
    q4f_moe_check(g, prec, "moevf_rows");
#if defined(Q4_GPU_CUDA)
    const bool align_ok = (g.mm.w.row_bytes & 1u) == 0u &&
                          (g.mm.w.type != q4::T_Q4_K || (g.mm.w.row_bytes & 3u) == 0u) &&
                          (g.mm.w.type != q4::T_IQ1_M || (g.mm.w.row_bytes & 3u) == 0u);
    if (align_ok) {
        const unsigned gx = (unsigned) ((g.mm.w.n_out + 7) / 8);
        const unsigned gy = (unsigned) (g.mm.T * g.k_il);
        void (*k)(const q4a_moevf, const q4_wdesc) = nullptr;
        switch (g.mm.w.type) {
#define Q4_CASE(T)                                                                                                      \
    case q4::T_##T:                                                                                                     \
        k = prec == 2 ? &q4k_moevf_gu_swiglu_cu_entry<q4k_moef_gu_cu_nt, q4::T_##T, 2>                                  \
                      : &q4k_moevf_gu_swiglu_cu_entry<q4k_moef_gu_cu_nt, q4::T_##T, 1>;                                 \
        break;
            Q4_MOEF_TYPES(Q4_CASE)
#undef Q4_CASE
            default: throw q4::error("q4g_moef_gu_swiglu: unsupported type");
        }
        Q4_LAUNCH(k, dim3(gx, gy, 1u), dim3((unsigned) q4k_moef_gu_cu_nt), 0u, s, g, up);
        Q4G_CHECK(Q4G(GetLastError)());
        return;
    }
#endif
    const unsigned gx  = (unsigned) ((g.mm.w.n_out + 15) / 16);
    const unsigned gy  = (unsigned) (g.mm.T * g.k_il);
    const size_t   lds = (size_t) q4f_moe_lds(g.mm.w.row_bytes);
    void (*k)(const q4a_moevf, const q4_wdesc) = nullptr;
    switch (g.mm.w.type) {
#define Q4_CASE(T)                                                                                                      case q4::T_##T:                                                                                                         k = prec == 2 ? &q4k_moevf_gu_swiglu_entry<Q4_GEMV_NT, q4::T_##T, 2>                                                              : &q4k_moevf_gu_swiglu_entry<Q4_GEMV_NT, q4::T_##T, 1>;                                               break;
        Q4_MOEF_TYPES(Q4_CASE)
#undef Q4_CASE
        default: throw q4::error("q4g_moef_gu_swiglu: unsupported type");
    }
    Q4_LAUNCH(k, dim3(gx, gy, 1u), dim3((unsigned) Q4_GEMV_NT), lds, s, g, up);
    Q4G_CHECK(Q4G(GetLastError)());
}


bool q4g_moef_down_cu_supported(uint32_t type, uint64_t row_bytes) {
#if defined(Q4_GPU_CUDA)
    if ((row_bytes & 1u) != 0u) {
        return false;
    }
    if ((type == q4::T_Q4_K || type == q4::T_IQ1_M) && (row_bytes & 3u) != 0u) {
        return false;
    }
    switch (type) {
#define Q4_CASE(T) case q4::T_##T: return true;
        Q4_MOEF_TYPES(Q4_CASE)
#undef Q4_CASE
        default: return false;
    }
#else
    (void) type;
    (void) row_bytes;
    return false;
#endif
}

void q4g_moef_down_cu(q4g_stream_t s, const q4a_moevf & g, int prec) {
#if defined(Q4_GPU_CUDA)
    q4f_moe_check(g, prec, "moevf_down");
    const unsigned gx = (unsigned) ((g.mm.w.n_out + 3) / 4);
    const unsigned gy = (unsigned) g.mm.T;
    void (*k)(const q4a_moevf) = nullptr;
    switch (g.mm.w.type) {
#define Q4_CASE(T)                                                                                                      \
    case q4::T_##T:                                                                                                     \
        k = prec == 2 ? &q4k_moevf_down_cu_entry<q4k_moef_down_cu_nt, q4::T_##T, 2>                                     \
                      : &q4k_moevf_down_cu_entry<q4k_moef_down_cu_nt, q4::T_##T, 1>;                                    \
        break;
        Q4_MOEF_TYPES(Q4_CASE)
#undef Q4_CASE
        default: throw q4::error("q4g_moef_down_cu: unsupported type");
    }
    Q4_LAUNCH(k, dim3(gx, gy, 1u), dim3((unsigned) q4k_moef_down_cu_nt), 0u, s, g);
    Q4G_CHECK(Q4G(GetLastError)());
#else
    (void) s; (void) g; (void) prec;
#endif
}

template <int G32>
__global__ void Q4_LAUNCH_BOUNDS(Q4_GEMV_NT) q4k_moef_q4k_up_entry(const q4a_moe a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_moef_q4k_up<G32>(q4_item(), lds, a);
}

template <int G32>
__global__ void Q4_LAUNCH_BOUNDS(Q4_GEMV_NT) q4k_moef_q4k_down_entry(const q4a_moe a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_moef_q4k_down<G32>(q4_item(), lds, a);
}

void q4g_moef_q4k_up(q4g_stream_t s, const q4a_moe & a) {
    const int      nb  = a.n_embd / 256;
    const int      g32 = nb >= 4 ? 4 : (nb >= 2 ? 2 : 1);
    const int      rpb = 8 / g32;
    const unsigned gx  = (unsigned) ((a.n_ff + rpb - 1) / rpb);
    const unsigned gy  = (unsigned) (a.T * a.k_il);
    const size_t   lds = 32u * sizeof(float);
    auto *         k   = g32 == 1 ? &q4k_moef_q4k_up_entry<1>
                       : g32 == 2 ? &q4k_moef_q4k_up_entry<2>
                                  : &q4k_moef_q4k_up_entry<4>;
    Q4_LAUNCH(k, dim3(gx, gy, 1u), dim3((unsigned) Q4_GEMV_NT), lds, s, a);
    Q4G_CHECK(Q4G(GetLastError)());
}

void q4g_moef_q4k_down(q4g_stream_t s, const q4a_moe & a) {
    const int      nb  = a.n_ff / 256;
    const int      g32 = nb >= 4 ? 4 : (nb >= 2 ? 2 : 1);
    const int      rpb = 8 / g32;
    const unsigned gx  = (unsigned) ((a.n_embd + rpb - 1) / rpb);
    const unsigned gy  = (unsigned) a.T;
    const size_t   lds = 16u * sizeof(float);
    auto *         k   = g32 == 1 ? &q4k_moef_q4k_down_entry<1>
                       : g32 == 2 ? &q4k_moef_q4k_down_entry<2>
                                  : &q4k_moef_q4k_down_entry<4>;
    Q4_LAUNCH(k, dim3(gx, gy, 1u), dim3((unsigned) Q4_GEMV_NT), lds, s, a);
    Q4G_CHECK(Q4G(GetLastError)());
}

void q4g_moef_check() {
#define Q4_CASE(T)                                                                                                      q4g_check_kernel(&q4k_moevf_gu_swiglu_entry<Q4_GEMV_NT, q4::T_##T, 1>, Q4_GEMV_NT,                                                   "q4k_moevf_gu_swiglu<256, " #T ", 1>");                                                            q4g_check_kernel(&q4k_moevf_gu_swiglu_entry<Q4_GEMV_NT, q4::T_##T, 2>, Q4_GEMV_NT,                                                   "q4k_moevf_gu_swiglu<256, " #T ", 2>");
    Q4_MOEF_TYPES(Q4_CASE)
#undef Q4_CASE
    q4g_check_kernel(&q4k_moef_q4k_up_entry<1>, Q4_GEMV_NT, "q4k_moef_q4k_up<1>");
    q4g_check_kernel(&q4k_moef_q4k_up_entry<2>, Q4_GEMV_NT, "q4k_moef_q4k_up<2>");
    q4g_check_kernel(&q4k_moef_q4k_up_entry<4>, Q4_GEMV_NT, "q4k_moef_q4k_up<4>");
    q4g_check_kernel(&q4k_moef_q4k_down_entry<1>, Q4_GEMV_NT, "q4k_moef_q4k_down<1>");
    q4g_check_kernel(&q4k_moef_q4k_down_entry<2>, Q4_GEMV_NT, "q4k_moef_q4k_down<2>");
    q4g_check_kernel(&q4k_moef_q4k_down_entry<4>, Q4_GEMV_NT, "q4k_moef_q4k_down<4>");
#if defined(Q4_GPU_CUDA)
#define Q4_CASE_CU(T)                                                                                                   \
    q4g_check_kernel(&q4k_moevf_gu_swiglu_cu_entry<q4k_moef_gu_cu_nt, q4::T_##T, 1>, q4k_moef_gu_cu_nt,                 \
                     "q4k_moevf_gu_swiglu_cu<128, " #T ", 1>");                                                         \
    q4g_check_kernel(&q4k_moevf_gu_swiglu_cu_entry<q4k_moef_gu_cu_nt, q4::T_##T, 2>, q4k_moef_gu_cu_nt,                 \
                     "q4k_moevf_gu_swiglu_cu<128, " #T ", 2>");                                                         \
    q4g_check_kernel(&q4k_moevf_down_cu_entry<q4k_moef_down_cu_nt, q4::T_##T, 1>, q4k_moef_down_cu_nt,                  \
                     "q4k_moevf_down_cu<64, " #T ", 1>");                                                               \
    q4g_check_kernel(&q4k_moevf_down_cu_entry<q4k_moef_down_cu_nt, q4::T_##T, 2>, q4k_moef_down_cu_nt,                  \
                     "q4k_moevf_down_cu<64, " #T ", 2>");
    Q4_MOEF_TYPES(Q4_CASE_CU)
#undef Q4_CASE_CU
#endif
}
