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

void q4g_moef_gu_swiglu(q4g_stream_t s, const q4a_moevf & g, const q4_wdesc & up, int prec) {
    q4f_moe_check(g, prec, "moevf_rows");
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

void q4g_moef_check() {
#define Q4_CASE(T)                                                                                                      q4g_check_kernel(&q4k_moevf_gu_swiglu_entry<Q4_GEMV_NT, q4::T_##T, 1>, Q4_GEMV_NT,                                                   "q4k_moevf_gu_swiglu<256, " #T ", 1>");                                                            q4g_check_kernel(&q4k_moevf_gu_swiglu_entry<Q4_GEMV_NT, q4::T_##T, 2>, Q4_GEMV_NT,                                                   "q4k_moevf_gu_swiglu<256, " #T ", 2>");
    Q4_MOEF_TYPES(Q4_CASE)
#undef Q4_CASE
}
