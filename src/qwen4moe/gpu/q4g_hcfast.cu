// Project Maya - qwen4moe
//
// gpu/q4g_hcfast.cu - CUDA / HIP / emulation entry points and launchers for fast RMSNorm, fused HC combine +
// RMSNorm, and coalesced Q4_K HC up-mix (gpu/q4k_hcfast.h).
//
#include "q4k_hcfast.h"

template <int NT> __global__ void Q4_LAUNCH_BOUNDS(NT) q4k_norm_fast_entry(const q4a_norm a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_norm_fast<NT>(q4_item(), lds, a);
}

template <int NT>
__global__ void Q4_LAUNCH_BOUNDS(NT) q4k_hc_combine_norm_entry(const q4a_hc_combine c, const q4a_norm n) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_hc_combine_norm<NT>(q4_item(), lds, c, n);
}

template <int NT, int TC> __global__ void Q4_LAUNCH_BOUNDS(NT) q4k_hc_up_mix_q4k_entry(const q4a_hc_mix a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_hc_up_mix_q4k<NT, TC>(q4_item(), lds, a);
}

void q4g_norm_fast(q4g_stream_t s, const q4a_norm & a) {
    q4a_check_norm(a);
    if (a.rows == 0) {
        return;
    }
    auto * k = &q4k_norm_fast_entry<q4k_hcfast_nt>;
    Q4_LAUNCH(k, dim3((unsigned) a.rows, 1u, 1u), dim3((unsigned) q4k_hcfast_nt), 16u * sizeof(float), s, a);
    Q4G_CHECK(Q4G(GetLastError)());
}

void q4g_hc_combine_norm(q4g_stream_t s, const q4a_hc_combine & c, const q4a_norm & n) {
    q4a_check_hc_combine(c);
    q4a_check_norm(n);
    auto * k = &q4k_hc_combine_norm_entry<q4k_hcfast_nt>;
    Q4_LAUNCH(k, dim3((unsigned) n.rows, 1u, 1u), dim3((unsigned) q4k_hcfast_nt), 16u * sizeof(float), s, c, n);
    Q4G_CHECK(Q4G(GetLastError)());
}

void q4g_hc_up_mix_q4k(q4g_stream_t s, const q4a_hc_mix & a) {
    q4a_check_hc_mix(a);
    const int      tc  = a.T <= 1 ? 1 : (a.T <= 2 ? 2 : (a.T <= 4 ? 4 : 8));
    const unsigned gx  = (unsigned) ((a.n_embd + 7) / 8);
    const size_t   lds = (size_t) (tc * 256 + 16 * tc * a.hc) * sizeof(float);
    void (*k)(const q4a_hc_mix) = tc == 1 ? &q4k_hc_up_mix_q4k_entry<q4k_hcfast_nt, 1>
                                : tc == 2 ? &q4k_hc_up_mix_q4k_entry<q4k_hcfast_nt, 2>
                                : tc == 4 ? &q4k_hc_up_mix_q4k_entry<q4k_hcfast_nt, 4>
                                          : &q4k_hc_up_mix_q4k_entry<q4k_hcfast_nt, 8>;
    Q4_LAUNCH(k, dim3(gx, 1u, 1u), dim3((unsigned) q4k_hcfast_nt), lds, s, a);
    Q4G_CHECK(Q4G(GetLastError)());
}

void q4g_hcfast_check() {
    q4g_check_kernel(&q4k_norm_fast_entry<q4k_hcfast_nt>, q4k_hcfast_nt, "q4k_norm_fast<256>");
    q4g_check_kernel(&q4k_hc_combine_norm_entry<q4k_hcfast_nt>, q4k_hcfast_nt, "q4k_hc_combine_norm<256>");
    q4g_check_kernel(&q4k_hc_up_mix_q4k_entry<q4k_hcfast_nt, 1>, q4k_hcfast_nt, "q4k_hc_up_mix_q4k<256, 1>");
    q4g_check_kernel(&q4k_hc_up_mix_q4k_entry<q4k_hcfast_nt, 2>, q4k_hcfast_nt, "q4k_hc_up_mix_q4k<256, 2>");
    q4g_check_kernel(&q4k_hc_up_mix_q4k_entry<q4k_hcfast_nt, 4>, q4k_hcfast_nt, "q4k_hc_up_mix_q4k<256, 4>");
    q4g_check_kernel(&q4k_hc_up_mix_q4k_entry<q4k_hcfast_nt, 8>, q4k_hcfast_nt, "q4k_hc_up_mix_q4k<256, 8>");
}
