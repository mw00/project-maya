// Project Maya - Maya-Core
//
// gpu/q4g_gdn_fast.cu - CUDA / HIP / emulation launchers for fast T = 1 Gated DeltaNet decode (gpu/q4k_gdn_fast.h).
//
#include "q4k_gdn_fast.h"

template <int NT> __global__ void Q4_LAUNCH_BOUNDS(NT) q4k_gdn_conv_prep_t1_entry(const q4a_gdn a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_gdn_conv_prep_t1<NT>(q4_item(), lds, a);
}

template <int NT> __global__ void Q4_LAUNCH_BOUNDS(NT) q4k_gdn_scan_t1_entry(const q4a_gdn a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_gdn_scan_t1<NT>(q4_item(), lds, a);
}

template <int NT> __global__ void Q4_LAUNCH_BOUNDS(NT) q4k_gdn_out_t1_entry(const q4a_gdn a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_gdn_out_t1<NT>(q4_item(), lds, a);
}

template <int NT> __global__ void Q4_LAUNCH_BOUNDS(NT) q4k_gdn_scan_out_t1_entry(const q4a_gdn a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_gdn_scan_out_t1<NT>(q4_item(), lds, a);
}

template <int NT, bool DC4 = false, bool QKV_BF16 = false, bool X_F16 = false>
__global__ void Q4_LAUNCH_BOUNDS(NT) q4k_gdn_conv_prep_pf_entry(const q4a_gdn a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_gdn_conv_prep_pf<NT, DC4, QKV_BF16, X_F16>(q4_item(), lds, a);
}

template <int NT, bool Z_BF16 = false>
__global__ void Q4_LAUNCH_BOUNDS(NT) q4k_gdn_out_pf_entry(const q4a_gdn a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_gdn_out_pf<NT, Z_BF16>(q4_item(), lds, a);
}

void q4g_gdn_step_t1(q4g_stream_t s, const q4a_gdn & a) {
    q4a_check_gdn(a, "conv");
    q4a_check_gdn(a, "scan");
    q4a_check_gdn(a, "out");
    {
#if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU)
        const unsigned gx = (unsigned) (q4a_gdn_cd(a) / 128);
        auto *         k  = &q4k_gdn_conv_prep_t1_entry<128>;
        Q4_LAUNCH(k, dim3(gx), dim3(128u), 16u * sizeof(float), s, a);
#else
        const unsigned gx = (unsigned) (q4a_gdn_cd(a) / q4k_gdn_fast_nt);
        auto *         k  = &q4k_gdn_conv_prep_t1_entry<q4k_gdn_fast_nt>;
        Q4_LAUNCH(k, dim3(gx), dim3((unsigned) q4k_gdn_fast_nt), 32u * sizeof(float), s, a);
#endif
        Q4G_CHECK(Q4G(GetLastError)());
    }
    {
        const unsigned gx = (unsigned) (a.Hv * 8);
        auto *         k  = &q4k_gdn_scan_t1_entry<q4k_gdn_fast_nt>;
        Q4_LAUNCH(k, dim3(gx), dim3((unsigned) q4k_gdn_fast_nt), 1024u * sizeof(float), s, a);
        Q4G_CHECK(Q4G(GetLastError)());
    }
    {
#if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU)
        const unsigned gx = (unsigned) a.Hv;
        auto *         k  = &q4k_gdn_out_t1_entry<128>;
        Q4_LAUNCH(k, dim3(gx, (unsigned) a.seq.T_cap, 1u), dim3(128u), 8u * sizeof(float), s, a);
#else
        const unsigned gx = (unsigned) (a.Hv / 2);
        auto *         k  = &q4k_gdn_out_t1_entry<q4k_gdn_fast_nt>;
        Q4_LAUNCH(k, dim3(gx, (unsigned) a.seq.T_cap, 1u), dim3((unsigned) q4k_gdn_fast_nt), 16u * sizeof(float), s,
                  a);
#endif
        Q4G_CHECK(Q4G(GetLastError)());
    }
}

void q4g_gdn_step_t1_v2(q4g_stream_t s, const q4a_gdn & a, int n_cu) {
    if (n_cu > 2 * a.Hv) {
        q4g_gdn_step_t1(s, a);
        return;
    }
    q4a_check_gdn(a, "conv");
    q4a_check_gdn(a, "scan");
    q4a_check_gdn(a, "out");
    {
        const unsigned gx = (unsigned) (q4a_gdn_cd(a) / q4k_gdn_fast_nt);
        auto *         k  = &q4k_gdn_conv_prep_t1_entry<q4k_gdn_fast_nt>;
        Q4_LAUNCH(k, dim3(gx), dim3((unsigned) q4k_gdn_fast_nt), 32u * sizeof(float), s, a);
        Q4G_CHECK(Q4G(GetLastError)());
    }
    {
        const unsigned gx = (unsigned) a.Hv;
        auto *         k  = &q4k_gdn_scan_out_t1_entry<512>;
        Q4_LAUNCH(k, dim3(gx), dim3(512u), (128u + 128u + 128u + 8u) * sizeof(float), s, a);
        Q4G_CHECK(Q4G(GetLastError)());
    }
}

void q4g_gdn_conv_prep_pf(q4g_stream_t s, const q4a_gdn & a) {
    q4a_check_gdn(a, "conv");
    q4a_check_gdn(a, "prep");
    const unsigned n_heads = (unsigned) (2 * a.Hk + a.Hv);
    const unsigned gx      = (n_heads + 7u) / 8u;
    const unsigned gy      = (unsigned) ((a.seq.T_cap + q4k_gdn_pf_conv_tt - 1) / q4k_gdn_pf_conv_tt);
    const size_t   lds     = 16u * sizeof(float);
    void (*k)(const q4a_gdn) = nullptr;
    if (a.qkv_bf16 != 0 && a.x_f16 != 0) {
        k = (a.dc == 4) ? &q4k_gdn_conv_prep_pf_entry<q4k_gdn_fast_nt, true, true, true>
                        : &q4k_gdn_conv_prep_pf_entry<q4k_gdn_fast_nt, false, true, true>;
    } else if (a.qkv_bf16 != 0) {
        k = (a.dc == 4) ? &q4k_gdn_conv_prep_pf_entry<q4k_gdn_fast_nt, true, true, false>
                        : &q4k_gdn_conv_prep_pf_entry<q4k_gdn_fast_nt, false, true, false>;
    } else if (a.x_f16 != 0) {
        k = (a.dc == 4) ? &q4k_gdn_conv_prep_pf_entry<q4k_gdn_fast_nt, true, false, true>
                        : &q4k_gdn_conv_prep_pf_entry<q4k_gdn_fast_nt, false, false, true>;
    } else {
        k = (a.dc == 4) ? &q4k_gdn_conv_prep_pf_entry<q4k_gdn_fast_nt, true, false, false>
                        : &q4k_gdn_conv_prep_pf_entry<q4k_gdn_fast_nt, false, false, false>;
    }
    Q4_LAUNCH(k, dim3(gx, gy, 1u), dim3((unsigned) q4k_gdn_fast_nt), lds, s, a);
    Q4G_CHECK(Q4G(GetLastError)());
}

void q4g_gdn_out_pf(q4g_stream_t s, const q4a_gdn & a) {
    q4a_check_gdn(a, "out");
    const unsigned gx  = (unsigned) ((a.Hv + 7) / 8);
    const unsigned gy  = (unsigned) ((a.seq.T_cap + q4k_gdn_pf_out_tt - 1) / q4k_gdn_pf_out_tt);
    const size_t   lds = 16u * sizeof(float);
    auto *         k   = (a.z_bf16 != 0) ? &q4k_gdn_out_pf_entry<q4k_gdn_fast_nt, true>
                                         : &q4k_gdn_out_pf_entry<q4k_gdn_fast_nt, false>;
    Q4_LAUNCH(k, dim3(gx, gy, 1u), dim3((unsigned) q4k_gdn_fast_nt), lds, s, a);
    Q4G_CHECK(Q4G(GetLastError)());
}

void q4g_gdn_fast_check() {
    q4g_check_kernel(&q4k_gdn_conv_prep_t1_entry<q4k_gdn_fast_nt>, q4k_gdn_fast_nt, "q4k_gdn_conv_prep_t1<256>");
#if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU)
    q4g_check_kernel(&q4k_gdn_conv_prep_t1_entry<128>, 128, "q4k_gdn_conv_prep_t1<128>");
    q4g_check_kernel(&q4k_gdn_out_t1_entry<128>, 128, "q4k_gdn_out_t1<128>");
#endif
    q4g_check_kernel(&q4k_gdn_scan_t1_entry<q4k_gdn_fast_nt>, q4k_gdn_fast_nt, "q4k_gdn_scan_t1<256>");
    q4g_check_kernel(&q4k_gdn_out_t1_entry<q4k_gdn_fast_nt>, q4k_gdn_fast_nt, "q4k_gdn_out_t1<256>");
    q4g_check_kernel(&q4k_gdn_scan_out_t1_entry<512>, 512, "q4k_gdn_scan_out_t1<512>");
    q4g_check_kernel(&q4k_gdn_conv_prep_pf_entry<q4k_gdn_fast_nt, true, false, false>, q4k_gdn_fast_nt,
                     "q4k_gdn_conv_prep_pf<256, dc4>");
    q4g_check_kernel(&q4k_gdn_conv_prep_pf_entry<q4k_gdn_fast_nt, false, false, false>, q4k_gdn_fast_nt,
                     "q4k_gdn_conv_prep_pf<256>");
    q4g_check_kernel(&q4k_gdn_conv_prep_pf_entry<q4k_gdn_fast_nt, true, true, true>, q4k_gdn_fast_nt,
                     "q4k_gdn_conv_prep_pf<256, dc4, bf16, f16>");
    q4g_check_kernel(&q4k_gdn_conv_prep_pf_entry<q4k_gdn_fast_nt, false, true, true>, q4k_gdn_fast_nt,
                     "q4k_gdn_conv_prep_pf<256, bf16, f16>");
    q4g_check_kernel(&q4k_gdn_conv_prep_pf_entry<q4k_gdn_fast_nt, true, true, false>, q4k_gdn_fast_nt,
                     "q4k_gdn_conv_prep_pf<256, dc4, bf16>");
    q4g_check_kernel(&q4k_gdn_conv_prep_pf_entry<q4k_gdn_fast_nt, false, true, false>, q4k_gdn_fast_nt,
                     "q4k_gdn_conv_prep_pf<256, bf16>");
    q4g_check_kernel(&q4k_gdn_conv_prep_pf_entry<q4k_gdn_fast_nt, true, false, true>, q4k_gdn_fast_nt,
                     "q4k_gdn_conv_prep_pf<256, dc4, f16>");
    q4g_check_kernel(&q4k_gdn_conv_prep_pf_entry<q4k_gdn_fast_nt, false, false, true>, q4k_gdn_fast_nt,
                     "q4k_gdn_conv_prep_pf<256, f16>");
    q4g_check_kernel(&q4k_gdn_out_pf_entry<q4k_gdn_fast_nt, false>, q4k_gdn_fast_nt, "q4k_gdn_out_pf<256>");
    q4g_check_kernel(&q4k_gdn_out_pf_entry<q4k_gdn_fast_nt, true>, q4k_gdn_fast_nt, "q4k_gdn_out_pf<256, bf16>");
}
