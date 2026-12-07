// Project Maya - qwen4moe
//
// q4g_gdn.cu - the CUDA / HIP / emulation entry points and launchers of the gated DeltaNet kernels (gpu/q4k_gdn.h,
// docs/qwen4moe/GPU_DESIGN.md 4.9). The SYCL twin is sycl/q4s_gdn.cpp. Each launcher is one q4_dev_ops method of
// q4_dev.h (gdn_conv, gdn_prep, gdn_scan, gdn_wy, gdn_out) on a native stream:
//
//   void q4g_gdn_conv(q4g_stream_t s, const q4a_gdn & a);  grid (ceil(cd / 256), ceil(T_cap / 16))
//   void q4g_gdn_prep(q4g_stream_t s, const q4a_gdn & a);  grid (max(ceil(2 Hk / 16), ceil(Hv / 256)), T_cap)
//   void q4g_gdn_scan(q4g_stream_t s, const q4a_gdn & a);  grid (Hv S / 16)
//   void q4g_gdn_wy(q4g_stream_t s, const q4a_gdn & a);    grid (ceil(T_cap / 64), Hv), then (Hv S / 16)
//   void q4g_gdn_out(q4g_stream_t s, const q4a_gdn & a);   grid (ceil(Hv / 16), T_cap)
//   void q4g_gdn_check();                                  at context creation (rule R4): every instance the
//                                                          launchers use runs 256 threads on this device
//
// Work-groups of 256 threads (Q4K_GDN_NT). A bad shape throws q4::error before anything is queued; the launch is
// checked (Q4G_CHECK on the last error).

#include "q4k_gdn.h"

#include <algorithm>
#include <string>

template <int NT> __global__ void Q4_LAUNCH_BOUNDS(NT) q4k_gdn_conv_entry(const q4a_gdn a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_gdn_conv<NT>(q4_item(), lds, a);
}

template <int NT> __global__ void Q4_LAUNCH_BOUNDS(NT) q4k_gdn_prep_entry(const q4a_gdn a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_gdn_prep<NT>(q4_item(), lds, a);
}

template <int NT, int R> __global__ void Q4_LAUNCH_BOUNDS(NT) q4k_gdn_scan_entry(const q4a_gdn a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_gdn_scan<NT, R>(q4_item(), lds, a);
}

template <int NT> __global__ void Q4_LAUNCH_BOUNDS(NT) q4k_gdn_out_entry(const q4a_gdn a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_gdn_out<NT>(q4_item(), lds, a);
}

template <int NT, int C> __global__ void Q4_LAUNCH_BOUNDS(NT) q4k_gdn_wy_mat_entry(const q4a_gdn a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_gdn_wy_mat<NT, C>(q4_item(), lds, a);
}

template <int NT, int R, int C> __global__ void Q4_LAUNCH_BOUNDS(NT) q4k_gdn_wy_state_entry(const q4a_gdn a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_gdn_wy_state<NT, R, C>(q4_item(), lds, a);
}

template <int NT, int TC, bool IS_F32> __global__ void Q4_LAUNCH_BOUNDS(NT) q4k_gdn_ba_entry(const q4a_gdn_fast a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_gdn_ba<NT, TC, IS_F32>(q4_item(), lds, a);
}

template <int NT> __global__ void Q4_LAUNCH_BOUNDS(NT) q4k_gdn_conv_norm_fast_entry(const q4a_gdn a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_gdn_conv_norm_fast<NT>(q4_item(), lds, a);
}

template <int NT> __global__ void Q4_LAUNCH_BOUNDS(NT) q4k_gdn_scan_fast_entry(const q4a_gdn a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_gdn_scan_fast<NT>(q4_item(), lds, a);
}

template <int NT> __global__ void Q4_LAUNCH_BOUNDS(NT) q4k_gdn_scan_prefill_entry(const q4a_gdn a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_gdn_scan_prefill<NT>(q4_item(), lds, a);
}

template <int NT> __global__ void Q4_LAUNCH_BOUNDS(NT) q4k_gdn_out_fast_entry(const q4a_gdn a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_gdn_out_fast<NT>(q4_item(), lds, a);
}

namespace {

constexpr int q4g_gdn_nt = Q4K_GDN_NT;
constexpr int q4g_gdn_c  = Q4A_GDN_WY_C;

unsigned q4g_gdn_cdiv(int64_t n, int64_t d) {
    return (unsigned) ((n + d - 1) / d);
}

}  // namespace

void q4g_gdn_conv(q4g_stream_t s, const q4a_gdn & a) {
    q4a_check_gdn(a, "conv");
    auto * k = &q4k_gdn_conv_entry<q4g_gdn_nt>;
    Q4_LAUNCH(k, dim3(q4g_gdn_cdiv(q4a_gdn_cd(a), q4g_gdn_nt), q4g_gdn_cdiv(a.seq.T_cap, Q4K_GDN_CONV_TT)),
              dim3((unsigned) q4g_gdn_nt), 0, s, a);
    Q4G_CHECK(Q4G(GetLastError)());
}

void q4g_gdn_prep(q4g_stream_t s, const q4a_gdn & a) {
    q4a_check_gdn(a, "prep");
    const unsigned gx = std::max(q4g_gdn_cdiv(2 * a.Hk, q4g_gdn_nt / 16), q4g_gdn_cdiv(a.Hv, q4g_gdn_nt));
    auto *         k  = &q4k_gdn_prep_entry<q4g_gdn_nt>;
    Q4_LAUNCH(k, dim3(gx, (unsigned) a.seq.T_cap), dim3((unsigned) q4g_gdn_nt), 0, s, a);
    Q4G_CHECK(Q4G(GetLastError)());
}

void q4g_gdn_scan(q4g_stream_t s, const q4a_gdn & a) {
    q4a_check_gdn(a, "scan");
    void (*k)(const q4a_gdn) = nullptr;
    switch (a.S) {
        case 16: k = &q4k_gdn_scan_entry<q4g_gdn_nt, 1>; break;
        case 32: k = &q4k_gdn_scan_entry<q4g_gdn_nt, 2>; break;
        case 64: k = &q4k_gdn_scan_entry<q4g_gdn_nt, 4>; break;
        case 128: k = &q4k_gdn_scan_entry<q4g_gdn_nt, 8>; break;
        default: k = &q4k_gdn_scan_entry<q4g_gdn_nt, 16>; break;  // 256 (q4a_check_gdn)
    }
    const unsigned gx = q4g_gdn_cdiv((int64_t) a.Hv * a.S, q4g_gdn_nt / 16);
    Q4_LAUNCH(k, dim3(gx), dim3((unsigned) q4g_gdn_nt), q4k_gdn_scan_lds_bytes(a.S), s, a);
    Q4G_CHECK(Q4G(GetLastError)());
}

void q4g_gdn_wy(q4g_stream_t s, const q4a_gdn & a) {
    q4a_check_gdn(a, "wy");
    auto * km = &q4k_gdn_wy_mat_entry<q4g_gdn_nt, q4g_gdn_c>;
    Q4_LAUNCH(km, dim3(q4g_gdn_cdiv(a.seq.T_cap, q4g_gdn_c), (unsigned) a.Hv), dim3((unsigned) q4g_gdn_nt),
              q4k_gdn_wy_mat_lds_bytes(), s, a);
    Q4G_CHECK(Q4G(GetLastError)());
    void (*k)(const q4a_gdn) = nullptr;
    switch (a.S) {
        case 16: k = &q4k_gdn_wy_state_entry<q4g_gdn_nt, 1, q4g_gdn_c>; break;
        case 32: k = &q4k_gdn_wy_state_entry<q4g_gdn_nt, 2, q4g_gdn_c>; break;
        case 64: k = &q4k_gdn_wy_state_entry<q4g_gdn_nt, 4, q4g_gdn_c>; break;
        default: k = &q4k_gdn_wy_state_entry<q4g_gdn_nt, 8, q4g_gdn_c>; break;  // 128 (q4a_check_gdn)
    }
    const unsigned gx = q4g_gdn_cdiv((int64_t) a.Hv * a.S, q4g_gdn_nt / 16);
    Q4_LAUNCH(k, dim3(gx), dim3((unsigned) q4g_gdn_nt), q4k_gdn_wy_state_lds_bytes(a.S), s, a);
    Q4G_CHECK(Q4G(GetLastError)());
}

void q4g_gdn_out(q4g_stream_t s, const q4a_gdn & a) {
    q4a_check_gdn(a, "out");
    auto * k = &q4k_gdn_out_entry<q4g_gdn_nt>;
    Q4_LAUNCH(k, dim3(q4g_gdn_cdiv(a.Hv, q4g_gdn_nt / 16), (unsigned) a.seq.T_cap), dim3((unsigned) q4g_gdn_nt), 0,
              s, a);
    Q4G_CHECK(Q4G(GetLastError)());
}

void q4g_gdn_fast(q4g_stream_t s, const q4a_gdn_fast & a) {
    const q4a_gdn & g = a.g;
    if (g.seq.step == nullptr || g.seq.T_cap < 1 || g.seq.T_cap > 8 || g.S != 128 || g.Hk < 1 || g.Hv < 1 ||
        g.dc < 1 || g.dc > Q4K_GDN_DC_MAX || (a.n_embd & 7) != 0 || (a.ld_x & 3) != 0 || a.x_in == nullptr ||
        a.beta_w == nullptr || a.alpha_w == nullptr || g.qkv == nullptr || g.conv_w == nullptr || g.dt == nullptr ||
        g.a == nullptr || g.norm_w == nullptr || g.x == nullptr || g.beta == nullptr || g.g == nullptr ||
        g.o == nullptr || g.z == nullptr || g.y == nullptr || g.st.base == nullptr) {
        throw q4::error("q4g_gdn_fast: bad arguments");
    }
    const int tc = g.seq.T_cap <= 1 ? 1 : g.seq.T_cap <= 2 ? 2 : g.seq.T_cap <= 4 ? 4 : 8;
    void (*k_ba)(const q4a_gdn_fast) = nullptr;
    if (a.ba_is_f32 != 0) {
        switch (tc) {
            case 1: k_ba = &q4k_gdn_ba_entry<q4k_gdn_fast_nt, 1, true>; break;
            case 2: k_ba = &q4k_gdn_ba_entry<q4k_gdn_fast_nt, 2, true>; break;
            case 4: k_ba = &q4k_gdn_ba_entry<q4k_gdn_fast_nt, 4, true>; break;
            default: k_ba = &q4k_gdn_ba_entry<q4k_gdn_fast_nt, 8, true>; break;
        }
    } else {
        switch (tc) {
            case 1: k_ba = &q4k_gdn_ba_entry<q4k_gdn_fast_nt, 1, false>; break;
            case 2: k_ba = &q4k_gdn_ba_entry<q4k_gdn_fast_nt, 2, false>; break;
            case 4: k_ba = &q4k_gdn_ba_entry<q4k_gdn_fast_nt, 4, false>; break;
            default: k_ba = &q4k_gdn_ba_entry<q4k_gdn_fast_nt, 8, false>; break;
        }
    }
    Q4_LAUNCH(k_ba, dim3((unsigned) (2 * g.Hv), 1u, 1u), dim3((unsigned) q4k_gdn_fast_nt), 8u * sizeof(float), s, a);
    Q4G_CHECK(Q4G(GetLastError)());

    auto * k_cn = &q4k_gdn_conv_norm_fast_entry<q4k_gdn_fast_nt>;
    Q4_LAUNCH(k_cn, dim3((unsigned) (2 * g.Hk + g.Hv), 1u, 1u), dim3((unsigned) q4k_gdn_fast_nt), 8u * sizeof(float),
              s, g);
    Q4G_CHECK(Q4G(GetLastError)());

    auto * k_sc = &q4k_gdn_scan_fast_entry<q4k_gdn_fast_nt>;
    Q4_LAUNCH(k_sc, dim3(q4g_gdn_cdiv((int64_t) g.Hv * 128, 4), 1u, 1u), dim3((unsigned) q4k_gdn_fast_nt),
              8u * sizeof(float), s, g);
    Q4G_CHECK(Q4G(GetLastError)());

    auto * k_out = &q4k_gdn_out_fast_entry<q4k_gdn_fast_nt>;
    Q4_LAUNCH(k_out, dim3((unsigned) g.Hv, 1u, 1u), dim3((unsigned) q4k_gdn_fast_nt), 8u * sizeof(float), s, g);
    Q4G_CHECK(Q4G(GetLastError)());
}

void q4g_gdn_scan_fast_only(q4g_stream_t s, const q4a_gdn & g) {
    if (g.seq.step == nullptr || g.seq.T_cap < 1 || g.S != 128 || g.Hk < 1 || g.Hv < 1 || g.x == nullptr ||
        g.beta == nullptr || g.g == nullptr || g.st.base == nullptr) {
        throw q4::error("q4g_gdn_scan_fast_only: bad arguments");
    }
    if (g.seq.T_cap >= 16) {
        auto * k_pf = &q4k_gdn_scan_prefill_entry<q4k_gdn_pf_nt>;
        Q4_LAUNCH(k_pf, dim3((unsigned) (g.Hv * 8), 1u, 1u), dim3((unsigned) q4k_gdn_pf_nt), q4k_gdn_pf_lds, s, g);
        Q4G_CHECK(Q4G(GetLastError)());
        return;
    }
    auto * k_sc = &q4k_gdn_scan_fast_entry<q4k_gdn_fast_nt>;
    Q4_LAUNCH(k_sc, dim3(q4g_gdn_cdiv((int64_t) g.Hv * 128, 4), 1u, 1u), dim3((unsigned) q4k_gdn_fast_nt),
              8u * sizeof(float), s, g);
    Q4G_CHECK(Q4G(GetLastError)());
}

void q4g_gdn_check() {
    const int nt = q4g_gdn_nt;
    q4g_check_kernel(&q4k_gdn_conv_entry<q4g_gdn_nt>, nt, "q4k_gdn_conv<256>");
    q4g_check_kernel(&q4k_gdn_prep_entry<q4g_gdn_nt>, nt, "q4k_gdn_prep<256>");
    q4g_check_kernel(&q4k_gdn_out_entry<q4g_gdn_nt>, nt, "q4k_gdn_out<256>");
    q4g_check_kernel(&q4k_gdn_scan_entry<q4g_gdn_nt, 1>, nt, "q4k_gdn_scan<256, 1>");
    q4g_check_kernel(&q4k_gdn_scan_entry<q4g_gdn_nt, 2>, nt, "q4k_gdn_scan<256, 2>");
    q4g_check_kernel(&q4k_gdn_scan_entry<q4g_gdn_nt, 4>, nt, "q4k_gdn_scan<256, 4>");
    q4g_check_kernel(&q4k_gdn_scan_entry<q4g_gdn_nt, 8>, nt, "q4k_gdn_scan<256, 8>");
    q4g_check_kernel(&q4k_gdn_scan_entry<q4g_gdn_nt, 16>, nt, "q4k_gdn_scan<256, 16>");
    q4g_check_kernel(&q4k_gdn_wy_mat_entry<q4g_gdn_nt, q4g_gdn_c>, nt, "q4k_gdn_wy_mat<256, 64>");
    q4g_check_kernel(&q4k_gdn_wy_state_entry<q4g_gdn_nt, 1, q4g_gdn_c>, nt, "q4k_gdn_wy_state<256, 1, 64>");
    q4g_check_kernel(&q4k_gdn_wy_state_entry<q4g_gdn_nt, 2, q4g_gdn_c>, nt, "q4k_gdn_wy_state<256, 2, 64>");
    q4g_check_kernel(&q4k_gdn_wy_state_entry<q4g_gdn_nt, 4, q4g_gdn_c>, nt, "q4k_gdn_wy_state<256, 4, 64>");
    q4g_check_kernel(&q4k_gdn_wy_state_entry<q4g_gdn_nt, 8, q4g_gdn_c>, nt, "q4k_gdn_wy_state<256, 8, 64>");
    q4g_check_kernel(&q4k_gdn_ba_entry<q4k_gdn_fast_nt, 1, false>, q4k_gdn_fast_nt, "q4k_gdn_ba<128, 1, f16>");
    q4g_check_kernel(&q4k_gdn_ba_entry<q4k_gdn_fast_nt, 2, false>, q4k_gdn_fast_nt, "q4k_gdn_ba<128, 2, f16>");
    q4g_check_kernel(&q4k_gdn_ba_entry<q4k_gdn_fast_nt, 4, false>, q4k_gdn_fast_nt, "q4k_gdn_ba<128, 4, f16>");
    q4g_check_kernel(&q4k_gdn_ba_entry<q4k_gdn_fast_nt, 8, false>, q4k_gdn_fast_nt, "q4k_gdn_ba<128, 8, f16>");
    q4g_check_kernel(&q4k_gdn_ba_entry<q4k_gdn_fast_nt, 1, true>, q4k_gdn_fast_nt, "q4k_gdn_ba<128, 1, f32>");
    q4g_check_kernel(&q4k_gdn_ba_entry<q4k_gdn_fast_nt, 2, true>, q4k_gdn_fast_nt, "q4k_gdn_ba<128, 2, f32>");
    q4g_check_kernel(&q4k_gdn_ba_entry<q4k_gdn_fast_nt, 4, true>, q4k_gdn_fast_nt, "q4k_gdn_ba<128, 4, f32>");
    q4g_check_kernel(&q4k_gdn_ba_entry<q4k_gdn_fast_nt, 8, true>, q4k_gdn_fast_nt, "q4k_gdn_ba<128, 8, f32>");
    q4g_check_kernel(&q4k_gdn_conv_norm_fast_entry<q4k_gdn_fast_nt>, q4k_gdn_fast_nt, "q4k_gdn_conv_norm_fast<128>");
    q4g_check_kernel(&q4k_gdn_scan_fast_entry<q4k_gdn_fast_nt>, q4k_gdn_fast_nt, "q4k_gdn_scan_fast<128>");
    q4g_check_kernel(&q4k_gdn_scan_prefill_entry<q4k_gdn_pf_nt>, q4k_gdn_pf_nt, "q4k_gdn_scan_prefill<256>");
    q4g_check_kernel(&q4k_gdn_out_fast_entry<q4k_gdn_fast_nt>, q4k_gdn_fast_nt, "q4k_gdn_out_fast<128>");
}
