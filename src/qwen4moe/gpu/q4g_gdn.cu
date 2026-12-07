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
#include "q4k_gdn_wy.h"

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

template <int NT, int TC, bool IS_F32>
__global__ void Q4_LAUNCH_BOUNDS(NT) q4k_gdn_ba_conv_norm_fast_entry(const q4a_gdn_fast a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_gdn_ba_conv_norm_fast<NT, TC, IS_F32>(q4_item(), lds, a);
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

template <int NT, int C> __global__ void Q4_LAUNCH_BOUNDS(NT) q4k_gdn_wy_mat_tc_entry(const q4a_gdn a, int chunk0) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_gdn_wy_mat_tc<NT, C>(q4_item(), lds, a, chunk0);
}

template <int NT, int C> __global__ void Q4_LAUNCH_BOUNDS(NT) q4k_gdn_wy_state_tc_entry(const q4a_gdn a, int chunk0, int nch) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_gdn_wy_state_tc<NT, C>(q4_item(), lds, a, chunk0, nch);
}

__global__ void Q4_LAUNCH_BOUNDS(128) q4k_gdn_conv_prep_fast_entry(const q4a_gdn a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_gdn_conv_prep_fast<128>(q4_item(), lds, a);
}

__global__ void Q4_LAUNCH_BOUNDS(128) q4k_gdn_wy_mat_bf16_entry(const q4a_gdn a, int chunk0) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_gdn_wy_mat_bf16<128>(q4_item(), lds, a, chunk0);
}

__global__ void Q4_LAUNCH_BOUNDS(256) q4k_gdn_wy_state_bf16_entry(const q4a_gdn a, int chunk0, int nch) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_gdn_wy_state_bf16<256>(q4_item(), lds, a, chunk0, nch);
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
    const int tc = g.seq.T_cap <= 1 ? 1 : g.seq.T_cap <= 2 ? 2 : g.seq.T_cap <= 3 ? 3 : g.seq.T_cap <= 4 ? 4 : 8;
    void (*k_bc)(const q4a_gdn_fast) = nullptr;
    if (a.ba_is_f32 != 0) {
        switch (tc) {
            case 1: k_bc = &q4k_gdn_ba_conv_norm_fast_entry<q4k_gdn_ex_fast_nt, 1, true>; break;
            case 2: k_bc = &q4k_gdn_ba_conv_norm_fast_entry<q4k_gdn_ex_fast_nt, 2, true>; break;
            case 3: k_bc = &q4k_gdn_ba_conv_norm_fast_entry<q4k_gdn_ex_fast_nt, 3, true>; break;
            case 4: k_bc = &q4k_gdn_ba_conv_norm_fast_entry<q4k_gdn_ex_fast_nt, 4, true>; break;
            default: k_bc = &q4k_gdn_ba_conv_norm_fast_entry<q4k_gdn_ex_fast_nt, 8, true>; break;
        }
    } else {
        switch (tc) {
            case 1: k_bc = &q4k_gdn_ba_conv_norm_fast_entry<q4k_gdn_ex_fast_nt, 1, false>; break;
            case 2: k_bc = &q4k_gdn_ba_conv_norm_fast_entry<q4k_gdn_ex_fast_nt, 2, false>; break;
            case 3: k_bc = &q4k_gdn_ba_conv_norm_fast_entry<q4k_gdn_ex_fast_nt, 3, false>; break;
            case 4: k_bc = &q4k_gdn_ba_conv_norm_fast_entry<q4k_gdn_ex_fast_nt, 4, false>; break;
            default: k_bc = &q4k_gdn_ba_conv_norm_fast_entry<q4k_gdn_ex_fast_nt, 8, false>; break;
        }
    }
    Q4_LAUNCH(k_bc, dim3((unsigned) (3 * g.Hv + 2 * g.Hk), 1u, 1u), dim3((unsigned) q4k_gdn_ex_fast_nt),
              8u * sizeof(float), s, a);
    Q4G_CHECK(Q4G(GetLastError)());

    auto * k_sc = &q4k_gdn_scan_fast_entry<q4k_gdn_ex_fast_nt>;
    Q4_LAUNCH(k_sc, dim3(q4g_gdn_cdiv((int64_t) g.Hv * 128, 4), 1u, 1u), dim3((unsigned) q4k_gdn_ex_fast_nt),
              8u * sizeof(float), s, g);
    Q4G_CHECK(Q4G(GetLastError)());

    auto * k_out = &q4k_gdn_out_fast_entry<q4k_gdn_ex_fast_nt>;
    Q4_LAUNCH(k_out, dim3((unsigned) g.Hv, 1u, 1u), dim3((unsigned) q4k_gdn_ex_fast_nt), 8u * sizeof(float), s, g);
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
    auto * k_sc = &q4k_gdn_scan_fast_entry<q4k_gdn_ex_fast_nt>;
    Q4_LAUNCH(k_sc, dim3(q4g_gdn_cdiv((int64_t) g.Hv * 128, 4), 1u, 1u), dim3((unsigned) q4k_gdn_ex_fast_nt),
              8u * sizeof(float), s, g);
    Q4G_CHECK(Q4G(GetLastError)());
}

bool q4g_gdn_wy_tc_supported(const q4a_gdn & a) {
#if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU)
    if (!q4k_gdn_wy_s_ok(a.S) || a.seq.T_cap <= 8 || a.st.win != nullptr || a.Hv > 65535) {
        return false;
    }
    static int ok = -1;
    if (ok < 0) {
        ok      = 0;
        int dev = 0;
        if (Q4G(GetDevice)(&dev) == Q4G(Success)) {
            int major = 0;
            if (Q4G(DeviceGetAttribute)(&major, Q4G(DevAttrComputeCapabilityMajor), dev) == Q4G(Success) &&
                major >= 8) {
                Q4G(FuncAttributes) fm{}, fs{};
                if (Q4G(FuncGetAttributes)(&fm, (const void *) &q4k_gdn_wy_mat_tc_entry<q4g_gdn_nt, q4g_gdn_c>) ==
                        Q4G(Success) &&
                    Q4G(FuncGetAttributes)(&fs, (const void *) &q4k_gdn_wy_state_tc_entry<q4g_gdn_nt, q4g_gdn_c>) ==
                        Q4G(Success) &&
                    fm.binaryVersion >= 80 && fs.binaryVersion >= 80) {
                    ok = 1;
                }
            }
        }
    }
    return ok == 1;
#else
    (void) a;
    return false;
#endif
}

void q4g_gdn_wy_tc(q4g_stream_t s, const q4a_gdn & a, float * wy_buf, uint64_t wy_floats) {
    if (a.fuse_out != 0u && a.S == 128 && a.dc == 4 && a.Hv <= 128 && a.x_raw == nullptr && a.st.win == nullptr) {
        q4a_check_gdn(a, "conv");
        q4a_check_gdn(a, "scan");
        q4a_check_gdn(a, "out");
        const uint64_t per_ch = (uint64_t) a.Hv * q4kf_gdn_wy_block;
        if (wy_buf == nullptr || wy_floats < per_ch) {
            throw q4::error("gdn_wy_tc(bf16): invalid scratch");
        }
        auto * kcp = &q4k_gdn_conv_prep_fast_entry;
        Q4_LAUNCH(kcp, dim3((unsigned) (2 * a.Hk + a.Hv), q4g_gdn_cdiv(a.seq.T_cap, q4kf_gdn_cp_tt), 1u),
                  dim3(128u), q4kf_gdn_conv_prep_lds, s, a);
        Q4G_CHECK(Q4G(GetLastError)());
        const int nch_tot = (a.seq.T_cap + q4g_gdn_c - 1) / q4g_gdn_c;
        const int max_ch  = (int) std::min<uint64_t>((uint64_t) nch_tot, wy_floats / per_ch);
        q4a_gdn   aw      = a;
        aw.wy             = wy_buf;
        aw.wy_floats      = wy_floats;
        for (int c0 = 0; c0 < nch_tot; c0 += max_ch) {
            const int nch_run = std::min(max_ch, nch_tot - c0);
            auto *    km      = &q4k_gdn_wy_mat_bf16_entry;
            Q4_LAUNCH(km, dim3((unsigned) nch_run, (unsigned) a.Hv, 1u), dim3(128u), q4kf_gdn_wy_mat_lds, s, aw, c0);
            Q4G_CHECK(Q4G(GetLastError)());
            auto * ks = &q4k_gdn_wy_state_bf16_entry;
            Q4_LAUNCH(ks, dim3((unsigned) a.Hv, 1u, 1u), dim3(256u), q4kf_gdn_wy_state_lds, s, aw, c0, nch_run);
            Q4G_CHECK(Q4G(GetLastError)());
        }
        return;
    }
    q4a_check_gdn(a, "scan");
    const uint64_t per_ch = (uint64_t) a.Hv * q4a_gdn_wy_block(a.S);
    if (wy_buf == nullptr || wy_floats < per_ch || !q4k_gdn_wy_s_ok(a.S) || a.Hv > 65535) {
        throw q4::error("gdn_wy_tc: invalid scratch or shape");
    }
    const int nch_tot = (a.seq.T_cap + q4g_gdn_c - 1) / q4g_gdn_c;
    const int max_ch  = (int) std::min<uint64_t>((uint64_t) nch_tot, wy_floats / per_ch);
    q4a_gdn   aw      = a;
    aw.wy             = wy_buf;
    aw.wy_floats      = wy_floats;
    const unsigned sgx = q4g_gdn_cdiv(a.S, 32);
    for (int c0 = 0; c0 < nch_tot; c0 += max_ch) {
        const int nch_run = std::min(max_ch, nch_tot - c0);
        auto *    km      = &q4k_gdn_wy_mat_tc_entry<q4g_gdn_nt, q4g_gdn_c>;
        Q4_LAUNCH(km, dim3((unsigned) nch_run, (unsigned) a.Hv, 1u), dim3((unsigned) q4g_gdn_nt),
                  q4k_gdn_wy_mat_tc_lds(), s, aw, c0);
        Q4G_CHECK(Q4G(GetLastError)());
        auto * ks = &q4k_gdn_wy_state_tc_entry<q4g_gdn_nt, q4g_gdn_c>;
        Q4_LAUNCH(ks, dim3(sgx, (unsigned) a.Hv, 1u), dim3((unsigned) q4g_gdn_nt),
                  q4k_gdn_wy_state_tc_lds(), s, aw, c0, nch_run);
        Q4G_CHECK(Q4G(GetLastError)());
    }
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
    q4g_check_kernel(&q4k_gdn_ba_entry<q4k_gdn_ex_fast_nt, 1, false>, q4k_gdn_ex_fast_nt, "q4k_gdn_ba<128, 1, f16>");
    q4g_check_kernel(&q4k_gdn_ba_entry<q4k_gdn_ex_fast_nt, 2, false>, q4k_gdn_ex_fast_nt, "q4k_gdn_ba<128, 2, f16>");
    q4g_check_kernel(&q4k_gdn_ba_entry<q4k_gdn_ex_fast_nt, 4, false>, q4k_gdn_ex_fast_nt, "q4k_gdn_ba<128, 4, f16>");
    q4g_check_kernel(&q4k_gdn_ba_entry<q4k_gdn_ex_fast_nt, 8, false>, q4k_gdn_ex_fast_nt, "q4k_gdn_ba<128, 8, f16>");
    q4g_check_kernel(&q4k_gdn_ba_entry<q4k_gdn_ex_fast_nt, 1, true>, q4k_gdn_ex_fast_nt, "q4k_gdn_ba<128, 1, f32>");
    q4g_check_kernel(&q4k_gdn_ba_entry<q4k_gdn_ex_fast_nt, 2, true>, q4k_gdn_ex_fast_nt, "q4k_gdn_ba<128, 2, f32>");
    q4g_check_kernel(&q4k_gdn_ba_entry<q4k_gdn_ex_fast_nt, 4, true>, q4k_gdn_ex_fast_nt, "q4k_gdn_ba<128, 4, f32>");
    q4g_check_kernel(&q4k_gdn_ba_entry<q4k_gdn_ex_fast_nt, 8, true>, q4k_gdn_ex_fast_nt, "q4k_gdn_ba<128, 8, f32>");
    q4g_check_kernel(&q4k_gdn_ba_conv_norm_fast_entry<q4k_gdn_ex_fast_nt, 1, false>, q4k_gdn_ex_fast_nt, "q4k_gdn_ba_cn<128, 1, f16>");
    q4g_check_kernel(&q4k_gdn_ba_conv_norm_fast_entry<q4k_gdn_ex_fast_nt, 2, false>, q4k_gdn_ex_fast_nt, "q4k_gdn_ba_cn<128, 2, f16>");
    q4g_check_kernel(&q4k_gdn_ba_conv_norm_fast_entry<q4k_gdn_ex_fast_nt, 3, false>, q4k_gdn_ex_fast_nt, "q4k_gdn_ba_cn<128, 3, f16>");
    q4g_check_kernel(&q4k_gdn_ba_conv_norm_fast_entry<q4k_gdn_ex_fast_nt, 4, false>, q4k_gdn_ex_fast_nt, "q4k_gdn_ba_cn<128, 4, f16>");
    q4g_check_kernel(&q4k_gdn_ba_conv_norm_fast_entry<q4k_gdn_ex_fast_nt, 8, false>, q4k_gdn_ex_fast_nt, "q4k_gdn_ba_cn<128, 8, f16>");
    q4g_check_kernel(&q4k_gdn_ba_conv_norm_fast_entry<q4k_gdn_ex_fast_nt, 1, true>, q4k_gdn_ex_fast_nt, "q4k_gdn_ba_cn<128, 1, f32>");
    q4g_check_kernel(&q4k_gdn_ba_conv_norm_fast_entry<q4k_gdn_ex_fast_nt, 2, true>, q4k_gdn_ex_fast_nt, "q4k_gdn_ba_cn<128, 2, f32>");
    q4g_check_kernel(&q4k_gdn_ba_conv_norm_fast_entry<q4k_gdn_ex_fast_nt, 3, true>, q4k_gdn_ex_fast_nt, "q4k_gdn_ba_cn<128, 3, f32>");
    q4g_check_kernel(&q4k_gdn_ba_conv_norm_fast_entry<q4k_gdn_ex_fast_nt, 4, true>, q4k_gdn_ex_fast_nt, "q4k_gdn_ba_cn<128, 4, f32>");
    q4g_check_kernel(&q4k_gdn_ba_conv_norm_fast_entry<q4k_gdn_ex_fast_nt, 8, true>, q4k_gdn_ex_fast_nt, "q4k_gdn_ba_cn<128, 8, f32>");
    q4g_check_kernel(&q4k_gdn_conv_norm_fast_entry<q4k_gdn_ex_fast_nt>, q4k_gdn_ex_fast_nt, "q4k_gdn_conv_norm_fast<128>");
    q4g_check_kernel(&q4k_gdn_scan_fast_entry<q4k_gdn_ex_fast_nt>, q4k_gdn_ex_fast_nt, "q4k_gdn_scan_fast<128>");
    q4g_check_kernel(&q4k_gdn_scan_prefill_entry<q4k_gdn_pf_nt>, q4k_gdn_pf_nt, "q4k_gdn_scan_prefill<256>");
    q4g_check_kernel(&q4k_gdn_out_fast_entry<q4k_gdn_ex_fast_nt>, q4k_gdn_ex_fast_nt, "q4k_gdn_out_fast<128>");
#if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU)
    (void) Q4G(FuncSetAttribute)((const void *) &q4k_gdn_wy_mat_tc_entry<q4g_gdn_nt, q4g_gdn_c>,
                                 Q4G(FuncAttributePreferredSharedMemoryCarveout), 100);
    (void) Q4G(FuncSetAttribute)((const void *) &q4k_gdn_wy_state_tc_entry<q4g_gdn_nt, q4g_gdn_c>,
                                 Q4G(FuncAttributePreferredSharedMemoryCarveout), 100);
    q4g_check_kernel(&q4k_gdn_wy_mat_tc_entry<q4g_gdn_nt, q4g_gdn_c>, nt, "q4k_gdn_wy_mat_tc<256, 64>");
    q4g_check_kernel(&q4k_gdn_wy_state_tc_entry<q4g_gdn_nt, q4g_gdn_c>, nt, "q4k_gdn_wy_state_tc<256, 64>");
    (void) Q4G(FuncSetAttribute)((const void *) &q4k_gdn_wy_mat_bf16_entry,
                                 Q4G(FuncAttributePreferredSharedMemoryCarveout), 100);
    (void) Q4G(FuncSetAttribute)((const void *) &q4k_gdn_wy_state_bf16_entry,
                                 Q4G(FuncAttributePreferredSharedMemoryCarveout), 100);
    q4g_check_kernel(&q4k_gdn_conv_prep_fast_entry, 128, "q4k_gdn_conv_prep_fast<128>");
    q4g_check_kernel(&q4k_gdn_wy_mat_bf16_entry, 128, "q4k_gdn_wy_mat_bf16<128>");
    q4g_check_kernel(&q4k_gdn_wy_state_bf16_entry, 256, "q4k_gdn_wy_state_bf16<256>");
#endif
}
