// Project Maya - Maya-Core
//
// q4g_ple.cu - the CUDA / HIP / emulation entry points and launchers of the PLE kernels (gpu/q4k_ple.h,
// docs/maya-core/GPU_DESIGN.md 4.10). The SYCL twin is sycl/q4s_ple.cpp.
//
//   void q4g_ple_gate(q4g_stream_t s, const q4a_ple & a);       the gate, the gated value and the grouped norm of one
//                                                               PLE layer, one 16-group per (t, s) row
//   void q4g_ple_conv(q4g_stream_t s, const q4a_ple & a);       the dilated causal convolution, the residual add and
//                                                               the history update, one thread per channel
//   void q4g_ple_check();                                       at context creation (rule R4): every instance the
//                                                               launchers use runs NT threads on this device
//
// The launchers queue the kernel on the stream and check the launch (Q4G_CHECK on the last error); a bad shape throws
// q4::error before anything is queued. The gate's grid is sized for T_cap (a captured graph replays a shorter step
// and the rows past its T store nothing); the convolution's grid is the layer's geometry.

#include "q4k_ple.h"

#include <string>

// the work-group size of every launch (rule R4: the launchers launch exactly NT threads). The gate: 16 rows of
// (t, s) per work-group, one 16-group each; the convolution: 256 channels per work-group.
constexpr int q4g_ple_nt      = 256;
constexpr int q4g_ple_conv_nt = 256;

template <int NT> __global__ void Q4_LAUNCH_BOUNDS(NT) q4k_ple_gate_entry(const q4a_ple a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_ple_gate<NT>(q4_item(), lds, a);
}

template <int NT> __global__ void Q4_LAUNCH_BOUNDS(NT) q4k_ple_gate_vec_entry(const q4a_ple a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_ple_gate_vec<NT>(q4_item(), lds, a);
}

template <int NT> __global__ void Q4_LAUNCH_BOUNDS(NT) q4k_ple_conv_entry(const q4a_ple a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_ple_conv<NT>(q4_item(), lds, a);
}

template <int NT> __global__ void Q4_LAUNCH_BOUNDS(NT) q4k_ple_conv_2d_entry(const q4a_ple a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_ple_conv_2d<NT>(q4_item(), lds, a);
}

template <int NT> __global__ void Q4_LAUNCH_BOUNDS(NT) q4k_ple_conv_hist_entry(const q4a_ple a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_ple_conv_hist<NT>(q4_item(), lds, a);
}

void q4g_ple_gate(q4g_stream_t s, const q4a_ple & a) {
    q4a_check_ple(a);
    if (q4a_ple_gate_vec_ok(a)) {
        auto * k = &q4k_ple_gate_vec_entry<q4k_ple_gate_vec_nt>;
        Q4_LAUNCH(k, dim3((unsigned) a.seq.T_cap, 1u, 1u), dim3((unsigned) q4k_ple_gate_vec_nt), q4k_ple_gate_vec_lds,
                  s, a);
        Q4G_CHECK(Q4G(GetLastError)());
        return;
    }
    auto *        k    = &q4k_ple_gate_entry<q4g_ple_nt>;
    const int32_t rows = a.seq.T_cap * a.hc;
    Q4_LAUNCH(k, dim3((unsigned) ((rows + q4g_ple_nt / 16 - 1) / (q4g_ple_nt / 16)), 1u, 1u),
              dim3((unsigned) q4g_ple_nt), 0, s, a);
    Q4G_CHECK(Q4G(GetLastError)());
}

void q4g_ple_conv(q4g_stream_t s, const q4a_ple & a) {
    q4a_check_ple_conv(a);
    const int32_t d = a.hc * a.n_embd;
    if (q4a_ple_conv_2d_ok(a)) {
        const int32_t d4 = d >> 2;
        auto *        k2 = &q4k_ple_conv_2d_entry<q4k_ple_conv2d_nt>;
        Q4_LAUNCH(k2, dim3((unsigned) ((d4 + q4k_ple_conv2d_nt - 1) / q4k_ple_conv2d_nt), q4a_ple_conv_2d_gy(a), 1u),
                  dim3((unsigned) q4k_ple_conv2d_nt), 0, s, a);
        Q4G_CHECK(Q4G(GetLastError)());
        auto * kh = &q4k_ple_conv_hist_entry<q4g_ple_conv_nt>;
        Q4_LAUNCH(kh, dim3((unsigned) ((d + q4g_ple_conv_nt - 1) / q4g_ple_conv_nt), 1u, 1u),
                  dim3((unsigned) q4g_ple_conv_nt), 0, s, a);
        Q4G_CHECK(Q4G(GetLastError)());
        return;
    }
    auto * k = &q4k_ple_conv_entry<q4g_ple_conv_nt>;
    Q4_LAUNCH(k, dim3((unsigned) ((d + q4g_ple_conv_nt - 1) / q4g_ple_conv_nt), 1u, 1u),
              dim3((unsigned) q4g_ple_conv_nt), 0, s, a);
    Q4G_CHECK(Q4G(GetLastError)());
}

void q4g_ple_check() {
    q4g_check_kernel(&q4k_ple_gate_entry<q4g_ple_nt>, q4g_ple_nt, "q4k_ple_gate<256>");
    q4g_check_kernel(&q4k_ple_gate_vec_entry<q4k_ple_gate_vec_nt>, q4k_ple_gate_vec_nt, "q4k_ple_gate_vec<64>");
    q4g_check_kernel(&q4k_ple_conv_entry<q4g_ple_conv_nt>, q4g_ple_conv_nt, "q4k_ple_conv<256>");
    q4g_check_kernel(&q4k_ple_conv_2d_entry<q4k_ple_conv2d_nt>, q4k_ple_conv2d_nt, "q4k_ple_conv_2d<64>");
    q4g_check_kernel(&q4k_ple_conv_hist_entry<q4g_ple_conv_nt>, q4g_ple_conv_nt, "q4k_ple_conv_hist<256>");
}
