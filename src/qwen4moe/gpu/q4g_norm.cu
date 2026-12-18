// Project Maya - qwen4moe
//
// q4g_norm.cu - the CUDA / HIP / emulation entry points and launchers of RMSNorm (with its RoPE) and of the rotation
// alone (gpu/q4k_norm.h, docs/qwen4moe/GPU_DESIGN.md 4.4, 4.5). The SYCL twin is sycl/q4s_norm.cpp.
//
//   void q4g_norm(q4g_stream_t s, const q4a_norm & a);   q4_dev_ops::norm: one 16-group per row
//   void q4g_rope(q4g_stream_t s, const q4a_rope & a);   q4_dev_ops::rope: a thread per pair
//   void q4g_norm_check();                               at context creation (rule R4): every instance the launchers
//                                                        use runs NT threads on this device
//
// The launchers queue the kernel on the stream and check the launch (Q4G_CHECK on the last error); a bad argument
// throws q4::error before anything is queued. Nothing is launched for zero rows.

#include "q4k_norm.h"

template <int NT> __global__ void Q4_LAUNCH_BOUNDS(NT) q4k_norm_entry(const q4a_norm a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_norm<NT>(q4_item(), lds, a);
}

template <int NT> __global__ void Q4_LAUNCH_BOUNDS(NT) q4k_rope_entry(const q4a_rope a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_rope<NT>(q4_item(), lds, a);
}

void q4g_norm(q4g_stream_t s, const q4a_norm & a) {
    q4a_check_norm(a);
    if (a.rows == 0) {
        return;
    }
    auto * k = &q4k_norm_entry<q4k_norm_nt>;
    Q4_LAUNCH(k, dim3(q4a_norm_groups(a), 1u, 1u), dim3((unsigned) q4k_norm_nt), q4a_norm_lds_bytes(a), s, a);
    Q4G_CHECK(Q4G(GetLastError)());
}

void q4g_rope(q4g_stream_t s, const q4a_rope & a) {
    q4a_check_rope(a);
    if (a.rows == 0) {
        return;
    }
    auto * k = &q4k_rope_entry<q4k_norm_nt>;
    Q4_LAUNCH(k, dim3(q4a_rope_groups_x(a), q4a_rope_groups_y(a), 1u), dim3((unsigned) q4k_norm_nt), 0, s, a);
    Q4G_CHECK(Q4G(GetLastError)());
}

void q4g_norm_check() {
    q4g_check_kernel(&q4k_norm_entry<q4k_norm_nt>, q4k_norm_nt, "q4k_norm<256>");
    q4g_check_kernel(&q4k_rope_entry<q4k_norm_nt>, q4k_norm_nt, "q4k_rope<256>");
}
