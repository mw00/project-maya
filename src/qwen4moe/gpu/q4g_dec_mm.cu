// Project Maya - qwen4moe
//
// gpu/q4g_dec_mm.cu - CUDA / HIP / emulation entry points and launchers for coalesced T = 1 exact FP32 dense
// decode GEMVs (F32, BF16, Q5_K, Q8_0) and fused Q5_K shared-expert gate+up+SwiGLU (gpu/q4k_dec_mm.h).
//
#include "q4k_dec_mm.h"

template <int G32> __global__ void Q4_LAUNCH_BOUNDS(q4k_dec_nt) q4k_dec_f32_entry(const q4a_mm a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_dec_f32<G32>(q4_item(), lds, a, 0);
}

template <int G32>
__global__ void Q4_LAUNCH_BOUNDS(q4k_dec_nt)
    q4k_dec_f32_multi_entry(const q4a_mm a, const q4a_mm b, const q4a_mm c, int s0, int s1) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_dec_f32_multi<G32>(q4_item(), lds, a, b, c, s0, s1);
}

template <int G32> __global__ void Q4_LAUNCH_BOUNDS(q4k_dec_nt) q4k_dec_bf16_entry(const q4a_mm a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_dec_bf16<G32>(q4_item(), lds, a, 0);
}

template <int G32>
__global__ void Q4_LAUNCH_BOUNDS(q4k_dec_nt)
    q4k_dec_bf16_multi_entry(const q4a_mm a, const q4a_mm b, const q4a_mm c, int s0, int s1) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_dec_bf16_multi<G32>(q4_item(), lds, a, b, c, s0, s1);
}

template <int G32> __global__ void Q4_LAUNCH_BOUNDS(q4k_dec_nt) q4k_dec_q5k_entry(const q4a_mm a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_dec_q5k<G32>(q4_item(), lds, a, 0);
}

template <int G32>
__global__ void Q4_LAUNCH_BOUNDS(q4k_dec_nt)
    q4k_dec_q5k_multi_entry(const q4a_mm a, const q4a_mm b, const q4a_mm c, int s0, int s1) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_dec_q5k_multi<G32>(q4_item(), lds, a, b, c, s0, s1);
}

template <int G32> __global__ void Q4_LAUNCH_BOUNDS(q4k_dec_nt) q4k_dec_q8_0_entry(const q4a_mm a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_dec_q8_0<G32>(q4_item(), lds, a);
}

template <int G32>
__global__ void Q4_LAUNCH_BOUNDS(q4k_dec_nt) q4k_shexp_gu_swiglu_q5k_entry(const q4a_mm gate, const q4a_mm up,
                                                                            float * y) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_shexp_gu_swiglu_q5k<G32>(q4_item(), lds, gate, up, y);
}

void q4g_dec_mm(q4g_stream_t s, const q4a_mm & a) {
    q4a_check_mm(a, "gemv");
    if (a.w.type == q4::T_F32) {
        const int    g32  = a.w.n_out >= 2048 ? 1 : 4;
        const int    rpb  = 8 / g32;
        const int    grid = (a.w.n_out + rpb - 1) / rpb;
        const size_t lds  = (size_t) (a.w.n_in + 16) * sizeof(float);
        auto *       k    = g32 == 1 ? &q4k_dec_f32_entry<1> : &q4k_dec_f32_entry<4>;
        Q4_LAUNCH(k, dim3((unsigned) grid), dim3((unsigned) q4k_dec_nt), lds, s, a);
    } else if (a.w.type == q4::T_BF16) {
        const int    g32  = a.w.n_out >= 2048 ? 1 : 4;
        const int    rpb  = 8 / g32;
        const int    grid = (a.w.n_out + rpb - 1) / rpb;
        const size_t lds  = (size_t) (a.w.n_in + 16) * sizeof(float);
        auto *       k    = g32 == 1 ? &q4k_dec_bf16_entry<1> : &q4k_dec_bf16_entry<4>;
        Q4_LAUNCH(k, dim3((unsigned) grid), dim3((unsigned) q4k_dec_nt), lds, s, a);
    } else if (a.w.type == q4::T_Q5_K) {
        const int    nb   = a.w.n_in / 256;
        const int    g32  = a.w.n_out >= 4096 ? 1 : (nb >= 4 ? 4 : (nb >= 2 ? 2 : 1));
        const int    rpb  = 8 / g32;
        const int    grid = (a.w.n_out + rpb - 1) / rpb;
        const size_t lds  = (size_t) (a.w.n_in + 16) * sizeof(float);
        auto *       k    = g32 == 1 ? &q4k_dec_q5k_entry<1>
                          : g32 == 2 ? &q4k_dec_q5k_entry<2>
                                     : &q4k_dec_q5k_entry<4>;
        Q4_LAUNCH(k, dim3((unsigned) grid), dim3((unsigned) q4k_dec_nt), lds, s, a);
    } else if (a.w.type == q4::T_Q8_0) {
        const size_t lds = 16u * sizeof(float);
        auto *       k   = &q4k_dec_q8_0_entry<8>;
        Q4_LAUNCH(k, dim3((unsigned) a.w.n_out), dim3((unsigned) q4k_dec_nt), lds, s, a);
    } else {
        throw q4::error("q4g_dec_mm: unsupported type");
    }
    Q4G_CHECK(Q4G(GetLastError)());
}

void q4g_dec_mm_multi(q4g_stream_t s, const q4a_mm * a, int n) {
    q4a_mm b[3] = {};
    int    tot_out = 0;
    for (int i = 0; i < n; ++i) {
        q4a_check_mm(a[i], "gemv");
        b[i] = a[i];
        tot_out += a[i].w.n_out;
    }
    const uint32_t ty  = a[0].w.type;
    const size_t   lds = (size_t) (a[0].w.n_in + 16) * sizeof(float);
    if (ty == q4::T_F32) {
        const int g32 = tot_out >= 2048 ? 1 : 4;
        const int rpb = 8 / g32;
        const int s0  = (b[0].w.n_out + rpb - 1) / rpb;
        const int s1  = (b[1].w.n_out + rpb - 1) / rpb;
        const int s2  = n == 3 ? (b[2].w.n_out + rpb - 1) / rpb : 0;
        auto *    k   = g32 == 1 ? &q4k_dec_f32_multi_entry<1> : &q4k_dec_f32_multi_entry<4>;
        Q4_LAUNCH(k, dim3((unsigned) (s0 + s1 + s2)), dim3((unsigned) q4k_dec_nt), lds, s, b[0], b[1], b[2], s0, s1);
    } else if (ty == q4::T_BF16) {
        const int g32 = tot_out >= 2048 ? 1 : 4;
        const int rpb = 8 / g32;
        const int s0  = (b[0].w.n_out + rpb - 1) / rpb;
        const int s1  = (b[1].w.n_out + rpb - 1) / rpb;
        const int s2  = n == 3 ? (b[2].w.n_out + rpb - 1) / rpb : 0;
        auto *    k   = g32 == 1 ? &q4k_dec_bf16_multi_entry<1> : &q4k_dec_bf16_multi_entry<4>;
        Q4_LAUNCH(k, dim3((unsigned) (s0 + s1 + s2)), dim3((unsigned) q4k_dec_nt), lds, s, b[0], b[1], b[2], s0, s1);
    } else if (ty == q4::T_Q5_K) {
        const int nb  = a[0].w.n_in / 256;
        const int g32 = tot_out >= 4096 ? 1 : (nb >= 4 ? 4 : (nb >= 2 ? 2 : 1));
        const int rpb = 8 / g32;
        const int s0  = (b[0].w.n_out + rpb - 1) / rpb;
        const int s1  = (b[1].w.n_out + rpb - 1) / rpb;
        const int s2  = n == 3 ? (b[2].w.n_out + rpb - 1) / rpb : 0;
        auto *    k   = g32 == 1 ? &q4k_dec_q5k_multi_entry<1>
                      : g32 == 2 ? &q4k_dec_q5k_multi_entry<2>
                                 : &q4k_dec_q5k_multi_entry<4>;
        Q4_LAUNCH(k, dim3((unsigned) (s0 + s1 + s2)), dim3((unsigned) q4k_dec_nt), lds, s, b[0], b[1], b[2], s0, s1);
    } else {
        throw q4::error("q4g_dec_mm_multi: unsupported type");
    }
    Q4G_CHECK(Q4G(GetLastError)());
}

void q4g_shexp_gu_swiglu(q4g_stream_t s, const q4a_mm & gate, const q4a_mm & up, float * y) {
    q4a_check_mm(gate, "gemv");
    q4a_check_mm(up, "gemv");
    const int    g32  = 4;
    const int    rpb  = 8 / g32;
    const int    grid = (gate.w.n_out + rpb - 1) / rpb;
    const size_t lds  = (size_t) (gate.w.n_in + 32) * sizeof(float);
    auto *       k    = &q4k_shexp_gu_swiglu_q5k_entry<g32>;
    Q4_LAUNCH(k, dim3((unsigned) grid), dim3((unsigned) q4k_dec_nt), lds, s, gate, up, y);
    Q4G_CHECK(Q4G(GetLastError)());
}

void q4g_dec_mm_check() {
    q4g_check_kernel(&q4k_dec_f32_entry<1>, q4k_dec_nt, "q4k_dec_f32<1>");
    q4g_check_kernel(&q4k_dec_f32_entry<4>, q4k_dec_nt, "q4k_dec_f32<4>");
    q4g_check_kernel(&q4k_dec_f32_multi_entry<1>, q4k_dec_nt, "q4k_dec_f32_multi<1>");
    q4g_check_kernel(&q4k_dec_f32_multi_entry<4>, q4k_dec_nt, "q4k_dec_f32_multi<4>");
    q4g_check_kernel(&q4k_dec_bf16_entry<1>, q4k_dec_nt, "q4k_dec_bf16<1>");
    q4g_check_kernel(&q4k_dec_bf16_entry<4>, q4k_dec_nt, "q4k_dec_bf16<4>");
    q4g_check_kernel(&q4k_dec_bf16_multi_entry<1>, q4k_dec_nt, "q4k_dec_bf16_multi<1>");
    q4g_check_kernel(&q4k_dec_bf16_multi_entry<4>, q4k_dec_nt, "q4k_dec_bf16_multi<4>");
    q4g_check_kernel(&q4k_dec_q5k_entry<1>, q4k_dec_nt, "q4k_dec_q5k<1>");
    q4g_check_kernel(&q4k_dec_q5k_entry<2>, q4k_dec_nt, "q4k_dec_q5k<2>");
    q4g_check_kernel(&q4k_dec_q5k_entry<4>, q4k_dec_nt, "q4k_dec_q5k<4>");
    q4g_check_kernel(&q4k_dec_q5k_multi_entry<1>, q4k_dec_nt, "q4k_dec_q5k_multi<1>");
    q4g_check_kernel(&q4k_dec_q5k_multi_entry<2>, q4k_dec_nt, "q4k_dec_q5k_multi<2>");
    q4g_check_kernel(&q4k_dec_q5k_multi_entry<4>, q4k_dec_nt, "q4k_dec_q5k_multi<4>");
    q4g_check_kernel(&q4k_dec_q8_0_entry<8>, q4k_dec_nt, "q4k_dec_q8_0<8>");
    q4g_check_kernel(&q4k_shexp_gu_swiglu_q5k_entry<4>, q4k_dec_nt, "q4k_shexp_gu_swiglu_q5k<4>");
}
