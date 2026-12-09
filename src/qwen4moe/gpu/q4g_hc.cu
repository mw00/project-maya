// Project Maya - qwen4moe
//
// q4g_hc.cu - the CUDA / HIP / emulation entry points and launchers of the hyper-connection kernels
// (gpu/q4k_hc.h, docs/qwen4moe/GPU_DESIGN.md 4.6). The SYCL twin is sycl/q4s_hc.cpp.
//
//   void q4g_hc_up_mix(q4g_stream_t s, const q4a_hc_mix & a);      the stream mixer; grid (ceil(n_embd/16), T), or, on
//                                                                  the AMD body (gpu/q4k_hc_amd.h: a gate row read
//                                                                  once for 16 tokens), grid (ceil(n_embd/16), ceil(T/16))
//   q4g_hc_combine: the residual scatter, including the four-stream vectorized CUDA prompt path
//   void q4g_hc_check();                                           at context creation (rule R4): every instance the
//                                                                  launchers use runs NT threads on this device
//
// The launchers check their arguments, queue the kernel on the stream and check the launch (Q4G_CHECK on the last
// error); a type without a decoder or a bad shape throws q4::error before anything is queued.

#include "q4k_hc.h"
#include "q4k_hc_amd.h"  // the AMD body of the stream mixer (a HIP build only; nothing else sees it)

#include <cstdlib>
#include <cstring>
#include <string>

// the work-group size of every hyper-connection launch (rule R4: the launchers launch exactly NT threads). 256 gives
// the mixer sixteen 16-lane groups, one output element each (design 4.6 step 3).
constexpr int q4g_hc_mix_nt     = 256;
constexpr int q4g_hc_combine_nt = 256;

template <int NT, uint32_t TYPE>
__global__ void Q4_LAUNCH_BOUNDS(NT) q4k_hc_up_mix_entry(const q4a_hc_mix a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_hc_up_mix<NT, TYPE>(q4_item(), lds, a);
}

template <int NT> __global__ void Q4_LAUNCH_BOUNDS(NT) q4k_hc_combine_entry(const q4a_hc_combine a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_hc_combine<NT>(q4_item(), lds, a);
}

template <int NT> __global__ void Q4_LAUNCH_BOUNDS(NT) q4k_hc_mix_gate_entry(const q4a_hc_mix_gate a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_hc_mix_gate<NT>(q4_item(), lds, a);
}

#if defined(Q4_HCA)
template <int NT, uint32_t TYPE>
__global__ void Q4_LAUNCH_BOUNDS(NT) q4k_hc_up_mix_b_entry(const q4a_hc_mix a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_hc_up_mix_b<NT, TYPE>(q4_item(), lds, a);
}
#endif

void q4g_hc_up_mix(q4g_stream_t s, const q4a_hc_mix & a) {
    q4a_check_hc_mix(a);
#if defined(Q4_HCA)
    // The AMD body (gpu/q4k_hc_amd.h): a gate row read once for 16 tokens, bit for bit the canonical result. It needs
    // the 16-segments-of-16 rank and a chunk of at least 16 tokens; a shorter chunk keeps the canonical body, where the
    // row is read once a token anyway and there is nothing to share. MAYA_Q4_GPU_HC16=0: the canonical body everywhere.
    static const bool b16 = [] {
        const char * e = std::getenv("MAYA_Q4_GPU_HC16");
        return e == nullptr || (std::strcmp(e, "0") != 0 && std::strcmp(e, "old") != 0);
    }();
    if (b16 && a.w_up.n_in == Q4_HCA_K && a.ldl % 4 == 0 && a.T >= Q4_HCA_T) {
        void (*kb)(const q4a_hc_mix) = nullptr;
        switch (a.w_up.type) {
#define Q4_CASE_B(T)                                          \
    case q4::T_##T:                                           \
        kb = &q4k_hc_up_mix_b_entry<q4g_hc_mix_nt, q4::T_##T>; \
        break;
            Q4_WTYPES(Q4_CASE_B)
#undef Q4_CASE_B
            default:
                break;
        }
        if (kb != nullptr) {
            const unsigned gx = (unsigned) ((a.n_embd + 15) / 16);
            const unsigned gy = (unsigned) ((a.T + Q4_HCA_T - 1) / Q4_HCA_T);
            Q4_LAUNCH(kb, dim3(gx, gy, 1u), dim3((unsigned) q4g_hc_mix_nt), 0, s, a);
            Q4G_CHECK(Q4G(GetLastError)());
            return;
        }
    }
#endif
    void (*k)(const q4a_hc_mix) = nullptr;
    switch (a.w_up.type) {
#define Q4_CASE(T)                                                \
    case q4::T_##T:                                               \
        k = &q4k_hc_up_mix_entry<q4g_hc_mix_nt, q4::T_##T>;       \
        break;
        Q4_WTYPES(Q4_CASE)
#undef Q4_CASE
        case q4::T_I8G128:
            k = &q4k_hc_up_mix_entry<q4g_hc_mix_nt, q4::T_I8G128>;
            break;
        default:
            throw q4::error("q4g_hc_up_mix: no decoder for type " + std::to_string(a.w_up.type));
    }
    const unsigned gx = (unsigned) ((a.n_embd + 15) / 16);
    Q4_LAUNCH(k, dim3(gx, (unsigned) a.T, 1u), dim3((unsigned) q4g_hc_mix_nt), 0, s, a);
    Q4G_CHECK(Q4G(GetLastError)());
}

#if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU)
template <int NT>
__global__ void Q4_LAUNCH_BOUNDS(NT) q4k_hc_combine4_entry(const q4a_hc_combine a) {
    q4k_hc_combine4<NT>(q4_item(), a);
}
#endif

void q4g_hc_mix_gate(q4g_stream_t s, const q4a_hc_mix_gate & a) {
    if (a.T <= 0 || a.n_embd <= 0 || a.hc <= 0) {
        return;
    }
    const int64_t  tot = (int64_t) a.T * a.n_embd;
    const unsigned gx  = (unsigned) ((tot + q4g_hc_mix_nt - 1) / q4g_hc_mix_nt);
    auto *         k   = &q4k_hc_mix_gate_entry<q4g_hc_mix_nt>;
    Q4_LAUNCH(k, dim3(gx, 1u, 1u), dim3((unsigned) q4g_hc_mix_nt), 0, s, a);
    Q4G_CHECK(Q4G(GetLastError)());
}

void q4g_hc_combine(q4g_stream_t s, const q4a_hc_combine & a, bool prompt_fast) {
    q4a_check_hc_combine(a);
#if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU)
    if (prompt_fast && a.hc == 4 && a.T >= 128 && a.T <= 65535 && ((a.n_embd | a.ldr | a.ldb) & 3) == 0 &&
        (((uintptr_t) a.blk | (uintptr_t) a.res) & 15) == 0) {
        const unsigned tiles = (unsigned) ((a.n_embd / 4 + q4g_hc_combine_nt - 1) / q4g_hc_combine_nt);
        auto * k = &q4k_hc_combine4_entry<q4g_hc_combine_nt>;
        Q4_LAUNCH(k, dim3(tiles, (unsigned) a.T), dim3(q4g_hc_combine_nt), 0, s, a);
        Q4G_CHECK(Q4G(GetLastError)());
        return;
    }
#endif
    (void) prompt_fast;
    const int64_t  n  = (int64_t) a.T * a.hc * a.n_embd;
    const unsigned gx = (unsigned) ((n + q4g_hc_combine_nt - 1) / q4g_hc_combine_nt);
    auto *         k  = &q4k_hc_combine_entry<q4g_hc_combine_nt>;
    Q4_LAUNCH(k, dim3(gx, 1u, 1u), dim3((unsigned) q4g_hc_combine_nt), 0, s, a);
    Q4G_CHECK(Q4G(GetLastError)());
}

void q4g_hc_check() {
#if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU)
    q4g_check_kernel(&q4k_hc_combine4_entry<q4g_hc_combine_nt>, q4g_hc_combine_nt, "q4k_hc_combine4<256>");
#endif
#define Q4_CASE(T)                                                                                             \
    q4g_check_kernel(&q4k_hc_up_mix_entry<q4g_hc_mix_nt, q4::T_##T>, q4g_hc_mix_nt,                            \
                     "q4k_hc_up_mix<256, " #T ">");
    Q4_WTYPES(Q4_CASE)
#undef Q4_CASE
#if defined(Q4_HCA)
#    define Q4_CASE_B(T)                                                                                       \
        q4g_check_kernel(&q4k_hc_up_mix_b_entry<q4g_hc_mix_nt, q4::T_##T>, q4g_hc_mix_nt,                    \
                         "q4k_hc_up_mix_b<256, " #T ">");
    Q4_WTYPES(Q4_CASE_B)
#    undef Q4_CASE_B
#endif
    q4g_check_kernel(&q4k_hc_combine_entry<q4g_hc_combine_nt>, q4g_hc_combine_nt, "q4k_hc_combine<256>");
    q4g_check_kernel(&q4k_hc_mix_gate_entry<q4g_hc_mix_nt>, q4g_hc_mix_nt, "q4k_hc_mix_gate<256>");
}
