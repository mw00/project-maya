// Project Maya - qwen4moe
//
// q4g_gemv.cu - the CUDA / HIP / emulation entry points and launchers of the GEMV kernels (gpu/q4k_gemv.h,
// docs/qwen4moe/GPU_DESIGN.md 4.2). The SYCL twin is sycl/q4s_gemv.cpp.
//
//   void q4g_gemv(q4g_stream_t s, const q4a_mm & a);      canonical: every type of Q4_WTYPES, T = 1 to 8
//   void q4g_gemv_q8(q4g_stream_t s, const q4a_mm & a);   fast (repeatable off): the types of Q4_WQ8TYPES, x = the
//                                                          q8 rows of q4g_quant_q8
//   void q4g_quant_q8(q4g_stream_t s, const q4a_mm & a);  the q8 rows of x (T up to 65535)
//   bool q4g_gemv_supported(uint32_t type);               a canonical GEMV for the type
//   bool q4g_gemv_q8_supported(uint32_t type);            a fast GEMV for the type
//   void q4g_gemv_check();                                 at context creation (rule R4): every instance the launchers
//                                                          use runs NT threads on this device
//
// The launchers queue the kernel on the stream and check the launch (Q4G_CHECK on the last error); a bad launch
// (q4a_check_mm) throws q4::error before anything is queued. Grid (ceil(n_out / 16), 1, 1), NT = 256, no LDS.

#include "q4k_gemv.h"

#include <string>

template <int NT, uint32_t TYPE, int TC> __global__ void Q4_LAUNCH_BOUNDS(NT) q4k_gemv_entry(const q4a_mm a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_gemv<NT, TYPE, TC>(q4_item(), lds, a);
}

#if defined(Q4_GPU_CUDA) || defined(Q4_GPU_HIP)
constexpr int q4g_gemv_lds_nt = 64;  // q4k_gemv_lds: 4 rows a work-group

template <int NT, uint32_t TYPE, int TC>
__global__ void Q4_LAUNCH_BOUNDS(NT) q4k_gemv_lds_entry(const q4a_mm a, const int C) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    if constexpr (q4k_gemv_vec_type<TYPE>) {
        q4k_gemv_lds<NT, TYPE, TC>(q4_item(), lds, a, C);
    }
}
#endif

template <int NT, uint32_t TYPE, int TC> __global__ void Q4_LAUNCH_BOUNDS(NT) q4k_gemv_q8_entry(const q4a_mm a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_gemv_q8<NT, TYPE, TC>(q4_item(), lds, a);
}

template <int NT> __global__ void Q4_LAUNCH_BOUNDS(NT) q4k_quant_q8_entry(const q4a_mm a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_quant_q8<NT>(q4_item(), lds, a);
}

namespace {

constexpr int q4g_gemv_rows = Q4_GEMV_NT / 16;  // rows per work-group

template <uint32_t TYPE> void q4g_gemv_t(q4g_stream_t s, const q4a_mm & a) {
#if defined(Q4_GPU_CUDA) || defined(Q4_GPU_HIP)
    if constexpr (q4k_gemv_vec_type<TYPE>) {
        // few rows of an element type: the staged kernel (q4k_gemv_lds), when the alignment it needs holds
        const auto al16 = [](const void * p) { return (reinterpret_cast<uintptr_t>(p) & 15u) == 0; };
        if (a.w.n_out < 4096 && a.w.n_in >= 512 && a.w.n_in % 32 == 0 && a.w.row_bytes % 16 == 0 &&
            al16(a.w.data) && al16(a.x) && (a.T == 1 || a.ldx % 4 == 0) && (a.w_hi == nullptr || al16(a.w_hi))) {
            const int tc = q4_gemv_tc(a.T);
            const int C  = q4k_gemv_lds_chunk<q4g_gemv_lds_nt>(TYPE, tc, a.w.n_in);
            void (*kl)(const q4a_mm, const int) = nullptr;
            switch (tc) {
                case 1: kl = &q4k_gemv_lds_entry<q4g_gemv_lds_nt, TYPE, 1>; break;
                case 2: kl = &q4k_gemv_lds_entry<q4g_gemv_lds_nt, TYPE, 2>; break;
                case 4: kl = &q4k_gemv_lds_entry<q4g_gemv_lds_nt, TYPE, 4>; break;
                default: kl = &q4k_gemv_lds_entry<q4g_gemv_lds_nt, TYPE, 8>; break;
            }
            const size_t lb = q4k_gemv_lds_bytes<q4g_gemv_lds_nt>(TYPE, tc, C);
            Q4_LAUNCH(kl, dim3((unsigned) ((a.w.n_out + q4g_gemv_lds_nt / 16 - 1) / (q4g_gemv_lds_nt / 16))),
                      dim3((unsigned) q4g_gemv_lds_nt), lb, s, a, C);
            return;
        }
    }
#endif
    void (*k)(const q4a_mm) = nullptr;
    switch (q4_gemv_tc(a.T)) {
        case 1: k = &q4k_gemv_entry<Q4_GEMV_NT, TYPE, 1>; break;
        case 2: k = &q4k_gemv_entry<Q4_GEMV_NT, TYPE, 2>; break;
        case 4: k = &q4k_gemv_entry<Q4_GEMV_NT, TYPE, 4>; break;
        default: k = &q4k_gemv_entry<Q4_GEMV_NT, TYPE, 8>; break;
    }
    Q4_LAUNCH(k, dim3((unsigned) ((a.w.n_out + q4g_gemv_rows - 1) / q4g_gemv_rows)), dim3((unsigned) Q4_GEMV_NT), 0,
              s, a);
}

template <uint32_t TYPE> void q4g_gemv_q8_t(q4g_stream_t s, const q4a_mm & a) {
    void (*k)(const q4a_mm) = nullptr;
    switch (q4_gemv_tc(a.T)) {
        case 1: k = &q4k_gemv_q8_entry<Q4_GEMV_NT, TYPE, 1>; break;
        case 2: k = &q4k_gemv_q8_entry<Q4_GEMV_NT, TYPE, 2>; break;
        case 4: k = &q4k_gemv_q8_entry<Q4_GEMV_NT, TYPE, 4>; break;
        default: k = &q4k_gemv_q8_entry<Q4_GEMV_NT, TYPE, 8>; break;
    }
    Q4_LAUNCH(k, dim3((unsigned) ((a.w.n_out + q4g_gemv_rows - 1) / q4g_gemv_rows)), dim3((unsigned) Q4_GEMV_NT), 0,
              s, a);
}

}  // namespace

bool q4g_gemv_supported(uint32_t type) {
    int qk = 0, bytes = 0;
    return q4d_block_of(type, qk, bytes);
}

bool q4g_gemv_q8_supported(uint32_t type) {
    return q4q_has(type);
}

void q4g_gemv(q4g_stream_t s, const q4a_mm & a) {
    q4a_check_mm(a, "gemv");
    if (a.w.n_out == 0) {
        return;
    }
    switch (a.w.type) {
#define Q4_CASE(T)                     \
    case q4::T_##T:                    \
        q4g_gemv_t<q4::T_##T>(s, a);   \
        break;
        Q4_WTYPES(Q4_CASE)
#undef Q4_CASE
        default:
            throw q4::error("q4g_gemv: no decoder for type " + std::to_string(a.w.type));
    }
    Q4G_CHECK(Q4G(GetLastError)());
}

void q4g_gemv_q8(q4g_stream_t s, const q4a_mm & a) {
    q4a_check_mm(a, "gemv_q8");
    if (a.w.n_out == 0) {
        return;
    }
    switch (a.w.type) {
#define Q4_CASE(T)                       \
    case q4::T_##T:                      \
        q4g_gemv_q8_t<q4::T_##T>(s, a);  \
        break;
        Q4_WQ8TYPES(Q4_CASE)
#undef Q4_CASE
        default:
            throw q4::error("q4g_gemv_q8: no integer decoder for type " + std::to_string(a.w.type));
    }
    Q4G_CHECK(Q4G(GetLastError)());
}

void q4g_quant_q8(q4g_stream_t s, const q4a_mm & a) {
    q4a_check_mm(a, "quant_q8");
    const int nb = a.w.n_in / 32;
    auto *    k  = &q4k_quant_q8_entry<Q4_GEMV_NT>;
    Q4_LAUNCH(k, dim3((unsigned) ((nb + q4g_gemv_rows - 1) / q4g_gemv_rows), (unsigned) a.T, 1u),
              dim3((unsigned) Q4_GEMV_NT), 0, s, a);
    Q4G_CHECK(Q4G(GetLastError)());
}

void q4g_gemv_check() {
#define Q4_CHECK_TC(T, TC)                                                                     \
    q4g_check_kernel(&q4k_gemv_entry<Q4_GEMV_NT, q4::T_##T, TC>, Q4_GEMV_NT,                   \
                     "q4k_gemv<256, " #T ", " #TC ">");
#define Q4_CASE(T) Q4_CHECK_TC(T, 1) Q4_CHECK_TC(T, 2) Q4_CHECK_TC(T, 4) Q4_CHECK_TC(T, 8)
    Q4_WTYPES(Q4_CASE)
#undef Q4_CASE
#undef Q4_CHECK_TC
#define Q4_CHECK_TC(T, TC)                                                                     \
    q4g_check_kernel(&q4k_gemv_q8_entry<Q4_GEMV_NT, q4::T_##T, TC>, Q4_GEMV_NT,                \
                     "q4k_gemv_q8<256, " #T ", " #TC ">");
#define Q4_CASE(T) Q4_CHECK_TC(T, 1) Q4_CHECK_TC(T, 2) Q4_CHECK_TC(T, 4) Q4_CHECK_TC(T, 8)
    Q4_WQ8TYPES(Q4_CASE)
#undef Q4_CASE
#undef Q4_CHECK_TC
    q4g_check_kernel(&q4k_quant_q8_entry<Q4_GEMV_NT>, Q4_GEMV_NT, "q4k_quant_q8<256>");
#if defined(Q4_GPU_CUDA) || defined(Q4_GPU_HIP)
#    define Q4_CHECK_TC(T, TC)                                                                  \
        q4g_check_kernel(&q4k_gemv_lds_entry<q4g_gemv_lds_nt, q4::T_##T, TC>, q4g_gemv_lds_nt,  \
                         "q4k_gemv_lds<64, " #T ", " #TC ">");
#    define Q4_CASE(T) Q4_CHECK_TC(T, 1) Q4_CHECK_TC(T, 2) Q4_CHECK_TC(T, 4) Q4_CHECK_TC(T, 8)
    Q4_CASE(F32) Q4_CASE(F16) Q4_CASE(BF16)
#    undef Q4_CASE
#    undef Q4_CHECK_TC
#endif
}
