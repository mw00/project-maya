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

// a fused launch (q4a_mm_multi): the product this work-group belongs to, and its place there
template <int NT, uint32_t TYPE, int TC>
__global__ void Q4_LAUNCH_BOUNDS(NT) q4k_gemv_multi_entry(const q4a_mm_multi m) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    const q4_item it = q4_item();
    const int     b  = it.bx();
    int           i  = 0;
    while (i + 1 < m.n && b >= m.block0[i + 1]) {
        ++i;
    }
    q4k_gemv_at<NT, TYPE, TC>(it, lds, m.mm[i], b - m.block0[i]);
}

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

// A product of few rows takes work-groups of 64 threads (4 rows each): its rows spread over four times the work-groups,
// so more of the device reads its weights at once. A row is computed by its own 16 lanes whatever the work-group's
// size: the same bits.
constexpr int q4g_gemv_small_nt   = 64;
constexpr int q4g_gemv_small_rows = 1024;  // fewer rows than this: the small work-groups

template <uint32_t TYPE, int NT> void q4g_gemv_nt(q4g_stream_t s, const q4a_mm & a) {
    void (*k)(const q4a_mm) = nullptr;
    switch (q4_gemv_tc(a.T)) {
        case 1: k = &q4k_gemv_entry<NT, TYPE, 1>; break;
        case 2: k = &q4k_gemv_entry<NT, TYPE, 2>; break;
        case 4: k = &q4k_gemv_entry<NT, TYPE, 4>; break;
        default: k = &q4k_gemv_entry<NT, TYPE, 8>; break;
    }
    Q4_LAUNCH(k, dim3((unsigned) ((a.w.n_out + NT / 16 - 1) / (NT / 16))), dim3((unsigned) NT), 0, s, a);
}

template <uint32_t TYPE> void q4g_gemv_t(q4g_stream_t s, const q4a_mm & a) {
    if (a.w.n_out < q4g_gemv_small_rows) {
        q4g_gemv_nt<TYPE, q4g_gemv_small_nt>(s, a);
    } else {
        q4g_gemv_nt<TYPE, Q4_GEMV_NT>(s, a);
    }
}

template <uint32_t TYPE, int NT> void q4g_gemv_multi_nt(q4g_stream_t s, q4a_mm_multi m) {
    void (*k)(const q4a_mm_multi) = nullptr;
    switch (q4_gemv_tc(m.mm[0].T)) {
        case 1: k = &q4k_gemv_multi_entry<NT, TYPE, 1>; break;
        case 2: k = &q4k_gemv_multi_entry<NT, TYPE, 2>; break;
        case 4: k = &q4k_gemv_multi_entry<NT, TYPE, 4>; break;
        default: k = &q4k_gemv_multi_entry<NT, TYPE, 8>; break;
    }
    for (int i = 0; i < m.n; ++i) {  // each product's work-groups at this size
        m.block0[i + 1] = m.block0[i] + (m.mm[i].w.n_out + NT / 16 - 1) / (NT / 16);
    }
    Q4_LAUNCH(k, dim3((unsigned) m.block0[m.n]), dim3((unsigned) NT), 0, s, m);
}

template <uint32_t TYPE> void q4g_gemv_multi_t(q4g_stream_t s, const q4a_mm_multi & m) {
    int rows = 0;
    for (int i = 0; i < m.n; ++i) {
        rows += m.mm[i].w.n_out;
    }
    if (rows < q4g_gemv_small_rows) {
        q4g_gemv_multi_nt<TYPE, q4g_gemv_small_nt>(s, m);
    } else {
        q4g_gemv_multi_nt<TYPE, Q4_GEMV_NT>(s, m);
    }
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

void q4g_gemv_multi(q4g_stream_t s, const q4a_mm * a, int n) {
    if (n < 1 || n > 4) {
        throw q4::error("q4g_gemv_multi: 1 to 4 products");
    }
    q4a_mm_multi m;
    m.n = n;
    for (int i = 0; i < n; ++i) {
        q4a_check_mm(a[i], "gemv_multi");
        if (a[i].w.type != a[0].w.type || a[i].T != a[0].T || a[i].T > 8 || a[i].cols != nullptr) {
            throw q4::error("q4g_gemv_multi: the products differ in type or columns, or gather columns");
        }
        m.mm[i]          = a[i];
        m.block0[i + 1]  = m.block0[i] + (a[i].w.n_out + q4g_gemv_rows - 1) / q4g_gemv_rows;
    }
    if (m.block0[n] == 0) {
        return;
    }
    switch (a[0].w.type) {
#define Q4_CASE(T)                            \
    case q4::T_##T:                           \
        q4g_gemv_multi_t<q4::T_##T>(s, m);    \
        break;
        Q4_WTYPES(Q4_CASE)
#undef Q4_CASE
        default:
            throw q4::error("q4g_gemv_multi: no decoder for type " + std::to_string(a[0].w.type));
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
                     "q4k_gemv<256, " #T ", " #TC ">");                                       \
    q4g_check_kernel(&q4k_gemv_entry<q4g_gemv_small_nt, q4::T_##T, TC>, q4g_gemv_small_nt,     \
                     "q4k_gemv<64, " #T ", " #TC ">");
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
}
