// Project Maya - qwen4moe
//
// q4g_decode.cu - the CUDA / HIP / emulation entry point and launchers of the decoders' test kernel q4k_decode_rows
// (gpu/q4k_decode.h, docs/qwen4moe/GPU_DESIGN.md 4.1). The SYCL twin is sycl/q4s_decode.cpp.
//
//   void q4g_decode_rows(q4g_stream_t s, const q4a_decode & a);  rows row0 .. row0 + n_rows - 1 of the experts
//                                                                 expert0 .. expert0 + n_experts - 1, segment a.seg
//   void q4g_decode_rows(q4g_stream_t s, const q4a_mm & a);      q4_dev_ops::decode_rows: every row of a.w (and
//                                                                 experts 0 .. T - 1), the canonical segment length
//   bool q4g_decode_supported(uint32_t type);                    the type has a decoder (Q4_WTYPES)
//   void q4g_decode_check();                                     at context creation (rule R4): every instance the
//                                                                 launchers use runs NT threads on this device
//
// The launchers queue the kernel on the stream and check the launch (Q4G_CHECK on the last error); a type without a
// decoder or a bad shape throws q4::error before anything is queued.

#include "q4k_decode.h"

#include <string>

// the work-group size of every decode launch (rule R4: the launchers launch exactly NT threads)
constexpr int q4g_decode_nt = 64;

template <int NT, uint32_t TYPE> __global__ void Q4_LAUNCH_BOUNDS(NT) q4k_decode_rows_entry(const q4a_decode a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_decode_rows<NT, TYPE>(q4_item(), lds, a);
}

bool q4g_decode_supported(uint32_t type) {
    int qk = 0, bytes = 0;
    return q4d_block_of(type, qk, bytes);
}

void q4g_decode_rows(q4g_stream_t s, const q4a_decode & a) {
    q4a_check_decode(a);
    if (a.n_rows == 0 || a.n_experts == 0) {
        return;
    }
    void (*k)(const q4a_decode) = nullptr;
    switch (a.w.type) {
#define Q4_CASE(T)                                  \
    case q4::T_##T:                                 \
        k = &q4k_decode_rows_entry<q4g_decode_nt, q4::T_##T>; \
        break;
        Q4_WTYPES(Q4_CASE)
#undef Q4_CASE
        default:
            throw q4::error("q4g_decode_rows: no decoder for type " + std::to_string(a.w.type));
    }
    Q4_LAUNCH(k, dim3((unsigned) a.n_rows, (unsigned) a.n_experts, 1u), dim3((unsigned) q4g_decode_nt), 0, s, a);
    Q4G_CHECK(Q4G(GetLastError)());
}

void q4g_decode_rows(q4g_stream_t s, const q4a_mm & a) {
    q4g_decode_rows(s, q4a_decode_all(a));
}

void q4g_decode_check() {
#define Q4_CASE(T) q4g_check_kernel(&q4k_decode_rows_entry<q4g_decode_nt, q4::T_##T>, q4g_decode_nt, "q4k_decode_rows<64, " #T ">");
    Q4_WTYPES(Q4_CASE)
#undef Q4_CASE
}
