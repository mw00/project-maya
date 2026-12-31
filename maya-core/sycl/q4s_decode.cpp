// Project Maya - Maya-Core
//
// q4s_decode.cpp - the SYCL launchers of the decoders' test kernel q4k_decode_rows (gpu/q4k_decode.h,
// docs/maya-core/GPU_DESIGN.md 4.1): the same body as gpu/q4g_decode.cu, under icpx -fsycl.
//
//   void q4s_decode_rows(sycl::queue & q, const q4a_decode & a);  rows row0 .. row0 + n_rows - 1 of the experts
//                                                                  expert0 .. expert0 + n_experts - 1, segment a.seg
//   void q4s_decode_rows(sycl::queue & q, const q4a_mm & a);      q4_dev_ops::decode_rows: every row of a.w (and
//                                                                  experts 0 .. T - 1), the canonical segment length
//   bool q4s_decode_supported(uint32_t type);                     the type has a decoder (Q4_WTYPES)
//
// The kernels are submitted to q (asynchronous); a type without a decoder or a bad shape throws q4::error before
// anything is submitted. Every kernel carries Q4S_KERNEL(NT) (sub-group Q4_SYCL_SG, work-group NT, no optional
// aspect), and q4s_decode_check(q) checks every instance on the device at context creation (rule R4).

#include "../gpu/q4k_decode.h"

#include <string>

namespace {

// the work-group size of every decode launch (rule R4: the launchers launch exactly NT items)
constexpr int q4s_decode_nt = 64;

}  // namespace

// the kernel's name: q4s_decode_check looks it up
template <int NT, uint32_t TYPE> class q4s_k_decode_rows;

namespace {

template <int NT, uint32_t TYPE> void q4s_decode_rows_t(sycl::queue & q, const q4a_decode & a) {
    q.submit([&](sycl::handler & h) {
        q4s_lds_acc lds(q4s_lds_size(0), h);
        h.parallel_for<q4s_k_decode_rows<NT, TYPE>>(q4s_range((size_t) a.n_rows, (size_t) a.n_experts, 1, NT),
                                                    [=](sycl::nd_item<3> ndi) Q4S_KERNEL(NT) {
                                                        q4k_decode_rows<NT, TYPE>(q4_item(ndi), q4s_lds_ptr(lds), a);
                                                    });
    });
}

}  // namespace

bool q4s_decode_supported(uint32_t type) {
    int qk = 0, bytes = 0;
    return q4d_block_of(type, qk, bytes);
}

void q4s_decode_rows(sycl::queue & q, const q4a_decode & a) {
    q4a_check_decode(a);
    if (a.n_rows == 0 || a.n_experts == 0) {
        return;
    }
    switch (a.w.type) {
#define Q4_CASE(T)                                   \
    case q4::T_##T:                                  \
        q4s_decode_rows_t<q4s_decode_nt, q4::T_##T>(q, a); \
        break;
        Q4_WTYPES(Q4_CASE)
#undef Q4_CASE
        default:
            throw q4::error("q4s_decode_rows: no decoder for type " + std::to_string(a.w.type));
    }
}

void q4s_decode_rows(sycl::queue & q, const q4a_mm & a) {
    q4s_decode_rows(q, q4a_decode_all(a));
}

void q4s_decode_check(sycl::queue & q) {
#define Q4_CASE(T) q4s_check_kernel<q4s_k_decode_rows<q4s_decode_nt, q4::T_##T>>(q, q4s_decode_nt, "q4k_decode_rows<64, " #T ">");
    Q4_WTYPES(Q4_CASE)
#undef Q4_CASE
}
