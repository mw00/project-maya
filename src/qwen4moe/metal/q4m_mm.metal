// Project Maya - qwen4moe
//
// q4m_mm.metal - the Metal entry points of the decoders, the canonical GEMV and GEMM and the int8 rows of x
// (gpu/q4k_decode.h, q4k_gemv.h, q4k_gemm.h; docs/qwen4moe/GPU_DESIGN.md 4.1 to 4.3), the twins of gpu/q4g_decode.cu,
// q4g_gemv.cu and q4g_gemm.cu: every type of Q4_WTYPES, the GEMV at T columns 1, 2, 4 and 8.

#include "q4_metal.h"  // first: the shared headers below need its limits
#include "../gpu/q4k_gemm.h"

constant constexpr int q4m_decode_nt = 64;  // gpu/q4g_decode.cu's q4g_decode_nt

#define Q4M_DECODE(T) Q4M_ENTRY(q4m_decode_rows_##T, q4m_decode_nt, q4a_decode, q4k_decode_rows<q4m_decode_nt, q4::T_##T>)
Q4_WTYPES(Q4M_DECODE)
#undef Q4M_DECODE

#define Q4M_GEMV_TC(T, TC) Q4M_ENTRY(q4m_gemv_##T##_##TC, Q4_GEMV_NT, q4a_mm, q4k_gemv<Q4_GEMV_NT, q4::T_##T, TC>)
#define Q4M_GEMV(T) Q4M_GEMV_TC(T, 1) Q4M_GEMV_TC(T, 2) Q4M_GEMV_TC(T, 4) Q4M_GEMV_TC(T, 8)
Q4_WTYPES(Q4M_GEMV)
#undef Q4M_GEMV
#undef Q4M_GEMV_TC

// the GEMV of narrow outputs at 64 threads (four rows a work-group, the same row per 16-group: the same bits), so a
// matrix of a few hundred rows spreads over more of the GPU's cores (metal/q4m_backend.cpp picks it)
constant constexpr int q4m_gemv_small_nt = 64;
#define Q4M_GEMV64(T) Q4M_ENTRY(q4m_gemv64_##T##_1, q4m_gemv_small_nt, q4a_mm, q4k_gemv<q4m_gemv_small_nt, q4::T_##T, 1>)
Q4_WTYPES(Q4M_GEMV64)
#undef Q4M_GEMV64
// and at 2 to 8 columns (a verify step) for the element types (the router's F32, the indexer's BF16): one column a
// row of work-groups (grid y = T), each the T = 1 body on its column. Measured on the M4 Max at the router's 256 x
// 2048, a launch of TC columns in each lane took twice the T = 1 time from TC = 3 on; a column's chains and sums are
// the same at any TC, so the same bits.
template <uint32_t TYPE>
void q4m_gemv64c(const q4_item & it, unsigned char * lds, const q4a_mm & a) {
    const int t0 = it.by();
    q4a_mm    k  = a;
    k.T          = 1;
    if (a.col_scale != nullptr) {
        k.col_scale = a.col_scale + t0;  // the launch column's scale (q4k_mm_store reads col_scale[t])
    }
    if (a.cols != nullptr) {
        k.cols = a.cols + t0;
    } else {
        k.x = a.x + (int64_t) t0 * a.ldx;
        k.y = a.y + (int64_t) t0 * a.ldy;
        if (a.y2 != nullptr) {
            k.y2 = a.y2 + (int64_t) t0 * a.ldy2;
        }
    }
    q4k_gemv<q4m_gemv_small_nt, TYPE, 1>(it, lds, k);
}
#define Q4M_GEMV64C(T) Q4M_ENTRY(q4m_gemv64c_##T, q4m_gemv_small_nt, q4a_mm, q4m_gemv64c<q4::T_##T>)
Q4M_GEMV64C(F32) Q4M_GEMV64C(BF16) Q4M_GEMV64C(F16)
#undef Q4M_GEMV64C

#define Q4M_GEMV_Q8_TC(T, TC) \
    Q4M_ENTRY(q4m_gemv_q8_##T##_##TC, Q4_GEMV_NT, q4a_mm, q4k_gemv_q8<Q4_GEMV_NT, q4::T_##T, TC>)
#define Q4M_GEMV_Q8(T) Q4M_GEMV_Q8_TC(T, 1) Q4M_GEMV_Q8_TC(T, 2) Q4M_GEMV_Q8_TC(T, 4) Q4M_GEMV_Q8_TC(T, 8)
Q4_WQ8TYPES(Q4M_GEMV_Q8)
#undef Q4M_GEMV_Q8
#undef Q4M_GEMV_Q8_TC

Q4M_ENTRY(q4m_quant_q8, Q4_GEMV_NT, q4a_mm, q4k_quant_q8<Q4_GEMV_NT>)

#define Q4M_GEMM(T) Q4M_ENTRY(q4m_gemm_##T, Q4_GEMM_NT, q4a_mm, q4k_gemm<Q4_GEMM_NT, q4::T_##T>)
Q4_WTYPES(Q4M_GEMM)
#undef Q4M_GEMM
