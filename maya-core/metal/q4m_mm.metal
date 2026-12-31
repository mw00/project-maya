// SPDX-License-Identifier: Apache-2.0
// Spec: docs/maya-core/spec/backend-table.md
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
