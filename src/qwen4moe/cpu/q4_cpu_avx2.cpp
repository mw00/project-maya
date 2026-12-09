// Project Maya - qwen4moe
//
// The AVX2 kernels of the CPU lane (q4_cpu.h; the arithmetic and the rules of this file: q4_cpu_kernels.h; the design:
// docs/qwen4moe/CPU_LANE.md). Built on x86-64 only, with -mavx2 -mfma -mf16c (GCC, clang) or /arch:AVX2 (MSVC); the
// dispatcher calls register_avx2 only on a CPU that reports AVX2, FMA and F16C, with an OS that saves the YMM state.
// The AVX-512 lane starts from the kernels registered here (for the types it does not implement itself).
//
// The kernels are in q4_cpu_x86_avx2.inc (shared with q4_cpu_avx512.cpp). What is there: vec_dot and gemm for the 17 lane types, each bit-identical to the generic lane
// (tests/qwen4moe/test_cpu_lane.cpp checks every one):
//   F32, F16, BF16   one 8-float accumulator per (row, token): _mm256_mul_ps then _mm256_add_ps (the reference's eight
//                    partial sums, never fused), k_reduce8, then the n % 8 tail in order. F16 through vcvtph2ps (equal
//                    to k_fp16), BF16 shifted left by 16.
//   32-value blocks  Q8_0, Q5_1, IQ4_NL against q8_32: each block's int32 sum with vpmaddubsw / vpmaddwd, the sums of
//                    8 blocks gathered into one vector, then the FP32 operations of the contract on 8 lanes at once
//                    (lane k = acc[b % 8] of block b = 8 g + k, so the order of every partial sum is kept).
//   256-value blocks the K and IQ types against q8_256: the block is decoded per 32 values into |w| (unsigned bytes) and
//                    the sign of w, the activations take the sign (vpsignb), vpmaddubsw pairs them (no saturation:
//                    |w| <= 128, |q| <= 127), vpmaddwd applies the multiplier of each 16 values, int32 sums; then the
//                    scalar FP32 operations of the contract. Unsigned weights (Q4_K, Q5_K, Q5_1) skip the sign step.
// A gemm decodes each weight block once per tile of tokens and gives every (row, token) the operations of its vec_dot;
// a gemm of one token (a matvec) runs the fused vec_dot.
// Not here: the activation quantizers (the generic ones run) and AVX-VNNI kernels (vpmaddwd applies each group's
// multiplier in the same instruction that widens the pairs, which VNNI cannot do; see CPU_LANE.md).
// Rules (q4_cpu_kernels.h): static functions only, no standard-library containers or algorithms, no global object with
// a constructor; the IQ tables come from third_party/ggml/ggml-common.h; unaligned loads only (blocks sit at any
// address); the code written from the block formats of q4_cpu_kernels.h and q4_quant.cpp.

#include "q4_cpu_kernels.h"

#if (defined(__x86_64__) || defined(_M_X64)) && defined(__AVX2__) && \
    (defined(_MSC_VER) || (defined(__FMA__) && defined(__F16C__)))
#define Q4_CPU_AVX2_KERNELS 1  // this file is compiled with its instruction-set flags
#include <immintrin.h>
#define GGML_COMMON_DECL_CPP
#define GGML_COMMON_IMPL_CPP
#include "../../../third_party/ggml/ggml-common.h"
#endif

// no fused multiply-add (see q4_cpu_kernels.h); GCC gets -ffp-contract=off from cmake/qwen4moe.cmake
#if defined(__clang__)
#pragma clang fp contract(off)
#elif defined(_MSC_VER)
#pragma fp_contract(off)
#endif

namespace q4 {
namespace cpu {

#if defined(Q4_CPU_AVX2_KERNELS)

#if defined(_MSC_VER) && !defined(__clang__)
#define K_INL __forceinline
#else
#define K_INL inline __attribute__((always_inline))
#endif

namespace {
#include "q4_cpu_x86_avx2.inc"
}  // namespace

#endif  // Q4_CPU_AVX2_KERNELS

void register_avx2(kernel_table & t, const cpu_features & f, char * extras, size_t extras_size) {
    (void) t;
    (void) f;
    if (extras != nullptr && extras_size > 0) {
        extras[0] = 0;
    }
#if defined(Q4_CPU_AVX2_KERNELS)
    t.type[wt::F32]     = {fdot<0>, fgemm<0>};
    t.type[wt::F16]     = {fdot<1>, fgemm<1>};
    t.type[wt::BF16]    = {fdot<2>, fgemm<2>};
    t.type[wt::Q8_0]    = {dot32<t_q8_0>, gemm32<t_q8_0>};
    t.type[wt::Q5_1]    = {dot32<t_q5_1>, gemm32<t_q5_1>};
    t.type[wt::IQ4_NL]  = {dot32<t_iq4_nl>, gemm32<t_iq4_nl>};
    t.type[wt::Q4_K]    = {dot256<t_q4_K>, gemm256<t_q4_K>};
    t.type[wt::Q5_K]    = {dot256<t_q5_K>, gemm256<t_q5_K>};
    t.type[wt::Q6_K]    = {dot256<t_q6_K>, gemm256<t_q6_K>};
    t.type[wt::IQ4_XS]  = {dot256<t_iq4_xs>, gemm256<t_iq4_xs>};
    t.type[wt::IQ3_XXS] = {dot256<t_iq3_xxs>, gemm256<t_iq3_xxs>};
    t.type[wt::IQ3_S]   = {dot256<t_iq3_s>, gemm256<t_iq3_s>};
    t.type[wt::IQ2_XXS] = {dot256<t_iq2_xxs>, gemm256<t_iq2_xxs>};
    t.type[wt::IQ2_XS]  = {dot256<t_iq2_xs>, gemm256<t_iq2_xs>};
    t.type[wt::IQ2_S]   = {dot256<t_iq2_s>, gemm256<t_iq2_s>};
    t.type[wt::IQ1_S]   = {dot256<t_iq1_s>, gemm256<t_iq1_s>};
    t.type[wt::IQ1_M]   = {dot256<t_iq1_m>, gemm256<t_iq1_m>};
#endif
}

}  // namespace cpu
}  // namespace q4
