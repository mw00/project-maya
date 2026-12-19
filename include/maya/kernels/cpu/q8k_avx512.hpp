// include/maya/kernels/cpu/q8k_avx512.hpp - AVX-512 Q8_K activation quantization (q8k_avx512.cpp):
// bit-exact with ggml-cpu's quantize_row_q8_K_ref (unfused mul+add or explicit FMA, chosen by the
// caller's byte-exact memcmp self-check against ggml-cpu).
#pragma once

namespace maya::kernels::cpu::q8k {

/// Quantize k floats (k % 256 == 0) into block_q8_K using AVX-512 F/BW/VL/DQ without FMA contraction.
void quantize_unfused(const float* x, void* dst, int k);

/// Quantize k floats (k % 256 == 0) into block_q8_K using AVX-512 F/BW/VL/DQ + explicit FMA.
void quantize_fused(const float* x, void* dst, int k);

}  // namespace maya::kernels::cpu::q8k
