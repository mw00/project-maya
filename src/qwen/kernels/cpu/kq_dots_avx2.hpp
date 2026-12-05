// kq_dots_avx2.hpp - multi-token CPU expert dots for Unsloth UD-Q4_K_XL rows in 256-bit lanes (clean-room round P-7).
//
// One weight row against several tokens' quantised activations: the weights of a block are unpacked once and every token's dot is formed from them.
// Each result is bit-identical, token by token, to the single-token Avx2 dot of the quant layer for the same row and activation
//   Q4_K x Q8_K   dot_kernel(Type::Q4_K, Arith::Avx2, Isa::Avx2)->fn
//   Q5_1 x Q8_1   dot_kernel(Type::Q5_1, Arith::Avx2, Isa::Avx2)->fn
//   Q8_0 x Q8_0   dot_kernel(Type::Q8_0, Arith::Avx2, Isa::Avx2)->fn
// whatever nt and however the tokens are grouped inside.  Compiled with AVX2 + FMA + F16C (MSVC /arch:AVX2).
#pragma once

#define GGML_COMMON_DECL_CPP
#include "ggml-common.h"   // the forwarder to strata-quant-common.h: block_q4_K, block_q5_1, block_q8_0, block_q8_K, block_q8_1

namespace maya::qwen::kernels::cpu::kqd {

/// x = one weight row of nb Q4_K blocks; act[t] (t < nt, 1 <= nt <= 8) = a row of nb Q8_K blocks; res[t] = dot of the row with token t.
void q4k_dot(const block_q4_K* x, int nb, const void* const* act, int nt, float* res);

/// x = one row of nb Q5_1 blocks (32 elements each); act[t] = a row of nb Q8_1 blocks; nt >= 1 (processed in groups of up to 4); res[0..nt).
void q5_1_dot_nt(const block_q5_1* x, int nb, const void* const* act, int nt, float* res);

/// x = one row of nb Q8_0 blocks; act[t] = a row of nb Q8_0 blocks; nt >= 1; res[0..nt).
void q8_0_dot_nt(const block_q8_0* x, int nb, const void* const* act, int nt, float* res);

}  // namespace strata::kernels::cpu::kqd
