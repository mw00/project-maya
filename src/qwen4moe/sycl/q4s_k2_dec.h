// SPDX-License-Identifier: LicenseRef-Maya-Attribution-1.0
// Project Maya - qwen4moe
//
// sycl/q4s_k2_dec.h - SYCL rebuilt shared (non-FITQ) decode kernels behind MAYA_Q4_GPU_KERNELS2
// (auto = on for FITQ models, off for GGUF models; never active under --repeatable):
//   1. q4s_k2_hc_up_mix_bf16: multi-token (TC=1,2,4,8) BF16 hyper-connection up+mix with zero-barrier L1
//      bottleneck reads and pipelined 16-byte coalesced BF16 loads (reads weights once across T tokens).
//   2. q4s_k2_dec_bf16 / q4s_k2_dec_bf16_multi: pipelined 16-byte BF16 dense decode GEMV (single and 2/3-way)
//      with shape-driven lanes/row (n_cu-invariant float reduction order) and caps-driven rows/WG.
//   3. q4s_k2_shexp_gu_swiglu_bf16: fused BF16 shared-expert gate + up + SwiGLU in one launch.
//   4. q4s_k2_router: single-WG, zero-barrier, zero-SLM all-tokens router selecting top-k on logits (k0 exps).

#pragma once

#include "../gpu/q4_gpu.h"
#include "../gpu/q4a_hc.h"
#include "../gpu/q4a_mm.h"
#include "../gpu/q4a_moe.h"
#include "../q4_gpu_caps.h"
#include "q4s_ctx.h"

bool q4s_k2_hc_up_mix_bf16_supported(const q4a_hc_mix & a);
void q4s_k2_hc_up_mix_bf16(sycl::queue & q, const q4a_hc_mix & a);

bool q4s_k2_hc_up_mix_i8g128_supported(const q4a_hc_mix & a);
void q4s_k2_hc_up_mix_i8g128(sycl::queue & q, const q4a_hc_mix & a);

bool q4s_k2_dec_bf16_supported(const q4a_mm & a);
void q4s_k2_dec_bf16(sycl::queue & q, const q4a_mm & a, const q4_gpu_caps * caps);

bool q4s_k2_dec_bf16_multi_supported(const q4a_mm * a, int n);
void q4s_k2_dec_bf16_multi(sycl::queue & q, const q4a_mm * a, int n, const q4_gpu_caps * caps);

bool q4s_k2_dec_i8g128_supported(const q4a_mm & a);
void q4s_k2_dec_i8g128(sycl::queue & q, const q4a_mm & a, const q4_gpu_caps * caps);

bool q4s_k2_dec_i8g128_multi_supported(const q4a_mm * a, int n);
void q4s_k2_dec_i8g128_multi(sycl::queue & q, const q4a_mm * a, int n, const q4_gpu_caps * caps);

bool q4s_k2_shexp_down_swiglu_supported(const q4a_mm & down, const float * shgu, int32_t ld_shgu);
void q4s_k2_shexp_down_swiglu(sycl::queue & q, const q4a_mm & down, const float * shgu, int32_t ld_shgu,
                              const q4_gpu_caps * caps);

bool q4s_k2_shexp_gu_swiglu_bf16_supported(const q4a_mm & gate, const q4a_mm & up, const float * y);
void q4s_k2_shexp_gu_swiglu_bf16(sycl::queue & q, const q4a_mm & gate, const q4a_mm & up, float * y,
                                 const q4_gpu_caps * caps);

bool q4s_k2_router_supported(const q4a_router & a);
void q4s_k2_router(sycl::queue & q, const q4a_router & a);

void q4s_k2_dec_check(sycl::queue & q);
