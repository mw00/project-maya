// Project Maya - Maya-Core
//
// sycl/q4s_dec_mm.h - SYCL launchers for coalesced T = 1..8 exact FP32 dense decode GEMVs
// (F32, BF16, Q4_K, Q5_K, Q8_0), 2/3-way multi-projection, and fused Q5_K shared-expert gate+up+SwiGLU
// (gpu/q4k_dec_mm.h).

#pragma once

#include "../gpu/q4a_mm.h"
#include "q4_sycl.h"

bool q4s_dec_mm_supported(const q4a_mm & a);
void q4s_dec_mm(sycl::queue & q, const q4a_mm & a, int n_cu = 0);

bool q4s_dec_mm_multi_supported(const q4a_mm * a, int n);
void q4s_dec_mm_multi(sycl::queue & q, const q4a_mm * a, int n, int n_cu = 0);

bool q4s_shexp_gu_swiglu_supported(const q4a_mm & gate, const q4a_mm & up, const float * y);
void q4s_shexp_gu_swiglu(sycl::queue & q, const q4a_mm & gate, const q4a_mm & up, float * y, int n_cu = 0);

void q4s_dec_mm_check(sycl::queue & q);
