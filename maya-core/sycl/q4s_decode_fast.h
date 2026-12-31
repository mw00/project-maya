// Project Maya - Maya-Core
//
// sycl/q4s_decode_fast.h - SYCL launchers for the portable T = 1..8 fast decode kernels
// (gpu/q4k_hcfast.h, gpu/q4k_gdn_fast.h, gpu/q4k_attn_fast.h, gpu/q4k_moefast.h).

#pragma once

#include "../gpu/q4a_attn.h"
#include "../gpu/q4a_gdn.h"
#include "../gpu/q4a_hc.h"
#include "../gpu/q4a_moe.h"
#include "../gpu/q4a_norm.h"
#include "q4_sycl.h"

struct q4a_moevf;

bool q4s_norm_fast_supported(const q4a_norm & a);
void q4s_norm_fast(sycl::queue & q, const q4a_norm & a);

bool q4s_hc_combine_norm_supported(const q4a_hc_combine & c, const q4a_norm & n);
void q4s_hc_combine_norm(sycl::queue & q, const q4a_hc_combine & c, const q4a_norm & n, bool allow_one_wg = false);

bool q4s_hc_up_mix_q4k_supported(const q4a_hc_mix & a);
void q4s_hc_up_mix_q4k(sycl::queue & q, const q4a_hc_mix & a);

bool q4s_gdn_fast_supported(const q4a_gdn & a);
void q4s_gdn_step_t1(sycl::queue & q, const q4a_gdn & a);
void q4s_gdn_step_t1_v2(sycl::queue & q, const q4a_gdn & a, int n_cu);
bool q4s_gdn_conv_prep_pf_supported(const q4a_gdn & a);
void q4s_gdn_conv_prep_pf(sycl::queue & q, const q4a_gdn & a);
bool q4s_gdn_out_pf_supported(const q4a_gdn & a);
void q4s_gdn_out_pf(sycl::queue & q, const q4a_gdn & a);

bool q4s_attn_fast_supported(const q4a_attn & a);
void q4s_attn_fast(sycl::queue & q, const q4a_attn & a);

bool q4s_router_fast_supported(const q4a_router & a);
void q4s_router_fast(sycl::queue & q, const q4a_router & a);

bool q4s_moef_gu_supported(uint32_t type, uint64_t row_bytes);
void q4s_moef_gu_swiglu(sycl::queue & q, const q4a_moevf & g, const q4_wdesc & up, int prec);

bool q4s_moef_q4k_up_supported(const q4a_moe & a);
void q4s_moef_q4k_up(sycl::queue & q, const q4a_moe & a);

bool q4s_moef_q4k_down_supported(const q4a_moe & a);
void q4s_moef_q4k_down(sycl::queue & q, const q4a_moe & a);

bool q4s_moef_iq_up_supported(const q4a_moe & a);
void q4s_moef_iq_up(sycl::queue & q, const q4a_moe & a);

bool q4s_moef_iq_down_supported(const q4a_moe & a);
void q4s_moef_iq_down(sycl::queue & q, const q4a_moe & a);

void q4s_decode_fast_check(sycl::queue & q);
