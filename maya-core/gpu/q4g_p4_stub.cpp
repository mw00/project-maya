// SPDX-License-Identifier: Apache-2.0
// Spec: docs/maya-core/spec/backend-table.md
// Project Maya - Maya-Core
//
// gpu/q4g_p4_stub.cpp - No-op stubs for builds without CUDA sm_6x architectures (sm_70..120, HIP).

#include "q4g_p4.h"

bool q4g_p4_compiled() {
    return false;
}

bool q4g_p4_cur_dev() {
    return false;
}

bool q4g_p4_fitq_dense_mm(void *, const q4a_fitq_p4_gemm &, int32_t, int32_t) {
    return false;
}

bool q4g_p4_fitq_grouped_mm(void *, const q4a_mm &, const int32_t *, const float *, const int32_t *, int32_t,
                            int32_t, float *, uint64_t) {
    return false;
}

bool q4g_p4_i8g128_mm(void *, const q4a_i8g128_imma_gemm &) {
    return false;
}

bool q4g_p4_i8g128_hc_mix4(void *, const q4a_i8g128_imma_hc_mix4 &) {
    return false;
}

bool q4g_p4_i8g128_f32x_mm(void *, const q4a_mm &) {
    return false;
}

bool q4g_p4_attn_pf(void *, const q4a_attn &) {
    return false;
}

bool q4g_p4_attn_dec(void *, const q4a_attn &) {
    return false;
}

bool q4g_p4_qsa_score(void *, const q4a_qsa_sel &, unsigned, unsigned) {
    return false;
}

bool q4g_p4_qsa_score_dec(void *, const q4a_qsa_sel &, int32_t) {
    return false;
}

bool q4g_p4_argmax_rows(void *, const float *, int32_t, int32_t, void *, int32_t *) {
    return false;
}

bool q4g_p4_fitq_mm_bp4(void *, const q4a_mm &, float *, uint64_t, int32_t, float, void *, bool) {
    return false;
}

bool q4g_p4_nc_q8_gemm(void *, const q4a_mm &) {
    return false;
}
