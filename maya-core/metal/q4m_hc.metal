// SPDX-License-Identifier: Apache-2.0
// Spec: docs/maya-core/spec/backend-table.md
// Project Maya - qwen4moe
//
// q4m_hc.metal - the Metal entry points of the hyper-connections (gpu/q4k_hc.h, docs/qwen4moe/GPU_DESIGN.md 4.6), the
// twin of gpu/q4g_hc.cu.

#include "q4_metal.h"  // first: the shared headers below need its limits
#include "../gpu/q4k_hc.h"

constant constexpr int q4m_hc_mix_nt     = 256;  // gpu/q4g_hc.cu's q4g_hc_mix_nt
constant constexpr int q4m_hc_combine_nt = 256;  // gpu/q4g_hc.cu's q4g_hc_combine_nt

#define Q4M_HC_UP(T) Q4M_ENTRY(q4m_hc_up_mix_##T, q4m_hc_mix_nt, q4a_hc_mix, q4k_hc_up_mix<q4m_hc_mix_nt, q4::T_##T>)
Q4_WTYPES(Q4M_HC_UP)
#undef Q4M_HC_UP

Q4M_ENTRY(q4m_hc_combine, q4m_hc_combine_nt, q4a_hc_combine, q4k_hc_combine<q4m_hc_combine_nt>)
Q4M_ENTRY(q4m_hc_mix_gate, q4m_hc_mix_nt, q4a_hc_mix_gate, q4k_hc_mix_gate<q4m_hc_mix_nt>)
