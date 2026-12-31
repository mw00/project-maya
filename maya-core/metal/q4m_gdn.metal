// SPDX-License-Identifier: Apache-2.0
// Spec: docs/maya-core/spec/backend-table.md
// Project Maya - qwen4moe
//
// q4m_gdn.metal - the Metal entry points of Gated DeltaNet (gpu/q4k_gdn.h, docs/qwen4moe/GPU_DESIGN.md 4.9), the twin
// of gpu/q4g_gdn.cu (the canonical kernels: the scan at R rows per thread and the WY chunked form).

#include "q4_metal.h"  // first: the shared headers below need its limits
#include "../gpu/q4k_gdn.h"

constant constexpr int q4m_gdn_nt = Q4K_GDN_NT;    // gpu/q4g_gdn.cu's q4g_gdn_nt
constant constexpr int q4m_gdn_c  = Q4A_GDN_WY_C;  // gpu/q4g_gdn.cu's q4g_gdn_c

Q4M_ENTRY(q4m_gdn_conv, q4m_gdn_nt, q4a_gdn, q4k_gdn_conv<q4m_gdn_nt>)
Q4M_ENTRY(q4m_gdn_prep, q4m_gdn_nt, q4a_gdn, q4k_gdn_prep<q4m_gdn_nt>)
Q4M_ENTRY(q4m_gdn_out, q4m_gdn_nt, q4a_gdn, q4k_gdn_out<q4m_gdn_nt>)

#define Q4M_GDN_SCAN(R) Q4M_ENTRY(q4m_gdn_scan_##R, q4m_gdn_nt, q4a_gdn, q4k_gdn_scan<q4m_gdn_nt, R>)
Q4M_GDN_SCAN(1)
Q4M_GDN_SCAN(2)
Q4M_GDN_SCAN(4)
Q4M_GDN_SCAN(8)
Q4M_GDN_SCAN(16)
#undef Q4M_GDN_SCAN

Q4M_ENTRY(q4m_gdn_wy_mat, q4m_gdn_nt, q4a_gdn, q4k_gdn_wy_mat<q4m_gdn_nt, q4m_gdn_c>)
#define Q4M_GDN_WY_STATE(R) \
    Q4M_ENTRY(q4m_gdn_wy_state_##R, q4m_gdn_nt, q4a_gdn, q4k_gdn_wy_state<q4m_gdn_nt, R, q4m_gdn_c>)
Q4M_GDN_WY_STATE(1)
Q4M_GDN_WY_STATE(2)
Q4M_GDN_WY_STATE(4)
Q4M_GDN_WY_STATE(8)
#undef Q4M_GDN_WY_STATE
