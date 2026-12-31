// SPDX-License-Identifier: Apache-2.0
// Spec: docs/maya-core/spec/backend-table.md
// Project Maya - qwen4moe
//
// q4m_attn.metal - the Metal entry points of attention and its selection (gpu/q4k_attn.h, gpu/q4k_qsa.h;
// docs/qwen4moe/GPU_DESIGN.md 4.8), the twins of gpu/q4g_attn.cu and gpu/q4g_qsa.cu (the canonical kernels).

#include "q4_metal.h"  // first: the shared headers below need its limits
#include "../gpu/q4k_qsa.h"

constant constexpr int q4m_attn_nt      = 256;  // gpu/q4g_attn.cu's q4g_attn_nt
constant constexpr int q4m_qsa_pool_nt  = 64;   // gpu/q4g_qsa.cu's q4g_qsa_pool_nt
constant constexpr int q4m_qsa_score_nt = 256;  // gpu/q4g_qsa.cu's q4g_qsa_score_nt
constant constexpr int q4m_qsa_topk_nt  = 512;  // gpu/q4g_qsa.cu's q4g_qsa_topk_nt

Q4M_ENTRY(q4m_attn_prep, q4m_attn_nt, q4a_attn_prep, q4k_attn_prep<q4m_attn_nt>)
Q4M_ENTRY(q4m_attn, q4m_attn_nt, q4a_attn, q4k_attn<q4m_attn_nt>)
Q4M_ENTRY(q4m_attn_merge, q4m_attn_nt, q4a_attn, q4k_attn_merge<q4m_attn_nt>)

Q4M_ENTRY(q4m_qsa_pool, q4m_qsa_pool_nt, q4a_qsa_pool, q4k_qsa_pool<q4m_qsa_pool_nt>)
Q4M_ENTRY(q4m_qsa_tail, q4m_qsa_pool_nt, q4a_qsa_pool, q4k_qsa_tail<q4m_qsa_pool_nt>)
Q4M_ENTRY(q4m_qsa_score, q4m_qsa_score_nt, q4a_qsa_sel, q4k_qsa_score<q4m_qsa_score_nt>)
Q4M_ENTRY(q4m_qsa_topk, q4m_qsa_topk_nt, q4a_qsa_sel, q4k_qsa_topk<q4m_qsa_topk_nt>)
