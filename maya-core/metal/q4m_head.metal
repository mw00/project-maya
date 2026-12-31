// SPDX-License-Identifier: Apache-2.0
// Spec: docs/maya-core/spec/backend-table.md
// Project Maya - qwen4moe
//
// q4m_head.metal - the Metal entry points of the embedding rows, the MTP input and the draft pick (gpu/q4k_head.h,
// docs/qwen4moe/GPU_DESIGN.md 4.11, 4.13), the twin of gpu/q4g_head.cu.

#include "q4_metal.h"  // first: the shared headers below need its limits
#include "../gpu/q4k_head.h"

constant constexpr int q4m_embed_nt         = 64;   // gpu/q4g_head.cu's q4g_embed_nt
constant constexpr int q4m_mtp_in_nt        = 128;  // gpu/q4g_head.cu's q4g_mtp_in_nt
constant constexpr int q4m_draft_pick_nt    = 512;  // gpu/q4g_head.cu's q4g_draft_pick_nt
constant constexpr int q4m_draft_pick_p1_nt = 512;  // gpu/q4g_head.cu's q4g_draft_pick_p1_nt
constant constexpr int q4m_draft_pick_p1_nb = 64;   // gpu/q4g_head.cu's q4g_draft_pick_p1_nb
constant constexpr int q4m_draft_pick_p2_nt = 256;  // gpu/q4g_head.cu's q4g_draft_pick_p2_nt

#define Q4M_EMBED(T) Q4M_ENTRY(q4m_embed_##T, q4m_embed_nt, q4a_head, q4k_embed<q4m_embed_nt, q4::T_##T>)
Q4_WTYPES(Q4M_EMBED)
#undef Q4M_EMBED

Q4M_ENTRY(q4m_mtp_in, q4m_mtp_in_nt, q4a_head, q4k_mtp_in<q4m_mtp_in_nt>)
Q4M_ENTRY(q4m_draft_pick, q4m_draft_pick_nt, q4a_head, q4k_draft_pick<q4m_draft_pick_nt>)
Q4M_ENTRY(q4m_draft_pick_p1, q4m_draft_pick_p1_nt, q4a_head, q4k_draft_pick_p1<q4m_draft_pick_p1_nt>)
Q4M_ENTRY(q4m_draft_pick_p2, q4m_draft_pick_p2_nt, q4a_head,
          q4k_draft_pick_p2<q4m_draft_pick_p2_nt, q4m_draft_pick_p1_nb>)
