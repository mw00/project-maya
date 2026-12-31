// SPDX-License-Identifier: Apache-2.0
// Spec: docs/maya-core/spec/backend-table.md
// Project Maya - qwen4moe
//
// q4m_fb.metal - the Metal entry points of G12's fallback kernels (gpu/q4k_fb.h; q4a_fb, gpu/q4a_fb.h): the token
// rows and taps of the hyper-connection streams, the MTP input rows, the cell positions of the dense attention mask
// and the batched prompt's MoE gather and combine. The twin of the fallback launches of gpu/q4g_backend.cu and
// sycl/q4s_backend.cpp; the grid is sized for seq.T_cap by metal/q4m_backend.cpp.

#include "q4_metal.h"  // first: the shared headers below need its limits
#include "../gpu/q4k_fb.h"

#define Q4M_FB(OP) Q4M_ENTRY_NOLDS(q4m_fb_##OP, q4fb_nt, q4a_fb, q4fb_elementwise<q4fb_##OP>)
Q4M_FB(embed)
Q4M_FB(tap)
Q4M_FB(mtp_cat)
Q4M_FB(cell_pos)
Q4M_FB(moe_x)
Q4M_FB(moe_comb)
Q4M_FB(moe_comb_bf16)
#undef Q4M_FB
