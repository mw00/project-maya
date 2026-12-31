// SPDX-License-Identifier: Apache-2.0
// Spec: docs/maya-core/spec/backend-table.md
// Project Maya - qwen4moe
//
// q4m_ple.metal - the Metal entry points of the per-layer embeddings (gpu/q4k_ple.h, docs/qwen4moe/GPU_DESIGN.md
// 4.10), the twin of gpu/q4g_ple.cu.

#include "q4_metal.h"  // first: the shared headers below need its limits
#include "../gpu/q4k_ple.h"

constant constexpr int q4m_ple_nt      = 256;  // gpu/q4g_ple.cu's q4g_ple_nt
constant constexpr int q4m_ple_conv_nt = 256;  // gpu/q4g_ple.cu's q4g_ple_conv_nt

Q4M_ENTRY(q4m_ple_gate, q4m_ple_nt, q4a_ple, q4k_ple_gate<q4m_ple_nt>)
Q4M_ENTRY(q4m_ple_gate_vec, q4k_ple_gate_vec_nt, q4a_ple, q4k_ple_gate_vec<q4k_ple_gate_vec_nt>)
Q4M_ENTRY(q4m_ple_conv, q4m_ple_conv_nt, q4a_ple, q4k_ple_conv<q4m_ple_conv_nt>)
Q4M_ENTRY(q4m_ple_conv_2d, q4k_ple_conv2d_nt, q4a_ple, q4k_ple_conv_2d<q4k_ple_conv2d_nt>)
Q4M_ENTRY(q4m_ple_conv_hist, q4m_ple_conv_nt, q4a_ple, q4k_ple_conv_hist<q4m_ple_conv_nt>)
