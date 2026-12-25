// Project Maya - qwen4moe
//
// metal/q4m_launch.h - the Metal launchers of the kernel families (metal/q4m_backend.cpp), the twins of the q4g_*
// launchers of gpu/q4g_*.cu and the q4s_* ones of sycl/q4s_*.cpp: each checks its arguments (the q4a_check_* of the
// body headers; q4::error before anything is queued), picks the entry point of metal/q4m_*.metal and queues it on l
// through q4m_ops_base::launch with the CUDA launcher's grid, work-group size and group-local bytes. Nothing is queued
// for an empty launch. The ops class of q4m_backend.cpp calls them; so do the Metal twins of the kernel tests
// (tests/qwen4moe/metal/q4t_metal.h). Host code: the argument structs are only named here.
#pragma once

#include "q4m_ctx.h"

#include <cstdint>

struct q4a_decode;
struct q4a_hc_mix;
struct q4a_hc_combine;
struct q4a_qsa_pool;
struct q4a_qsa_sel;

void q4m_decode_rows(q4m_ops_base & o, const q4_launch & l, const q4a_decode & a);
void q4m_gemv(q4m_ops_base & o, const q4_launch & l, const q4a_mm & a);  // T = 1 to 8
// T = 1 over Q8_0 rows (metal/q4m_gemv1.metal): with fast and at most 1024 rows the fast kernel, else the canonical
// one (n_in a multiple of 512), when x is 16-byte aligned (a gathered column: ldx a multiple of 4 too) and the weight
// is 2-D. False (nothing queued) when neither applies: q4m_gemv takes the launch.
bool q4m_gemv1(q4m_ops_base & o, const q4_launch & l, const q4a_mm & a, bool fast);
void q4m_gemm(q4m_ops_base & o, const q4_launch & l, const q4a_mm & a);  // any T; a grouped launch (tiles)
void q4m_gemm_fast(q4m_ops_base & o, const q4_launch & l, const q4a_mm & a);  // the fast one (repeatable off)
void q4m_quant_q8(q4m_ops_base & o, const q4_launch & l, const q4a_mm & a);
void q4m_norm(q4m_ops_base & o, const q4_launch & l, const q4a_norm & a);
void q4m_rope(q4m_ops_base & o, const q4_launch & l, const q4a_rope & a);
void q4m_elem(q4m_ops_base & o, const q4_launch & l, const q4a_elem & a);
void q4m_steer(q4m_ops_base & o, const q4_launch & l, const q4a_steer & a);
void q4m_hc_up_mix(q4m_ops_base & o, const q4_launch & l, const q4a_hc_mix & a);
void q4m_hc_combine(q4m_ops_base & o, const q4_launch & l, const q4a_hc_combine & a);
// hc_combine then the grouped norm of the rows it wrote, in one launch with the bits of the two (q4m_hc_combine_norm,
// metal/q4m_norm.metal); false, with nothing queued, when n's rows are not the combine's streams
bool q4m_hc_combine_norm(q4m_ops_base & o, const q4_launch & l, const q4a_hc_combine & c, const q4a_norm & n);
void q4m_router(q4m_ops_base & o, const q4_launch & l, const q4a_router & a);
void q4m_moe_count(q4m_ops_base & o, const q4_launch & l, const q4a_moe & a);
void q4m_moe_scan(q4m_ops_base & o, const q4_launch & l, const q4a_moe & a);
void q4m_moe_fill(q4m_ops_base & o, const q4_launch & l, const q4a_moe & a);
void q4m_moe_up(q4m_ops_base & o, const q4_launch & l, const q4a_moe & a);
void q4m_moe_down(q4m_ops_base & o, const q4_launch & l, const q4a_moe & a);
void q4m_moe_up_slots(q4m_ops_base & o, const q4_launch & l, const q4a_moe & a);
void q4m_moe_down_slots(q4m_ops_base & o, const q4_launch & l, const q4a_moe & a);
void q4m_moe_combine(q4m_ops_base & o, const q4_launch & l, const q4a_moe & a);
void q4m_attn_prep(q4m_ops_base & o, const q4_launch & l, const q4a_attn_prep & a);
void q4m_attn(q4m_ops_base & o, const q4_launch & l, const q4a_attn & a, int ta);  // ta <= q4a_attn_ta
void q4m_qsa_pool(q4m_ops_base & o, const q4_launch & l, const q4a_qsa_pool & a, int pools_cap);
void q4m_qsa_select(q4m_ops_base & o, const q4_launch & l, const q4a_qsa_sel & a, int max_pools, int ta);
void q4m_gdn_conv(q4m_ops_base & o, const q4_launch & l, const q4a_gdn & a);
void q4m_gdn_prep(q4m_ops_base & o, const q4_launch & l, const q4a_gdn & a);
void q4m_gdn_scan(q4m_ops_base & o, const q4_launch & l, const q4a_gdn & a);
void q4m_gdn_wy(q4m_ops_base & o, const q4_launch & l, const q4a_gdn & a);
void q4m_gdn_out(q4m_ops_base & o, const q4_launch & l, const q4a_gdn & a);
void q4m_ple_gate(q4m_ops_base & o, const q4_launch & l, const q4a_ple & a);
void q4m_ple_conv(q4m_ops_base & o, const q4_launch & l, const q4a_ple & a);
void q4m_embed(q4m_ops_base & o, const q4_launch & l, const q4a_head & a);
void q4m_mtp_in(q4m_ops_base & o, const q4_launch & l, const q4a_head & a);
void q4m_draft_pick(q4m_ops_base & o, const q4_launch & l, const q4a_head & a);
void q4m_selftest(q4m_ops_base & o, const q4_launch & l, const q4a_selftest & a);
bool q4m_type_supported(uint32_t type);  // a weight type with Metal kernels (Q4_WTYPES)
