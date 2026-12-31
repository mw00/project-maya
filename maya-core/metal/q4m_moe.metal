// SPDX-License-Identifier: Apache-2.0
// Spec: docs/maya-core/spec/backend-table.md
// Project Maya - qwen4moe
//
// q4m_moe.metal - the Metal entry points of the router and the routed experts (gpu/q4k_moe.h,
// docs/qwen4moe/GPU_DESIGN.md 4.7), the twin of gpu/q4g_moe.cu.

#include "q4_metal.h"  // first: the shared headers below need its limits
#include "../gpu/q4k_moe.h"

constant constexpr int q4m_moe_nt       = 256;  // gpu/q4g_moe.cu's q4g_moe_nt
constant constexpr int q4m_moe_small_nt = 64;   // gpu/q4g_moe.cu's q4g_moe_small_nt

Q4M_ENTRY(q4m_router, q4m_moe_nt, q4a_router, q4k_router<q4m_moe_nt>)
Q4M_ENTRY(q4m_moe_count, q4m_moe_small_nt, q4a_moe, q4k_moe_count<q4m_moe_small_nt>)
Q4M_ENTRY(q4m_moe_scan, q4m_moe_nt, q4a_moe, q4k_moe_scan<q4m_moe_nt>)
Q4M_ENTRY(q4m_moe_fill, q4m_moe_small_nt, q4a_moe, q4k_moe_fill<q4m_moe_small_nt>)
Q4M_ENTRY(q4m_moe_combine, q4m_moe_nt, q4a_moe, q4k_moe_combine<q4m_moe_nt>)

#define Q4M_MOE(T)                                                                                          \
    Q4M_ENTRY(q4m_moe_up_##T, q4m_moe_nt, q4a_moe, q4k_moe_up<q4m_moe_nt, q4::T_##T>)                      \
    Q4M_ENTRY(q4m_moe_down_##T, q4m_moe_nt, q4a_moe, q4k_moe_down<q4m_moe_nt, q4::T_##T>)                  \
    Q4M_ENTRY(q4m_moe_up_slots_##T, q4m_moe_nt, q4a_moe, q4k_moe_up_slots<q4m_moe_nt, q4::T_##T>)          \
    Q4M_ENTRY(q4m_moe_down_slots_##T, q4m_moe_nt, q4a_moe, q4k_moe_down_slots<q4m_moe_nt, q4::T_##T>)
Q4_WTYPES(Q4M_MOE)
#undef Q4M_MOE

// ---------------------------------------------------------------------------------------------------------------
// The decode down pass as Metal runs it (metal/q4m_backend.cpp), with the bits of q4k_moe_down:
//   q4m_moe_down_dec_<T> grid (ceil(n_embd / 16), T * k_il): one work-group per (row block, slot) writes the slot's d
//                        row into the lane buffer (q4m_down_slot_rows, as the prefill's down pass), then
//                        q4m_moe_combine adds the slots in slot order: the arithmetic of q4k_moe_down, with eight
//                        times the work-groups (q4k_moe_down runs a row's slots one after another)

template <int NT, uint32_t TYPE>
inline void q4m_moe_down_dec(const q4_item & it, unsigned char * lds, const q4a_moe & a) {
    (void) lds;
    const int col = it.by();
    if (col >= a.T * a.k_il) {
        return;
    }
    const int t    = col / a.k_il;
    const int j    = col - t * a.k_il;
    const int slot = t * a.k0 + j;
    const int e    = a.sel[(int64_t) t * a.lsel + j];
    if (!q4m_expert_live(a.down, e)) {
        return;  // the lane buffer holds the CPU lane's row of this slot already
    }
    switch (q4_seg_len(a.n_ff)) {
        case 1: q4m_down_slot_rows<NT, TYPE, 1>(it, a, e, slot); break;
        case 2: q4m_down_slot_rows<NT, TYPE, 2>(it, a, e, slot); break;
        case 4: q4m_down_slot_rows<NT, TYPE, 4>(it, a, e, slot); break;
        case 8: q4m_down_slot_rows<NT, TYPE, 8>(it, a, e, slot); break;
        case 16: q4m_down_slot_rows<NT, TYPE, 16>(it, a, e, slot); break;
        default: q4m_down_slot_rows<NT, TYPE, 32>(it, a, e, slot); break;
    }
}

#define Q4M_MOE_DEC(T)                                                                              \
    Q4M_ENTRY(q4m_moe_down_dec_##T, q4m_moe_nt, q4a_moe, q4m_moe_down_dec<q4m_moe_nt, q4::T_##T>)
Q4_WTYPES(Q4M_MOE_DEC)
#undef Q4M_MOE_DEC
