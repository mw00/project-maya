// Project Maya - Maya-Core
//
// q4k_moe.h - the MoE kernels (docs/maya-core/GPU_DESIGN.md 4.7, row G7 of section 8):
//   q4k_router<NT>            one work-group per token: softmax over the logits, the group-limited mask, the top-k0
//                             experts in the total order (probability descending, index ascending), the
//                             renormalised weights with the reference's clamp, and the shared expert's sigmoid gate;
//   q4k_moe_up<NT, TYPE>      grid (ceil(n_ff / 16), k_il, T): a 16-group computes the gate row i and the up row i of
//                             one slot's expert against the token's input and stores silu(gate) * up;
//   q4k_moe_down<NT, TYPE>    grid (ceil(n_embd / 16), T): a 16-group owns output row r, sums the k_il slots'
//                             d_j * w_j in slot order and adds the shared expert;
//   q4k_moe_count<NT>         grid (T): the prefill dispatch's counts (integer atomics);
//   q4k_moe_scan<NT>          grid (1): the exclusive prefix sums over the experts and the tile list;
//   q4k_moe_fill<NT>          grid (T): the slot lists per expert (integer atomics);
//   q4k_moe_up_slots<NT, TYPE>   grid (ceil(n_ff / 16), T * k_il): the prefill gate/up, one work-group per slot;
//   q4k_moe_down_slots<NT, TYPE> grid (ceil(n_embd / 16), T * k_il): the prefill down, one work-group per slot, into
//                             the lane buffer;
//   q4k_moe_combine<NT>       grid (ceil(n_embd / 16), T): the combine-only form of q4k_moe_down (every d_j from the
//                             lane buffer), for the prefill path.
//
// Numerics (4.7, 5.3, 5.4): every dot is the canonical dot of 5.3 (16 lanes, segments of q4_seg_len, one q4x_fma
// chain each, then q4_sum16), so a row's d_j has the same bits whether a work-group, the CPU lane (q4_canon.h) or
// another slot computed it; the softmax uses q4x_expf, its sum the canonical block sum; the weights sum in a float
// pair (TwoSum per addition, slot order) rounded once; silu is q4x_silu; the slot combine is the reference's mul then
// add, never an fma. The CPU twins of these kernels are tests/maya-core/gpu/q4c_moe.h.
//
// Prefill = decode per token: every slot's act row and d row is computed by the same canonical dot as in the decode
// kernels and the combine runs in slot order, so one launch over T tokens and T launches over one token give the
// same bits. The tile list only decides which work-group computes which slot; a slot's value never depends on where
// it lands (q4k_moe_fill needs no ordering).
//
// Specification: llama.cpp PR #33626 (commit c1ba741d), MIT - src/llama-graph.cpp build_moe_ffn (softmax, the group
// scores of a group's top two probabilities, ggml_argsort_top_k, the weights divided by their sum clamped to
// 6.103515625e-5, the merged gate/up split, silu * up, the weighted slots added in order) and
// src/models/qwen4exp.cpp build_layer_ffn / build_ffn (the gated shared expert). The arithmetic follows the CPU
// reference (maya-core/q4_ref.cpp:ffn_layer) operation by operation; the code here is written for this engine.

#pragma once

#include "q4_gpu.h"
#include "q4a_moe.h"
#include "q4k_decode.h"

#include "../q4_gguf.h"

#include <cstdint>
#include <string>

// The reference's clamp of the renormalisation (q4_ref.cpp:1734, the smallest normal FP16).
constexpr float q4m_weight_sum_floor = 6.103515625e-5f;

// ----------------------------------------------------------------------------------------------------------------
// the ordered pick: the best (value descending, index ascending) of the values a work-group has seen

struct q4m_pick {
    float   v;
    int32_t i;
};

Q4_DEV q4m_pick q4m_pick_better(q4m_pick a, q4m_pick b) {
    if (b.v > a.v) {
        return b;
    }
    if (b.v < a.v) {
        return a;
    }
    return b.i < a.i ? b : a;  // a tie: the lower index wins (the total order of 4.7)
}

// the best of the 16 lanes of the calling group (every lane of the sub-group calls it)
Q4_DEV q4m_pick q4m_pick16(const q4_item & it, q4m_pick p) {
    Q4_UNROLL
    for (int o = 8; o > 0; o >>= 1) {
        q4m_pick    q;
        const float ov = q4_shfl_xor(it, p.v, o);
        const int   oi = q4_shfl_xor(it, p.i, o);
        q.v            = ov;
        q.i            = oi;
        p              = q4m_pick_better(p, q);
    }
    return p;
}

// the best of the whole work-group: q4m_pick16 per group of 16, then the groups' picks folded in the order of
// q4_block_sum16 (lane l takes red[l], red[l + 16], ..., then q4m_pick16). Called by every thread of the group.
template <int NT>
Q4_DEV q4m_pick q4m_pick_block(const q4_item & it, q4m_pick p, float * redf, int32_t * redi) {
    static_assert(NT % 64 == 0 && NT <= Q4_NT_MAX, "q4m_pick_block: 64 to Q4_NT_MAX threads, a multiple of 64");
    constexpr int NG = NT / 16;
    p                = q4m_pick16(it, p);
    if (q4_lane16(it) == 0) {
        redf[it.tid() >> 4] = p.v;
        redi[it.tid() >> 4] = p.i;
    }
    q4_sync(it);
    const int l = q4_lane16(it);
    q4m_pick  q;
    q.v = l < NG ? redf[l] : q4_neg_inf();
    q.i = l < NG ? redi[l] : 0x7fffffff;
    for (int g = l + 16; g < NG; g += 16) {
        q4m_pick o;
        o.v = redf[g];
        o.i = redi[g];
        q      = q4m_pick_better(q, o);
    }
    p = q4m_pick16(it, q);
    q4_sync(it);  // redf and redi may be reused right after
    return p;
}

// ----------------------------------------------------------------------------------------------------------------
// the router (4.7)

// One work-group per token (grid (T)); the group-local memory is q4a_router_lds(NT, ne, k0, n_groups) bytes, carved
// p, pm, gsc, gkeep, psel, redf, redi in that order.
template <int NT>
Q4_DEV void q4k_router(const q4_item & it, unsigned char * lds, const q4a_router & a) {
    static_assert(NT % 64 == 0 && NT <= Q4_NT_MAX, "q4k_router: 64 to Q4_NT_MAX threads, a multiple of 64");
    float *   p     = q4_lds_take<float>(lds, (size_t) a.ne);
    float *   pm    = q4_lds_take<float>(lds, (size_t) a.ne);
    float *   gsc   = q4_lds_take<float>(lds, (size_t) a.n_groups);
    int32_t * gkeep = q4_lds_take<int32_t>(lds, (size_t) a.n_groups);
    int32_t * psel  = q4_lds_take<int32_t>(lds, (size_t) a.k0);
    float *   redf  = q4_lds_take<float>(lds, Q4_RED_FLOATS(NT));
    int32_t * redi  = q4_lds_take<int32_t>(lds, Q4_RED_FLOATS(NT));

    const int     t  = it.bx();
    const int     k_il = a.k_il > 0 ? a.k_il : a.k0;
    const float * lg = a.logits + (int64_t) t * a.ld;

    // the softmax: the max (exact, any order), the canonical sum of the exponentials, p = e * (1 / sum)
    float mx = q4_neg_inf();
    for (int i = it.tid(); i < a.ne; i += NT) {
        mx = fmaxf(mx, lg[i]);
    }
    mx = q4_block_max<NT>(it, mx, redf);
    float acc = 0.0f;
    for (int i = it.tid(); i < a.ne; i += NT) {
        const float e = q4x_expf(lg[i] - mx);
        pm[i]         = e;  // pm holds e until p is formed; then the masked copy
        acc           = acc + e;
    }
    const float sum = q4_block_sum16<NT>(it, acc, redf);
    const float inv = 1.0f / sum;
    for (int i = it.tid(); i < a.ne; i += NT) {
        const float pi = pm[i] * inv;
        p[i]           = pi;
        pm[i]          = pi;
    }
    q4_sync(it);

    // group-limited routing: a group's score is the sum of its two best probabilities; the n_group_used best groups
    // keep their members, the others become -inf (4.7)
    if (a.n_groups > 1) {
        const int per = a.ne / a.n_groups;
        for (int gi = 0; gi < a.n_groups; ++gi) {
            const int base = gi * per;
            q4m_pick  p1;
            p1.v = q4_neg_inf();
            p1.i = 0x7fffffff;
            for (int k = it.tid(); k < per; k += NT) {
                q4m_pick c;
                c.v = p[base + k];
                c.i = k;
                p1  = q4m_pick_better(p1, c);
            }
            p1 = q4m_pick_block<NT>(it, p1, redf, redi);
            q4m_pick p2;
            p2.v = q4_neg_inf();
            p2.i = 0x7fffffff;
            for (int k = it.tid(); k < per; k += NT) {
                if (k == p1.i) {
                    continue;
                }
                q4m_pick c;
                c.v = p[base + k];
                c.i = k;
                p2  = q4m_pick_better(p2, c);
            }
            p2 = q4m_pick_block<NT>(it, p2, redf, redi);
            if (it.tid() == 0) {
                gsc[gi] = p1.v + p2.v;
            }
            q4_sync(it);
        }
        // the keep flags: a group's rank is the number of groups that beat it (score descending, index ascending)
        for (int gi = it.tid(); gi < a.n_groups; gi += NT) {
            int rank = 0;
            for (int j = 0; j < a.n_groups; ++j) {
                if (gsc[j] > gsc[gi] || (gsc[j] == gsc[gi] && j < gi)) {
                    ++rank;
                }
            }
            gkeep[gi] = rank < a.n_group_used ? 1 : 0;
        }
        q4_sync(it);
        for (int i = it.tid(); i < a.ne; i += NT) {
            if (gkeep[i / per] == 0) {
                pm[i] = q4_neg_inf();
            }
        }
        q4_sync(it);
    }

    // the top k0 in the total order: k0 rounds of the block arg-max; the chosen slot leaves the mask
    for (int j = 0; j < a.k0; ++j) {
        q4m_pick c;
        c.v = q4_neg_inf();
        c.i = 0x7fffffff;
        for (int i = it.tid(); i < a.ne; i += NT) {
            q4m_pick x;
            x.v = pm[i];
            x.i = i;
            c   = q4m_pick_better(c, x);
        }
        c = q4m_pick_block<NT>(it, c, redf, redi);
        if (it.tid() == 0) {
            psel[j]                 = c.i;
            a.sel[(int64_t) t * a.k0 + j] = c.i;
        }
        for (int i = it.tid(); i < a.ne; i += NT) {
            if (i == c.i) {
                pm[i] = q4_neg_inf();
            }
        }
        q4_sync(it);
    }

    // the weights: the unmasked probabilities of the chosen experts, summed in a float pair in slot order and rounded
    // once, divided by the sum clamped from below (4.7)
    float sp = p[psel[0]];
    float c2 = 0.0f;
    for (int j = 1; j < a.k0; ++j) {
        const float wv  = p[psel[j]];
        const float tt  = sp + wv;
        const float z   = tt - sp;
        const float err = (sp - (tt - z)) + (wv - z);
        c2              = c2 + err;
        sp              = tt;
    }
    const float wclamp = fmaxf(sp + c2, q4m_weight_sum_floor);
    for (int j = it.tid(); j < a.k0; j += NT) {
        a.wts[(int64_t) t * a.k0 + j] = p[psel[j]] / wclamp;
    }
    if (a.counts != nullptr) {
        for (int j = it.tid(); j < k_il && j < a.k0; j += NT) {
            q4_atomic_add(&a.counts[psel[j]], 1);
        }
    }
    if (it.tid() == 0) {
        a.sg[t] = q4x_sigmoid(a.sg_logit[t]);
    }
}

// ----------------------------------------------------------------------------------------------------------------
// the routed experts: the canonical dot of one weight row

// lane `lane`'s accumulator of the canonical dot of row[0 .. n) with x[0 .. n), before q4_sum16: the segments
// s = lane, lane + 16, ... of L = q4_seg_len(n) values at s * L, one q4x_fma chain each in increasing element order
// (5.3). The L values of a segment are decoded together (q4d<TYPE>::run<L>); the tail of an element-type row, whose
// length L need not divide, is decoded value by value.
template <uint32_t TYPE, int L>
Q4_DEV float q4m_row_chain(int lane, const uint8_t * row, int n, const float * x) {
    using D = q4d<TYPE>;
    static_assert(L == 1 || L == 2 || L == 4 || L == 8 || L == 16 || L == 32, "q4m_row_chain: L is 1, 2, 4, 8, 16 or 32");
    float acc = 0.0f;
    for (int s = lane; s * L < n; s += 16) {
        const int e0 = s * L;
        if (e0 + L <= n) {
            float v[L];
            D::template run<L>(row + (uint64_t) (e0 / D::QK) * D::BYTES, e0 % D::QK, v);
            Q4_UNROLL
            for (int j = 0; j < L; ++j) {
                acc = q4x_fma(v[j], x[e0 + j], acc);
            }
        } else {
            for (int e = e0; e < n; ++e) {  // the tail of an element-type row, whose length L need not divide
                float v1[1];
                D::template run<1>(row + (uint64_t) (e / D::QK) * D::BYTES, e % D::QK, v1);
                acc = q4x_fma(v1[0], x[e], acc);
            }
        }
    }
    return acc;
}

// the expert lives on this device (q4_wdesc: a table entry, or expert e of the tensor)
Q4_DEV bool q4m_expert_live(const q4_wdesc & w, int e) {
    if (e < 0) {
        return false;
    }
    return w.experts == nullptr || w.experts[e] != nullptr;
}

Q4_DEV bool q4m_expert_live(const q4_wdesc & w, int e, int n_expert) {
    if (e < 0 || e >= n_expert) {
        return false;
    }
    return w.experts == nullptr || w.experts[e] != nullptr;
}

// The gate row i and the up row i of one slot (the calling 16-group owns row i = 16 * bx + group16): the two
// canonical dots against x, then silu(gate) * up into act_row[i] (q4_ref.cpp:1603-1608). A row past n_ff runs the
// dots with n = 0 and stores nothing, so every group of the sub-group keeps the same shuffle sequence.
template <int NT, uint32_t TYPE, int L>
Q4_DEV void q4m_up_rows(const q4_item & it, const q4a_moe & a, int e, const float * x, float * act_row) {
    const bool       merged = a.gate_up.data != nullptr || a.gate_up.experts != nullptr;
    const q4_wdesc & wg     = merged ? a.gate_up : a.gate;
    const q4_wdesc & wu     = merged ? a.gate_up : a.up;
    const int        g  = q4_group16(it);
    const int        i  = it.bx() * 16 + g;
    const bool       on = i < a.n_ff && q4m_expert_live(a.down, e, a.n_expert);  // (the callers skip absent experts)
    const uint8_t *  bg = q4d_expert(wg, e);
    const uint8_t *  bu = q4d_expert(wu, e);
    const int        n  = on ? a.n_embd : 0;
    const uint8_t *  rg = on ? bg + (uint64_t) i * wg.row_bytes : bg;
    const uint8_t *  ru = on ? bu + (uint64_t) (merged ? i + a.n_ff : i) * wu.row_bytes : bu;
    const int        l  = q4_lane16(it);
    const float      ag = q4m_row_chain<TYPE, L>(l, rg, n, x);
    const float      au = q4m_row_chain<TYPE, L>(l, ru, n, x);
    const float      vg = q4_sum16(it, ag);
    const float      vu = q4_sum16(it, au);
    if (on && l == 0) {
        act_row[i] = q4x_silu(vg) * vu;
    }
}

// The decode gate/up pass (4.7): grid (ceil(n_ff / 16), k_il, T), one work-group per (row block, slot, token). A slot
// whose expert is not resident is skipped (the CPU lane computes its whole d row); the whole work-group agrees.
template <int NT, uint32_t TYPE>
Q4_DEV void q4k_moe_up_t(const q4_item & it, const q4a_moe & a) {
    const int j = it.by();
    if (j >= a.k_il) {
        return;
    }
    const int t = it.bz();
    const int e = a.sel[(int64_t) t * a.lsel + j];
    if (!q4m_expert_live(a.down, e, a.n_expert)) {
        return;
    }
    const int lr = q4_seg_len(a.n_embd);
    const float * x = a.cur + (int64_t) t * a.ldx;
    float * act_row = a.act + ((int64_t) t * (int64_t) a.k0 + (int64_t) j) * (int64_t) a.lda;
    switch (lr) {
        case 1: q4m_up_rows<NT, TYPE, 1>(it, a, e, x, act_row); break;
        case 2: q4m_up_rows<NT, TYPE, 2>(it, a, e, x, act_row); break;
        case 4: q4m_up_rows<NT, TYPE, 4>(it, a, e, x, act_row); break;
        case 8: q4m_up_rows<NT, TYPE, 8>(it, a, e, x, act_row); break;
        case 16: q4m_up_rows<NT, TYPE, 16>(it, a, e, x, act_row); break;
        default: q4m_up_rows<NT, TYPE, 32>(it, a, e, x, act_row); break;
    }
}

template <int NT, uint32_t TYPE>
Q4_DEV void q4k_moe_up(const q4_item & it, unsigned char * lds, const q4a_moe & a) {
    static_assert(NT % 64 == 0 && NT <= Q4_NT_MAX, "q4k_moe_up: 64 to Q4_NT_MAX threads, a multiple of 64");
    (void) lds;
    q4k_moe_up_t<NT, TYPE>(it, a);
}

// The decode down pass and the combine (4.7): grid (ceil(n_embd / 16), T), a 16-group owns output row
// r = 16 * bx + group16. d_j is one canonical dot (or the CPU lane's row when the expert is not resident), v_j =
// d_j * w_j, the slots are added in slot order (mul then add, as the reference does), and the shared expert is added
// at the end. A row past n_embd, or a slot whose expert is not resident, runs the dot with n = 0 (nothing is read)
// and keeps the shuffle of q4_sum16, so every group of the sub-group runs the same shuffle sequence (rule R5).
template <int NT, uint32_t TYPE, int L>
Q4_DEV void q4m_down_rows(const q4_item & it, const q4a_moe & a) {
    const int  t  = it.by();
    const int  l  = q4_lane16(it);
    const int  r  = it.bx() * 16 + q4_group16(it);
    const bool on = r < a.n_embd;
    float      moe = 0.0f;
    for (int j = 0; j < a.k_il; ++j) {
        const int64_t   slot = (int64_t) t * (int64_t) a.k0 + (int64_t) j;
        const int       e    = a.sel[(int64_t) t * (int64_t) a.lsel + j];
        const bool      res  = q4m_expert_live(a.down, e, a.n_expert);
        const int       n    = on && res ? a.n_ff : 0;
        const uint8_t * row  = n > 0 ? q4d_expert(a.down, e) + (uint64_t) r * a.down.row_bytes : nullptr;
        const float     acc  = q4m_row_chain<TYPE, L>(l, row, n, a.act + slot * (int64_t) a.lda);
        float          d    = q4_sum16(it, acc);
        if (!res && on) {
            d = a.lane[slot * (int64_t) a.ldlane + r];
        }
        const float v = d * a.wts[(int64_t) t * (int64_t) a.lwt + j];
        moe           = j == 0 ? v : moe + v;
    }
    if (on && l == 0) {
        a.out[(int64_t) t * a.ldo + r] = moe + a.sh[(int64_t) t * a.ldh + r];
    }
}

template <int NT, uint32_t TYPE>
Q4_DEV void q4k_moe_down(const q4_item & it, unsigned char * lds, const q4a_moe & a) {
    static_assert(NT % 64 == 0 && NT <= Q4_NT_MAX, "q4k_moe_down: 64 to Q4_NT_MAX threads, a multiple of 64");
    (void) lds;
    switch (q4_seg_len(a.n_ff)) {
        case 1: q4m_down_rows<NT, TYPE, 1>(it, a); break;
        case 2: q4m_down_rows<NT, TYPE, 2>(it, a); break;
        case 4: q4m_down_rows<NT, TYPE, 4>(it, a); break;
        case 8: q4m_down_rows<NT, TYPE, 8>(it, a); break;
        case 16: q4m_down_rows<NT, TYPE, 16>(it, a); break;
        default: q4m_down_rows<NT, TYPE, 32>(it, a); break;
    }
}

// The combine-only form (prefill, 4.7): every d_j comes from the lane buffer, which the prefill down pass and the CPU
// lane have written. Grid (ceil(n_embd / 16), T); no shuffle here, so a row past n_embd returns at once.
template <int NT>
Q4_DEV void q4k_moe_combine(const q4_item & it, unsigned char * lds, const q4a_moe & a) {
    static_assert(NT % 64 == 0 && NT <= Q4_NT_MAX, "q4k_moe_combine: 64 to Q4_NT_MAX threads, a multiple of 64");
    (void) lds;
    const int t = it.by();
    const int r = it.bx() * 16 + q4_group16(it);
    if (r >= a.n_embd) {
        return;
    }
    float moe = 0.0f;
    for (int j = 0; j < a.k_il; ++j) {
        const int64_t slot = (int64_t) t * (int64_t) a.k0 + j;
        const float   v    = a.lane[slot * (int64_t) a.ldlane + r] * a.wts[(int64_t) t * (int64_t) a.lwt + j];
        moe                = j == 0 ? v : moe + v;
    }
    if (q4_lane16(it) == 0) {
        a.out[(int64_t) t * (int64_t) a.ldo + r] = moe + a.sh[(int64_t) t * (int64_t) a.ldh + r];
    }
}

// ----------------------------------------------------------------------------------------------------------------
// the prefill dispatch (4.7): counts, prefix sums and tiles, slot lists

// grid (T): counts[e] += 1 per chosen slot (integer atomics; counts must be zero before, q4a_moe::zero_counts).
template <int NT>
Q4_DEV void q4k_moe_count(const q4_item & it, unsigned char * lds, const q4a_moe & a) {
    static_assert(NT % 64 == 0 && NT <= Q4_NT_MAX, "q4k_moe_count: 64 to Q4_NT_MAX threads, a multiple of 64");
    (void) lds;
    const int t = it.bx();
    for (int j = it.tid(); j < a.k_il; j += NT) {
        const int e = a.sel[(int64_t) t * a.lsel + j];
        if (e >= 0 && e < a.n_expert) {
            q4_atomic_add(&a.counts[e], 1);
        }
    }
}

constexpr size_t q4k_moe_scan_lds(int nt) {
    return (size_t) (2 * nt) * sizeof(int32_t);
}

// grid (1): parallel block prefix sums turn counts[] into the experts' exclusive offsets, cut each expert's slots into
// tiles of at most tmax (64, or 128 when zero_counts == 2) in ascending expert order, and mark unused tiles empty.
template <int NT>
Q4_DEV void q4k_moe_scan(const q4_item & it, unsigned char * lds, const q4a_moe & a) {
    static_assert(NT % 64 == 0 && NT <= Q4_NT_MAX, "q4k_moe_scan: 64 to Q4_NT_MAX threads, a multiple of 64");
    const int32_t   tid   = it.tid();
    const int32_t   tmax  = (a.zero_counts == 2) ? 128 : 64;
    int32_t * const s_off = q4_lds_take<int32_t>(lds, (size_t) NT);
    int32_t * const s_nt  = q4_lds_take<int32_t>(lds, (size_t) NT);
    int32_t         base_off = 0;
    int32_t         base_nt  = 0;

    for (int32_t e0 = 0; e0 < a.n_expert; e0 += NT) {
        const int32_t e    = e0 + tid;
        const int32_t c    = e < a.n_expert ? a.counts[e] : 0;
        const int32_t nt_e = c > 0 ? ((c + tmax - 1) / tmax) : 0;
        s_off[tid]         = c;
        s_nt[tid]          = nt_e;
        q4_sync(it);
        Q4_UNROLL
        for (int32_t d = 1; d < NT; d <<= 1) {
            const int32_t add_o = tid >= d ? s_off[tid - d] : 0;
            const int32_t add_n = tid >= d ? s_nt[tid - d] : 0;
            q4_sync(it);
            s_off[tid] += add_o;
            s_nt[tid]  += add_n;
            q4_sync(it);
        }
        const int32_t my_off  = base_off + (tid > 0 ? s_off[tid - 1] : 0);
        const int32_t my_tile = base_nt + (tid > 0 ? s_nt[tid - 1] : 0);
        if (e < a.n_expert) {
            a.counts[e] = my_off;
            int32_t ti  = my_tile;
            for (int32_t k = 0; k < c; k += tmax, ++ti) {
                if (ti < a.n_tiles) {
                    a.tiles[(int64_t) ti * 3 + 0] = e;
                    a.tiles[(int64_t) ti * 3 + 1] = my_off + k;
                    a.tiles[(int64_t) ti * 3 + 2] = c - k < tmax ? c - k : tmax;
                }
            }
        }
        base_off += s_off[NT - 1];
        base_nt  += s_nt[NT - 1];
        q4_sync(it);
    }
    if (tid == 0 && a.n_tiles_used != nullptr) {
        *a.n_tiles_used = base_nt;
    }
    for (int32_t k = base_nt + tid; k < a.n_tiles; k += NT) {
        a.tiles[(int64_t) k * 3 + 0] = -1;
        a.tiles[(int64_t) k * 3 + 1] = 0;
        a.tiles[(int64_t) k * 3 + 2] = 0;
    }
}

// grid (T): bucket[counts[e]++] = the slot, so the slots of one expert sit together in the order the atomics gave
// them (a slot's value does not depend on where it lands, so this order is not part of any result).
template <int NT>
Q4_DEV void q4k_moe_fill(const q4_item & it, unsigned char * lds, const q4a_moe & a) {
    static_assert(NT % 64 == 0 && NT <= Q4_NT_MAX, "q4k_moe_fill: 64 to Q4_NT_MAX threads, a multiple of 64");
    (void) lds;
    const int t = it.bx();
    for (int j = it.tid(); j < a.k_il; j += NT) {
        const int e = a.sel[(int64_t) t * (int64_t) a.lsel + j];
        if (e >= 0 && e < a.n_expert) {
            const int64_t slot64 = (int64_t) t * (int64_t) a.k0 + (int64_t) j;
            if (slot64 < 0 || slot64 > INT32_MAX) {
                continue;
            }
            const int pos  = q4_atomic_add(&a.counts[e], 1);
            const int slot = (int) slot64;
            a.bucket[pos]  = slot;
            if (a.inv_bucket != nullptr) {
                a.inv_bucket[slot64] = pos;
            }
        }
    }
}

// The prefill gate/up pass: grid (ceil(n_ff / 16), T * k_il), one work-group per (row block, slot). Column c of the
// launch is the c-th slot of the bucket: the experts' slot lists (q4k_moe_count / scan / fill, 4.7), in ascending
// expert order. The tile list describes the same lists cut into tiles of at most 64 columns, which a grouped GEMM
// launch of 4.3 consumes (q4a_mm::tiles, cols); the per-slot kernels walk the bucket directly.
template <int NT, uint32_t TYPE>
Q4_DEV void q4k_moe_up_slots(const q4_item & it, unsigned char * lds, const q4a_moe & a) {
    static_assert(NT % 64 == 0 && NT <= Q4_NT_MAX, "q4k_moe_up_slots: 64 to Q4_NT_MAX threads, a multiple of 64");
    (void) lds;
    const int col = it.by();
    if ((int64_t) col >= (int64_t) a.T * (int64_t) a.k_il) {
        return;
    }
    const int slot = a.bucket[col];
    if (slot < 0) {
        return;
    }
    const int t = slot / a.k0;
    const int j = slot - t * a.k0;
    if (t < 0 || t >= a.T || j < 0 || j >= a.k_il) {
        return;
    }
    const int e = a.sel[(int64_t) t * (int64_t) a.lsel + j];
    if (!q4m_expert_live(a.down, e, a.n_expert)) {
        return;
    }
    const float * x = a.cur + (int64_t) t * (int64_t) a.ldx;
    float * act_row = a.act + (int64_t) slot * (int64_t) a.lda;
    switch (q4_seg_len(a.n_embd)) {
        case 1: q4m_up_rows<NT, TYPE, 1>(it, a, e, x, act_row); break;
        case 2: q4m_up_rows<NT, TYPE, 2>(it, a, e, x, act_row); break;
        case 4: q4m_up_rows<NT, TYPE, 4>(it, a, e, x, act_row); break;
        case 8: q4m_up_rows<NT, TYPE, 8>(it, a, e, x, act_row); break;
        case 16: q4m_up_rows<NT, TYPE, 16>(it, a, e, x, act_row); break;
        default: q4m_up_rows<NT, TYPE, 32>(it, a, e, x, act_row); break;
    }
}

// The prefill down pass: grid (ceil(n_embd / 16), T * k_il), one work-group per (row block, slot); each slot's d row
// goes into the lane buffer, then q4k_moe_combine adds the slots up.
template <int NT, uint32_t TYPE, int L>
Q4_DEV void q4m_down_slot_rows(const q4_item & it, const q4a_moe & a, int e, int64_t slot) {
    const int       l   = q4_lane16(it);
    const int       r   = it.bx() * 16 + q4_group16(it);
    const bool      on  = r < a.n_embd;
    const uint8_t * bd  = q4d_expert(a.down, e);
    const uint8_t * row = on ? bd + (uint64_t) r * a.down.row_bytes : bd;
    const float     acc = q4m_row_chain<TYPE, L>(l, row, on ? a.n_ff : 0, a.act + slot * (int64_t) a.lda);
    const float     d   = q4_sum16(it, acc);
    if (on && l == 0) {
        a.lane[slot * (int64_t) a.ldlane + r] = d;
    }
}

template <int NT, uint32_t TYPE>
Q4_DEV void q4k_moe_down_slots(const q4_item & it, unsigned char * lds, const q4a_moe & a) {
    static_assert(NT % 64 == 0 && NT <= Q4_NT_MAX, "q4k_moe_down_slots: 64 to Q4_NT_MAX threads, a multiple of 64");
    (void) lds;
    const int col = it.by();
    if ((int64_t) col >= (int64_t) a.T * (int64_t) a.k_il) {
        return;
    }
    const int slot = a.bucket[col];
    if (slot < 0) {
        return;
    }
    const int t = slot / a.k0;
    const int j = slot - t * a.k0;
    if (t < 0 || t >= a.T || j < 0 || j >= a.k_il) {
        return;
    }
    const int e = a.sel[(int64_t) t * (int64_t) a.lsel + j];
    if (e < 0 || e >= a.n_expert || !q4m_expert_live(a.down, e)) {
        return;
    }
    switch (q4_seg_len(a.n_ff)) {
        case 1: q4m_down_slot_rows<NT, TYPE, 1>(it, a, e, (int64_t) slot); break;
        case 2: q4m_down_slot_rows<NT, TYPE, 2>(it, a, e, (int64_t) slot); break;
        case 4: q4m_down_slot_rows<NT, TYPE, 4>(it, a, e, (int64_t) slot); break;
        case 8: q4m_down_slot_rows<NT, TYPE, 8>(it, a, e, (int64_t) slot); break;
        case 16: q4m_down_slot_rows<NT, TYPE, 16>(it, a, e, (int64_t) slot); break;
        default: q4m_down_slot_rows<NT, TYPE, 32>(it, a, e, (int64_t) slot); break;
    }
}

// Direct slot-only deferred down pass: grid (ceil(n_embd / 16), k_il, T). Indexes (t, j) directly without requiring
// dispatch counts/tiles/bucket, skips masked or missing experts without clearing earlier banks, and uses wide 64-bit
// slot/stride arithmetic.
template <int NT, uint32_t TYPE>
Q4_DEV void q4k_moe_down_slots_direct(const q4_item & it, unsigned char * lds, const q4a_moe & a) {
    static_assert(NT % 64 == 0 && NT <= Q4_NT_MAX,
                  "q4k_moe_down_slots_direct: 64 to Q4_NT_MAX threads, a multiple of 64");
    (void) lds;
    const int j = it.by();
    const int t = it.bz();
    if (j >= a.k_il || t >= a.T) {
        return;
    }
    const int e = a.sel[(int64_t) t * (int64_t) a.lsel + j];
    if (e < 0 || e >= a.n_expert || !q4m_expert_live(a.down, e)) {
        return;
    }
    const int64_t slot = (int64_t) t * (int64_t) a.k0 + j;
    switch (q4_seg_len(a.n_ff)) {
        case 1: q4m_down_slot_rows<NT, TYPE, 1>(it, a, e, slot); break;
        case 2: q4m_down_slot_rows<NT, TYPE, 2>(it, a, e, slot); break;
        case 4: q4m_down_slot_rows<NT, TYPE, 4>(it, a, e, slot); break;
        case 8: q4m_down_slot_rows<NT, TYPE, 8>(it, a, e, slot); break;
        case 16: q4m_down_slot_rows<NT, TYPE, 16>(it, a, e, slot); break;
        default: q4m_down_slot_rows<NT, TYPE, 32>(it, a, e, slot); break;
    }
}

#if !defined(__METAL_VERSION__)  // the host side: the Metal compiler reads only the kernels above
// ----------------------------------------------------------------------------------------------------------------
// host side: the checks of every launch (before anything is queued), and the launchers

inline bool q4a_moe_weight_ok(const q4_wdesc & w) {
    if (w.type == q4::T_FITQ) {
        return w.fitq != nullptr && w.n_in > 0 && (w.n_in & 15) == 0 && w.n_out > 0 && (w.n_out & 15) == 0 &&
               (w.data != nullptr || w.experts != nullptr);
    }
    int qk = 0, bytes = 0;
    return q4d_block_of(w.type, qk, bytes) && w.n_in > 0 && w.n_in % qk == 0 && w.n_out > 0 &&
           w.row_bytes == (uint64_t) (w.n_in / qk) * (uint64_t) bytes && (w.data != nullptr || w.experts != nullptr);
}

inline void q4a_check_router(const q4a_router & a) {
    std::string why;
    if (a.T <= 0 || a.ne <= 0) {
        why = "T and ne must be positive";
    } else if (a.k0 <= 0 || a.k0 > a.ne) {
        why = "k0 must be in 1 .. ne";
    } else if (a.k_il < 0 || a.k_il > a.k0) {
        why = "k_il must be in 0 .. k0 (0: k0)";
    } else if (a.n_groups < 0 || (a.n_groups > 0 && (a.ne % a.n_groups != 0 || a.ne / a.n_groups < 2))) {
        why = "n_groups must divide ne into groups of at least two";
    } else if (a.n_groups > 1 && (a.n_group_used <= 0 || a.n_group_used > a.n_groups)) {
        why = "n_group_used must be in 1 .. n_groups";
    } else if (a.n_groups > 1 && a.n_group_used * (a.ne / a.n_groups) < a.k0) {
        // the kept groups must hold the k0 experts: otherwise the top-k rounds run out of unmasked entries and the
        // -inf ties repeat an excluded expert (the mask would be silently overridden)
        why = "the kept groups hold fewer than k0 experts (n_group_used * ne / n_groups < k0)";
    } else if (a.logits == nullptr || a.sg_logit == nullptr || a.sel == nullptr || a.wts == nullptr ||
               a.sg == nullptr) {
        why = "missing logits, the shared gate logit, sel, wts or sg";
    } else if (a.ld < a.ne) {
        why = "ld < ne";
    } else if ((size_t) q4a_router_lds(256, a.ne, a.k0, a.n_groups) > (size_t) Q4_LDS_MAX) {
        why = "ne needs more group-local memory than a launch may ask for";
    }
    if (!why.empty()) {
        throw q4::error("router: " + why + " (ne " + std::to_string(a.ne) + ", k0 " + std::to_string(a.k0) + ")");
    }
}

inline void q4a_check_moe(const q4a_moe & a, bool require_same_gu = true) {
    std::string why;
    const bool  merged = q4a_moe_merged(a);
    if (a.T <= 0 || a.n_ff <= 0 || a.n_embd <= 0 || a.n_expert <= 0) {
        why = "T, n_ff, n_embd and n_expert must be positive";
    } else if (a.k0 <= 0 || a.k0 > a.n_expert || a.k_il < 1 || a.k_il > a.k0) {
        why = "k0 must be in 1 .. n_expert and k_il in 1 .. k0";
    } else if (!q4a_moe_weight_ok(a.down)) {
        why = "the down weight is not a decodable matrix";
    } else if (merged && !q4a_moe_weight_ok(a.gate_up)) {
        why = "the merged gate/up weight is not a decodable matrix";
    } else if (!merged && (!q4a_moe_weight_ok(a.gate) || !q4a_moe_weight_ok(a.up))) {
        why = "the gate or up weight is not a decodable matrix";
    } else if (a.down.n_in != a.n_ff || a.down.n_out != a.n_embd) {
        why = "the down weight is not [n_ff][n_embd] per expert";
    } else if (merged ? (a.gate_up.n_in != a.n_embd || a.gate_up.n_out != 2 * a.n_ff)
                      : (a.gate.n_in != a.n_embd || a.gate.n_out != a.n_ff || a.up.n_in != a.n_embd ||
                         a.up.n_out != a.n_ff)) {
        why = merged ? "the merged gate/up weight is not [n_embd][2 * n_ff] per expert"
                     : "the gate and up weights are not [n_embd][n_ff] per expert";
    } else if (require_same_gu && !merged && a.up.type != a.gate.type) {
        why = "the separate gate and up expert tensors must share one weight type";
    } else if (a.T > 65535) {
        why = "T is above 65535 (a launch dimension)";
    } else if (a.cur == nullptr || a.sel == nullptr || a.wts == nullptr || a.act == nullptr || a.lane == nullptr ||
               a.sh == nullptr || a.out == nullptr) {
        why = "missing an activation buffer";
    } else if (a.ldx < a.n_embd || a.lda < a.n_ff || a.ldlane < a.n_embd || a.ldh < a.n_embd || a.ldo < a.n_embd) {
        why = "a stride is smaller than its row";
    } else if (a.lsel < a.k0 || a.lwt < a.k0) {
        why = "lsel or lwt is smaller than k0";
    } else {
        const uint64_t slots = (uint64_t) a.T * (uint64_t) a.k0;
        if (slots == 0u || (uint64_t) a.lda > (UINT64_MAX / sizeof(float)) / slots ||
            (uint64_t) a.ldlane > (UINT64_MAX / sizeof(float)) / slots) {
            why = "slot stride product overflows";
        }
    }
    if (!why.empty()) {
        throw q4::error("moe: " + why + " (T " + std::to_string(a.T) + ", n_embd " + std::to_string(a.n_embd) +
                        ", n_ff " + std::to_string(a.n_ff) + ", k0 " + std::to_string(a.k0) + ")");
    }
}

inline void q4a_check_moe_down_slots_direct(const q4a_moe & a) {
    std::string why;
    if (a.T <= 0 || a.T > 65535 || a.n_ff <= 0 || a.n_embd <= 0 || a.n_expert <= 0) {
        why = "T (1..65535), n_ff, n_embd and n_expert must be positive";
    } else if (a.k0 <= 0 || a.k0 > a.n_expert || a.k_il < 1 || a.k_il > a.k0) {
        why = "k0 must be in 1 .. n_expert and k_il in 1 .. k0";
    } else if (!q4a_moe_weight_ok(a.down) || a.down.n_in != a.n_ff || a.down.n_out != a.n_embd) {
        why = "the down weight is not a decodable [n_ff][n_embd] matrix";
    } else if (a.sel == nullptr || a.act == nullptr || a.lane == nullptr) {
        why = "missing sel, act or lane buffer";
    } else if (a.lda < a.n_ff || a.ldlane < a.n_embd || a.lsel < a.k0) {
        why = "a stride is smaller than its row";
    } else {
        const uint64_t slots = (uint64_t) a.T * (uint64_t) a.k0;
        if (slots == 0u || (uint64_t) a.ldlane > (UINT64_MAX / sizeof(float)) / slots ||
            (uint64_t) a.lda > (UINT64_MAX / sizeof(float)) / slots) {
            why = "slot stride product overflows";
        }
    }
    if (!why.empty()) {
        throw q4::error("moe down_slots_direct: " + why + " (T " + std::to_string(a.T) + ", n_embd " +
                        std::to_string(a.n_embd) + ", n_ff " + std::to_string(a.n_ff) + ", k0 " +
                        std::to_string(a.k0) + ")");
    }
}

inline void q4a_check_moe_dispatch(const q4a_moe & a, bool require_same_gu = true) {
    q4a_check_moe(a, require_same_gu);
    if (a.counts == nullptr || a.tiles == nullptr || a.bucket == nullptr) {
        throw q4::error("moe dispatch: counts, tiles and bucket are required");
    }
    if (a.n_tiles < q4a_moe_tile_cap(a.T, a.k_il, a.n_expert)) {
        throw q4::error("moe dispatch: n_tiles is below ceil(T * k_il / 64) + n_expert (" +
                        std::to_string(q4a_moe_tile_cap(a.T, a.k_il, a.n_expert)) + ")");
    }
    if ((int64_t) a.T * (int64_t) a.k_il > 65535) {  // the slot kernels' grid y (a step of n_ubatch inputs: split the step)
        throw q4::error("moe dispatch: T * k_il is above 65535 (" + std::to_string((int64_t) a.T * (int64_t) a.k_il) + ")");
    }
    if ((int64_t) a.T * (int64_t) a.k0 > (int64_t) INT32_MAX) {
        throw q4::error("moe dispatch: T * k0 exceeds signed 32-bit bucket range");
    }
}

// the launchers (gpu/q4g_moe.cu for CUDA, HIP and the emulation; sycl/q4s_moe.cpp for SYCL)
#if defined(Q4_GPU_SYCL)
void q4s_router(sycl::queue & q, const q4a_router & a);
void q4s_moe_up(sycl::queue & q, const q4a_moe & a);
void q4s_moe_down(sycl::queue & q, const q4a_moe & a);
void q4s_moe_count(sycl::queue & q, const q4a_moe & a);
void q4s_moe_scan(sycl::queue & q, const q4a_moe & a);
void q4s_moe_fill(sycl::queue & q, const q4a_moe & a);
void q4s_moe_up_slots(sycl::queue & q, const q4a_moe & a);
void q4s_moe_down_slots(sycl::queue & q, const q4a_moe & a);
void q4s_moe_down_slots_direct(sycl::queue & q, const q4a_moe & a);
void q4s_moe_combine(sycl::queue & q, const q4a_moe & a);
void q4s_moe_check(sycl::queue & q);         // every instance (the backend's context creation, rule R4)
void q4s_moe_check_sample(sycl::queue & q);  // one instance of each family (a kernel test on a JIT device)
#else
void q4g_router(q4g_stream_t s, const q4a_router & a);
void q4g_moe_up(q4g_stream_t s, const q4a_moe & a);
void q4g_moe_down(q4g_stream_t s, const q4a_moe & a);
void q4g_moe_count(q4g_stream_t s, const q4a_moe & a);
void q4g_moe_scan(q4g_stream_t s, const q4a_moe & a);
void q4g_moe_fill(q4g_stream_t s, const q4a_moe & a);
void q4g_moe_up_slots(q4g_stream_t s, const q4a_moe & a);
void q4g_moe_down_slots(q4g_stream_t s, const q4a_moe & a);
void q4g_moe_combine(q4g_stream_t s, const q4a_moe & a);
void q4g_moe_check();
#endif
#endif  // !__METAL_VERSION__
