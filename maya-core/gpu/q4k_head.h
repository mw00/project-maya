// Project Maya - Maya-Core
//
// gpu/q4k_head.h - the kernel bodies of the output head's hand-off and the MTP block (docs/maya-core/GPU_DESIGN.md
// 4.11 and 6.4; row G11 of section 8), the checks of their launches, and their group-local sizes:
//
//   q4k_embed<NT, TYPE>       (it, lds, a)  the step's token rows of the embedding table, decoded in registers from
//                                           the GGUF blocks (the decoders of 4.1), each copied into the hc streams of
//                                           the residual; or the rows the record carries (a table kept on the host)
//   q4k_mtp_in<NT>            (it, lds, a)  the MTP block's input: the RMS norm of the hidden rows per stream, gated
//                                           by hnorm[s], the RMS norm of the embedding rows, gated by enorm, and the
//                                           two concatenated per stream into eh_proj's rows (the projection itself is
//                                           G3's mm over the T*hc rows)
//   q4k_draft_pick<NT = 512>  (it, lds, a)  one work-group: the top-k of one logits row by (logit descending, id
//                                           ascending), the top id, its probability among the top k, and the loop's
//                                           stop flag when that probability is below p_min (the flag holds the
//                                           stopping iteration's index + 1, so one copy back gives tokens and count)
//
// Launch shapes (rule R4: exactly NT threads per work-group):
//   embed       grid (T_cap, 1, 1), NT = 64, no group-local memory. Work-group t is input t; one past the live T it
//               returns. Thread i decodes the segments i, i + NT, ... of q4_seg_len(n_embd) values.
//   mtp_in      grid (T_cap * hc, 1, 1), NT = 128, Q4_RED_FLOATS(NT) floats. Work-group g is token g / hc, stream
//               g % hc.
//   draft_pick  grid (1, 1, 1), NT = 512, (NT / 16) * Q4A_DRAFT_K entries of q4a_top (2560 bytes at NT = 512).
//
// The norms' reduction order is the canonical one of 5.3 extended to NT threads: thread t runs one q4x_fma chain
// over the segments t, t + NT, t + 2 NT, ... of q4_seg_len(n) values in increasing element order, then
// q4_block_sum16<NT>. At NT = 16 that is q4_dot16 (a sum of squares is a dot with itself); q4c_head.h has the same
// arithmetic on the CPU, and the tests compare bit for bit (class B). The means, the reciprocal square roots and the
// gate products are the reference's steps in the reference's order (q4_ref.cpp rms_norm_row, mtp_ubatch): divide by
// n, add eps, one square root and one divide, then x * scale, then * gate, each rounding separately (rule R8: no
// contraction). The reference sums the norm in double, which the canonical path never does (5.4), so those rows are
// compared against its dumps by class U (4 ulps), not bit for bit.
//
// The draft pick follows llama.cpp's draft-mtp (common/speculative.cpp:1999-2001, :2337-2345, :2358) as the
// reference's mtp_draft repeats it: k = min(a.k, n_vocab) logits in rank order, p_top = 1 / the sum of
// q4x_expf(l_j - l_0) over that rank order in float, the top id when p_top >= p_min, and the stop flag when it is
// below. The order is total (the id breaks a tie), so several threads' lists merge into one answer without a rule
// about arrival; a NaN logit ranks after every number. The lists are per-thread in registers, then per 16-group with
// sub-group shuffles (every lane ends with the same bits), then across the work-group's groups in group-local memory
// (a fixed tree over NT / 16 lists, so NT is part of the kernel's specification, rule R1, and NT / 16 must be a
// power of two: NT = 512 in the launchers).
//
// Specification: llama.cpp PR #33626 (commit c1ba741d), MIT - src/models/qwen4exp.cpp (:478-505, :565-587, :590-679)
// and common/speculative.cpp (the drafter). The code here is written for this engine.

#pragma once

#include "q4_gpu.h"
#include "q4k_decode.h"  // q4d<TYPE>::run, q4d_block_of, q4d_expert: the embedding rows are weight rows too

#include "q4a_head.h"

#include <cstddef>
#include <cstdint>
#include <string>

// ----------------------------------------------------------------------------------------------------------------
// the canonical sum of squares of a row, over NT threads (5.3 as extended above)

template <int NT>
Q4_DEV float q4k_sumsq(const q4_item & it, const float * x, int n, float * red) {
    static_assert(NT % 64 == 0 && NT <= Q4_NT_MAX, "q4k_sumsq: 64 to Q4_NT_MAX threads, a multiple of 64");
    const int lr  = q4_seg_len(n);
    float     acc = 0.0f;
    for (int s = it.tid(); s * lr < n; s += NT) {
        const int e1 = s * lr + lr < n ? s * lr + lr : n;
        for (int e = s * lr; e < e1; ++e) {
            acc = q4x_fma(x[e], x[e], acc);
        }
    }
    return q4_block_sum16<NT>(it, acc, red);
}

// the reference's scale for a row whose sum of squares is `ss`: 1 / sqrt(ss / n + eps)
Q4_DEV float q4k_norm_scale(float ss, int n, float eps) {
    const float mean = ss / (float) n;
    return 1.0f / q4_sqrtf(mean + eps);
}

// ----------------------------------------------------------------------------------------------------------------
// embed: one output value into the rows the kernel writes

Q4_DEV void q4k_embed_put(const q4a_head & a, int t, int i, float v) {
    if (a.rows != nullptr) {
        a.rows[(int64_t) t * a.n_embd + i] = v;
    }
    if (a.res != nullptr) {
        float * p = a.res + ((int64_t) t * a.hc) * a.n_embd + i;
        for (int s = 0; s < a.hc; ++s) {
            p[(int64_t) s * a.n_embd] = v;
        }
    }
}

// token t's row decoded at segment length L (the tail of an element-type row one value at a time)
template <int NT, uint32_t TYPE, int L>
Q4_DEV void q4k_embed_row(const q4_item & it, const uint8_t * row, const q4a_head & a, int t) {
    using D        = q4d<TYPE>;
    const int n    = a.n_embd;
    const int nseg = (n + L - 1) / L;
    for (int s = it.tid(); s < nseg; s += NT) {
        const int e0 = s * L;
        if (e0 + L <= n) {
            float v[L];
            D::template run<L>(row + (uint64_t) (e0 / D::QK) * D::BYTES, e0 % D::QK, v);
            Q4_UNROLL
            for (int j = 0; j < L; ++j) {
                q4k_embed_put(a, t, e0 + j, v[j]);
            }
        } else {
            for (int e = e0; e < n; ++e) {
                float v1[1];
                D::template run<1>(row + (uint64_t) (e / D::QK) * D::BYTES, e % D::QK, v1);
                q4k_embed_put(a, t, e, v1[0]);
            }
        }
    }
}

template <int NT, uint32_t TYPE>
Q4_DEV void q4k_embed(const q4_item & it, unsigned char * lds, const q4a_head & a) {
    static_assert(NT % 64 == 0 && NT <= Q4_NT_MAX, "q4k_embed: 64 to Q4_NT_MAX threads, a multiple of 64");
    (void) lds;
    const q4_step * st = a.seq.step;
    const int       t  = it.bx();
    if (t >= st->T) {
        return;  // the whole work-group: one past the live inputs
    }
    if ((st->flags & (q4_step_embd | q4_step_tok_rows)) != 0) {
        const float * src = q4a_embd(a.seq) + (int64_t) t * a.n_embd;
        for (int i = it.tid(); i < a.n_embd; i += NT) {
            q4k_embed_put(a, t, i, src[i]);
        }
        return;
    }
    if (a.embd.data == nullptr) {
        return;  // no table on the device and no rows in the record: nothing to embed from
    }
    const int32_t tok = q4a_tok(a.seq)[t];
    if (tok < 0 || tok >= a.embd.n_out) {
        return;  // out of the table (the record's builder refuses such a token)
    }
    const uint8_t * row = a.embd.data + (uint64_t) tok * a.embd.row_bytes;
    switch (a.seg > 0 ? (int) a.seg : q4_seg_len(a.n_embd)) {
        case 1: q4k_embed_row<NT, TYPE, 1>(it, row, a, t); break;
        case 2: q4k_embed_row<NT, TYPE, 2>(it, row, a, t); break;
        case 4: q4k_embed_row<NT, TYPE, 4>(it, row, a, t); break;
        case 8: q4k_embed_row<NT, TYPE, 8>(it, row, a, t); break;
        case 16: q4k_embed_row<NT, TYPE, 16>(it, row, a, t); break;
        default: q4k_embed_row<NT, TYPE, 32>(it, row, a, t); break;
    }
}

// Direct decode of host-gathered raw quantised token rows [T][row_bytes] into hc residual streams [T][hc][n_embd].
// Bit-identical to CPU dequantize_row + q4fb_embed, while cutting host CPU work and PCIe H2D traffic by 2-7x.
template <int NT, uint32_t TYPE>
Q4_DEV void q4k_embed_raw(const q4_item & it, const uint8_t * raw, uint64_t row_bytes, int32_t T, int32_t n_embd,
                          int32_t hc, float * res) {
    using D         = q4d<TYPE>;
    const int32_t t = it.bx();
    if (t >= T) {
        return;
    }
    const uint8_t * row  = raw + (uint64_t) t * row_bytes;
    float *         dst0 = res + (int64_t) t * hc * n_embd;
    const int32_t   nseg = (n_embd + 3) >> 2;
    for (int32_t sg = it.tid(); sg < nseg; sg += NT) {
        const int32_t e0 = sg << 2;
        if (e0 + 4 <= n_embd) {
            float v[4];
            if constexpr (D::QK >= 4) {
                D::template run<4>(row + (uint64_t) (e0 / D::QK) * D::BYTES, e0 % D::QK, v);
            } else {
                Q4_UNROLL for (int32_t j = 0; j < 4; ++j) {
                    const int32_t ej = e0 + j;
                    float         vj[1];
                    D::template run<1>(row + (uint64_t) (ej / D::QK) * D::BYTES, ej % D::QK, vj);
                    v[j] = vj[0];
                }
            }
            for (int32_t s = 0; s < hc; ++s) {
                float * p = dst0 + (int64_t) s * n_embd + e0;
                p[0] = v[0];
                p[1] = v[1];
                p[2] = v[2];
                p[3] = v[3];
            }
        } else {
            for (int32_t e = e0; e < n_embd; ++e) {
                float v1[1];
                D::template run<1>(row + (uint64_t) (e / D::QK) * D::BYTES, e % D::QK, v1);
                for (int32_t s = 0; s < hc; ++s) {
                    dst0[(int64_t) s * n_embd + e] = v1[0];
                }
            }
        }
    }
}

// ----------------------------------------------------------------------------------------------------------------
// mtp_in: the MTP block's input rows (4.11)

template <int NT>
Q4_DEV void q4k_mtp_in(const q4_item & it, unsigned char * lds, const q4a_head & a) {
    static_assert(NT % 64 == 0 && NT <= Q4_NT_MAX, "q4k_mtp_in: 64 to Q4_NT_MAX threads, a multiple of 64");
    float *   red = q4_lds_take<float>(lds, Q4_RED_FLOATS(NT));
    const int T   = a.seq.step->T;
    const int g   = it.bx();
    if (g >= T * a.hc) {
        return;  // the whole work-group: one past the live inputs
    }
    const int     t = g / a.hc;
    const int     s = g % a.hc;
    const int     E = a.n_embd;
    const float * e = a.e + (int64_t) t * E;
    const float * h = a.h + ((int64_t) t * a.hc + s) * E;
    const float   se = q4k_sumsq<NT>(it, e, E, red);
    const float   sh = q4k_sumsq<NT>(it, h, E, red);
    const float   ce = q4k_norm_scale(se, E, a.eps);
    const float   ch = q4k_norm_scale(sh, E, a.eps);
    float *       cat = a.cat + ((int64_t) t * a.hc + s) * 2 * E;
    for (int i = it.tid(); i < E; i += NT) {
        const float en = (e[i] * ce) * a.enorm[i];
        const float hn = (h[i] * ch) * a.hnorm[(int64_t) s * E + i];
        cat[i]     = en;
        cat[E + i] = hn;
        if (a.hn != nullptr) {
            a.hn[((int64_t) t * a.hc + s) * E + i] = hn;
        }
    }
}

// ----------------------------------------------------------------------------------------------------------------
// draft_pick: the top-k of one logits row, the drafted id and the stop flag (4.11)

// true when (av, ai) comes before (bv, bi): logit descending, id ascending, an empty slot (id -1) last, a NaN after
// every number
Q4_DEV bool q4k_top_before(float av, int32_t ai, float bv, int32_t bi) {
    if (ai < 0) {
        return false;
    }
    if (bi < 0) {
        return true;
    }
    const bool an = av != av, bn = bv != bv;
    if (an || bn) {
        return an != bn ? bn : ai < bi;  // a number before a NaN; two NaNs by id
    }
    return av > bv || (av == bv && ai < bi);
}

// insert (av, ai) into the sorted list v[0..k) / id[0..k) when it belongs there (k <= Q4A_DRAFT_K)
Q4_DEV void q4k_top_insert(float * v, int32_t * id, int k, float av, int32_t ai) {
    if (!q4k_top_before(av, ai, v[k - 1], id[k - 1])) {
        return;
    }
    int p = 0;
    while (p + 1 < k && !q4k_top_before(av, ai, v[p], id[p])) {
        ++p;  // the list's last entry is worse than (av, ai), so the loop stops at or before k - 1
    }
    for (int j = k - 1; j > p; --j) {
        v[j]  = v[j - 1];
        id[j] = id[j - 1];
    }
    v[p]  = av;
    id[p] = ai;
}

// dst = the top k of dst and src (two lists in the same order)
Q4_DEV void q4k_top_merge(q4a_top * dst, const q4a_top * src, int k) {
    q4a_top out[Q4A_DRAFT_K];
    int     ia = 0, ib = 0;
    for (int j = 0; j < k; ++j) {
        const bool take_src = ib >= k ? false
                              : ia >= k ? true
                                        : q4k_top_before(src[ib].v, src[ib].id, dst[ia].v, dst[ia].id);
        if (take_src) {
            out[j] = src[ib];
            ++ib;
        } else {
            out[j] = dst[ia];
            ++ia;
        }
    }
    for (int j = 0; j < k; ++j) {
        dst[j] = out[j];
    }
}

template <int NT>
Q4_DEV void q4k_draft_pick(const q4_item & it, unsigned char * lds, const q4a_head & a) {
    static_assert(NT % 64 == 0 && NT <= Q4_NT_MAX, "q4k_draft_pick: 64 to Q4_NT_MAX threads, a multiple of 64");
    // the merge below is a fixed tree over NT / 16 lists, so their number must be a power of two (NT = 512 in the
    // launchers); a ragged count would leave lists unmerged and silently answer from a subset of the row
    static_assert(((NT / 16) & (NT / 16 - 1)) == 0, "q4k_draft_pick: NT / 16 lists, a power of two");
    if (a.stop == nullptr || *a.stop != 0) {
        return;  // an iteration after a stop: the whole work-group, before any barrier
    }
    if (a.i < 0 || a.i >= a.n_max || a.logits == nullptr) {
        return;
    }
    const int k = a.k;
    if (k < 1 || k > Q4A_DRAFT_K) {
        return;
    }
    const int n   = a.n_vocab;
    const int cnt = k < n ? k : n;
    if (cnt < 1) {
        return;
    }

    // the thread's own top-k over the ids i, i + NT, ... (its list is a subset of the row's: the merge below never
    // needs an entry a thread dropped)
    float   ov[Q4A_DRAFT_K], mv[Q4A_DRAFT_K];
    int32_t oi[Q4A_DRAFT_K], mi[Q4A_DRAFT_K];
    for (int j = 0; j < k; ++j) {
        ov[j] = q4_neg_inf();
        oi[j] = -1;
    }
    for (int i = it.tid(); i < n; i += NT) {
        q4k_top_insert(ov, oi, k, a.logits[i], i);
    }

    // the 16-group's list: every lane merges the group's lists in its own order and ends with the group's top k (the
    // top k of a set does not depend on the order the lists were merged in, and the order is total)
    for (int j = 0; j < k; ++j) {
        mv[j] = ov[j];
        mi[j] = oi[j];
    }
    const int lb = q4_lane(it) & ~15;  // the lane of the group's first lane within its sub-group
    for (int d = 1; d <= 15; ++d) {
        const int src = lb + ((q4_lane16(it) + d) & 15);
        for (int r = 0; r < k; ++r) {
            const float v  = q4_shfl(it, ov[r], src);
            const int   id = q4_shfl(it, oi[r], src);
            q4k_top_insert(mv, mi, k, v, id);
        }
    }

    // the work-group's lists, one per 16-group, merged by a fixed tree (rule R1: only NT decides the tree)
    constexpr int NG = NT / 16;
    q4a_top * tab    = q4_lds_take<q4a_top>(lds, (size_t) NG * Q4A_DRAFT_K);
    if (q4_lane16(it) == 0) {
        q4a_top * g = tab + (size_t) q4_group16(it) * Q4A_DRAFT_K;
        for (int j = 0; j < k; ++j) {
            g[j].v  = mv[j];
            g[j].id = mi[j];
        }
    }
    q4_sync(it);
    for (int step = 1; step < NG; step <<= 1) {
        const int nmerge = NG / (2 * step);
        for (int m = it.tid(); m < nmerge; m += NT) {
            q4a_top *       dst = tab + (size_t) (m * 2 * step) * Q4A_DRAFT_K;
            const q4a_top * src = dst + (size_t) step * Q4A_DRAFT_K;
            q4k_top_merge(dst, src, k);
        }
        q4_sync(it);
    }

    if (it.tid() == 0) {
        const float mx  = tab[0].v;
        float       sum = 0.0f;
        for (int j = 0; j < cnt; ++j) {
            sum += q4x_expf(tab[j].v - mx);  // the rank order, as the reference sums it
        }
        const float p = 1.0f / sum;
        if (p < a.p_min) {
            *a.stop = a.i + 1;  // stopped here: the host reads the count from it (count = stop - 1)
        } else {
            a.tokens[a.i] = tab[0].id;
            a.p_top[a.i]  = p;
        }
    }
}

// Divergence-free block-wide argmax under q4k_top_before (v desc, id asc), portable across wave16/32/64.
// tab holds NT / 16 entries. Synchronize before reusing it, or alternate buffers like draft_pick.
template <int NT>
Q4_DEV q4a_top q4k_block_max(const q4_item & it, q4a_top * tab, float tv, int32_t ti) {
#if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    constexpr int NW   = NT / 32;
    const int     wid  = it.tid() >> 5;
    const int     lane = it.tid() & 31;
    auto key_of = [](float v, int32_t id) -> uint32_t {
        if (id < 0) {
            return 0u;
        }
        if (v != v) {
            return 1u;
        }
        const uint32_t u = q4_as_u32(v == 0.0f ? 0.0f : v);
        return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
    };
    auto warp_argmax = [&](float v, int32_t id) -> q4a_top {
        const uint32_t k    = key_of(v, id);
        uint32_t       wmax = k;
        asm("redux.sync.max.u32 %0, %1, 0xffffffff;" : "=r"(wmax) : "r"(k));
        const uint32_t m        = (uint32_t) q4_ballot(it, k == wmax);
        int            win_lane = __ffs((int) m) - 1;
        if (__popc(m) > 1 && wmax != 0u) {
            const uint32_t cid    = (k == wmax && id >= 0) ? (uint32_t) id : 0xffffffffu;
            uint32_t       min_id = cid;
            asm("redux.sync.min.u32 %0, %1, 0xffffffff;" : "=r"(min_id) : "r"(cid));
            const uint32_t m2 = (uint32_t) q4_ballot(it, cid == min_id);
            win_lane          = __ffs((int) m2) - 1;
        }
        return q4a_top{q4_shfl(it, v, win_lane), q4_shfl(it, id, win_lane)};
    };
    const q4a_top wbest = warp_argmax(tv, ti);
    if (lane == 0) {
        tab[wid] = wbest;
    }
    q4_sync(it);
    const float   bv = (lane < NW) ? tab[lane].v : 0.0f;
    const int32_t bi = (lane < NW) ? tab[lane].id : -1;
    return warp_argmax(bv, bi);
#else
    constexpr int NG  = NT / 16;
    const int     lb  = q4_lane(it) & ~15;
    const int     l16 = q4_lane16(it);
    const int     g16 = q4_group16(it);
    Q4_UNROLL
    for (int d = 8; d >= 1; d >>= 1) {
        const int   src = lb + (l16 ^ d);
        const float ov  = q4_shfl(it, tv, src);
        const int   oi  = q4_shfl(it, ti, src);
        if (q4k_top_before(ov, oi, tv, ti)) {
            tv = ov;
            ti = oi;
        }
    }
    if (l16 == 0) {
        tab[g16].v  = tv;
        tab[g16].id = ti;
    }
    q4_sync(it);
    float   bv = tab[l16].v;
    int32_t bi = tab[l16].id;
    for (int g = l16 + 16; g < NG; g += 16) {
        const float   gv = tab[g].v;
        const int32_t gi = tab[g].id;
        if (q4k_top_before(gv, gi, bv, bi)) {
            bv = gv;
            bi = gi;
        }
    }
    Q4_UNROLL
    for (int d = 8; d >= 1; d >>= 1) {
        const int   src = lb + (l16 ^ d);
        const float ov  = q4_shfl(it, bv, src);
        const int   oi  = q4_shfl(it, bi, src);
        if (q4k_top_before(ov, oi, bv, bi)) {
            bv = ov;
            bi = oi;
        }
    }
    return q4a_top{bv, bi};
#endif
}

// Two-stage parallel draft_pick: stage 1 runs NB work-groups of NT threads over the logits row and extracts each
// work-group's sorted top-k via k iterative block-argmax passes (zero local-memory stack frame); stage 2 runs one
// work-group to extract the global top-k from the NB * k candidates and write stop / tokens / p_top.
// Bit-for-bit identical to q4k_draft_pick under the strict total order q4k_top_before (v desc, id asc).
template <int NT>
Q4_DEV void q4k_draft_pick_p1(const q4_item & it, unsigned char * lds, const q4a_head & a) {
    static_assert(NT % 64 == 0 && NT <= Q4_NT_MAX, "q4k_draft_pick_p1: 64 to Q4_NT_MAX threads, a multiple of 64");
    static_assert(NT / 16 >= 16, "q4k_draft_pick_p1: at least 16 groups of 16 (NT >= 256)");
    if (a.stop == nullptr || *a.stop != 0) {
        return;
    }
    if (a.i < 0 || a.i >= a.n_max || a.logits == nullptr || a.scratch == nullptr) {
        return;
    }
    const int k = a.k;
    if (k < 1 || k > Q4A_DRAFT_K) {
        return;
    }
    const int n = a.n_vocab;
    if (n < 1) {
        return;
    }

    constexpr int NG     = NT / 16;
    q4a_top *     tab    = q4_lds_take<q4a_top>(lds, (size_t) (2 * NG + Q4A_DRAFT_K));
    const int     stride = it.nbx() * NT;
    const int     base   = it.bx() * NT + it.tid();

    if (n <= 8 * stride) {
        int32_t i0 = base < n ? base : -1;
        int32_t i1 = base + 1 * stride < n ? base + 1 * stride : -1;
        int32_t i2 = base + 2 * stride < n ? base + 2 * stride : -1;
        int32_t i3 = base + 3 * stride < n ? base + 3 * stride : -1;
        int32_t i4 = base + 4 * stride < n ? base + 4 * stride : -1;
        int32_t i5 = base + 5 * stride < n ? base + 5 * stride : -1;
        int32_t i6 = base + 6 * stride < n ? base + 6 * stride : -1;
        int32_t i7 = base + 7 * stride < n ? base + 7 * stride : -1;
        const float v0 = i0 >= 0 ? a.logits[i0] : 0.0f;
        const float v1 = i1 >= 0 ? a.logits[i1] : 0.0f;
        const float v2 = i2 >= 0 ? a.logits[i2] : 0.0f;
        const float v3 = i3 >= 0 ? a.logits[i3] : 0.0f;
        const float v4 = i4 >= 0 ? a.logits[i4] : 0.0f;
        const float v5 = i5 >= 0 ? a.logits[i5] : 0.0f;
        const float v6 = i6 >= 0 ? a.logits[i6] : 0.0f;
        const float v7 = i7 >= 0 ? a.logits[i7] : 0.0f;

        for (int r = 0; r < k; ++r) {
            float   tv = v0;
            int32_t ti = i0;
            if (q4k_top_before(v1, i1, tv, ti)) { tv = v1; ti = i1; }
            if (q4k_top_before(v2, i2, tv, ti)) { tv = v2; ti = i2; }
            if (q4k_top_before(v3, i3, tv, ti)) { tv = v3; ti = i3; }
            if (q4k_top_before(v4, i4, tv, ti)) { tv = v4; ti = i4; }
            if (q4k_top_before(v5, i5, tv, ti)) { tv = v5; ti = i5; }
            if (q4k_top_before(v6, i6, tv, ti)) { tv = v6; ti = i6; }
            if (q4k_top_before(v7, i7, tv, ti)) { tv = v7; ti = i7; }
            const q4a_top best = q4k_block_max<NT>(it, tab + (r & 1) * NG, tv, ti);
            if (it.tid() == 0) {
                a.scratch[(size_t) it.bx() * Q4A_DRAFT_K + r] = best;
            }
            if (best.id >= 0) {
                if (i0 == best.id) i0 = -1;
                if (i1 == best.id) i1 = -1;
                if (i2 == best.id) i2 = -1;
                if (i3 == best.id) i3 = -1;
                if (i4 == best.id) i4 = -1;
                if (i5 == best.id) i5 = -1;
                if (i6 == best.id) i6 = -1;
                if (i7 == best.id) i7 = -1;
            }
        }
        return;
    }

    for (int r = 0; r < k; ++r) {
        float   tv = q4_neg_inf();
        int32_t ti = -1;
        for (int i = base; i < n; i += stride) {
            bool skip = false;
            for (int p = 0; p < r; ++p) {
                if (tab[2 * NG + p].id == i) {
                    skip = true;
                    break;
                }
            }
            if (!skip) {
                const float v = a.logits[i];
                if (q4k_top_before(v, i, tv, ti)) {
                    tv = v;
                    ti = i;
                }
            }
        }
        const q4a_top best = q4k_block_max<NT>(it, tab + (r & 1) * NG, tv, ti);
        if (it.tid() == 0) {
            tab[2 * NG + r]                               = best;
            a.scratch[(size_t) it.bx() * Q4A_DRAFT_K + r] = best;
        }
        q4_sync(it);
    }
}

template <int NT, int NB>
Q4_DEV void q4k_draft_pick_p2(const q4_item & it, unsigned char * lds, const q4a_head & a) {
    static_assert((NB & (NB - 1)) == 0 && NB >= 2, "q4k_draft_pick_p2: NB must be a power of two >= 2");
    static_assert(NT >= 256 && NT % 64 == 0 && NT <= Q4_NT_MAX, "q4k_draft_pick_p2: NT >= 256, multiple of 64");
    static_assert(NB * Q4A_DRAFT_K <= 4 * NT, "q4k_draft_pick_p2: at most 4 candidates per thread");
    if (a.stop == nullptr || *a.stop != 0) {
        return;
    }
    if (a.i < 0 || a.i >= a.n_max || a.logits == nullptr || a.scratch == nullptr) {
        return;
    }
    const int k = a.k;
    if (k < 1 || k > Q4A_DRAFT_K) {
        return;
    }
    const int n   = a.n_vocab;
    const int cnt = k < n ? k : n;
    if (cnt < 1) {
        return;
    }

    constexpr int NG  = NT / 16;
    q4a_top *     tab = q4_lds_take<q4a_top>(lds, (size_t) (2 * NG + Q4A_DRAFT_K));
    const int     tot = NB * k;
    const int     tid = it.tid();

    float   v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
    int32_t i0 = -1, i1 = -1, i2 = -1, i3 = -1;
    if (tid + 0 * NT < tot) {
        const int idx = tid + 0 * NT; const int b = idx / k;
        const q4a_top t = a.scratch[(size_t) b * Q4A_DRAFT_K + (idx - b * k)];
        v0 = t.v; i0 = t.id;
    }
    if (tid + 1 * NT < tot) {
        const int idx = tid + 1 * NT; const int b = idx / k;
        const q4a_top t = a.scratch[(size_t) b * Q4A_DRAFT_K + (idx - b * k)];
        v1 = t.v; i1 = t.id;
    }
    if (tid + 2 * NT < tot) {
        const int idx = tid + 2 * NT; const int b = idx / k;
        const q4a_top t = a.scratch[(size_t) b * Q4A_DRAFT_K + (idx - b * k)];
        v2 = t.v; i2 = t.id;
    }
    if (tid + 3 * NT < tot) {
        const int idx = tid + 3 * NT; const int b = idx / k;
        const q4a_top t = a.scratch[(size_t) b * Q4A_DRAFT_K + (idx - b * k)];
        v3 = t.v; i3 = t.id;
    }

    for (int r = 0; r < k; ++r) {
        float   tv = v0;
        int32_t ti = i0;
        if (q4k_top_before(v1, i1, tv, ti)) { tv = v1; ti = i1; }
        if (q4k_top_before(v2, i2, tv, ti)) { tv = v2; ti = i2; }
        if (q4k_top_before(v3, i3, tv, ti)) { tv = v3; ti = i3; }
        const q4a_top best = q4k_block_max<NT>(it, tab + (r & 1) * NG, tv, ti);
        if (tid == 0) {
            tab[2 * NG + r] = best;
        }
        if (best.id >= 0) {
            if (i0 == best.id) i0 = -1;
            if (i1 == best.id) i1 = -1;
            if (i2 == best.id) i2 = -1;
            if (i3 == best.id) i3 = -1;
        }
    }

    if (tid == 0) {
        const float mx  = tab[2 * NG].v;
        float       sum = 0.0f;
        for (int j = 0; j < cnt; ++j) {
            sum += q4x_expf(tab[2 * NG + j].v - mx);
        }
        const float p = 1.0f / sum;
        if (p < a.p_min) {
            *a.stop = a.i + 1;
        } else {
            a.tokens[a.i] = tab[2 * NG].id;
            a.p_top[a.i]  = p;
        }
    }
}

// ----------------------------------------------------------------------------------------------------------------
// row_top: the top k of each of n logits rows by (logit descending, id ascending), and whether the row holds a value
// that is not finite, so the verify step copies k entries a row back to the host instead of n_vocab floats.
//
// Stage 1 (q4k_row_top_p1): grid (NB, n_rows); work-group (b, r) writes the sorted top k of its share of row r to
// scratch[(r * NB + b) * (Q4A_ROW_K + 1) + j], j < k, and at j = Q4A_ROW_K {1, 0} when its share holds a NaN or an
// infinity, else {0, 0}. Stage 2 (q4k_row_top_p2): grid (n_rows); work-group r merges the NB lists into
// out[r * (Q4A_ROW_K + 1) + j], j < k, and at j = Q4A_ROW_K {1 or 0, k} for the whole row. The same order as
// draft_pick (q4k_top_before), so the lists are the ones a sort of the row would give.

Q4_DEV bool q4k_not_finite(float v) { return (q4_as_u32(v) & 0x7f800000u) == 0x7f800000u; }

template <int NT>
Q4_DEV void q4k_row_top_p1(const q4_item & it, unsigned char * lds, const float * logits, int32_t n_vocab, int32_t k,
                           q4a_top * scratch) {
    static_assert(NT % 64 == 0 && NT <= Q4_NT_MAX, "q4k_row_top_p1: 64 to Q4_NT_MAX threads, a multiple of 64");
    static_assert(NT / 16 >= 16, "q4k_row_top_p1: at least 16 groups of 16 (NT >= 256)");
    if (k < 1 || k > Q4A_ROW_K || n_vocab < 1) {
        return;
    }
    constexpr int NG     = NT / 16;
    q4a_top *     tab    = q4_lds_take<q4a_top>(lds, (size_t) (NG + 1 + Q4A_ROW_K));
    const int     n      = n_vocab;
    const float * L      = logits + (size_t) it.by() * (size_t) n;
    q4a_top *     out    = scratch + ((size_t) it.by() * (size_t) it.nbx() + (size_t) it.bx()) * (Q4A_ROW_K + 1);
    const int     stride = it.nbx() * NT;
    const int     base   = it.bx() * NT + it.tid();
    bool          bad    = false;

    if (n <= 8 * stride) {
        int32_t     i0 = base < n ? base : -1;
        int32_t     i1 = base + 1 * stride < n ? base + 1 * stride : -1;
        int32_t     i2 = base + 2 * stride < n ? base + 2 * stride : -1;
        int32_t     i3 = base + 3 * stride < n ? base + 3 * stride : -1;
        int32_t     i4 = base + 4 * stride < n ? base + 4 * stride : -1;
        int32_t     i5 = base + 5 * stride < n ? base + 5 * stride : -1;
        int32_t     i6 = base + 6 * stride < n ? base + 6 * stride : -1;
        int32_t     i7 = base + 7 * stride < n ? base + 7 * stride : -1;
        const float v0 = i0 >= 0 ? L[i0] : 0.0f;
        const float v1 = i1 >= 0 ? L[i1] : 0.0f;
        const float v2 = i2 >= 0 ? L[i2] : 0.0f;
        const float v3 = i3 >= 0 ? L[i3] : 0.0f;
        const float v4 = i4 >= 0 ? L[i4] : 0.0f;
        const float v5 = i5 >= 0 ? L[i5] : 0.0f;
        const float v6 = i6 >= 0 ? L[i6] : 0.0f;
        const float v7 = i7 >= 0 ? L[i7] : 0.0f;
        bad = q4k_not_finite(v0) || q4k_not_finite(v1) || q4k_not_finite(v2) || q4k_not_finite(v3) ||
              q4k_not_finite(v4) || q4k_not_finite(v5) || q4k_not_finite(v6) || q4k_not_finite(v7);

        for (int r = 0; r < k; ++r) {
            float   tv = v0;
            int32_t ti = i0;
            if (q4k_top_before(v1, i1, tv, ti)) { tv = v1; ti = i1; }
            if (q4k_top_before(v2, i2, tv, ti)) { tv = v2; ti = i2; }
            if (q4k_top_before(v3, i3, tv, ti)) { tv = v3; ti = i3; }
            if (q4k_top_before(v4, i4, tv, ti)) { tv = v4; ti = i4; }
            if (q4k_top_before(v5, i5, tv, ti)) { tv = v5; ti = i5; }
            if (q4k_top_before(v6, i6, tv, ti)) { tv = v6; ti = i6; }
            if (q4k_top_before(v7, i7, tv, ti)) { tv = v7; ti = i7; }
            const q4a_top best = q4k_block_max<NT>(it, tab, tv, ti);
            q4_sync(it);  // row_top reuses tab for the next rank and the non-finite flag
            if (it.tid() == 0) {
                out[r] = best;
            }
            if (best.id >= 0) {
                if (i0 == best.id) i0 = -1;
                if (i1 == best.id) i1 = -1;
                if (i2 == best.id) i2 = -1;
                if (i3 == best.id) i3 = -1;
                if (i4 == best.id) i4 = -1;
                if (i5 == best.id) i5 = -1;
                if (i6 == best.id) i6 = -1;
                if (i7 == best.id) i7 = -1;
            }
        }
    } else {
        for (int r = 0; r < k; ++r) {
            float   tv = q4_neg_inf();
            int32_t ti = -1;
            for (int i = base; i < n; i += stride) {
                const float v = L[i];
                if (r == 0 && q4k_not_finite(v)) {
                    bad = true;
                }
                bool skip = false;
                for (int p = 0; p < r; ++p) {
                    if (tab[NG + 1 + p].id == i) {
                        skip = true;
                        break;
                    }
                }
                if (!skip && q4k_top_before(v, i, tv, ti)) {
                    tv = v;
                    ti = i;
                }
            }
            const q4a_top best = q4k_block_max<NT>(it, tab, tv, ti);
            if (it.tid() == 0) {
                tab[NG + 1 + r] = best;
                out[r]          = best;
            }
            q4_sync(it);
        }
    }
    // the share's flag: the largest of 0 / 1 over the work-group (block_max orders by value first)
    const q4a_top flag = q4k_block_max<NT>(it, tab, bad ? 1.0f : 0.0f, it.tid());
    if (it.tid() == 0) {
        out[Q4A_ROW_K].v  = flag.v > 0.5f ? 1.0f : 0.0f;
        out[Q4A_ROW_K].id = 0;
    }
}

template <int NT, int NB>
Q4_DEV void q4k_row_top_p2(const q4_item & it, unsigned char * lds, int32_t k, const q4a_top * scratch, q4a_top * out) {
    static_assert((NB & (NB - 1)) == 0 && NB >= 2, "q4k_row_top_p2: NB must be a power of two >= 2");
    static_assert(NT >= 256 && NT % 64 == 0 && NT <= Q4_NT_MAX, "q4k_row_top_p2: NT >= 256, multiple of 64");
    static_assert(NB * Q4A_ROW_K <= 4 * NT, "q4k_row_top_p2: at most 4 candidates per thread");
    static_assert(NB <= NT, "q4k_row_top_p2: one share's flag per thread");
    if (k < 1 || k > Q4A_ROW_K) {
        return;
    }
    constexpr int   NG  = NT / 16;
    q4a_top *       tab = q4_lds_take<q4a_top>(lds, (size_t) (NG + 1));
    const q4a_top * src = scratch + (size_t) it.bx() * NB * (Q4A_ROW_K + 1);
    q4a_top *       dst = out + (size_t) it.bx() * (Q4A_ROW_K + 1);
    const int       tot = NB * k;
    const int       tid = it.tid();

    float   v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
    int32_t i0 = -1, i1 = -1, i2 = -1, i3 = -1;
    if (tid + 0 * NT < tot) {
        const int idx = tid + 0 * NT; const int b = idx / k;
        const q4a_top t = src[(size_t) b * (Q4A_ROW_K + 1) + (idx - b * k)];
        v0 = t.v; i0 = t.id;
    }
    if (tid + 1 * NT < tot) {
        const int idx = tid + 1 * NT; const int b = idx / k;
        const q4a_top t = src[(size_t) b * (Q4A_ROW_K + 1) + (idx - b * k)];
        v1 = t.v; i1 = t.id;
    }
    if (tid + 2 * NT < tot) {
        const int idx = tid + 2 * NT; const int b = idx / k;
        const q4a_top t = src[(size_t) b * (Q4A_ROW_K + 1) + (idx - b * k)];
        v2 = t.v; i2 = t.id;
    }
    if (tid + 3 * NT < tot) {
        const int idx = tid + 3 * NT; const int b = idx / k;
        const q4a_top t = src[(size_t) b * (Q4A_ROW_K + 1) + (idx - b * k)];
        v3 = t.v; i3 = t.id;
    }

    for (int r = 0; r < k; ++r) {
        float   tv = v0;
        int32_t ti = i0;
        if (q4k_top_before(v1, i1, tv, ti)) { tv = v1; ti = i1; }
        if (q4k_top_before(v2, i2, tv, ti)) { tv = v2; ti = i2; }
        if (q4k_top_before(v3, i3, tv, ti)) { tv = v3; ti = i3; }
        const q4a_top best = q4k_block_max<NT>(it, tab, tv, ti);
        q4_sync(it);
        if (tid == 0) {
            dst[r] = best;
        }
        if (best.id >= 0) {
            if (i0 == best.id) i0 = -1;
            if (i1 == best.id) i1 = -1;
            if (i2 == best.id) i2 = -1;
            if (i3 == best.id) i3 = -1;
        }
    }
    const float   fv   = tid < NB ? src[(size_t) tid * (Q4A_ROW_K + 1) + Q4A_ROW_K].v : 0.0f;
    const q4a_top flag = q4k_block_max<NT>(it, tab, fv, tid);
    if (tid == 0) {
        dst[Q4A_ROW_K].v  = flag.v > 0.5f ? 1.0f : 0.0f;
        dst[Q4A_ROW_K].id = k;
    }
}

// the group-local bytes of a draft_pick launch of NT threads (a compile-time size from NT alone, rule R6)
constexpr size_t q4k_draft_pick_lds_bytes(int nt) {
    return (size_t) (nt / 16) * (size_t) Q4A_DRAFT_K * sizeof(q4a_top);
}
constexpr size_t q4k_draft_pick_p1_lds_bytes(int nt) {
    return (size_t) (2 * (nt / 16) + Q4A_DRAFT_K) * sizeof(q4a_top);
}
constexpr size_t q4k_draft_pick_p2_lds_bytes(int nt) {
    return (size_t) (2 * (nt / 16) + Q4A_DRAFT_K) * sizeof(q4a_top);
}
constexpr size_t q4k_row_top_p1_lds_bytes(int nt) {
    return (size_t) (nt / 16 + 1 + Q4A_ROW_K) * sizeof(q4a_top);
}
constexpr size_t q4k_row_top_p2_lds_bytes(int nt) { return (size_t) (nt / 16 + 1) * sizeof(q4a_top); }
// the device bytes of row_top's stage-1 lists and of its output, for n_rows rows
constexpr size_t q4k_row_top_scratch_bytes(int n_rows) {
    return (size_t) n_rows * Q4A_ROW_NB * (Q4A_ROW_K + 1) * sizeof(q4a_top);
}
constexpr size_t q4k_row_top_out_bytes(int n_rows) { return (size_t) n_rows * (Q4A_ROW_K + 1) * sizeof(q4a_top); }

#if !defined(__METAL_VERSION__)  // the host side: the Metal compiler reads only the kernels above
// ----------------------------------------------------------------------------------------------------------------
// the checks of a launch (host side, before anything is queued): throws q4::error naming what is wrong

inline std::string q4a_seg_why(uint32_t seg) {
    return seg != 0 && seg != 1 && seg != 2 && seg != 4 && seg != 8 && seg != 16 && seg != 32
               ? "the segment length must be 0, 1, 2, 4, 8, 16 or 32"
               : std::string();
}

inline void q4a_check_embed(const q4a_head & a) {
    int         qk = 0, bytes = 0;
    std::string why;
    if (a.seq.step == nullptr || a.seq.rec == nullptr) {
        why = "no step record";
    } else if (a.n_embd <= 0 || a.hc < 1) {
        why = "n_embd must be positive and hc at least 1";
    } else if (a.res == nullptr && a.rows == nullptr) {
        why = "neither res nor rows to write";
    } else if (a.embd.data != nullptr) {
        if (!q4d_block_of(a.embd.type, qk, bytes)) {
            why = "no decoder for the embedding table's type";
        } else if (a.embd.n_in != a.n_embd) {
            why = "the table's rows are not n_embd values";
        } else if (a.embd.n_out < 1) {
            why = "the table has no rows";
        } else if (a.embd.row_bytes != q4::row_bytes(a.embd.type, a.n_embd)) {
            why = "row_bytes does not match the type and n_embd (the rows the record carries need no table)";
        }
    }
    if (why.empty()) {
        why = q4a_seg_why(a.seg);
    }
    if (!why.empty()) {
        throw q4::error("embed: " + why + " (n_embd " + std::to_string(a.n_embd) + ", hc " +
                        std::to_string(a.hc) + ", type " + std::to_string(a.embd.type) + ")");
    }
}

inline void q4a_check_mtp_in(const q4a_head & a) {
    std::string why;
    if (a.seq.step == nullptr || a.seq.rec == nullptr) {
        why = "no step record";
    } else if (a.n_embd <= 0 || a.hc < 1) {
        why = "n_embd must be positive and hc at least 1";
    } else if (a.h == nullptr || a.e == nullptr) {
        why = "no hidden rows or no embedding rows";
    } else if (a.hnorm == nullptr || a.enorm == nullptr) {
        why = "no hnorm or no enorm";
    } else if (a.cat == nullptr) {
        why = "no cat output";
    } else if (a.seq.T_cap < 1) {
        why = "the record has no room for an input";
    }
    if (!why.empty()) {
        throw q4::error("mtp_in: " + why + " (n_embd " + std::to_string(a.n_embd) + ", hc " +
                        std::to_string(a.hc) + ", T_cap " + std::to_string(a.seq.T_cap) + ")");
    }
}

inline void q4a_check_draft_pick(const q4a_head & a) {
    std::string why;
    if (a.stop == nullptr || a.tokens == nullptr || a.p_top == nullptr) {
        why = "missing stop flag, tokens or p_top";
    } else if (a.n_max < 1 || a.i < 0 || a.i >= a.n_max) {
        why = "the iteration is outside 0 .. n_max - 1";
    } else if (a.n_vocab < 1) {
        why = "an empty logits row";
    } else if (a.k < 1 || a.k > Q4A_DRAFT_K) {
        why = "the top-k must be 1 .. " + std::to_string(Q4A_DRAFT_K);
    } else if (a.logits == nullptr) {
        why = "no logits row";
    }
    if (!why.empty()) {
        throw q4::error("draft_pick: " + why + " (n_vocab " + std::to_string(a.n_vocab) + ", k " +
                        std::to_string(a.k) + ", i " + std::to_string(a.i) + " of " + std::to_string(a.n_max) + ")");
    }
}

// ----------------------------------------------------------------------------------------------------------------
// the launchers (gpu/q4g_head.cu for CUDA, HIP and the emulation; sycl/q4s_head.cpp for SYCL)
#if defined(Q4_GPU_SYCL)
void q4s_embed(sycl::queue & q, const q4a_head & a);
void q4s_mtp_in(sycl::queue & q, const q4a_head & a);
void q4s_draft_pick(sycl::queue & q, const q4a_head & a);
void q4s_row_top(sycl::queue & q, const float * logits, int32_t n_rows, int32_t n_vocab, int32_t k, void * scratch,
                 void * out_dev);
void q4s_head_check(sycl::queue & q);  // at context creation (rule R4)
#else
void q4g_embed(q4g_stream_t s, const q4a_head & a);
void q4g_mtp_in(q4g_stream_t s, const q4a_head & a);
void q4g_draft_pick(q4g_stream_t s, const q4a_head & a);
void q4g_row_top(q4g_stream_t s, const float * logits, int32_t n_rows, int32_t n_vocab, int32_t k, void * scratch,
                 void * out_dev);
#    if defined(Q4_GPU_HIP) || defined(Q4_GPU_CUDA) || defined(Q4_GPU_EMU)
void q4g_argmax_rows(q4g_stream_t s, const float * logits, int32_t n_rows, int32_t n_vocab, void * scratch,
                     int32_t * out_dev, int n_cu);
#    endif
void q4g_head_check();  // at context creation (rule R4)
#endif
#endif  // !__METAL_VERSION__
