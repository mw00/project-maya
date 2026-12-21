// src/hy4/hy4_rows_attn.inc - maya-hy4 --parallel N: the attention of Rows (hy4_rows.hpp), each request's rows over its
// own caches (included in hy4_model.cu's Impl).
//
// Rows are one token window (T <= kMaxWin rows) that carries the rows of several requests: segment s's rows
// [s.first, s.first + s.rows) are its token and its drafts at its positions s.pos .. s.pos + s.rows - 1.  The window's
// position rows (gp.pos, gp.lo, gp.nk) are each row's own already (win_begin), so the GEMVs and the rotations run once for
// all rows, as for one request's window.  What reads or writes a request's history runs per request, on its own caches:
// the latent cache's rows (kv_store), the indexer's value | gate rows and pools (store_rows, ix_pool), its scores and picks
// (ix_score, ix_select), the attention.  Each of those calls gets exactly the arguments the request's own window would give
// it (its rows, its positions, its pointers), one request after the other on the layer's stream, so each row's output is
// the one its window gives it alone.  The GEMVs give a row the same bits whatever the window's other rows are
// (tests/hy4_rows_test.cu).
//
// Not here, refused before Rows run: a window over kMaxWin rows (the prompt path), tensor parallel, KV
// streaming (l.wrapped(), l.res), pictures (one rotary table, mr_of), dumps and injections, the MTP block.

// (the pools a segment completes and scores: seg_pools, hy4_rows_attn.hpp)

// Whether layer l's attention for this window goes through attn_rows: its stage runs Rows of two requests or more
// (a DFly2 draft layer - l.ext - is a request's own draft pass: attn_core)
bool rows_attn_on(const Layer& l, int T) const { return !l.ext && T <= W && rows_at(chat_stage_of(l)).n > 1; }

// The attention of layer l for Rows: xa [T][E] -> y [T][E] (before its post norm), as attn_core for a token window
// (xa_pre: gp.xq / gp.xd hold xa's int8 rows already, the mixing's own launch made them - attention()'s)
bool attn_rows(Layer& l, Gpu& gp, int T, std::string& err, bool xa_pre) {
    const int E = g.n_embd, H = l.H, KL = g.kv_lora, R = g.rope, KR = g.kv_row(), nope = g.nope();
    cudaStream_t s = gp.s;
    // (hs_capturing: a captured graph's pools are hs_cap_npool for every row, attn_core's - never a segment's own)
    if (tp > 1 || l.wrapped() || l.res > 0 || l.ext || mr_of(gp) != nullptr || dump || inject || T > W || hs_capturing) {
        err = "layer " + std::to_string(l.il) + ": Rows' attention with tensor parallel, KV streaming, pictures, a dump, "
              "a drafter layer, a graph capture or more than " + std::to_string(W) + " rows";
        return false;
    }
    const Rows& rw = rows_at(chat_stage_of(l));
    if (rw.T != T) {
        err = "layer " + std::to_string(l.il) + ": Rows of " + std::to_string(rw.T) + " rows in a window of " +
              std::to_string(T);
        return false;
    }
    rc_count();
    part0(gp);
    // the projections of every row at once (attn_core's forms without the side streams: the same GEMVs)
    bool ok = l.ix ? mm_multi(gp, {{&l.q_a, gp.qa, (size_t) g.q_lora}, {&l.kv_a, gp.kvr, (size_t) KR},
                                   {&l.gate, gp.g, (size_t) H * g.v_mla}, {&l.ix_k, gp.ik, (size_t) g.ix_dim}},
                              gp.xa, E, T, xa_pre)
                   : mm_multi(gp, {{&l.q_a, gp.qa, (size_t) g.q_lora}, {&l.kv_a, gp.kvr, (size_t) KR},
                                   {&l.gate, gp.g, (size_t) H * g.v_mla}}, gp.xa, E, T, xa_pre);
    // The int8 rows the next GEMV reads, as a segment's window alone makes them (attn_core): q8f(n) is the same for
    // every n <= W (q8f: T <= W, no dump, no inject), so q8f(T) here is q8f(s.rows) of each segment, and so is every
    // decision made from it (qr_pre, kb_pre, ik_pre, wo_pre: none looks at the rows' count otherwise).  Where alone a
    // kernel writes the rows (k::Q8Out, q8_put) and here the GEMV quantizes them itself (q8_rows / q8_heads), the bytes
    // are the same: q8_put is q8_kernel's and q8_heads_kernel's arithmetic on the value stored - the 32 values' exact
    // max, one division, the same rounding (hy4_kernels.cu, one file, the same flags) - and a row's bytes depend on its
    // own 32-value blocks only, never on the window's other rows.
    const bool f8 = q8f(T);
    // (the norm's second copy of qr's rows for ix_q_b, where alone it makes one - fork8: the indexer's scratch xq4 then,
    //  which the query's rotation below does not overwrite)
    const bool fork8 = l.ix && gp.ixf && gp.s4 != nullptr && gp.xq4 != nullptr && !dump && !inject;
    const bool qr_pre = k::rmsnorm(gp.qa, g.q_lora, T, g.q_lora, l.q_a_norm, g.eps, gp.qr, g.q_lora, s,
                                   q8o(f8, gp.xq, gp.xd, fork8 ? gp.xq4 : nullptr, fork8 ? gp.xd4 : nullptr));
    if (rc.rows_arm) rc_fault_q8(rw, gp, qr_pre);   // (--rows-check: fault 3)
    ok = ok && mm(gp, l.q_b, gp.qr, g.q_lora, T, gp.q, (size_t) H * g.k_mla, 1.0f, qr_pre);
    // each request's latent rows into its own cache
    for (int si = 0; si < rw.n; ++si) {
        const RowSeg& sg = rw.seg[si];
        const ChatRows cr = place_rows(sg.place, l.il);
        k::kv_store(gp.kvr + (size_t) sg.first * KR, sg.rows, KL, R, l.kv_a_norm, g.eps, gp.pos + sg.first, l.base, cr.kv,
                    cr.ring, s, kv_q8, l.hs(), nullptr);
    }
    // q: every row's rotation at its own position, q_nope through k_b
    const bool kb_pre = f8 && l.k_b.k == nope && l.k_b.type != kF32 && l.k_b.type != kBF16 &&
                        k::rope_q8_copy(gp.q, T, H, g.k_mla, nope, R, gp.pos, l.base, gp.qcat, (size_t) KR, KL,
                                        q8o(true, gp.xq, gp.xd), s, nullptr);
    if (!kb_pre) k::rope(gp.q, T, H, g.k_mla, (size_t) H * g.k_mla, nope, R, gp.pos, l.base, s, nullptr);
    ok = ok && mm_heads(gp, l.k_b, gp.q, (size_t) H * g.k_mla, g.k_mla, T, H, gp.qcat, (size_t) H * KR, KR, kb_pre);
    if (!kb_pre) k::copy_cols(gp.q + nope, g.k_mla, gp.qcat + KL, KR, T * H, R, s);
    part(gp, "rows attn: q_a, kv_a, gate, q_b, kv store, rope, k_b", T);
    const float scale = 1.0f / std::sqrt((float) g.k_mla);
    if (l.ix) {
        const int D = g.ix_dim, IH = g.ix_heads, KP = g.ix_kpool;
        // the indexer's projections of every row at once, attn_core's forked forms on the layer's stream: its GEMVs' int8
        // scratch xq4 where the norm made qr's second copy there (ix_q_b reads it), else gp's and ix_q_b quantizes qr
        Gpu gi = gp;
        if (fork8) {
            gi.xq = gp.xq4;
            gi.xd = gp.xd4;
        }
        ok = ok && mm(gi, l.ix_q_b, gp.qr, g.q_lora, T, gp.iq, (size_t) IH * D, 1.0f, fork8 && qr_pre);
        k::rope(gp.iq, T, IH, D, (size_t) IH * D, D - R, R, gp.pos, l.base, s, nullptr);
        const bool ik_pre = k::rmsnorm(gp.ik, D, T, D, l.ix_k_norm, g.eps, gp.ik, D, s, q8o(f8, gi.xq, gi.xd));
        ok = ok && mm_multi(gi, {{&l.ix_val, gp.ivt, (size_t) 2 * D}, {&l.ix_gate, gp.ivt + D, (size_t) 2 * D}}, gp.ik, D, T,
                            ik_pre);
        ok = ok && mm(gi, l.ix_proj, gp.xa, E, T, gp.wt, IH, 1.0f / std::sqrt((float) D * IH));
        const int npool_ld = (int) (o.max_ctx / KP + 1), maxk = g.ix_top_k + KP, top = g.ix_top_k / KP - 1;
        const int dsl = df.on ? df.slot(l.il) : -1;
        for (int si = 0; si < rw.n; ++si) {
            const RowSeg& sg = rw.seg[si];
            const ChatRows cr = place_rows(sg.place, l.il);
            const SegPools sp = seg_pools(sg.pos, sg.rows, KP);
            k::store_rows(gp.ivt + (size_t) sg.first * 2 * D, sg.rows, 2 * D, cr.ivg, cr.ivr, gp.pos + sg.first, s,
                          kv_q8);
            if (sp.g1 > sp.g0)
                k::ix_pool(cr.ivg, cr.ivr, (int) sp.g0, (int) (sp.g1 - sp.g0), KP, D, l.ix_ape, l.ix_pnorm, g.eps, R,
                           l.base, cr.pooled, s, kv_q8, nullptr);
            k::ix_score(gp.iq + (size_t) sg.first * IH * D, gp.wt + (size_t) sg.first * IH, sg.rows, IH, D, cr.pooled,
                        gp.pos + sg.first, KP, sp.n_pool, gp.score, npool_ld, s, kv_q8);
            k::ix_select(gp.score, npool_ld, sg.rows, gp.pos + sg.first, KP, top, gp.keys + (size_t) sg.first * maxk,
                         maxk, gp.knk + sg.first, s);
            // (the drafter's picks of this request's rows into its own snapshot, dfly_snap: rows from sg.first)
            if (dsl >= 0) ok = ok && dfly_snap(dsl, gp, sg.rows, sg.pos, err, sg.place, sg.first);
            const ChatRows ca = rc.rows_arm ? place_rows(rw.seg[rc_att_seg(rw, si)].place, l.il) : cr;   // (fault 1)
            k::attention(gp.qcat + (size_t) sg.first * H * KR, sg.rows, H, KL, R, ca.kv, 0,
                         gp.keys + (size_t) sg.first * maxk, maxk, nullptr, gp.knk + sg.first, maxk, scale, l.sinks,
                         gp.ws, gp.o + (size_t) sg.first * H * KL, s, kv_q8);
        }
        part(gp, "rows attn: the indexer and the attention, a request each", T);
    } else {
        for (int si = 0; si < rw.n; ++si) {
            const RowSeg& sg = rw.seg[si];
            const ChatRows cr = place_rows(sg.place, l.il);
            const ChatRows ca = rc.rows_arm ? place_rows(rw.seg[rc_att_seg(rw, si)].place, l.il) : cr;   // (fault 1)
            k::attention(gp.qcat + (size_t) sg.first * H * KR, sg.rows, H, KL, R, ca.kv, ca.ring, nullptr, 0,
                         gp.lo + sg.first, gp.nk + sg.first, g.n_swa, scale, l.sinks, gp.ws,
                         gp.o + (size_t) sg.first * H * KL, s, kv_q8);
        }
        part(gp, "rows attn: the window attention, a request each", T);
    }
    // the output: v_b, the gate, wo.  v_b quantizes the attention's output itself (q8_heads): alone the attention's
    // combine writes those rows (vb8, one call over the window's rows), but q8_heads' layout puts head h's row of token
    // t at h T + t, and a segment's call knows only its own rows (the kernel's row h rows + t) - so no segment can write
    // its rows where the whole Rows' v_b reads them.  The same bytes all the same (above)
    part0(gp);
    ok = ok && mm_heads(gp, l.v_b, gp.o, (size_t) H * KL, KL, T, H, gp.ob, (size_t) H * g.v_mla, g.v_mla, false);
    const bool wo_pre = k::sigmoid_mul(gp.ob, gp.g, (size_t) T * H * g.v_mla, s,
                                       q8o(f8 && (H * g.v_mla) % 32 == 0 && l.wo.k == H * g.v_mla, gp.xq, gp.xd));
    ok = ok && mm(gp, l.wo, gp.ob, (size_t) H * g.v_mla, T, gp.y, E, 1.0f, wo_pre);
    part(gp, "rows attn: v_b, gate and output", T);
    if (!ok) err = "layer " + std::to_string(l.il) + ": a GEMV the kernels do not take";
    return ok;
}
