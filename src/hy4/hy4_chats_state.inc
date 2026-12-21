// src/hy4/hy4_chats_state.inc - inside struct Model::Impl: what each chat after the first owns, its VRAM in the plan, and
// the exchange of the bound chat's members (hy4_chats.hpp).  With one chat (Options::chats 1) every size here is 0, nothing
// is allocated and chat_bind returns at once
    Chats chats;
    std::string chats_off;   // (why this start went back to one chat)
    std::string chats_note;  // (the line before READY where fewer chats fit than were asked for)
    int chat_break = 0;   // (tests: ChatFault, Model::load)
    // the rows of a later chat's rings: the engine's rule (set_chunk) with Options::chat_ring for the slack and its own context
    int chat_ring_rows() const {
        return (int) std::min<int64_t>(o.chat_ctx, (int64_t) g.n_swa + std::max(o.chat_ring, Tc));
    }
    int chats_more() const { return std::max(0, o.chats - 1); }
    size_t chat_pooled_bytes() const { return (size_t) (o.chat_ctx / g.ix_kpool + 1) * g.ix_dim * pool_b(); }
    // the VRAM of all the later chats' caches of trunk layer il, and of their part on the head's GPU (the trunk's states, the
    // drafter's picks): dense_bytes and the head's room in plan() count them
    size_t chat_layer_bytes(int il) const {
        if (chats_more() == 0) return 0;
        const size_t ring_n = (size_t) chat_ring_rows();
        const size_t b = g.swa[(size_t) il] ? ring_n * kv_rb()
                                            : (size_t) o.chat_ctx * kv_rb() + chat_pooled_bytes() + ring_n * 2 * g.ix_dim * pool_b();
        return b * (size_t) chats_more();
    }
    size_t chat_head_bytes() const {
        if (chats_more() == 0) return 0;
        size_t b = (size_t) chat_ring_rows() * g.n_embd * sizeof(float);
        if (o.dfly2) {
            const size_t n = (size_t) std::max(0LL, (long long) pk.num("dfly_layers"));
            b += n * W * ((size_t) g.ix_top_k + g.ix_kpool + 1) * sizeof(int) + 512;
        }
        return b * (size_t) chats_more();
    }
    // ... on GPU gi, the layers placed
    double chat_plan_bytes(int gi) const {
        double b = gi == head_gpu ? (double) chat_head_bytes() : 0.0;
        for (const Layer& l : L)
            if (l.gpu == gi) b += (double) chat_layer_bytes(l.il);
        return b;
    }
    // whether the layout just planned (ok: it fits) is one several chats run on; "": yes.  What only the load shows
    // (HY4_PP's other conditions) is chats_why_not's
    std::string chats_plan_why_not(bool ok) const {
        if (!ok) return "the caches of " + std::to_string(o.chats) + " conversations do not fit beside the model in VRAM";
#if defined(MAYA_USE_HIP) || defined(MAYA_USE_SYCL)
        if (const char* e = std::getenv("HY4_PP"); !e || std::atoi(e) == 0) return "not measured on AMD and Intel GPUs yet (HY4_PP is off there)";
#endif
        if (tp > 1 || hs_on) return "the GPUs share every layer (tensor parallel)";
        const bool one = rows_env() && G.size() == 1 && !L.empty();   // (one GPU: every request in one window, HY4_ROWS=0: not there)
        if (!one && (L.empty() || L.front().gpu == L.back().gpu || G.size() != 2)) return rows_env() ? "it needs one GPU or the layers split over two" : "it needs the layers split over two GPUs";
        if (L.back().gpu != head_gpu) return "it needs the output head on the second GPU";
        if (kv_res() > 0) return "the cache streams from the RAM (KV streaming)";
        if (grow_wanted()) return "HY4_KV_GROW lends the cache's room to experts";   // (chats_alloc: one cache alone)
        if (!df_room) return "it needs the DFly2 drafter";   // (decide(): not asked for, not in the pack, or no room for it)
        if (const char* e = std::getenv("HY4_PP"); !one && e && *e && std::atoi(e) == 0) return "HY4_PP=0";
        return "";
    }
    int64_t chat_ctx(int chat) const {
        return chat <= 0 || (size_t) chat >= chats.c.size() ? o.max_ctx : chats.c[(size_t) chat].max_ctx;
    }
    // a chat's tokens, bound to the first stage or not (stage 0's thread)
    const std::vector<int>& chat_tokens(int chat) const {
        return chats.c.empty() || chats.bound[0] == chat ? tokens : chats.c[(size_t) chat].seq.tokens;
    }
    // the context of the chat this thread's stage works on
    int64_t ctx_bound() const { return chat_ctx(chats.bound[t_pp_stage]); }
    // a trunk layer's stage: the head's GPU is stage 1's (HY4_PP's split, which the run of several chats asks for)
    int chat_stage_of(const Layer& l) const { return l.gpu == head_gpu ? 1 : 0; }

    // at the load's end: the later chats' caches, the indexer's pools zeroed as caches() does
    bool chats_alloc(std::string& err) {
        chats = Chats();
        if (chats_more() == 0) return true;
        const char* why = tp > 1 || hs_on ? "tensor parallel or the helper split" : kv_res() > 0 || spill() ? "KV streaming" : nullptr;
        for (const Layer& l : L)
            if (!why && l.grow_buf != nullptr) why = "HY4_KV_GROW";
        if (why) {
            err = std::string("several chats at once do not run with ") + why;
            return false;
        }
        const int rows = chat_ring_rows();
        std::vector<size_t> used0;
        for (const Gpu& gp : G) used0.push_back(gp.used);
        chats.c.resize((size_t) o.chats);
        chats.c[0].max_ctx = o.max_ctx;
        chats.c[0].rows.resize(L.size());
        for (int c = 1; c < o.chats; ++c) {
            Chat& ch = chats.c[(size_t) c];
            ch.max_ctx = o.chat_ctx;
            ch.rows.resize(L.size());
            ch.seq.ring = rows;
            VPart vpart(kVKv);
            for (size_t i = 0; i < L.size(); ++i) {
                const Layer& l = L[i];
                Gpu& gp = G[(size_t) l.gpu];
                ChatRows& r = ch.rows[i];
                CK(cudaSetDevice(gp.dev));
                r.ivr = rows;
                if (l.swa) {
                    r.ring = rows;
                    if (!gp.alloc(r.kv, (size_t) rows * kv_rb() / 2, err)) return false;
                    continue;
                }
                if (!gp.alloc(r.kv, (size_t) o.chat_ctx * kv_rb() / 2, err) ||
                    !gp.alloc(r.pooled, chat_pooled_bytes() / sizeof(float), err) ||
                    !gp.alloc(r.ivg, (size_t) rows * 2 * g.ix_dim * pool_b() / sizeof(float), err))
                    return false;
                CK(cudaMemset(r.pooled, 0, chat_pooled_bytes()));
            }
            Gpu& hg = G[(size_t) head_gpu];
            CK(cudaSetDevice(hg.dev));
            ch.head.hring_n = rows;
            if (!hg.alloc(ch.head.hring, (size_t) rows * g.n_embd, err)) return false;
            if (df.on) {
                const size_t n = (size_t) df.n * W, maxk = (size_t) g.ix_top_k + g.ix_kpool;
                if (!hg.alloc(ch.head.snap, n * maxk, err) || !hg.alloc(ch.head.snap_nk, n, err)) return false;
            }
        }
        CK(cudaSetDevice(G[(size_t) head_gpu].dev));
        std::string s = "INFO chats: " + std::to_string(o.chats) + " at once, each after the first with a context of " +
                        std::to_string(o.chat_ctx) + " and rings of " + std::to_string(rows) + " positions, VRAM";
        for (size_t gi = 0; gi < G.size(); ++gi) {
            char buf[96];
            std::snprintf(buf, sizeof buf, "%s GPU%d %.0f MB (planned %.0f)", gi ? "," : "", G[gi].dev,
                          (double) (G[gi].used - used0[gi]) / 1e6, chat_plan_bytes((int) gi) / 1e6);
            s += buf;
        }
        info.push_back(s);
        return true;
    }

    // stage's half of the members exchanged: the bound chat's into its entry, chat's out of its own.  The caller's thread
    // owns the stage, and its GPU has nothing queued that reads these on the host.  No GPU call, no wait
    void chat_bind(int stage, int chat) {
        if (chats.c.empty() || chats.bound[stage] == chat) return;
        Chat &was = chats.c.at((size_t) chats.bound[stage]), &now = chats.c.at((size_t) chat);
        for (size_t i = 0; i < L.size(); ++i) {
            Layer& l = L[i];
            if (chat_stage_of(l) != stage) continue;
            was.rows[i] = ChatRows{l.kv, l.ring, l.ivr, l.pooled, l.ivg};
            const ChatRows& r = now.rows[i];
            if (!(chat_break == kFaultCache && i == 5)) l.kv = r.kv;
            l.ring = r.ring;
            l.ivr = r.ivr;
            l.pooled = r.pooled;
            l.ivg = r.ivg;
        }
        if (stage == 1) {
            was.head = ChatHead{hring, hring_n, df.snap, df.snap_nk, df.snap_p0, df.snap_T};
            const ChatHead& h = now.head;
            hring = h.hring;
            hring_n = h.hring_n;
            df.snap = h.snap;
            df.snap_nk = h.snap_nk;
            df.snap_p0 = h.snap_p0;
            df.snap_T = h.snap_T;
            // (the drafter's layers read their trunk layer's rows: on this GPU, dfly_load's rule)
            for (size_t i = 0; i < df.L.size(); ++i) df.L[i].kv = L[(size_t) df.tgt[i]].kv;
        } else {
            auto seq = [&](ChatSeq& q) {
                std::swap(ring, q.ring);
                std::swap(tokens, q.tokens);
                std::swap(end, q.end);
                std::swap(ring_lo, q.ring_lo);
                std::swap(mtp_done, q.mtp_done);
                std::swap(mtp_apos, q.mtp_apos);
                std::swap(mtp_atok, q.mtp_atok);
                std::swap(snaps, q.snaps);
                std::swap(snap_pic, q.snap_pic);
            };
            seq(was.seq);   // (the members now hold was' stale entry, handed on to now's)
            seq(now.seq);
        }
        chats.bound[stage] = chat;
    }
    void chat_bind_all(int chat) {
        chat_bind(0, chat);
        chat_bind(1, chat);
    }

    // --parallel N's Rows (hy4_rows.hpp): the Rows each stage's thread works on now - n == 0 whenever the stage runs
    // anything else (a request alone, a prompt's chunk); the runner fills and clears them, attention() takes
    // attn_rows where n > 1 (hy4_rows_attn.inc)
    hy4::Rows rows_now[2];
    const hy4::Rows& rows_at(int stage) const { return rows_now[stage]; }
    // a place's caches of trunk layer il, by value: the layer's own fields while the place is bound at il's stage (its
    // entry in chats.c is stale then), else that entry - chat_bind's five pointers
    ChatRows place_rows(int place, int il) const {
        const Layer& l = L[(size_t) il];
        if (chats.c.empty() || chats.bound[chat_stage_of(l)] == place) return ChatRows{l.kv, l.ring, l.ivr, l.pooled, l.ivg};
        return chats.c.at((size_t) place).rows.at((size_t) il);
    }
