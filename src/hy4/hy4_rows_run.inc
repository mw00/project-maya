// src/hy4/hy4_rows_run.inc - inside struct Model::Impl: --parallel N's runner (hy4_rows.hpp).  The running requests' token
// and verify windows go through the trunk as Rows - one window with every request's rows, the weights read once for all of
// them - two Rows (RowSlots) alternating over the two stages of the layer split: slot 0 at the second GPU while slot 1 is at
// the first.  A request stays in its slot (i % 2 of the requests in their order) until the other slot's requests have all
// ended: then that slot takes half of them at their next round.  One GPU: one slot, every layer and the head in one go.
// Per segment: its place's caches (attn_rows), its Engram rows from its own tokens (engram_window), its drafter
// state (rows_draft), its HY4_HOT picks, its accept.  HY4_ROWS=1 takes it for several chats instead of one window a
// chat (chats_go); off by default until --parallel N turns it on.  Tensor parallel and the helper split (whose graphs are
// captured for one window's pointers) never meet Rows: chats_why_not refuses them
    struct RowsBuf {
        int* pos = nullptr;            // pinned [3][Tc]: the rows' positions, as Impl::h_pos (pos, lo, nk)
        float* hx = nullptr;           // pinned [kRowsMax][hc][E]: stage 0's state on its way to the other GPU
        float* logits = nullptr;       // pinned [kRowsMax][n_vocab]
        cudaEvent_t ev_read = nullptr; // (stage 0's GPU has read the host's rows: h_x)
        cudaEvent_t ev_out = nullptr;  // (hx is there)
        Rows r;                        // the Rows in flight (n 0: none)
        std::vector<int> jobs;         // its requests: indices into the jobs, in their order
        std::vector<std::vector<int>> drafts;   // (the next Rows' drafts, a request each)
        WindowPicks pend;              // (HY4_HOT: the Rows' routes, every row, both stages' layers)
        bool idle = false;             // (no request left: runner.mu's)
    };
    struct RowsRun {
        RowsBuf b[kRowSlots];
        bool made = false;
        std::vector<void*> pinned;
        size_t pinned_b = 0;
        std::vector<cudaEvent_t> evs;
        int rows_in_use = -1;          // (the slot whose host rows stage 0's GPU may still read)
        cudaEvent_t wait_s0 = nullptr; // (a prompt read's chunk whose stage 0 reads h_x: rd_stage0 sets it)
        std::vector<WindowPicks> jp;   // (HY4_HOT: each request's picks of its last Rows, until its kept rows are known)
        RowsLog log;
        std::vector<ChatJob>* run = nullptr;   // (rows_go's jobs while it runs: rows_join appends to them)
        std::vector<int> joining;      // (requests joined while every slot was busy: runner.mu's, rows_next takes them)
        std::vector<char> free;        // (an ended request's entry, its place cleaned: rows_join reuses it.  runner.mu's)
    } rr;
    // whether request ji is in a slot or waits to join one (runner.mu held): its entry and its place are the runner's then
    bool rows_held(int ji) const {
        for (const RowsBuf& b : rr.b)
            if (std::find(b.jobs.begin(), b.jobs.end(), ji) != b.jobs.end()) return true;
        return std::find(rr.joining.begin(), rr.joining.end(), ji) != rr.joining.end();
    }
    // Before a prompt read on `place` while the Rows run (stage 0's thread, runner.mu held; one GPU: between rounds): an
    // ended request's entry at that place is cleaned now, as rows_go's end cleans every one - its picks settled, its
    // sequence cut back to its last kept token (the last round's drafts that were not kept forgotten) - and its entry
    // freed for rows_join.  True: the place is the read's.  False with why: a request still runs there, or the one that
    // ended there is still in its slot's last round (ask again at the next turn)
    bool rows_free_place(int place, std::string& why) {
        if (rr.run == nullptr) return true;
        std::vector<ChatJob>& jobs = *rr.run;
        for (size_t i = 0; i < jobs.size(); ++i) {
            ChatJob& j = jobs[i];
            if (rr.free[i] || j.chat != place) continue;
            // (held first: rows_next drops an ended request from its slot under runner.mu, after its accept wrote ended and
            // pos, so both are this thread's to read once it is not held)
            if (rows_held((int) i)) {
                why = "the request at that place is still in a slot (running, or in its last round)";
                return false;
            }
            if (!j.ended) {
                why = "a parked request holds that place";
                return false;
            }
            rows_settle(rr.jp[i], j.pos);
            chat_bind(0, place);
            ring_cut(j.pos, ring_lo, end, ring);
            tokens.resize((size_t) end);
            j.pos = end;
            rr.free[i] = 1;
        }
        return true;
    }
    // A request that joins the run while it goes (its prompt read between the Rows, rd_settle done): j.chat its place,
    // j.pos its place's end, j.tok its first token, accept / drafts / n_draft / floor set.  runner.mu held by the caller
    // (stage 0's thread between items; one GPU: the only thread between rounds).  An idle slot takes it at once, else the
    // slot with fewer requests at its next rows_next.  False with err: no run, kParMax requests running, or (one GPU) the
    // run has ended - the caller answers it as a request that does not fit
    bool rows_join(ChatJob&& j, std::string& err) {
        if (rr.run == nullptr) {
            err = "no answers are running";
            return false;
        }
        std::vector<ChatJob>& jobs = *rr.run;
        int i = -1;   // (a freed entry first: rows_free_place cleaned its place, nothing of the runner holds it)
        for (size_t x = 0; x < jobs.size() && i < 0; ++x)
            if (rr.free[x]) i = (int) x;
        if (i < 0 && jobs.size() >= (size_t) kParMax) {   // (reserved to kParMax: a push_back never moves the running ones)
            err = std::to_string(kParMax) + " requests at once at most";
            return false;
        }
        for (size_t x = 0; x < jobs.size(); ++x)
            if (!rr.free[x] && jobs[x].chat == j.chat) {   // (rows_free_place first: one entry a place)
                err = "place " + std::to_string(j.chat) + " has a request of this run that is not freed";
                return false;
            }
        if (!pp.on && rr.b[0].idle) {
            err = "the answers' run has ended";
            return false;
        }
        j.ended = j.parked = false;
        j.rounds = 0;
        WindowPicks p;
        p.pend.assign((size_t) g.n_layer * W * g.n_used, 0);
        p.on.assign((size_t) g.n_layer, 0);
        if (i >= 0) {
            jobs[(size_t) i] = std::move(j);
            rr.jp[(size_t) i] = std::move(p);
            rr.free[(size_t) i] = 0;
        } else {
            i = (int) jobs.size();
            jobs.push_back(std::move(j));
            rr.jp.push_back(std::move(p));
            rr.free.push_back(0);
        }
        int s = -1;
        for (int x = 0; x < kRowSlots && pp.on; ++x)
            if (rr.b[x].idle) s = x;
        if (s >= 0) {   // (its first drafts on stage 1's thread, as the run's first requests)
            rr.b[s].jobs = {i};
            rr.b[s].idle = false;
            ++runner.live;
            runner.q[1].push_back(s);
        } else {
            rr.joining.push_back(i);
        }
        runner.cv.notify_all();
        return true;
    }
    // slot s's share of the joined requests (rows_next, before its Rows are built): all of them while it has no more running
    // requests than the other slot (a slot about to go idle has none: it takes every one, none is left behind)
    void rows_take_joins(int s, const std::vector<ChatJob>& jobs) {
        std::lock_guard<std::mutex> lk(runner.mu);
        if (rr.joining.empty()) return;
        auto running = [&](int x) {
            int n = 0;
            for (int ji : rr.b[x].jobs) n += !jobs[(size_t) ji].ended && !jobs[(size_t) ji].parked;
            return n;
        };
        if (pp.on && !rr.b[1 - s].idle && running(s) > running(1 - s)) return;
        for (int ji : rr.joining) rr.b[s].jobs.push_back(ji);
        rr.joining.clear();
    }
    bool rows_hot() const { return hot.on && !hot.quiet; }
    // a request's picks of its last segment, the rows before `end` kept, into HY4_HOT's counts (as chat_settle; thread 0)
    void rows_settle(WindowPicks& p, int64_t to) {
        if (!rows_hot()) {
            p.T = 0;
            return;
        }
        auto swap_pend = [&] {
            std::swap(hot.pend, p.pend);
            std::swap(hot.pend_on, p.on);
            std::swap(hot.pend_pos, p.pos);
            std::swap(hot.pend_T, p.T);
        };
        swap_pend();
        hot_settle(to);
        swap_pend();
    }
    // segment g0's rows of the slot's picks into its request's own (stage 1's thread, after the Rows' last layer)
    void rows_pick_seg(RowsBuf& b, const RowSeg& g0, WindowPicks& p) {
        const size_t nu = (size_t) g.n_used;
        const size_t first = chat_break == kFaultPicks ? 0 : (size_t) g0.first;   // (tests: the first request's rows for all)
        p.pos = g0.pos;
        p.T = g0.rows;
        for (int il = 0; il < g.n_layer; ++il) {
            p.on[(size_t) il] = b.pend.on[(size_t) il];
            if (!p.on[(size_t) il]) continue;
            const int* from = b.pend.pend.data() + ((size_t) il * W + first) * nu;
            std::copy(from, from + (size_t) g0.rows * nu, p.pend.begin() + (size_t) il * W * nu);
        }
    }
    static bool rows_env() {
        static const bool on = [] {
            const char* e = std::getenv("HY4_ROWS");
            return e && std::atoi(e) != 0;
        }();
        return on;
    }
    // the host part of Rows before stage 0's layers: every row's embedding into h_x, its position into b.pos (win_begin's
    // for one sequence; the Engram rows are engram_window's)
    bool rows_begin(RowsBuf& b, std::string& err) {
        const Rows& r = b.r;
        const int E = g.n_embd;
        win_t0 = now_s();
        cur_p0 = r.seg[0].pos;
        rk.p0 = -1;   // (HY4_ROWS_AHEAD's rows are one sequence's: written anew)
        ps.chunk = false;
        for (int t = 0; t < r.T; ++t) {
            const int id = r.ids[t];
            if (id < 0 || id >= g.n_vocab) {
                err = "token id " + std::to_string(id) + " outside the vocabulary";
                return false;
            }
            tok_row(tok_type, tok_embd + (size_t) id * tok_ld, E, h_x + (size_t) t * E);
            const int64_t p = r.row_pos[t];
            b.pos[t] = (int) p;
            b.pos[Tc + t] = (int) std::max<int64_t>(0, p - g.n_swa + 1);
            b.pos[2 * Tc + t] = (int) (p - b.pos[Tc + t] + 1);
        }
        eg_lz = EgLazy();
        return true;
    }
    bool rows_pos(Gpu& gp, const RowsBuf& b, std::string& err) {
        const int T = b.r.T;
        CK(cudaMemcpyAsync(gp.pos, b.pos, sizeof(int) * T, cudaMemcpyHostToDevice, gp.s));
        CK(cudaMemcpyAsync(gp.lo, b.pos + Tc, sizeof(int) * T, cudaMemcpyHostToDevice, gp.s));
        CK(cudaMemcpyAsync(gp.nk, b.pos + 2 * Tc, sizeof(int) * T, cudaMemcpyHostToDevice, gp.s));
        return true;
    }
    // Every segment's place moved on, as chat_stage0 moves one chat's (thread 0): its last segment's picks settled (the rows
    // before its new position kept), its tokens to the segment's position and the segment's ids in, end, the ring
    bool rows_seq(RowsBuf& b, std::string& err) {
        const Rows& r = b.r;
        for (int i = 0; i < r.n; ++i) {
            const RowSeg& g0 = r.seg[i];
            rows_settle(rr.jp[(size_t) b.jobs[(size_t) i]], g0.pos);
            chat_bind(0, g0.place);
            if (g0.pos > end || g0.pos + g0.rows > chat_ctx(g0.place) ||
                !ring_holds(g0.pos, end, ring_lo, ring, (int64_t) std::max(g.n_swa, g.ix_kpool) - 1)) {
                err = "request " + std::to_string(g0.rid) + ": no window of " + std::to_string(g0.rows) + " at " +
                      std::to_string(g0.pos);
                return false;
            }
            ring_lo = ring_lo_at(g0.pos, ring_lo, end, ring);
            tokens.resize((size_t) g0.pos);
            tokens.insert(tokens.end(), r.ids + g0.first, r.ids + g0.first + g0.rows);
            mtp_done = std::min(mtp_done, g0.pos);
            mtp_apos = -1;
            end = g0.pos + g0.rows;
        }
        return true;
    }
    // Stage 0 of slot s: every segment's sequence moved on (its place's tokens, end, ring), the rows on the host, the first
    // GPU's layers, the state on its way to the other GPU.  Back with all of it queued
    bool rows_stage0(int s, std::string& err) {
        RowsBuf& b = rr.b[s];
        const Rows& r = b.r;
        const int T = r.T, E = g.n_embd;
        Gpu& ga = G[(size_t) pp.g0];
        CK(cudaSetDevice(ga.dev));
        if (rr.rows_in_use >= 0) CK(cudaEventSynchronize(rr.b[rr.rows_in_use].ev_read));   // (h_x is read then)
        rr.rows_in_use = -1;
        if (rr.wait_s0) {   // (a prompt's chunk read h_x before: rd_stage0)
            CK(cudaEventSynchronize(rr.wait_s0));
            rr.wait_s0 = nullptr;
        }
        if (!rows_seq(b, err)) return false;
        if (r.n == 1) chat_bind(0, r.seg[0].place);   // (one segment: a window alone, attn_core on the bound place)
        ga.late = {};
        ga.at = r.seg[0].pos;
        sh[0].pend = rows_hot() ? &b.pend : nullptr;   // (HY4_HOT: every row's routes, sliced a request each at the accept)
        eg_wslot = sh[0].eg_slot = rows_eg(s);
        sh[0].eg_want = 0;
        if (pk.eg.modules > 0) engram_window(r);
        if (!rows_begin(b, err) || !rows_pos(ga, b, err)) return false;
        rows_now[0] = r;
        CK(cudaMemcpyAsync(ga.cur, h_x, sizeof(float) * T * E, cudaMemcpyHostToDevice, ga.s));
        k::expand_streams(ga.cur, T, g.hc, E, ga.x, ga.s);
        size_t last_eg = 0;
        for (size_t i = 0; i < pp.split; ++i)
            if (L[i].eg >= 0) last_eg = i;
        bool ok = true;
        for (size_t i = 0; i < pp.split && ok; ++i) {
            Layer& l = L[i];
            if (l.eg >= 0 && !engram(l, ga, T, err)) ok = false;
            if (ok && i == last_eg) CK(cudaEventRecord(b.ev_read, ga.s));
            if (ok && (!attention(l, ga, T, r.seg[0].pos, err) || !ffn(l, ga, T, err))) ok = false;
        }
        rows_now[0].n = 0;
        sh[0].pend = nullptr;
        if (!ok) return false;
        CK(cudaMemcpyAsync(b.hx, ga.x, sizeof(float) * T * g.hc * E, cudaMemcpyDeviceToHost, ga.s));
        CK(cudaEventRecord(b.ev_out, ga.s));
        k::submit(ga.s);
        rr.rows_in_use = s;
        st.tokens += T;
        return true;
    }
    // Stage 1 of slot s: the second GPU's layers and the head.  Back with b.logits there
    bool rows_stage1(int s, std::string& err) {
        RowsBuf& b = rr.b[s];
        const Rows& r = b.r;
        const int T = r.T;
        Gpu& gb = G[(size_t) pp.g1];
        CK(cudaSetDevice(gb.dev));
        if (r.n == 1) chat_bind(1, r.seg[0].place);
        gb.late = {};
        gb.at = r.seg[0].pos;
        sh[1].eg_slot = rows_eg(s);
        sh[1].eg_want = 0;
        sh[1].pend = rows_hot() ? &b.pend : nullptr;
        if (!rows_pos(gb, b, err)) return false;
        rows_now[1] = r;
        CK(cudaStreamWaitEvent(gb.s, b.ev_out, 0));
        CK(cudaMemcpyAsync(gb.x, b.hx, sizeof(float) * T * g.hc * g.n_embd, cudaMemcpyHostToDevice, gb.s));
        bool ok = true;
        for (size_t i = pp.split; i < L.size() && ok; ++i) {
            Layer& l = L[i];
            if (l.eg >= 0 && !engram(l, gb, T, err)) ok = false;
            if (ok && (!attention(l, gb, T, r.seg[0].pos, err) || !ffn(l, gb, T, err))) ok = false;
        }
        ok = ok && head_tail(r.ids, T, r.seg[0].pos, T, b.logits, err, nullptr, false, r.n > 1 ? &r : nullptr);
        rows_now[1].n = 0;
        sh[1].pend = nullptr;
        if (!ok) return false;
        CK(cudaStreamSynchronize(gb.s));
        if (k::errors()) {
            err = "a kernel failed (above)";
            return false;
        }
        return true;
    }
    // slot s's Rows read: each segment's rows of logits to its request's accept (as chat_accept, one window a request)
    bool rows_accept(int s, std::vector<ChatJob>& jobs, std::string& err) {
        RowsBuf& b = rr.b[s];
        const Rows& r = b.r;
        for (int i = 0; i < r.n; ++i) {
            const RowSeg& g0 = r.seg[i];
            ChatJob& j = jobs[(size_t) b.jobs[(size_t) i]];
            float* rows = b.logits + (size_t) g0.first * g.n_vocab;
            ++j.rounds;
            j.offered += g0.rows - 1;
            int kept = 0;
            j.ended = !j.accept(rows, r.ids + g0.first, g0.rows, kept, j.tok);
            if (kept < 1 || kept > g0.rows) {
                err = "request " + std::to_string(g0.rid) + ": the accept kept " + std::to_string(kept) + " of " +
                      std::to_string(g0.rows);
                return false;
            }
            if (chat_hash) j.hash = rows_hash(rows, (size_t) g.n_vocab * (size_t) kept, j.hash);
            j.kept += kept - 1;
            if (rows_hot()) rows_pick_seg(b, g0, rr.jp[(size_t) b.jobs[(size_t) i]]);
            j.pos = g0.pos + kept;
            if (j.pos + 2 >= chat_ctx(j.chat)) j.ended = true;
            j.parked = !j.ended && ((runner.pause && runner.pause->load()) || (j.park_after > 0 && j.rounds >= j.park_after));
        }
        std::fill(b.pend.on.begin(), b.pend.on.end(), 0);
        return true;
    }
    // slot s's next Rows: the drafts of its requests that go on (rows_draft, stage 1's GPU), then rows_build.  False with
    // err: a failure.  b.r.n 0: none of them goes on
    bool rows_next(int s, std::vector<ChatJob>& jobs, std::string& err) {
        RowsBuf& b = rr.b[s];
        rows_take_joins(s, jobs);
        std::vector<int> go;
        std::vector<RowWant> want;
        std::vector<float> floor;
        for (int ji : b.jobs) {
            ChatJob& j = jobs[(size_t) ji];
            if (j.ended || j.parked) continue;
            go.push_back(ji);
            // (the least of n_draft and drafts(), as chat_draft: a request alone gets the drafts it gets today)
            want.push_back(RowWant{ji, j.chat, j.pos, j.tok, std::min(j.n_draft, j.drafts())});
            floor.push_back(j.floor);
        }
        {
            std::lock_guard<std::mutex> lk(runner.mu);   // (rows_held reads b.jobs on stage 0's thread)
            b.jobs = go;
        }
        const long long round = b.r.round;
        b.r = Rows();
        if (go.empty()) return true;
        if (!rows_draft(want, floor, kRowsMax, b.drafts, err)) return false;
        std::vector<int> rows;
        for (const auto& d : b.drafts) rows.push_back(1 + (int) d.size());
        Rows r;
        const std::string why = rows_build(want, rows, s, [&](int i, int d) { return b.drafts[(size_t) i][(size_t) d]; }, r);
        if (!why.empty()) {
            err = "Rows of slot " + std::to_string(s) + ": " + why;
            return false;
        }
        r.round = round + 1;
        b.r = r;
        const std::string line = rr.log.step(b.r);
        if (!line.empty()) std::fprintf(stderr, "%s\n", line.c_str());
        return true;
    }
    // One GPU (no layer split): slot 0's Rows through every layer and the head in one go.  Every layer is the head GPU's
    // there (chat_stage_of: 1), so chat_bind(1) holds the layers' caches and the drafter's state, chat_bind(0) the host's
    // sequence, and attention reads rows_at(1)
    bool rows_one(int s, std::string& err) {
        RowsBuf& b = rr.b[s];
        const Rows& r = b.r;
        const int T = r.T, E = g.n_embd;
        Gpu& gp = G[(size_t) head_gpu];
        CK(cudaSetDevice(gp.dev));
        if (!rows_seq(b, err)) return false;
        if (r.n == 1) chat_bind_all(r.seg[0].place);   // (one segment: a window alone on the bound place)
        gp.late = {};
        gp.at = r.seg[0].pos;
        sh[0].pend = rows_hot() ? &b.pend : nullptr;   // (this thread's: shost() is sh[0])
        eg_wslot = sh[0].eg_slot = sh[1].eg_slot = rows_eg(s);
        sh[0].eg_want = sh[1].eg_want = 0;
        if (pk.eg.modules > 0) engram_window(r);
        if (!rows_begin(b, err) || !rows_pos(gp, b, err)) return false;
        rows_now[1] = r;
        CK(cudaMemcpyAsync(gp.cur, h_x, sizeof(float) * T * E, cudaMemcpyHostToDevice, gp.s));
        k::expand_streams(gp.cur, T, g.hc, E, gp.x, gp.s);
        bool ok = true;
        for (size_t i = 0; i < L.size() && ok; ++i) {
            Layer& l = L[i];
            if (l.eg >= 0 && !engram(l, gp, T, err)) ok = false;
            if (ok && (!attention(l, gp, T, r.seg[0].pos, err) || !ffn(l, gp, T, err))) ok = false;
        }
        ok = ok && head_tail(r.ids, T, r.seg[0].pos, T, b.logits, err, nullptr, false, r.n > 1 ? &r : nullptr);
        rows_now[1].n = 0;
        sh[0].pend = nullptr;
        if (!ok) return false;
        CK(cudaStreamSynchronize(gp.s));
        st.tokens += T;
        if (k::errors()) {
            err = "a kernel failed (above)";
            return false;
        }
        return true;
    }
    // a stage's thread over the slots (runner.q[stage] holds slot numbers): stage 0's half, or stage 1's half with the
    // accepts and the next Rows (a slot with b.r.n 0 in q[1]: its first drafts only)
    void rows_stage(int stage, std::vector<ChatJob>& jobs) {
        std::unique_lock<std::mutex> lk(runner.mu);
        for (;;) {
            runner.cv.wait(lk, [&] { return runner.fail || runner.live == 0 || !runner.q[stage].empty(); });
            if (runner.fail || runner.live == 0) return;
            const int s = runner.q[stage].front();
            runner.q[stage].pop_front();
            lk.unlock();
            if (stage == 1) chats_core();
            RowsBuf& b = rr.b[s];
            std::string e;
            bool ok;
            int take = -1;   // (the other slot, idle, takes half of this one's requests from their next round on)
            if (stage == 0) {
                ok = rows_stage0(s, e);
            } else if (b.r.n == 0) {
                ok = rows_next(s, jobs, e);
            } else {
                ok = rows_stage1(s, e) && rows_accept(s, jobs, e);
                std::vector<int> go;
                for (int ji : b.jobs)
                    if (!jobs[(size_t) ji].ended && !jobs[(size_t) ji].parked) go.push_back(ji);
                if (ok && go.size() >= 2) {
                    lk.lock();
                    if (rr.b[1 - s].idle) {
                        rr.b[1 - s].idle = false;
                        ++runner.live;
                        take = 1 - s;
                    }
                    lk.unlock();
                }
                if (take >= 0) {   // (its places' last rows are through both stages: nothing of theirs is in flight)
                    const size_t half = go.size() / 2;
                    lk.lock();   // (rows_held reads b.jobs on stage 0's thread)
                    rr.b[take].jobs.assign(go.begin() + (std::ptrdiff_t) half, go.end());
                    b.jobs.assign(go.begin(), go.begin() + (std::ptrdiff_t) half);
                    lk.unlock();
                    ok = rows_next(take, jobs, e);
                }
                ok = ok && rows_next(s, jobs, e);
            }
            lk.lock();
            if (!ok) {
                runner.fail = true;
                if (runner.err.empty()) runner.err = e;
            } else {
                for (int x : {s, take}) {
                    if (x < 0) continue;
                    if (rr.b[x].r.n == 0) {
                        rr.b[x].idle = true;   // (a slot whose requests all ended or parked)
                        --runner.live;
                    } else {
                        runner.q[x == s ? 1 - stage : 0].push_back(x);
                    }
                }
            }
            runner.cv.notify_all();
        }
    }
    // the jobs' answers through Rows (chats_go's work with HY4_ROWS=1): as chats_go before and after, the slots between.
    // runner.live counts the slots in flight
    bool rows_go(std::vector<ChatJob>& jobs, std::string& err) {
        if (jobs.size() > (size_t) kParMax) {
            err = std::to_string(jobs.size()) + " requests at once: " + std::to_string(kParMax) + " at most";
            return false;
        }
        if (!rows_windows(err)) return false;
        jobs.reserve((size_t) kParMax);   // (before the threads: rows_join's push_back moves nothing that runs)
        rr.jp.reserve((size_t) kParMax);
        rr.joining.clear();
        rr.free.assign(jobs.size(), 0);
        rr.free.reserve((size_t) kParMax);
        runner.q[0].clear();
        runner.q[1].clear();
        runner.live = 0;
        runner.fail = false;
        runner.err.clear();
        rr.rows_in_use = -1;
        for (RowsBuf& b : rr.b) {
            b.r = Rows();
            b.jobs.clear();
            std::fill(b.pend.on.begin(), b.pend.on.end(), 0);
        }
        rr.jp.assign(jobs.size(), WindowPicks());
        for (WindowPicks& p : rr.jp) {
            p.pend.assign((size_t) g.n_layer * W * g.n_used, 0);
            p.on.assign((size_t) g.n_layer, 0);
        }
        for (size_t i = 0; i < jobs.size(); ++i) {
            ChatJob& j = jobs[i];
            chat_bind(0, j.chat);
            j.pos = j.pos >= 0 ? std::min(j.pos, end) : end;
            j.ended = j.parked = false;
            j.rounds = 0;
            rr.b[rows_slot_of((int) i, (int) jobs.size(), pp.on)].jobs.push_back((int) i);
        }
        for (int s = 0; s < kRowSlots; ++s) {
            rr.b[s].idle = rr.b[s].jobs.empty();
            if (!rr.b[s].idle) {
                ++runner.live;
                runner.q[1].push_back(s);   // (its first drafts)
            }
        }
        // (a line a run: the checks demand it where HY4_ROWS is on and its absence where it is off)
        std::fprintf(stderr, "maya-hy4: rows: %zu requests in %d slots (HY4_ROWS)\n", jobs.size(), runner.live);
        sh[1].st = Stats();
        bool ok = true;
        rr.run = &jobs;   // (rows_join may add requests from here on)
        if (!pp.on) {   // (one GPU: one slot, on this thread)
            RowsBuf& b = rr.b[0];
            ok = b.jobs.empty() || rows_next(0, jobs, err);
            while (ok && b.r.n > 0) ok = rows_one(0, err) && rows_accept(0, jobs, err) && rows_next(0, jobs, err);
            b.idle = true;
        } else if (runner.live > 0) {
            pp_live.store(true);
            runner.overlapped.store(true);
            std::thread t1([&] {
                t_pp_stage = 1;
                unpin_this_thread();
                rows_stage(1, jobs);
            });
            rows_stage(0, jobs);
            t1.join();
            runner.overlapped.store(false);
            pp_live.store(false);
            q4x_trial_restart();
            ok = !runner.fail;
            if (!ok) err = runner.err;
        }
        rr.run = nullptr;
        if (ok && !rr.joining.empty()) {   // (a slot about to go idle takes every joined request: never expected)
            ok = false;
            err = std::to_string(rr.joining.size()) + " joined requests never ran";
        }
        rr.joining.clear();
        rows_now[0].n = rows_now[1].n = 0;
        const int gs[2] = {pp.on ? pp.g0 : head_gpu, pp.on ? pp.g1 : head_gpu};   // (a plain array: no list's dead store)
        for (int k = 0; k < (pp.on ? 2 : 1); ++k) {
            const int gi = gs[k];
            (void) cudaSetDevice(G[(size_t) gi].dev);
            (void) cudaStreamSynchronize(G[(size_t) gi].s);
            if (!ok && G[(size_t) gi].s4) (void) cudaStreamSynchronize(G[(size_t) gi].s4);
        }
        if (rr.log.multi > 0) std::fprintf(stderr, "%s\n", rr.log.end().c_str());
        rr.log = RowsLog();
        Stats& s1 = sh[1].st;
        st.experts += s1.experts;
        st.cpu_experts += s1.cpu_experts;
        st.cpu_ms += s1.cpu_ms;
        s1 = Stats();
        for (size_t i = 0; i < jobs.size(); ++i) {   // (each place's drafts that were not kept forgotten, as chats_go)
            ChatJob& j = jobs[i];
            if (rr.free[i]) continue;   // (cleaned by rows_free_place: its place may have another request's rows now)
            rows_settle(rr.jp[i], j.pos);   // (its last segment's picks, the rows before its next token kept)
            chat_bind_all(j.chat);
            ring_cut(j.pos, ring_lo, end, ring);
            j.pos = end;
            tokens.resize((size_t) end);
        }
        return ok;
    }
