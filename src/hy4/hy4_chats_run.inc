// src/hy4/hy4_chats_run.inc - inside struct Model::Impl: the windows of several chats through the two stages of a layer
// split (hy4_chats.hpp says who may touch what).  One chat alone does not come here: Model::draft and Model::forward
    struct ChatRunner {
        std::vector<ChatWin> w;        // (a window a chat)
        std::vector<void*> pinned;
        std::vector<cudaEvent_t> evs;
        size_t pinned_b = 0;
        int rows_in_use = -1;          // (the chat whose host rows stage 0's GPU may still read)
        // the overlapped run: the windows that wait for a stage, in the order they came
        std::mutex mu;
        std::condition_variable cv;
        std::deque<int> q[2];
        int live = 0;                  // (chats neither at their end nor parked)
        const std::atomic<bool>* pause = nullptr;
        int broke = 0;                 // (tests, ChatFault: the times its place was passed, a fault comes once)
        std::atomic<bool> overlapped{false};   // (two stages run on two threads: q4x_trial rests)
        bool fail = false;
        std::string err;
    } runner;
    // whether chats can share the GPUs here at all ("": yes)
    std::string chats_why_not() const {
        if (!pp.on || !pp.head1) return "they need the two-GPU layer split HY4_PP runs on, its head on the second GPU";
        if (!df.on) return "they need the DFly2 drafter";
        if (M.mtp) return "the MTP block is loaded";
        if (spill() || kv_res() > 0) return "KV streaming";
        if (fx.mode != 0 || fx.want != 0) return "the GPU fetch";
        if (prof || dump || inject || eg_dump || dfly_dump || !o.profile_out.empty()) return "a dump or a profile is asked for";
        if (!imgs.empty()) return "a prompt with pictures";
        if (hs_on || tp > 1) return "tensor parallel or the helper split";
        return "";
    }
    bool chats_overlapped() const { return runner.overlapped.load(std::memory_order_relaxed); }
    void chats_free() {
        for (void* p : runner.pinned) cudaFreeHost(p);
        for (cudaEvent_t e : runner.evs) cudaEventDestroy(e);
        runner.pinned.clear();
        runner.evs.clear();
        runner.w.clear();
        runner.pinned_b = 0;
        for (int i = eg_set_of(0); i < kEgSets; ++i) eg_sets[i] = EgSet();   // (their memory was the runner's)
    }
    // the windows' host buffers for n chats
    bool chats_windows(int n, std::string& err) {
        chats_free();
        if (chat_break == kFaultPinned) {
            err = "HY4_CHATS_BREAK=8: no pinned memory";
            return false;
        }
        struct Undo {                  // (a failure on the way: nothing half made is left - chats_ready takes runner.w's size as
            Impl& m;                   //  the sign that the buffers are there)
            bool done = false;
            ~Undo() { if (!done) m.chats_free(); }
        } undo{*this};
        runner.w.resize((size_t) n);
        auto pin = [&](auto*& p, size_t bytes) {
            void* v = nullptr;
            CK(cudaMallocHost(&v, bytes));
            runner.pinned.push_back(v);
            runner.pinned_b += bytes;
            p = (std::remove_reference_t<decltype(p)>) v;
            return true;
        };
        auto pin_eg = [&](int set) {   // (a token window's Engram rows: nobody else's window writes there)
            if (pk.eg.modules <= 0) return true;
            EgSet& q = eg_sets[set];
            const size_t look = (size_t) pk.eg.modules * W * pk.eg.cols();
            q.cap = W;
            return pin(q.rows, look * pk.eg.head_dim) && pin(q.valid, sizeof(float) * W) &&
                   (eg_scale == nullptr || pin(q.scale, sizeof(float) * look));
        };
        CK(cudaSetDevice(G[(size_t) pp.g0].dev));
        for (int c = 0; c < n; ++c) {
            ChatWin& w = runner.w[(size_t) c];
            w.chat = c;
            if (!pin(w.pos, sizeof(int) * 3 * Tc) || !pin(w.hx, sizeof(float) * W * g.hc * g.n_embd) ||
                !pin(w.logits, sizeof(float) * W * g.n_vocab))
                return false;
            if (!pin_eg(eg_set_of(c))) return false;
            for (cudaEvent_t* e : {&w.ev_read, &w.ev_out}) {
                CK(cudaEventCreateWithFlags(e, cudaEventDisableTiming));
                runner.evs.push_back(*e);
            }
            w.pend.pend.assign((size_t) g.n_layer * W * g.n_used, 0);
            w.pend.on.assign((size_t) g.n_layer, 0);
        }
        for (int i = 0; i < kRowSlots; ++i)
            if (!pin_eg(eg_set_of_rows(i))) return false;
        undo.done = true;
        return true;
    }
    // (Model::load's end: the buffers there before the first two requests, and named.  Not to be had now: chats_ready tries again)
    bool chats_load(std::string& err) {
        if (o.chats < 2 || chats.c.empty() || !chats_why_not().empty()) return true;
        if (!chats_windows(o.chats, err)) {
            info.push_back("NOTE chats: no pinned host memory for their windows now (" + err + "): tried again when a second request comes");
            err.clear();
            return true;
        }
        char buf[96];
        std::snprintf(buf, sizeof buf, "INFO chats: %.1f MB of pinned host memory for their windows", (double) runner.pinned_b / 1e6);
        info.push_back(buf);
        return true;
    }
    // the picks of w's last window that were kept - its rows before position `end` - into HY4_HOT's counts (thread 0)
    void chat_settle(ChatWin& w, int64_t end) {
        if (!hot.on || hot.quiet) {
            w.pend.T = 0;
            return;
        }
        auto swap_pend = [&] {
            std::swap(hot.pend, w.pend.pend);
            std::swap(hot.pend_on, w.pend.on);
            std::swap(hot.pend_pos, w.pend.pos);
            std::swap(hot.pend_T, w.pend.T);
        };
        swap_pend();
        hot_settle(end);
        swap_pend();
    }
    bool chat_pos(Gpu& gp, const ChatWin& w, std::string& err) {
        CK(cudaMemcpyAsync(gp.pos, w.pos, sizeof(int) * w.T, cudaMemcpyHostToDevice, gp.s));
        CK(cudaMemcpyAsync(gp.lo, w.pos + Tc, sizeof(int) * w.T, cudaMemcpyHostToDevice, gp.s));
        if (chat_break == kFaultRowCounts) return true;   // (tests: the rows before a window left to whoever was here last)
        CK(cudaMemcpyAsync(gp.nk, w.pos + 2 * Tc, sizeof(int) * w.T, cudaMemcpyHostToDevice, gp.s));
        return true;
    }
    // Stage 0 of w: its sequence moved on (fwd_begin's), its rows on the host, the first GPU's layers, the state on its way
    // to the other GPU.  Back with all of it queued
    bool chat_stage0(ChatWin& w, std::string& err) {
        const int T = w.T, E = g.n_embd;
        Gpu& ga = G[(size_t) pp.g0];
        CK(cudaSetDevice(ga.dev));
        if (runner.rows_in_use >= 0)   // (h_x is read then)
            CK(cudaEventSynchronize(runner.w[(size_t) runner.rows_in_use].ev_read));
        runner.rows_in_use = -1;
        chat_bind(0, w.chat);
        if (T < 1 || T > W || w.p0 > end || w.p0 + T > chat_ctx(w.chat) ||
            !ring_holds(w.p0, end, ring_lo, ring, (int64_t) std::max(g.n_swa, g.ix_kpool) - 1)) {
            err = "chat " + std::to_string(w.chat) + ": no window of " + std::to_string(T) + " at " + std::to_string(w.p0);
            return false;
        }
        chat_settle(w, w.p0);
        w.pend.pos = w.p0;
        w.pend.T = T;
        sh[0].pend = nullptr;   // (stage 1's is its own thread's: it may be at another chat's layers now)
        if (chat_break == kFaultPicks) sh[1].pend = nullptr;   // (tests: that fault put back, the picks' count has to find it)
        ring_lo = ring_lo_at(w.p0, ring_lo, end, ring);
        tokens.resize((size_t) w.p0);
        tokens.insert(tokens.end(), w.ids.begin(), w.ids.begin() + T);
        mtp_done = std::min(mtp_done, w.p0);
        mtp_apos = -1;
        end = w.p0 + T;
        ga.late = {};
        ga.at = w.p0;
        eg_wslot = sh[0].eg_slot = eg_set_of(w.chat);
        sh[0].eg_want = 0;
        if (hot.on && !hot.quiet) sh[0].pend = &w.pend;
        if (!win_begin(w.ids.data(), T, w.p0, err, w.pos)) return false;
        if (!chat_pos(ga, w, err)) return false;
        CK(cudaMemcpyAsync(ga.cur, h_x, sizeof(float) * T * E, cudaMemcpyHostToDevice, ga.s));
        k::expand_streams(ga.cur, T, g.hc, E, ga.x, ga.s);
        size_t last_eg = 0;
        for (size_t i = 0; i < pp.split; ++i)
            if (L[i].eg >= 0) last_eg = i;
        for (size_t i = 0; i < pp.split; ++i) {
            Layer& l = L[i];
            if (l.eg >= 0 && !engram(l, ga, T, err)) return false;
            if (i == last_eg) CK(cudaEventRecord(w.ev_read, ga.s));   // (h_x was read before it on the same stream)
            if (!attention(l, ga, T, w.p0, err) || !ffn(l, ga, T, err)) return false;
        }
        // (the second GPU's Engram rows too: stage 1 never looks one up - `tokens` may be another chat's by then)
        if (eg_lz.n > 0) {
            eg_lz.layer = true;
            eg_pump(eg_lz.n);
            eg_lz = EgLazy();
        }
        CK(cudaMemcpyAsync(w.hx, ga.x, sizeof(float) * T * g.hc * E, cudaMemcpyDeviceToHost, ga.s));
        CK(cudaEventRecord(w.ev_out, ga.s));
        k::submit(ga.s);
        runner.rows_in_use = w.chat;
        sh[0].pend = nullptr;
        st.tokens += T;
        return true;
    }
    // Stage 1 of w: the second GPU's layers and the head.  Back with w.logits there
    bool chat_stage1(ChatWin& w, std::string& err) {
        const int T = w.T;
        Gpu& gb = G[(size_t) pp.g1];
        CK(cudaSetDevice(gb.dev));
        chat_bind(1, w.chat);
        gb.late = {};
        gb.at = w.p0;
        sh[1].eg_slot = eg_set_of(w.chat);
        sh[1].eg_want = 0;
        sh[1].pend = hot.on && !hot.quiet ? &w.pend : nullptr;
        if (chat_break == kFaultWindow && runner.broke++ == 4) {
            err = "HY4_CHATS_BREAK=5: a window that fails";
            return false;
        }
        if (!chat_pos(gb, w, err)) return false;
        CK(cudaStreamWaitEvent(gb.s, w.ev_out, 0));
        CK(cudaMemcpyAsync(gb.x, w.hx, sizeof(float) * T * g.hc * g.n_embd, cudaMemcpyHostToDevice, gb.s));
        for (size_t i = pp.split; i < L.size(); ++i) {
            Layer& l = L[i];
            if (l.eg >= 0 && !engram(l, gb, T, err)) return false;
            if (!attention(l, gb, T, w.p0, err) || !ffn(l, gb, T, err)) return false;
        }
        if (!head_tail(w.ids.data(), T, w.p0, T, w.logits, err)) return false;
        CK(cudaStreamSynchronize(gb.s));
        sh[1].pend = nullptr;
        if (k::errors()) {
            err = "a kernel failed (above)";
            return false;
        }
        return true;
    }
    // w's window read: which rows are kept, j's answer longer by them.  The next window begins with j.tok at w.p0 + kept.
    // Host alone, and nothing of the engine's
    bool chat_accept(ChatWin& w, ChatJob& j, std::string& err) {
        if (chat_hash) j.hash = rows_hash(w.logits, (size_t) g.n_vocab * (size_t) w.T, j.hash);
        ++j.rounds;
        j.offered += w.T - 1;
        int kept = 0;
        j.ended = !j.accept(w.logits, w.ids.data(), w.T, kept, j.tok);
        if (kept < 1 || kept > w.T) {
            err = "chat " + std::to_string(w.chat) + ": the accept kept " + std::to_string(kept) + " of " + std::to_string(w.T);
            return false;
        }
        j.kept += kept - 1;
        w.p0 += kept;
        if (w.p0 + 2 >= chat_ctx(w.chat)) j.ended = true;
        j.parked = !j.ended && ((runner.pause && runner.pause->load()) || (j.park_after > 0 && j.rounds >= j.park_after));
        return true;
    }
    // ... and that next window: the token and its drafts (stage 1's GPU)
    bool chat_draft(ChatWin& w, ChatJob& j, std::string& err) {
        chat_bind(1, w.chat);
        std::vector<int> d;
        std::vector<float> conf;
        const int room = (int) std::min<int64_t>(j.drafts(), chat_ctx(w.chat) - w.p0 - 1);
        if (!dfly_draft(j.tok, w.p0, std::max(0, std::min(j.n_draft, room)), j.floor, d, conf, err)) return false;
        w.ids.assign(1, j.tok);
        for (size_t i = 0; i < d.size() && conf[i] >= j.floor; ++i) w.ids.push_back(d[i]);
        w.T = (int) w.ids.size();
        return true;
    }
    // a window's steps after stage 0 came back, all on the second GPU: the answer longer, the next window made
    bool chat_second(ChatWin& w, ChatJob& j, std::string& err) {
        return chat_stage1(w, err) && chat_accept(w, j, err) && (j.ended || j.parked || chat_draft(w, j, err));
    }
    // The lane pins every thread that brings it a job to one hardware thread, at its first call.  Both stages poll without
    // sleeping and would take turns there, so stage 1's thread moves to that core's other one (none: anywhere) and stays.
    // Called at each window's start
    static void chats_core() {
#if defined(__linux__)
        cpu_set_t m;
        if (pthread_getaffinity_np(pthread_self(), sizeof m, &m) != 0 || CPU_COUNT(&m) != 1) return;
        static thread_local int moved = -1;
        int c = 0;
        while (!CPU_ISSET(c, &m)) ++c;
        if (c == moved) return;
        std::ifstream f("/sys/devices/system/cpu/cpu" + std::to_string(c) + "/topology/thread_siblings_list");
        int a = -1, b = -1;
        char sep = 0;
        if (f >> a) f >> sep >> b;   // ("0,16" or "0-1")
        const int to = a == c ? b : a;
        if (to >= 0 && to != c) {
            CPU_ZERO(&m);
            CPU_SET(to, &m);
            if (pthread_setaffinity_np(pthread_self(), sizeof m, &m) == 0) {
                moved = to;
                return;
            }
        }
        unpin_this_thread();
        moved = -1;
#endif
    }
    // a stage's thread: the windows that wait for it, one after the other
    void chats_stage(int stage, std::vector<ChatJob>& jobs) {
        std::unique_lock<std::mutex> lk(runner.mu);
        for (;;) {
            runner.cv.wait(lk, [&] { return runner.fail || runner.live == 0 || !runner.q[stage].empty(); });
            if (runner.fail || runner.live == 0) return;
            const int i = runner.q[stage].front();
            runner.q[stage].pop_front();
            lk.unlock();
            if (stage == 1) chats_core();
            ChatJob& j = jobs[(size_t) i];
            ChatWin& w = runner.w[(size_t) j.chat];
            std::string e;
            const bool ok = stage == 0 ? chat_stage0(w, e) : w.T == 0 ? chat_draft(w, j, e) : chat_second(w, j, e);
            lk.lock();
            if (!ok) {
                runner.fail = true;
                if (runner.err.empty()) runner.err = e;
            } else if (j.ended || j.parked) {
                --runner.live;
            } else {
                runner.q[1 - stage].push_back(i);
            }
            runner.cv.notify_all();
        }
    }
    bool chat_hash = false;   // (tests: Model::load)
    // every way out of chats_go, the early ones too: no second stage, no window's picks or Engram set left set, and the
    // first chat bound - the server's loop counts on it, a prompt for it must not go into another chat's caches.  A start
    // made ahead (HY4_AHEAD) belongs to the chat that is bound now, so it goes before the exchange
    void chats_home() {
        std::string e;
        ahead_drop();
        (void) ahead_settle(e);
        runner.overlapped.store(false);
        pp_live.store(false);
        runner.pause = nullptr;
        if (hot.on && !hot.quiet) hot_settle(end);   // (as Model::chat_bind: the bound chat's last window)
        hot.rec = false;
        eg_wslot = sh[0].eg_slot = sh[1].eg_slot = 0;
        sh[0].pend = sh[1].pend = nullptr;
        eg_lz = EgLazy();
        rk.p0 = -1;
        chat_bind_all(0);
    }
    // the jobs' answers, each chat's prompt read before (chat_bind_all, then Model::forward).  Nothing else runs meanwhile
    bool chats_go(std::vector<ChatJob>& jobs, ChatRun how, uint64_t seed, std::string& err) {
        err = chats_why_not();
        if (!err.empty()) {
            err = "several chats at once: not here: " + err;
            return false;
        }
        if (chat_break == kFaultStart && runner.broke++ == 0) {
            err = "HY4_CHATS_BREAK=4: a start that fails";
            return false;
        }
        ahead_drop();
        if (!ahead_settle(err)) return false;
        if (hot.on && !hot.quiet) {   // (the last window before: a prompt's token, or one whose drafts were not all kept)
            int64_t to = end;
            for (const ChatJob& j : jobs)
                if (j.chat == chats.bound[0] && j.pos >= 0) to = std::min(to, j.pos);
            hot_settle(to);
        }
        hot.rec = false;
        rk.p0 = -1;
        runner.q[0].clear();
        runner.q[1].clear();
        runner.live = 0;
        runner.fail = false;
        runner.err.clear();
        runner.rows_in_use = -1;
        for (size_t i = 0; i < jobs.size(); ++i) {
            ChatJob& j = jobs[i];
            ChatWin& w = runner.w.at((size_t) j.chat);
            chat_bind(0, j.chat);
            w.p0 = j.pos >= 0 ? std::min(j.pos, end) : end;
            w.T = 0;
            w.pend.T = 0;
            j.ended = j.parked = false;
            j.rounds = 0;
            ++runner.live;
            runner.q[1].push_back((int) i);   // (its first draft)
        }
        sh[1].st = Stats();
        bool ok = true;
        if (how != ChatRun::kOverlap) {
            ok = chats_steps(jobs, how == ChatRun::kShuffle, seed, err);
        } else if (runner.live > 0) {
            pp_live.store(true);   // (the lane's lock)
            runner.overlapped.store(true);
            std::thread b([&] {
                t_pp_stage = 1;
                unpin_this_thread();
                chats_stage(1, jobs);
            });
            chats_stage(0, jobs);
            b.join();
            runner.overlapped.store(false);
            pp_live.store(false);
            q4x_trial_restart();
            ok = !runner.fail;
            if (!ok) err = runner.err;
        }
        for (int gi : {pp.g0, pp.g1}) {   // (also after an error: nothing of a window is left running)
            (void) cudaSetDevice(G[(size_t) gi].dev);
            (void) cudaStreamSynchronize(G[(size_t) gi].s);
            if (!ok && G[(size_t) gi].s4) (void) cudaStreamSynchronize(G[(size_t) gi].s4);   // (a window that ended in a fork)
        }
        Stats& s1 = sh[1].st;
        st.experts += s1.experts;
        st.cpu_experts += s1.cpu_experts;
        st.cpu_ms += s1.cpu_ms;
        s1 = Stats();   // (HY4_PP's next prompt adds it too)
        for (ChatJob& j : jobs) {
            ChatWin& w = runner.w[(size_t) j.chat];
            chat_settle(w, w.p0);
            chat_bind_all(j.chat);
            if (chat_break == kFaultRing) end = std::min(end, w.p0);   // (tests: the rows its dropped drafts wrote over forgotten)
            else ring_cut(w.p0, ring_lo, end, ring);
            j.pos = end;
            tokens.resize((size_t) end);
        }
        return ok;   // (the rest: chats_home)
    }
