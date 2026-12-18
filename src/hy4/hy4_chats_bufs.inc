// src/hy4/hy4_chats_bufs.inc - inside struct Model::Impl: the host buffers several chats' windows need (hy4_chats_run.inc
// and hy4_rows_run.inc say what for).  Made before the second chat joins the first: where one of them is not to be had,
// nothing half made is left and the first goes on alone (Model::chats_ready).  tools/test_hy4_serve_chats.py runs this file
// as it is, with a host that has no memory from the n-th buffer on
    void chats_free() {
        for (void* p : runner.pinned) cudaFreeHost(p);
        for (cudaEvent_t e : runner.evs) cudaEventDestroy(e);
        runner.pinned.clear();
        runner.evs.clear();
        runner.w.clear();
        runner.pinned_b = 0;
        for (int i = eg_set_of(0); i < kEgSets; ++i) eg_sets[i] = EgSet();   // (their memory was the runner's)
        rows_free();
    }
    // the host buffers for n chats: their windows', and with HY4_ROWS the Rows' - all of them, or none and false
    bool chats_windows(int n, std::string& err) {
        chats_free();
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
        CK(cudaSetDevice(G[(size_t) (pp.on ? pp.g0 : head_gpu)].dev));   // (one GPU: no stages, pp.g0 is -1)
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
        if (chat_break == kFaultPinned && !rows_env()) {
            err = "HY4_CHATS_BREAK=8: no pinned memory";
            return false;
        }
        if (rows_env()) {              // (asked for here too: rows_go begins beside an answer that is being written)
            if (!rows_windows(err)) return false;
            runner.pinned_b += rr.pinned_b;
        }
        undo.done = true;
        return true;
    }
    void rows_free() {
        for (void* p : rr.pinned) cudaFreeHost(p);
        for (cudaEvent_t e : rr.evs) cudaEventDestroy(e);
        rr = RowsRun();
    }
    bool rows_windows(std::string& err) {
        if (rr.made) return true;
        if (chat_break == kFaultPinned) {
            err = "HY4_CHATS_BREAK=8: no pinned memory";
            return false;
        }
        struct Undo {
            Impl& m;
            ~Undo() { if (!m.rr.made) m.rows_free(); }
        } undo{*this};
        CK(cudaSetDevice(G[(size_t) (pp.on ? pp.g0 : head_gpu)].dev));
        for (RowsBuf& b : rr.b) {
            for (auto [p, n] : {std::pair<void**, size_t>{(void**) &b.pos, sizeof(int) * 3 * Tc},
                                {(void**) &b.hx, sizeof(float) * kRowsMax * g.hc * g.n_embd},
                                {(void**) &b.logits, sizeof(float) * kRowsMax * g.n_vocab}}) {
                if (cudaMallocHost(p, n) != cudaSuccess) {
                    err = "no pinned host memory for the Rows";
                    return false;
                }
                rr.pinned.push_back(*p);
                rr.pinned_b += n;
            }
            for (cudaEvent_t* e : {&b.ev_read, &b.ev_out}) {
                CK(cudaEventCreateWithFlags(e, cudaEventDisableTiming));
                rr.evs.push_back(*e);
            }
            b.pend.pend.assign((size_t) g.n_layer * W * g.n_used, 0);
            b.pend.on.assign((size_t) g.n_layer, 0);
        }
        rr.made = true;
        return true;
    }
