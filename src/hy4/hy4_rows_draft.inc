// src/hy4/hy4_rows_draft.inc - inside struct Model::Impl: the DFly2 drafter of requests answered together (--parallel).  Each
// request drafts from its own state (ChatHead: the trunk's states by position, the picks of its last window), one after the
// other through dfly_draft, and gets its share of the next Rows (share_rows, hy4_rows.hpp)
    // a chat's picks for the drafter, wherever they are: the bound chat's in df, any other's in its own entry
    struct SnapRef {
        int *snap, *nk;
        int64_t& p0;
        int& T;
    };
    SnapRef snap_of(int chat) {
        if (chat < 0 || chats.c.empty() || chat == chats.bound[1]) return {df.snap, df.snap_nk, df.snap_p0, df.snap_T};
        ChatHead& h = chats.c.at((size_t) chat).head;
        return {h.snap, h.snap_nk, h.snap_p0, h.snap_T};
    }
    // The trunk's final states of a window's rows [first, first + T) into their own request's ring, by position (the draft step
    // reads the one before its token).  hg.hcur and hg.pos hold the whole window's; -1: the bound chat
    void hring_store(Gpu& hg, int T, int chat = -1, int first = 0) {
        const bool bound = chat < 0 || chats.c.empty() || chat == chats.bound[1];
        const ChatHead* h = bound ? nullptr : &chats.c.at((size_t) chat).head;
        k::store_rows(hg.hcur + (size_t) first * g.n_embd, T, g.n_embd, h ? h->hring : hring, h ? h->hring_n : hring_n,
                      hg.pos + first, hg.s);
    }
    // The drafts of the next Rows' requests, `cap` rows with their tokens at most: drafts[i] are want[i]'s, down to floor[i].
    // rows_build takes 1 + drafts[i].size() rows for each.  The head's GPU is the caller's (stage 1's thread, or the only
    // one), and the last window of each request is through the head.  want[i].drafts: the least of the request's n_draft and
    // its drafts() now, as chat_draft asks, then one request alone gets chat_draft's drafts.  The floor cuts after the rows are
    // shared out: what a request leaves free there nobody gets
    bool rows_draft(const std::vector<RowWant>& want, const std::vector<float>& floor, int cap,
                    std::vector<std::vector<int>>& drafts, std::string& err) {
        drafts.assign(want.size(), {});
        if ((int) want.size() > cap || floor.size() != want.size()) {
            err = "the drafts of " + std::to_string(want.size()) + " requests for " + std::to_string(cap) + " rows";
            return false;
        }
        std::vector<int> ask;
        for (const RowWant& a : want)
            ask.push_back((int) std::clamp<int64_t>(chat_ctx(a.place) - a.pos - 1, 0, std::clamp(a.drafts, 0, W - 1)));
        const std::vector<int> rows = share_rows(ask, cap);
        std::vector<int> d;
        std::vector<float> conf;
        for (size_t i = 0; i < want.size(); ++i) {
            chat_bind(1, want[i].place);
            if (!dfly_draft(want[i].tok, want[i].pos, rows[i] - 1, floor[i], d, conf, err)) return false;
            for (size_t k = 0; k < d.size() && conf[k] >= floor[i]; ++k) drafts[i].push_back(d[k]);
        }
        return true;
    }
