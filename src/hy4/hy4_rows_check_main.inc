// src/hy4/hy4_rows_check_main.inc - inside hy4_main.cpp: the driver of --rows-check, tests only (Model::rows_check).

// --chats N --rows-check "@a.ids;@b.ids;...": each ids file read alone into a chat of its own, its last rows held back
// (HY4_ROWS_CHECK_ROWS "1,7,3,5": request i's rows, 1 each by default - its token, then its drafts, teacher forced: every
// arm reads the same ids), then ONE Rows window of every request's held-back rows against each request alone,
// every layer's attention out, the cache rows and the logits bitwise.  0: the same, 1: not, 2: no check (the reason on
// stderr)
int run_rows_check(hy4::Model& m, const std::string& spec) {
    std::string err;
    std::vector<std::vector<int>> P;
    for (size_t a = 0; a <= spec.size();) {
        const size_t b = std::min(spec.find(';', a), spec.size());
        P.push_back(parse_ids(spec.substr(a, b - a)));
        a = b + 1;
    }
    const int N = (int) P.size();
    const char* rs = std::getenv("HY4_ROWS_CHECK_ROWS");
    std::vector<int> K = rs && *rs ? parse_ids(rs) : std::vector<int>();
    K.resize((size_t) N, 1);
    int sum = 0;
    for (int i = 0; i < N; ++i) {
        sum += K[(size_t) i];
        if (K[(size_t) i] < 1 || P[(size_t) i].size() < (size_t) K[(size_t) i] + 2) err = "request " + std::to_string(i) +
                                                                                        ": a prompt of 2 tokens or more beside its rows, 1 row or more";
    }
    if (N < 2 || N > m.chats_room())
        err = "2 requests or more, at most the chats this load holds (" + std::to_string(m.chats_room()) + ")" +
              (m.chats_note().empty() ? std::string() : ": " + m.chats_note());
    if (sum > hy4::k::kMaxWin) err = std::to_string(sum) + " rows: " + std::to_string(hy4::k::kMaxWin) + " at most";
    if (!err.empty()) {
        std::fprintf(stderr, "maya-hy4: rows check: %s\n", err.c_str());
        return 2;
    }
    std::vector<std::vector<int>> win;
    std::vector<int64_t> pos;
    for (int i = 0; i < N; ++i) {
        const std::vector<int>& p = P[(size_t) i];
        const int n = (int) p.size() - K[(size_t) i];
        if (!m.chat_bind(i, err) || !m.forward(p.data(), n, 0, 0, nullptr, err)) {
            std::fprintf(stderr, "maya-hy4: rows check: request %d's prompt: %s\n", i, err.c_str());
            return 2;
        }
        win.emplace_back(p.begin() + n, p.end());
        pos.push_back(n);
        std::printf("rows check: request %d read alone into chat %d, %d tokens, its window of %d rows at %d\n", i, i, n,
                    K[(size_t) i], n);
    }
    const int rc = m.rows_check(win, pos, err);
    if (rc < 0) {
        std::fprintf(stderr, "maya-hy4: %s\n", err.c_str());
        return 2;
    }
    std::fflush(stdout);
    return rc;
}
