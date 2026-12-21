// src/hy4/hy4_chats_test.inc - inside hy4_main.cpp: the driver of --chats-test, answers of several chats at once beside the
// same answers alone.  No server and no answer runs any of it.

// --chats N --chats-test "@a.ids;@b.ids" --gen N: greedy answers to fixed prompts, a chat each, by every way there is, in
// one start, so on one placement (HY4_HOT swaps only between a server's requests): each chat alone by Model::draft and
// Model::forward (today's way), each alone through the two stages, all of them one step after another, in HY4_CHATS_SEEDS
// (5) random orders with garbage in between, and overlapped, HY4_CHATS_ROUNDS (2) times.  0: every answer the same
int run_chats(hy4::Model& m, const std::string& spec, int gen, int n_draft, float floor, int n_chats) {
    std::string err;
    std::vector<std::vector<int>> P;
    for (size_t a = 0; a <= spec.size();) {
        const size_t b = std::min(spec.find(';', a), spec.size());
        P.push_back(parse_ids(spec.substr(a, b - a)));
        a = b + 1;
    }
    const int N = (int) P.size();
    auto fail = [&] {
        std::fprintf(stderr, "maya-hy4: chats: %s\n", err.c_str());
        return 1;
    };
    for (const auto& p : P)
        if (p.size() < 2 || N > n_chats || gen < 2) {
            err = "a prompt of 2 tokens or more for each of at most --chats chats, and --gen 2 or more";
            return fail();
        }
    auto env = [](const char* k, int d) {
        const char* v = std::getenv(k);
        return v && *v ? std::atoi(v) : d;
    };
    // (tests: HY4_CHATS_GEN / HY4_CHATS_DRAFT, a chat's own answer length and drafts: "200,40" / "5,0")
    auto own = [&](const char* k, int d) {
        const char* v = std::getenv(k);
        std::vector<int> x = v && *v ? parse_ids(v) : std::vector<int>();
        x.resize((size_t) N, d);
        return x;
    };
    std::vector<int> gens = own("HY4_CHATS_GEN", gen);
    const std::vector<int> nd = own("HY4_CHATS_DRAFT", n_draft);
    int eos = m.eos();   // (HY4_CHATS_BACK writes on past an answer's end: -1)
    const size_t V = (size_t) m.vocab();
    std::vector<float> lg(V * hy4::k::kMaxWin);
    Unpin lg_unpin{lg.data(), hy4::Model::pin(lg.data(), lg.size() * sizeof(float))};
    // (chat c's prompt from 0, its last token alone as the server reads it; the first token of the answer: tok)
    auto read = [&](int c, int& tok) {
        const std::vector<int>& p = P[(size_t) c];
        const int n = (int) p.size();
        if (!m.chat_bind(c, err) || !m.forward(p.data(), n - 1, 0, 0, nullptr, err) ||
            !m.forward(p.data() + n - 1, 1, n - 1, 1, lg.data(), err))
            return false;
        tok = argmax(lg.data(), (int) V);
        return true;
    };
    std::vector<std::vector<int>> want((size_t) N);
    std::vector<uint64_t> hash((size_t) N, 0);
    double t_today = 0;
    long long n_today = 0;
    // today's way: chat c's answer by Model::draft and Model::forward, one round after the other
    // (an answer on its way: tok drawn and not read, at pos.  Either way may go on with it)
    struct Live {
        int tok = -1;
        int64_t pos = 0;
        std::vector<int> out;          // (tok its last)
        uint64_t hash = hy4::kRowsHash;
        bool end = false;
    };
    const bool hashed = env("HY4_CHATS_HASH", 0) != 0;
    auto start = [&](int c, Live& a) {
        a = Live();
        if (!read(c, a.tok)) return false;
        a.pos = (int64_t) P[(size_t) c].size();
        a.out.assign(1, a.tok);
        a.end = a.tok == m.eos() || gens[(size_t) c] <= 1;
        return true;
    };
    // today's way for `rounds` rounds at most (the engine is bound to c)
    auto one_by_one = [&](int c, Live& a, long long rounds) {
        const int gen = gens[(size_t) c], n_draft = nd[(size_t) c];
        std::vector<int> d;
        std::vector<float> conf;
        for (; !a.end && rounds > 0; --rounds) {
            if (!m.draft(a.tok, a.pos, std::min(n_draft, gen - (int) a.out.size()), floor, d, conf, err)) return false;
            std::vector<int> win(1, a.tok);
            for (size_t i = 0; i < d.size() && conf[i] >= floor; ++i) win.push_back(d[i]);
            if (!m.forward(win.data(), (int) win.size(), a.pos, (int) win.size(), lg.data(), err)) return false;
            for (size_t i = 0;; ++i) {   // (a kept row each: rows of drafts not kept are not hashed, Rows may offer fewer)
                if (hashed) a.hash = hy4::rows_hash(lg.data() + i * V, V, a.hash);
                a.tok = argmax(lg.data() + i * V, (int) V);
                a.out.push_back(a.tok);
                ++a.pos;
                a.end = a.tok == eos || (int) a.out.size() >= gen;
                if (a.end || i + 1 >= win.size() || win[i + 1] != a.tok) break;
            }
        }
        return true;
    };
    auto today = [&](int c, std::vector<int>& out) {
        Live a;
        if (!start(c, a)) return false;
        const double t0 = now();
        if (!one_by_one(c, a, LLONG_MAX)) return false;
        t_today += now() - t0;
        n_today += (long long) a.out.size() - 1;
        m.answered(a.pos);   // (HY4_HOT: the last window's kept rows counted)
        out = std::move(a.out);
        return true;
    };
    // (HY4_CHATS_FIT=n: n answers of every chat first, HY4_HOT's swaps after each as a server makes them: a placement
    //  that knows the texts.  None after that: one placement for all that follows)
    if (env("HY4_CHATS_FIT", 0) > 0 || env("HY4_CHATS_SPEED", 0) > 0) (void) m.settle(600.0);
    for (int i = 0; i < env("HY4_CHATS_FIT", 0); ++i)
        for (int c = 0; c < N; ++c) {
            std::vector<int> out;
            if (!today(c, out)) return fail();
            m.idle();
        }
    if (env("HY4_CHATS_FIT", 0) > 0) (void) m.settle(600.0);   // (the pages of the experts that moved)
    t_today = 0, n_today = 0;
    const long long ex0 = (long long) m.stats().experts, cpu0 = (long long) m.stats().cpu_experts;
    // (what HY4_HOT counts for the swaps: the same picks whichever way the answers were made)
    auto since = [&](const std::vector<uint32_t>& a) {
        std::vector<uint32_t> b = hy4::ChatsProbe::picks(m);
        for (size_t i = 0; i < b.size() && i < a.size(); ++i) b[i] -= a[i];
        return b;
    };
    // (a job that goes on with the answer `l` of chat c, for `rounds` rounds at most; 0: to its end)
    auto job_of = [&](int c, Live& l, long long rounds) {
        hy4::ChatJob j;
        j.chat = c, j.tok = l.tok, j.pos = l.pos, j.n_draft = nd[(size_t) c], j.floor = floor, j.hash = l.hash;
        j.park_after = rounds;
        const int gen = gens[(size_t) c];
        j.drafts = [&l, gen] { return gen - (int) l.out.size(); };
        j.accept = [&l, gen, &eos, V](const float* rows, const int* ids, int T, int& kept, int& next) {
            for (kept = 1;; ++kept) {
                next = argmax(rows + (size_t) (kept - 1) * V, (int) V);
                l.out.push_back(next);
                if (next == eos || (int) l.out.size() >= gen) return false;
                if (kept >= T || ids[kept] != next) return true;
            }
        };
        return j;
    };
    // (HY4_CHATS_BACK=60,800: a chat goes BACK over an answer.  Its prompt but the last HY4_CHATS_BACK_NEW tokens (560) is
    //  read, so many tokens are written, then those 560 are read at the prompt's cut.  The logits of the first and the last
    //  of them, and 50 tokens with theirs, have to be the ones of a chat that wrote nothing: after one token, after the answer
    //  alone, and after the answer beside the other chat, which writes on.  Then a row before the cut is spoilt: it has to show)
    if (const char* const bv = std::getenv("HY4_CHATS_BACK"); bv && *bv) {
        const int more = env("HY4_CHATS_BACK_NEW", 560);
        if (!hashed || N != 2 || more < 2 || std::any_of(P.begin(), P.end(), [&](const auto& p) { return (int) p.size() < more + 8; })) {
            err = "HY4_CHATS_BACK needs HY4_CHATS_HASH=1 and two prompts longer than HY4_CHATS_BACK_NEW";
            return fail();
        }
        (void) m.settle(600.0);
        auto cut = [&](int c) { return (int) P[(size_t) c].size() - more; };
        auto read_cut = [&](int c, Live& l) {
            const std::vector<int>& p = P[(size_t) c];
            l = Live();
            if (!m.chat_bind(c, err) || !m.forward(p.data(), cut(c) - 1, 0, 0, nullptr, err) ||
                !m.forward(p.data() + cut(c) - 1, 1, cut(c) - 1, 1, lg.data(), err))
                return false;
            l.tok = argmax(lg.data(), (int) V);
            l.pos = cut(c);
            l.out.assign(1, l.tok);
            return true;
        };
        struct Back {
            uint64_t first = 0, last = 0, hash = 0;
            std::vector<int> out;
            bool held = true;   // (false: too far back, the engine says so)
            bool operator==(const Back& b) const { return first == b.first && last == b.last && hash == b.hash && out == b.out; }
        };
        auto back = [&](int c, Back& b, int at) {
            const std::vector<int>& p = P[(size_t) c];
            b = Back();
            if (!m.chat_bind(c, err)) return false;
            if (!m.resumable(at)) {
                b.held = false;
                return true;
            }
            if (!m.forward(p.data() + at, 1, at, 1, lg.data(), err)) return false;
            b.first = hy4::rows_hash(lg.data(), V, hy4::kRowsHash);
            if (!m.forward(p.data() + at + 1, more - 1, at + 1, 1, lg.data(), err)) return false;
            b.last = hy4::rows_hash(lg.data(), V, hy4::kRowsHash);
            Live l;
            l.tok = argmax(lg.data(), (int) V);
            l.pos = at + more;
            l.out.assign(1, l.tok);
            eos = m.eos();
            gens[(size_t) c] = 50;
            if (!one_by_one(c, l, LLONG_MAX)) return false;
            m.answered(l.pos);
            b.out = std::move(l.out);
            b.hash = l.hash;
            return true;
        };
        auto write = [&](int c, int n, bool beside) {
            Live l[2];
            eos = -1;
            gens[(size_t) c] = n + 1;         // (the first one is the prompt's: n are written)
            gens[(size_t) (1 - c)] = n + 201;
            if (!read_cut(c, l[c])) return false;
            if (!beside) {
                const bool ok = one_by_one(c, l[c], LLONG_MAX);
                m.answered(l[c].pos);
                return ok;
            }
            if (!read_cut(1 - c, l[1 - c])) return false;
            std::vector<hy4::ChatJob> jobs;
            for (int i = 0; i < 2; ++i) jobs.push_back(job_of(i, l[i], 0));
            return m.chats_go(jobs, hy4::ChatRun::kOverlap, 0, err);
        };
        int wrong = 0, found = 0, far = 0;
        // (HY4_CHATS_BACK_EDGE=n: the second chat alone, to the edge of its rings.  It writes 40, 41, .. tokens beside the other
        //  one, n times, then goes back as far as the engine lets it, up to 2,049: into its prompt.  Against the same step back
        //  with nothing written.  Dropped drafts at the end make the way shorter, so some have to be)
        if (const int edge = env("HY4_CHATS_BACK_EDGE", 0); edge > 0) {
            const int most = (int) m.chat_back(1) + 1;   // (the engine's own limit, the server stays one below it)
            int shorter = 0;
            if (cut(1) < most + 600) {
                err = "HY4_CHATS_BACK_EDGE: the second prompt is too short";
                return fail();
            }
            for (int i = 0; i < edge; ++i) {
                const int n = 40 + i;
                Back plain, b;
                Live l;
                if (!write(1, n, true) || !m.chat_bind(1, err)) return fail();
                int d = most + 1;   // (one more than it may: has to be refused)
                while (d > most - 16 && !m.resumable(cut(1) + n - d)) --d;
                const int at = cut(1) + n - d;
                if (!back(1, b, at) || !read_cut(1, l) || !back(1, plain, at)) return fail();
                const bool same = b.held && plain.held && d <= most && b == plain;
                wrong += !same;
                shorter += d < most;
                std::printf("EDGE %d written, %d back (of %d):%s\n", n, d, most, same ? " same" : !b.held ? " too far back" : " OTHER LOGITS");
                std::fflush(stdout);
            }
            std::printf("EDGE %s, %d of %d ways shorter by dropped drafts\n", wrong ? "NOT THE SAME" : "every time the same", shorter, edge);
            return wrong ? 1 : 0;
        }
        for (int c = 0; c < 2; ++c) {
            Back fresh, one, b;
            Live l;
            if (!read_cut(c, l) || !back(c, fresh, cut(c)) || !write(c, 1, false) || !back(c, one, cut(c))) return fail();
            wrong += !(fresh == one);
            std::printf("BACK chat %d, %d tokens read to the cut, %d new: after one token%s\n", c, cut(c), more, fresh == one ? " same" : " OTHER LOGITS");
            for (int n : parse_ids(bv)) {
                std::printf("BACK chat %d over %d tokens:", c, n);
                for (const bool beside : {false, true}) {
                    if (!write(c, n, beside) || !back(c, b, cut(c))) return fail();
                    far += !b.held;
                    wrong += b.held && !(b == fresh);
                    std::printf(" written %s%s%s", beside ? "beside the other" : "alone",
                                !b.held ? " too far back" : b == fresh ? " same" : b.first != fresh.first ? " OTHER LOGITS from the first new token" : " OTHER LOGITS",
                                beside ? "\n" : ",");
                }
                std::fflush(stdout);
            }
            if (!write(c, 60, true) || !m.chat_bind(c, err) || !hy4::ChatsProbe::spoil_row(m, cut(c) - 5, cut(c) + 2, err) || !back(c, b, cut(c))) return fail();
            found += !(b == fresh);
            std::printf("BACK chat %d, a row before the cut spoilt: %s\n", c, b == fresh ? "NOT SEEN" : "found");
        }
        std::printf("BACK %s, %d times too far back\n", wrong || found != 2 ? "NOT THE SAME" : "every time the same", far);
        return wrong || found != 2 ? 1 : 0;
    }
    // (HY4_CHATS_MOVES=n: experts move while the answers are on their way.  Every chat makes n rounds and stands still, at
    //  most HY4_CHATS_MOVES_MOST swaps, and so on.  HY4_CHATS_MOVES_HOW=0: the rounds one chat after the other by forward,
    //  1: both at once, 2: by steps on one thread.  A start does one of them, from the list it was given: the lines MOVES of
    //  two starts have to be equal - tokens, logits, swaps, every expert's slot and score)
    if (const int every = env("HY4_CHATS_MOVES", 0); every > 0) {
        const int way = env("HY4_CHATS_MOVES_HOW", 0), most = env("HY4_CHATS_MOVES_MOST", 200);
        if (!hashed || !m.can_swap()) {
            err = "HY4_CHATS_MOVES needs HY4_CHATS_HASH=1 and HY4_HOT's swaps";
            return fail();
        }
        (void) m.settle(600.0);
        std::vector<Live> a((size_t) N);
        for (int c = 0; c < N; ++c) {
            if (!start(c, a[(size_t) c])) return fail();
            m.answered(a[(size_t) c].pos);
        }
        const long long before = m.swaps();
        int points = 0;
        double longest = 0, all_s = 0;
        for (;;) {
            std::vector<hy4::ChatJob> jobs;
            for (int c = 0; c < N; ++c) {
                Live& l = a[(size_t) c];
                if (l.end) continue;
                if (way == 0) {
                    if (!m.chat_bind(c, err) || !one_by_one(c, l, every)) return fail();
                    m.answered(l.pos);
                } else {
                    jobs.push_back(job_of(c, l, every));
                }
            }
            if (!jobs.empty() && !m.chats_go(jobs, way == 1 ? hy4::ChatRun::kOverlap : hy4::ChatRun::kSerial, 0, err)) return fail();
            for (const hy4::ChatJob& j : jobs) {
                Live& l = a[(size_t) j.chat];
                l.tok = j.tok, l.pos = j.pos, l.hash = j.hash, l.end = j.ended;
            }
            if (std::all_of(a.begin(), a.end(), [](const Live& l) { return l.end; })) break;
            const double t0 = now();
            if (!m.swap_inside(-1, most, err)) return fail();
            const double s = now() - t0;
            longest = std::max(longest, s), all_s += s;
            ++points;
        }
        std::printf("MOVES");
        for (int c = 0; c < N; ++c) {
            uint64_t h = hy4::kRowsHash;
            for (int t : a[(size_t) c].out) h = (h ^ (uint32_t) t) * 1099511628211ull;
            std::printf(" chat %d: %zu tokens %016llx logits %016llx,", c, a[(size_t) c].out.size(), (unsigned long long) h,
                        (unsigned long long) a[(size_t) c].hash);
        }
        std::printf(" %lld swaps at %d points, placement and scores %016llx\n", m.swaps() - before, points,
                    (unsigned long long) hy4::ChatsProbe::place(m));
        std::printf("MOVED way %d: a point %.1f ms, the longest %.1f ms\n", way, 1e3 * all_s / std::max(1, points), 1e3 * longest);
        return 0;
    }
    const std::vector<uint32_t> picks0 = hy4::ChatsProbe::picks(m);
    for (int c = 0; c < N; ++c) {
        if (!today(c, want[(size_t) c])) return fail();
    }
    const std::vector<uint32_t> picks = since(picks0);
    double alone = (double) n_today / t_today;
    const long long ex = (long long) m.stats().experts - ex0, cpu = (long long) m.stats().cpu_experts - cpu0;
    std::printf("CHATS today, one after the other: %.1f tok/s, %.1f%% of the experts on the CPU lane\n", alone,
                ex > 0 ? 100.0 * (double) cpu / (double) ex : 0.0);
    int bad = 0;
    auto go = [&](const char* name, const std::vector<int>& who, hy4::ChatRun how, uint64_t seed, bool first) {
        std::vector<hy4::ChatJob> jobs;
        std::vector<Live> a((size_t) N);
        std::vector<double> done((size_t) N, 0.0);
        const std::vector<uint32_t> p0 = hy4::ChatsProbe::picks(m);
        double t0 = 0, both = 0;       // (both: until the first chat's end, all of them write)
        long long n_both = 0;
        for (int c : who) {
            Live& l = a[(size_t) c];
            if (!start(c, l)) return false;
            if (l.end) continue;       // (its first token was its last)
            jobs.push_back(job_of(c, l, 0));
            jobs.back().accept = [&, c, accept = jobs.back().accept](float* rows, const int* ids, int T, int& kept, int& next) {
                if (accept(rows, ids, T, kept, next)) return true;
                done[(size_t) c] = now() - t0;
                if (both == 0) {
                    both = done[(size_t) c];
                    for (int k : who) n_both += (long long) a[(size_t) k].out.size() - 1;
                }
                return false;
            };
        }
        const long long ex0 = (long long) m.stats().experts, cpu0 = (long long) m.stats().cpu_experts;
        t0 = now();
        if (!m.chats_go(jobs, how, seed, err)) return false;
        const double s = now() - t0;
        if (env("HY4_CHATS_SPEED", 0) > 0) {
            std::printf("SPEED %s: while all wrote %.1f tok/s", name, both > 0 ? (double) n_both / both : 0.0);
            for (const hy4::ChatJob& j : jobs) std::printf(", chat %d %.1f rounds/s", j.chat, (double) j.rounds / std::max(1e-9, done[(size_t) j.chat]));
            std::printf("\n");
        }
        long long n = 0, kept = 0, off = 0, rounds = 0;
        for (const hy4::ChatJob& j : jobs) a[(size_t) j.chat].hash = j.hash, kept += j.kept, off += j.offered, rounds += j.rounds;
        std::string ok;
        for (const int k : who) {
            const size_t c = (size_t) k;
            if (first) hash[c] = a[c].hash;
            const bool same = a[c].out == want[c], bits = a[c].hash == hash[c];
            bad += !same + !bits;
            ok += same && bits ? " same" : same ? " OTHER LOGITS" : " OTHER TOKENS";
            n += (long long) a[c].out.size() - 1;
        }
        if ((int) who.size() == N && !picks.empty()) {
            const std::vector<uint32_t> p = since(p0);
            size_t layers = 0;
            const size_t ne = p.size() / (size_t) std::max(1, hy4::ChatsProbe::layers(m));
            for (size_t l = 0; ne > 0 && l < p.size() / ne; ++l)
                layers += !std::equal(p.begin() + (std::ptrdiff_t) (l * ne), p.begin() + (std::ptrdiff_t) ((l + 1) * ne),
                                      picks.begin() + (std::ptrdiff_t) (l * ne));
            bad += layers > 0;
            ok += layers > 0 ? " PICKS MISSING in " + std::to_string(layers) + " layers" : std::string(", picks compared");
        } else if ((int) who.size() == N) {
            ok += ", picks NOT compared (HY4_HOT is off)";
        }
        std::printf("CHATS %s, %zu chats, seed %llu:%s; %.1f tok/s in all (%.2f of today), first end after %.2f s of %.2f; %lld "
                    "rounds, %lld of %lld drafts kept, %.1f%% of the experts on the CPU lane\n", name, who.size(), (unsigned long long) seed, ok.c_str(),
                    (double) n / s, (double) n / s / alone, both, s, rounds, kept, off,
                    100.0 * (double) ((long long) m.stats().cpu_experts - cpu0) /
                        (double) std::max(1LL, (long long) m.stats().experts - ex0));
        std::fflush(stdout);
        return true;
    };
    std::vector<int> all;
    for (int c = 0; c < N; ++c) all.push_back(c);
    if (const int rounds = env("HY4_CHATS_SPEED", 0); rounds > 0) {   // (both ways in turn, nothing else: for times)
        for (int c : all) hash[(size_t) c] = hy4::kRowsHash;
        for (int i = 0; i < rounds; ++i) {
            t_today = 0, n_today = 0;
            for (int c : all) {
                std::vector<int> out;
                if (!today(c, out)) return fail();
                bad += out != want[(size_t) c];
            }
            alone = (double) n_today / t_today;
            std::printf("CHATS round %d: today, one after the other: %.1f tok/s in %.2f s\n", i, alone, t_today);
            if (!go("overlapped", all, hy4::ChatRun::kOverlap, 0, false)) return fail();
        }
        std::printf("CHATS %s\n", bad ? "NOT THE SAME" : "every answer the same");
        return bad ? 1 : 0;
    }
    const bool staged = hy4::ChatsProbe::staged(m);
    if (!staged)
        std::printf("CHATS one GPU: 'alone by stages' is each chat as one request through the Rows runner, 'in turns' and "
                    "'shuffled with garbage' are skipped (no stages to take turns on)\n");
    for (int c = 0; c < N; ++c) {
        if (!go("alone by stages", {c}, hy4::ChatRun::kSerial, 0, true)) return fail();
    }
    // (HY4_CHATS_HAND=n: the answers handed from one way to the other and back in the middle - after 1, 2, 3 rounds each
    //  time, then n times after 1 to 12 at random, and n times parked by a flag at a moment nobody chose.  Chat 1 comes
    //  later than chat 0, the runner takes the tokens by its call backs)
    if (const int hand = env("HY4_CHATS_HAND", 0); hand > 0) {
        for (int h = 0; h < 3 + 2 * hand; ++h) {
            std::mt19937_64 rng((uint64_t) h);
            const bool flag = h >= 3 + hand;
            auto some = [&] { return h < 3 ? (long long) h + 1 : 1 + (long long) (rng() % 12); };
            std::vector<Live> a((size_t) N);
            long long n_hand = 0, n_both = 0;
            int in = 1;
            if (!start(0, a[0])) return fail();
            for (;;) {
                for (int c = 0; c < in; ++c)
                    if (!a[(size_t) c].end && (!m.chat_bind(c, err) || !one_by_one(c, a[(size_t) c], some()))) return fail();
                if (in < N) {
                    if (!start(in, a[(size_t) in])) return fail();
                    ++in;
                }
                std::vector<hy4::ChatJob> jobs;
                for (int c = 0; c < in; ++c) {
                    Live& l = a[(size_t) c];
                    if (l.end) continue;
                    jobs.push_back(job_of(c, l, flag ? 0 : some()));
                }
                if (jobs.empty()) break;
                std::atomic<bool> pause{false};
                std::thread t;
                if (flag) t = std::thread([&pause, us = rng() % 150000] {
                    std::this_thread::sleep_for(std::chrono::microseconds(us));
                    pause.store(true);
                });
                const bool ok = m.chats_go(jobs, hy4::ChatRun::kOverlap, 0, err, &pause);
                if (t.joinable()) t.join();
                if (!ok) return fail();
                for (const hy4::ChatJob& j : jobs) {
                    Live& l = a[(size_t) j.chat];
                    l.tok = j.tok, l.pos = j.pos, l.hash = j.hash, l.end = j.ended;
                    if (!j.ended && !j.parked) {
                        err = "a chat neither parked nor at its end";
                        return fail();
                    }
                    n_both += j.rounds;
                }
                n_hand += 1;
            }
            std::string ok;
            for (int c = 0; c < N; ++c) {
                const bool same = a[(size_t) c].out == want[(size_t) c], bits = a[(size_t) c].hash == hash[(size_t) c];
                bad += !same + !bits;
                ok += same && bits ? " same" : same ? " OTHER LOGITS" : " OTHER TOKENS";
            }
            std::printf("CHATS handed over %s %d:%s; %lld times, %lld rounds by the runner\n",
                        flag ? "by a flag," : h < 3 ? "after rounds:" : "at random,", h < 3 ? h + 1 : h, ok.c_str(), n_hand, n_both);
            std::fflush(stdout);
        }
        // (one chat stopped by its own flag while the other writes: that one's answer whole, the stopped one's a beginning)
        for (int c = 0; c < N && N > 1; ++c) {
            std::vector<hy4::ChatJob> jobs;
            std::vector<Live> a((size_t) N);
            std::atomic<bool> stop{false};
            for (int k = 0; k < N; ++k) {
                if (!start(k, a[(size_t) k])) return fail();
                if (a[(size_t) k].end) continue;
                jobs.push_back(job_of(k, a[(size_t) k], 0));
                if (k == c)
                    jobs.back().accept = [&stop, accept = jobs.back().accept](float* rows, const int* ids, int T, int& kept, int& next) {
                        return accept(rows, ids, T, kept, next) && !stop.load();
                    };
            }
            std::thread t([&] {
                std::this_thread::sleep_for(std::chrono::milliseconds(300));
                stop.store(true);
            });
            const bool ok = m.chats_go(jobs, hy4::ChatRun::kOverlap, 0, err);
            t.join();
            if (!ok) return fail();
            bool good = true;
            for (int k = 0; k < N; ++k) {
                const std::vector<int>&o = a[(size_t) k].out, &w = want[(size_t) k];
                good = good && o.size() <= w.size() && std::equal(o.begin(), o.end(), w.begin()) && (k == c || o.size() == w.size());
            }
            // (the stopped chat read again and answered by today's way: nothing of the stop is left in it)
            std::vector<int> out;
            if (!today(c, out)) return fail();
            good = good && out == want[(size_t) c];
            bad += !good;
            std::printf("CHATS chat %d stopped after %zu of %zu tokens:%s\n", c, a[(size_t) c].out.size(), want[(size_t) c].size(),
                        good ? " same" : " NOT THE SAME");
        }
        std::printf("CHATS %s\n", bad ? "NOT THE SAME" : "every answer the same");
        return bad ? 1 : 0;
    }
    if (staged && !go("in turns", all, hy4::ChatRun::kSerial, 0, false)) return fail();
    for (int i = 1; staged && i <= env("HY4_CHATS_SEEDS", 5); ++i)
        if (!go("shuffled with garbage", all, hy4::ChatRun::kShuffle, (uint64_t) i, false)) return fail();
    for (int i = 0; i < env("HY4_CHATS_ROUNDS", 2); ++i)
        if (!go("overlapped", all, hy4::ChatRun::kOverlap, 0, false)) return fail();
    std::printf("CHATS %s\n", bad ? "NOT THE SAME" : "every answer the same");
    return bad ? 1 : 0;
}
