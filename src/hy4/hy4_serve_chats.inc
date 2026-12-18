// src/hy4/hy4_serve_chats.inc - inside hy4_main.cpp: --serve with --parallel N, several conversations at once on one GPU or on
// a layer split of two (hy4_chats.hpp).  serve/server.py's protocol for several requests, as maya-mm3 has it: READY ... multi=N,
// each GEN / GENI line carries rid=<id>, every line a request causes carries it behind its keyword, STOP <rid> ends that
// request alone, STOP and WRAP are for all.
//
// A request alone runs as in serve(): one round after the other, HY4_AHEAD and all.  While several write, Model::chats_go
// runs their rounds together.  The change from one to the other is always at one point of an answer: its next token is written
// and not read yet (hy4::Answer::shown).  The windows are cut alike in both, so the same request gives the same tokens
// either way as long as no expert moves - a next turn too, alone or not, while its conversation keeps its place in the caches
// (read again from its start it is cut elsewhere, which rounds differently), but not always those of --parallel 1 (finish()
// says why: the last token of the answer before it is read again here).  Experts move when nobody else writes: after an
// answer, and inside one that is alone.
// While several write as well (HY4_CHATS_MOVE=0: not) - at a point of any of them all stop, the experts they used move, all
// go on.  An answer then depends on what was written beside it and cannot be repeated.
//
// Kept conversations (MAYA_HY4_SLOT_KEEP) are one list for all: a request that does not go on with what its conversation
// holds sets that aside and takes its own back.  Only a conversation nobody writes in is touched, and no stage runs meanwhile.
//
// Not here yet, each said in one line: pictures beside another conversation (the request waits until it is alone), and
// everything Model::chats_why_not names (then: one request at a time, serve()).

struct ChatGen {
    int rid = -1, chat = -1;
    bool pics_in = false;              // (pictures in its prompt: it runs alone)
    bool done = false, told = false;   // (told: that it waits)
    bool apart = false;                // (its read between the answers' windows was refused: read as before)
    hy4::Lines::Flags on;              // (its STOP and WRAP)
    hy4::Answer ans;                   // (ans.r: the request)
    std::vector<Pic> pics;
    size_t n_prompt = 0, from = 0;
    double t0 = 0, t1 = 0;
    long long ex0 = 0, cpu0 = 0;       // (the engine's counts when its answer began: shared with the other one's)
};
// the room an answer needs at least in a conversation's context, or all it asked for if that is less (a client without a
// limit asks for the rest of the engine's context, more than the second one has)
constexpr long long kLeastRoom = 8192;   // (MAYA_HY4_MULTI_ROOM)
constexpr long long kCtxSlack = 8;     // (serve/server.py's CTX_SLACK: it asks for the context less this and the prompt then)
// a request that waits in here is told of so often, in seconds (serve/server.py ends one it hears nothing of for 900)
#ifndef HY4_WAITS_EVERY
#define HY4_WAITS_EVERY 60.0
#endif

int serve_chats(hy4::Model& m, const std::vector<int>& eos, int n_draft, float floor0, int n_chats,
                const std::string& pack) {
    serve_header(m, n_draft);
    Slots slots(m);
    slots.start(pack);   // (MAYA_HY4_SLOT_KEEP: off unless set - its notes before READY)
    std::printf("NOTE --parallel %d: the first conversation may have %lld tokens, each other one %lld\n", n_chats,
                (long long) m.chat_ctx(0), (long long) m.chat_ctx(1));
    std::printf("READY %lld stop multi=%d\n", (long long) m.max_ctx(), n_chats);
    std::fflush(stdout);
#if defined(SIGPIPE)
    std::signal(SIGPIPE, SIG_IGN);
#endif
    hy4::Lines& in = *new hy4::Lines;   // (never freed: serve()'s reason)
    in.several = true;
    in.start([](char* p, size_t n) { return (long) mm3::os::read_stdin(p, n); });

    struct Conv {
        std::vector<int> state;        // the tokens in its caches, positions 0 ..
        std::vector<Held> held;        // the pictures in them
        bool busy = false, dirty = false;   // (dirty: changed since it was taken back or set aside, Slots::put)
        unsigned long long used = 0;
        SlotTurn turn;                 // (what Slots knows of it)
    };
    std::vector<Conv> conv((size_t) n_chats);
    std::vector<std::unique_ptr<ChatGen>> run;
    std::atomic<int> n_joined{0};      // (answers that joined the running ones and are not in `run` yet: the STAT line's)
    std::deque<std::unique_ptr<ChatGen>> waiting;   // (in the order they came: one behind takes only what those ahead cannot use)
    std::mutex wait_mu;                // (waiting's: a request read between the answers' windows changes it while they write)
    PicKeep pic_keep;
    hy4::InsidePoints inside;   // (HY4_HOT_INSIDE, or what two_move takes where it is not set)
    int inside_most = serve_settings(pic_keep, inside);
    const bool move_two = [&] {        // (HY4_CHATS_MOVE)
        const char* e = std::getenv("HY4_CHATS_MOVE");
        const bool on = hy4::two_move(e, std::getenv("HY4_HOT_INSIDE"), std::getenv("HY4_HOT_INSIDE_SWAPS"), inside, inside_most) && m.can_swap();
        if (!on && (!e || std::atoi(e) == 0)) return false;   // (not asked for: nothing to say)
        std::printf("NOTE HY4_CHATS_MOVE%s\n", on ? ": experts move while several answers are written, the same request is not repeated word for word (0: they do not)"
                                                  : " is off: it needs HY4_HOT_INSIDE's points and an engine that moves experts");
        std::fflush(stdout);
        return on;
    }();
    long long two_points = 0, two_moved = 0, two_put_off = 0;
    double two_ms = 0;                 // (the longest of those pauses)
    const size_t V = (size_t) m.vocab();
    std::vector<float> lg(V * (size_t) (n_draft + 1));
    Unpin lg_unpin{lg.data(), hy4::Model::pin(lg.data(), lg.size() * sizeof(float))};
    unsigned long long counter = 0, clock = 0;
    const int64_t ring0 = m.ring_rows();   // (the first conversation's: it is bound)
    const long long least_room = [] {
        const char* e = std::getenv("MAYA_HY4_MULTI_ROOM");
        return e && *e ? std::max(0LL, std::atoll(e)) : kLeastRoom;
    }();

    // ---- what goes out.  One printf a line: while two write, the token lines come from the second stage's thread
    std::atomic<long long> out_n{0};   // (tokens since the engine was last idle, of all requests: the token lines' thread)
    double busy_t0 = 0, hit = 1.0, cpu_tok = 0;
    long long busy_ex = 0, busy_cpu = 0;
    auto counts = [&] {                // (the STAT line's shares of experts: read only while no stage runs)
        const long long ex = (long long) m.stats().experts - busy_ex, cpu = (long long) m.stats().cpu_experts - busy_cpu;
        if (ex > 0) hit = 1.0 - (double) cpu / (double) ex;
        if (out_n.load() > 0) cpu_tok = (double) cpu / (double) out_n.load();
    };
    auto stat_line = [&] {
        const double ms = now() * 1e3 - busy_t0, n = (double) std::max(1LL, out_n.load());
        std::printf("STAT tok_s=%.2f ms_tok=%.2f vram_hit=%.4f cpu=%.3f active=%zu\n", ms > 0 ? 1000.0 * n / ms : 0.0, ms / n, hit,
                    cpu_tok, run.size() + (size_t) n_joined.load());
    };
    // the requests that wait.  (No count in the line: the page would show a prompt read at 0%.  `waiting` changes only while
    // neither a stage nor a prompt runs, so whichever thread writes the tokens may look)
    double waits_at = 0;
    auto waits = [&] {
        std::lock_guard<std::mutex> lk(wait_mu);
        if (waiting.empty() || now() - waits_at < HY4_WAITS_EVERY) return;
        waits_at = now();
        for (const auto& w : waiting) std::printf("PP %d waits\n", w->rid);
    };
    auto tell_of = [&](ChatGen& g) {
        return [&, rid = g.rid](int t) {
            std::printf("T %d %d\n", rid, t);
            if (++out_n % 8 == 0) stat_line(), waits();
            std::fflush(stdout);
        };
    };
    auto say_err = [&](const ChatGen& g, std::string why) {
        std::replace(why.begin(), why.end(), '\n', ' ');
        std::printf("ERR %d %s\n", g.rid, why.c_str());
        std::fprintf(stderr, "hy4: request %d: %s\n", g.rid, why.c_str());
    };
    // a request that ends before its answer began
    auto no_answer = [&](ChatGen& g, double ms) {
        std::printf("DONE %d 0 %zu %.1f 0.0 cancel 0 0 %zu 0 0\n", g.rid, g.ans.r.ids.size(), ms, g.from);
        std::fflush(stdout);
        in.leave(g.rid);
        g.done = true;
    };
    // the engine's state unknown after a swap that failed half way (HY4_HOT): said, then the end, as in serve()
    auto end_if_broken = [&] {
        if (m.broken().empty()) return;
        say_end(m);
        for (const auto& g : run)
            if (!g->done) no_answer(*g, 0.0);
        after_end();
    };

    // ---- the conversations
    // (which one the engine works on is asked of the engine each time: chats_go can fail before or after it changes it)
    auto settle = [&] {   // (the bound one's last window: its kept rows, for HY4_HOT)
        if (const int b = m.chat_bound(); b >= 0) m.answered((int64_t) conv[(size_t) b].state.size());
    };
    auto bind = [&](int c, std::string& err) {
        if (c == m.chat_bound()) return true;
        settle();
        return m.chat_bind(c, err);
    };
    auto asked_of = [](const ChatGen& g) {
        std::vector<Held> v;
        for (const Pic& x : g.pics) v.push_back({x.start, x.hash});
        return v;
    };
    // the tokens of the request that conversation c holds already (its last one is always read again)
    auto shared = [&](const ChatGen& g, const Conv& C) {
        const std::vector<int>& ids = g.ans.r.ids;
        return shared_start(C.state, C.held, ids, asked_of(g), std::max<size_t>(1, ids.size()) - 1);
    };
    // (MAYA_HY4_SLOT_KEEP) Slots set for conversation c: the later ones have shorter rings and no restore points
    auto slots_of = [&](size_t c) {
        static_cast<SlotTurn&>(slots) = conv[c].turn;
        slots.rows = c > 0 ? m.chat_back((int) c) + 512 : ring0;
        slots.points = c == 0;
        slots.ctx = c > 0 ? m.chat_ctx((int) c) : 0;
    };
    // ... the request's tokens a kept one would bring into conversation c
    auto kept_for = [&](const ChatGen& g, size_t c) {
        size_t len = 0;
        slots_of(c);
        if (slots.on && g.ans.r.ids.size() > 1) (void) slots.find(g.ans.r.ids, asked_of(g), len);
        return len;
    };
    // ... and those another free conversation would, set aside (a chat that has outgrown the second one's context): all of it, or
    // all but a part of its last answer - stopped, or sent back otherwise - where the rings of both reach that far back
    auto moves_to = [&](const ChatGen& g, size_t o, size_t c) -> size_t {
        const size_t n = conv[o].state.size(), last = conv[o].turn.last;
        if (!slots.on || o == c || conv[o].busy || n < slots.min_tokens || (int64_t) n > m.chat_ctx((int) c)) return 0;
        const size_t from = shared(g, conv[o]);
        const int64_t back = std::min(m.chat_back((int) o), m.chat_back((int) c)) - n_draft - 1;   // (dropped drafts cost rows too)
        return from == n || (last > 1 && from + 1 >= last && (int64_t) (n - from) <= back) ? from : 0;
    };
    // the tokens of it that conversation c can go on behind (further back than its rings, and without restore points: none)
    auto usable = [&](const ChatGen& g, size_t c) -> size_t {
        const size_t from = shared(g, conv[c]);
        return (int64_t) (conv[c].state.size() - from) > m.chat_back((int) c) ? 0 : from;
    };
    // whether conversation c has the room for a request
    auto fits = [&](const ChatGen& g, size_t c) {
        const long long n = (long long) g.ans.r.ids.size(), want = std::min(std::max(0LL, g.ans.r.max_new), least_room);
        return n + want <= m.chat_ctx((int) c) && !(g.pics_in && c > 0);
    };
    // the conversation a request takes, -1: none yet.  kept: those a request ahead of it waits for.  (Asked also while others
    // write: nothing is read of a conversation that is busy, it grows meanwhile)
    auto pick = [&](const ChatGen& g, const std::vector<char>& kept) {
        for (const auto& o : run)
            if (o->pics_in || g.pics_in) return -1;
        // (large: the first one's chat with no room in a later one for its next turn, fits' least room or a quarter of it there)
        const long long later = m.chat_ctx(1), room = std::min(least_room, later / 4);
        std::vector<hy4::ChatView> v(conv.size());
        for (size_t c = 0; c < conv.size(); ++c) {
            if (conv[c].busy || kept[c] || !fits(g, c)) continue;
            v[c].free = true;
            v[c].size = conv[c].state.size();
            v[c].used = conv[c].used;
            v[c].large = c == 0 && m.chat_ctx(0) > later && (int64_t) v[c].size + room > later;
            v[c].from = usable(g, c);
            const long long most = (long long) g.ans.r.ids.size() + std::max(0LL, g.ans.r.max_new);
            v[c].whole = most <= m.chat_ctx((int) c) || most + kCtxSlack >= m.max_ctx();   // (no limit of its own: as it fits)
            if (!slots.on) continue;
            v[c].kept = true;
            v[c].back = kept_for(g, c);
            for (size_t o = 0; o < conv.size(); ++o)
                if (!conv[o].busy) v[c].back = std::max(v[c].back, moves_to(g, o, c));
        }
        return hy4::pick_chat(v);
    };
    // ... and those a request that stays in the line waits for (pictures: until it is alone)
    auto keep_for = [&](const ChatGen& g, std::vector<char>& kept) {
        for (size_t k = 0; k < conv.size(); ++k) kept[k] |= g.pics_in || fits(g, k);
    };

    // g's prompt into conversation c, its first token drawn and written.  Nobody writes meanwhile
    auto read_prompt = [&](ChatGen& g, int c) -> bool {
        Conv& C = conv[(size_t) c];
        const std::vector<int>& ids = g.ans.r.ids;
        std::string err;
        g.chat = c;
        g.t0 = now() * 1e3;
        auto lost = [&](const std::string& why) {   // (its caches may hold part of a chunk: read again)
            say_err(g, why);
            C.state.clear();
            C.held.clear();
            m.set_images({});
            no_answer(g, now() * 1e3 - g.t0);
            return false;
        };
        size_t from = shared(g, C);
        std::vector<Held> asked = asked_of(g);
        for (size_t o = 0; o < conv.size(); ++o) {   // (its chat is in the other conversation and goes on in this one)
            if (const size_t n = moves_to(g, o, (size_t) c); n <= std::max(usable(g, (size_t) c), kept_for(g, (size_t) c)) || !bind((int) o, err)) continue;
            slots_of(o);
            slots.moving = true;
            slots.put(conv[o].state, conv[o].held, conv[o].dirty, " for the other conversation");
            slots.moving = false;
            conv[o].turn = slots;
            if (conv[o].dirty) continue;   // (not saved)
            conv[o].state.clear();
            conv[o].held.clear();
        }
        if (!bind(c, err)) return lost(err);
        C.used = ++clock;   // (a read that is stopped counts as a turn too: what was read stays)
        slots_of((size_t) c);
        struct Turn {                  // (however this ends)
            Slots& z;
            SlotTurn& t;
            ~Turn() { t = z; }
        } turn{slots, C.turn};
        if (slots.on && (C.state.empty() || from < C.state.size() || C.state.size() >= ids.size()))   // (as in serve())
            slots.leave(C.state, C.held, C.dirty, ids, asked, from);
        slots.begin();
        bool moved = false, other = false;   // (other: the caches hold a kept conversation now, or none)
        if (from > 0 && !m.resumable((int64_t) from)) {   // (the windows before it gone: a restore point, else from 0)
            const int64_t at = m.restore(ids.data(), (int64_t) from, asked, err);
            if (at <= 0 && !err.empty()) std::fprintf(stderr, "maya hy4 serve: restore point: %s - read from 0\n", err.c_str());
            moved = at > 0 || !err.empty();
            from = at > 0 ? (size_t) at : 0;
            err.clear();
        }
        if (slots.on) {
            bool none = false;
            const size_t back = slots.take(ids, asked, from, C.state, C.held, C.dirty, none);
            other = back > 0 || none;
            if (other) from = back;
            moved = moved || other;
        }
        if (moved) {
            C.state.resize(from);
            C.held.erase(std::remove_if(C.held.begin(), C.held.end(), [&](const Held& q) { return q.start >= (long long) from; }),
                         C.held.end());
        }
        g.from = from;
        {
            std::vector<hy4::Model::Image> rows;
            if ((g.pics_in && !picture_rows(m, g.pics, ids, from, rows, err, &pic_keep, nullptr, &g.on.stop)) ||
                !m.set_pictures(spans_of(m, g.pics), err) || g.on.stop.load()) {
                // (no forward has run: the caches still hold what `state` says)
                if (!other) slots.stay(C.state.size());
                if (!err.empty()) say_err(g, err);
                no_answer(g, now() * 1e3 - g.t0);
                return false;
            }
            C.state.resize(from);
            C.held = asked;
            std::vector<Pic>().swap(g.pics);
            m.set_images(std::move(rows));
            m.snap_pictures(std::move(asked));
            slots.last = ids.size();
        }
        // (the prompt's chunks as in serve(): all but the last token, pipelined where Model::forward does, then that one)
        const size_t K = (size_t) std::max(1, m.chunk()), body = ids.size() - from > 1 && last_alone() ? ids.size() - 1 : ids.size();
        const bool pp_body = body > from && body - from > K && m.pipelines((int) (body - from));
        std::vector<int> plan;
        size_t pi = 0;
        if (!pp_body && body > from && body - from > K && !m.chunks((int) (body - from), plan)) plan.clear();
        auto progress = [&](size_t a) {
            const double ms = now() * 1e3 - g.t0;
            std::printf("PP %d %zu %zu %.1f %.1f %zu\n", g.rid, a, ids.size(), ms,
                        ms > 0 ? 1000.0 * (double) (a - from) / ms : 0.0, from);
            waits();
            std::fflush(stdout);
        };
        if (pp_body) m.watch(&g.on.stop, [&](int read) { progress(from + (size_t) read); });
        m.reading((int64_t) from, (int64_t) body);
        bool ok = true, cancel = false;
        for (size_t a = from; a < ids.size();) {
            const int T = pp_body && a == from ? (int) (body - from)
                          : pi < plan.size()   ? plan[pi++]
                                               : (int) std::min(K, (a < body ? body : ids.size()) - a);
            const bool last = a + (size_t) T == ids.size();
            if (!m.forward(ids.data() + a, T, (int64_t) a, last ? 1 : 0, last ? lg.data() : nullptr, err)) {
                ok = false;
                break;
            }
            const size_t got = std::min((size_t) T, (size_t) m.end() - a);   // (fewer: a pipelined body stopped)
            C.state.insert(C.state.end(), ids.begin() + (long) a, ids.begin() + (long) (a + got));
            a += got;
            progress(a);
            if (got < (size_t) T || (g.on.stop.load() && !last)) {
                cancel = true;
                break;
            }
        }
        m.reading(0, 0);
        if (pp_body) m.watch(nullptr, {});
        if (!ok || C.state.size() != from) C.dirty = true;
        if (!ok) return lost(err);
        m.set_images({});
        g.t1 = now() * 1e3;
        if (cancel) {
            no_answer(g, g.t1 - g.t0);
            return false;
        }
        ++counter;
        g.n_prompt = ids.size();
        hy4::Answer& a = g.ans;
        a.state = &C.state;
        a.eos = &eos;
        a.stop = &g.on.stop;
        a.wrap = &g.on.wrap;
        a.max_ctx = m.chat_ctx(c);
        a.V = (int) V;
        a.n_draft = n_draft;
        if (inside.on() && inside_most > 0 && m.can_swap()) a.swaps = hy4::InsideCursor(&inside);
        a.begin(a.r.seed != 0 ? a.r.seed : 0x9E3779B97F4A7C15ull * counter, lg.data(), [&](int i) { return m.row_top(i); });
        g.ex0 = (long long) m.stats().experts;
        g.cpu0 = (long long) m.stats().cpu_experts;
        if (run.empty()) {   // (the STAT lines' window: since the engine was idle)
            busy_t0 = g.t1;
            busy_ex = g.ex0;
            busy_cpu = g.cpu0;
            out_n = 0;
        }
        return true;
    };

    // ---- the answers
    // an answer's end.  Its conversation stays in the caches
    // (in_run: told while the others write, from the runner's first stage - the engine's counts are not read then, the
    //  expert numbers of its DONE line are those up to the run's start, run0)
    long long run0_ex = 0, run0_cpu = 0;
    auto finish = [&](ChatGen& g, const std::string& fail, bool in_run = false) {
        Conv& C = conv[(size_t) g.chat];
        hy4::Answer& a = g.ans;
        if (!fail.empty()) {
            if (m.broken().empty()) say_err(g, fail);
            a.finish = "cancel";
            C.state.clear();
            C.held.clear();
        }
        // (one rule for every end: its last token written is read again with the next turn.  A STOP finds it read where it came
        //  inside a window and not read where the answer was parked.  Nothing written: the prompt stays as it is)
        if (a.produced > 0) C.state.resize(std::min(C.state.size(), g.n_prompt + (size_t) a.produced - 1));
        if (!in_run) counts();
        stat_line();
        const double t2 = now() * 1e3;
        const long long ex = (in_run ? run0_ex : (long long) m.stats().experts) - g.ex0,
                        cpu = (in_run ? run0_cpu : (long long) m.stats().cpu_experts) - g.cpu0;
        if (!m.broken().empty()) say_end(m);
        std::printf("DONE %d %lld %zu %.1f %.1f %s %lld %lld %zu %lld %lld\n", g.rid, a.produced, g.n_prompt, g.t1 - g.t0, t2 - g.t1,
                    a.finish, a.kept, a.offered, g.from, std::max(0LL, ex - cpu), std::max(0LL, ex));
        std::fflush(stdout);
        std::fprintf(stderr,
                     "maya hy4 serve: request %d (conversation %d): prompt %zu tokens = %zu reused + %zu read in %.0f ms, "
                     "%lld generated in %.0f ms (%.2f tok/s, %zu at once) - %s\n",
                     g.rid, g.chat, g.n_prompt, g.from, g.n_prompt - g.from, g.t1 - g.t0, a.produced, t2 - g.t1,
                     t2 > g.t1 ? 1000.0 * (double) a.produced / (t2 - g.t1) : 0.0,
                     run.size() + (size_t) n_joined.load(), a.finish);   // (those that joined in this run too, as STAT)
        in.leave(g.rid);
        C.busy = false;
        C.used = ++clock;
        g.done = true;
    };
    auto drafts_of = [&](const ChatGen& g) { return m.has_draft() && g.ans.r.spec != 0 ? n_draft : 0; };
    auto floor_of = [&](const ChatGen& g) { return g.ans.r.conf >= 0.0f ? g.ans.r.conf : floor0; };
    // one answer alone, until it ends or a line comes
    auto alone = [&](ChatGen& g) {
        hy4::Answer& a = g.ans;
        std::string err;
        const auto tell = tell_of(g);
        const auto row_top = [&](int i) { return m.row_top(i); };
        if (!bind(g.chat, err)) return finish(g, err);
        std::vector<int> drafts, win;
        std::vector<float> confs;
        while (a.show(tell)) {
            if (in.line_waits.load()) return;   // (its token is written and not read: the point to hand it over)
            const int64_t pos = (int64_t) a.state->size();
            if (a.swaps.due(a.produced) && !g.on.stop.load() && !m.swap_inside(pos, inside_most, err)) return finish(g, err);
            const long long room = std::min<long long>(a.room(), drafts_of(g));
            int k = 0;
            if (room > 0) {
                if (!m.draft(a.tok, pos, (int) room, floor_of(g), drafts, confs, err)) return finish(g, err);
                while (k < (int) drafts.size() && confs[(size_t) k] >= floor_of(g)) ++k;
            }
            win.assign(1, a.tok);
            win.insert(win.end(), drafts.begin(), drafts.begin() + k);
            if (!m.forward(win.data(), k + 1, pos, k + 1, lg.data(), err)) return finish(g, err);
            if (out_n % 8 == 0) counts();
            if (!a.take(win.data() + 1, k, lg.data(), row_top, tell)) break;
        }
        finish(g, "");
    };
    // a line from the server
    auto handle = [&](const std::string& line) {
        const bool geni = line.rfind("GENI ", 0) == 0;
        if (!geni && line.rfind("GEN ", 0) != 0) {
            std::printf("ERR unsupported command '%s' (GEN, GENI, STOP, WRAP and QUIT)\n", line.substr(0, line.find(' ')).c_str());
            std::fflush(stdout);
            return;
        }
        auto p = std::make_unique<ChatGen>();
        ChatGen& g = *p;
        g.ans.end_unread = true;   // (its next turn finds the same tokens in the caches, whoever wrote beside it)
        Req& r = g.ans.r;
        std::string err;
        const bool parsed = parse_gen(line, r) && !(geni && r.file.empty());
        if (r.rid < 0) {
            std::printf("ERR expected rid=<id> in each GEN line (this engine runs %d conversations at once)\n", n_chats);
            std::fflush(stdout);
            return;
        }
        g.rid = r.rid;
        in.join(g.rid, &g.on);
        if (!parsed) err = "expected: GEN <max_new> [keys] <id,id,...> (GENI: the pictures' file before the ids)";
        else if (!r.file.empty() && !read_pics(r.file, g.pics, err)) err = err.empty() ? "the pictures cannot be read" : err;
        else if ((long long) r.ids.size() + std::max(0LL, r.max_new) > m.max_ctx())
            err = "the prompt (" + std::to_string(r.ids.size()) + " tokens) and max_new " + std::to_string(r.max_new) +
                  " are more than the context " + std::to_string((long long) m.max_ctx());
        if (!err.empty()) {
            say_err(g, err);
            return no_answer(g, 0.0);
        }
        const int itok = m.vision() ? m.vision()->image_token : -1;
        g.pics_in = !g.pics.empty() || (itok >= 0 && std::find(r.ids.begin(), r.ids.end(), itok) != r.ids.end());
        std::lock_guard<std::mutex> lk(wait_mu);
        waiting.push_back(std::move(p));
    };

    std::string line;
    bool quit = false;
    bool one_only = false;             // (the windows of several had no pinned memory: one request at a time from then on)

    // (HY4_ROWS) a request that comes while others write is read between their windows and its answer joins
    // them (HY4_READ_ORDER=arrival: as before, they park while its prompt is read).  Only one that needs nothing but its
    // tokens read: no picture, no conversation copied for it (MAYA_HY4_SLOT_KEEP: in_place), its last token alone
    // (HY4_LAST_ALONE), enough of them to pipeline.
    // Anything else parks the run, and it is read as before
    const bool weave = [&] {
        const char* e = std::getenv("HY4_READ_ORDER");
        const bool arrival = e && std::string(e) == "arrival";
        if (e && *e && !arrival && std::string(e) != "woven")
            std::fprintf(stderr, "maya hy4 serve: HY4_READ_ORDER=%s is neither woven nor arrival: woven\n", e);
        const bool on = !arrival && m.chats_weave() && last_alone();
        if (on) {
            std::printf("NOTE HY4_READ_ORDER=woven: a request that comes while others write is read between their windows, "
                        "an answer that ends leaves them writing and its next turn goes on at its conversation; one with pictures, a restore "
                        "point, a kept conversation to set aside or take back or 16 tokens or fewer to read as before, while they stand (arrival: all of them)\n");
            std::fflush(stdout);
        }
        return on;
    }();
    // (MAYA_HY4_SLOT_KEEP) whether a request goes on in conversation c behind its first `from` tokens with nothing copied: what
    // c holds is not set aside (Slots::leave and put: too short for it, gone on with whole, or only its last answer left
    // out) and no kept one nor another free conversation has more of the request (take, moves_to).  Copies are the GPUs'
    // work on the bound conversation, which the running answers do not leave room for: those requests park them
    auto in_place = [&](const ChatGen& g, size_t c, size_t from) {
        if (!slots.on) return true;
        const size_t n = conv[c].state.size(), last = conv[c].turn.last;
        if (from < shared(g, conv[c])) return false;   // (its rings do not reach: read_prompt looks for a restore point)
        if (n >= slots.min_tokens && from < n && !(last > 1 && from + 1 >= last)) return false;
        if (kept_for(g, c) > from) return false;
        for (size_t o = 0; o < conv.size(); ++o)
            if (!conv[o].busy && moves_to(g, o, c) > from) return false;
        return true;
    };
    // the conversation a request takes while others write (pick's) where its read can go between their windows; -1: none
    // free (it waits), -2: free but not to be woven (park: the main loop takes it then, so a run never stands for nothing)
    auto weave_pick = [&](const ChatGen& g, const std::vector<char>& kept) -> int {
        const int c = pick(g, kept);
        if (c < 0) return -1;
        if (g.apart) return -2;
        const size_t n = g.ans.r.ids.size(), from = usable(g, (size_t) c);
        return n - from >= 2 && in_place(g, (size_t) c, from) && m.chats_reads((int) (n - 1 - from)) ? c : -2;
    };
    // a request's job among the answers that write: as it stands (its next token shown), or (first) one whose prompt was
    // read between their windows but its last token, which the job's first window reads - that row draws its first token,
    // as read_prompt's a.begin does, and that window has no drafts
    // (weave: the answers that ended while the others write, told by ask on the runner's first stage - the token lines'
    //  thread puts them here and sets the line, so their DONE does not wait for the run's end and they park nobody)
    std::mutex ended_mu;
    std::vector<ChatGen*> ended_now;
    // (HY4_CHATS_MOVE) a run's point of a move: all its answers park for it.  Not while a prompt is read between their windows,
    // they would stand until its end: the point is owed then, the first answer that shows a token after the read takes it, and
    // no other read begins before that.  One lock: an accept (second stage) and ask (first stage) see the same order
    struct Point {
        std::mutex mu;
        bool reading = false, owed = false, take = false;
        long long put_off = 0;         // (points that fell into a read)
        void due(bool now, std::atomic<bool>& park) {
            std::lock_guard<std::mutex> lk(mu);
            if (!now && !owed) return;
            put_off += now && reading;
            owed = reading;
            if (reading) return;
            take = true;
            park.store(true);
        }
        bool read_begins(const std::atomic<bool>& park) {   // (false: the move first)
            std::lock_guard<std::mutex> lk(mu);
            return reading = !owed && !park.load();
        }
        void read_ended() {
            std::lock_guard<std::mutex> lk(mu);
            reading = false;
        }
    };
    auto job_of = [&](ChatGen& g, bool first, Point& point, std::atomic<bool>& park) {
        hy4::Answer& a = g.ans;
        const auto tell = tell_of(g);
        hy4::ChatJob j;
        j.chat = g.chat;
        j.tag = g.rid;
        j.tok = first ? g.ans.r.ids.back() : a.tok;
        j.pos = (int64_t) a.state->size();
        j.n_draft = drafts_of(g);
        j.floor = floor_of(g);
        auto once = std::make_shared<bool>(first);
        const uint64_t seed = a.r.seed != 0 ? a.r.seed : 0x9E3779B97F4A7C15ull * counter;
        j.accept = [&, &a = a, &g = g, pt = &point, pk = &park, tell, once, seed](float* rows, const int* ids, int T, int& kept,
                                                                                  int& next) {
            bool more;
            if (*once) {   // (the prompt's last token's row: its first token)
                *once = false;
                a.state->push_back(ids[0]);
                g.t1 = now() * 1e3;
                a.begin(seed, rows, [](int) { return -1; });
                kept = 1;
                more = a.show(tell);
            } else {
                const size_t n0 = a.state->size();
                more = a.take(ids + 1, T - 1, rows, [](int) { return -1; }, tell) && a.show(tell);
                kept = (int) (a.state->size() - n0);
            }
            next = a.tok;
            if (!more && weave) {   // (the others write on: ask tells it at the next step)
                std::lock_guard<std::mutex> lk(ended_mu);
                ended_now.push_back(&g);
                in.line_waits.store(true);
            } else if (!more) {
                pk->store(true);   // (the others park too: it ends, and they go on without it)
            }
            if (more && move_two) pt->due(a.swaps.due(a.produced), *pk);
            return more;
        };
        j.drafts = [&a, n = j.n_draft, once] {
            if (*once) return 0;   // (the prompt's last token alone)
            (void) a.swaps.due(a.produced);   // (a point of HY4_HOT_INSIDE passed without a move: two write)
            return (int) std::clamp<long long>(a.room(), 0, n);
        };
        return j;
    };
    // several at once, until one ends or a line comes: the others stand where alone() can go on.  join: a waiting request is
    // to be read between their windows at once (weave)
    auto together = [&](bool join_now) {
        std::vector<hy4::ChatJob> jobs;
        std::vector<ChatGen*> who;     // (every request of the run, those that joined too: the jobs' tags name them)
        std::string err;
        Point point;
        std::atomic<bool> parked{false};
        std::atomic<bool>& park = weave ? parked : in.line_waits;   // (woven: a line does not park them, ask takes it)
        for (auto& p : run) {
            ChatGen& g = *p;
            if (!g.ans.show(tell_of(g))) {   // (its first token, or a STOP since)
                finish(g, "");
                return;
            }
            jobs.push_back(job_of(g, false, point, park));
            who.push_back(&g);
        }
        // (weave: the request read now, the requests that joined - this thread, the runner's first stage, between two steps)
        std::unique_ptr<ChatGen> woven;
        size_t woven_at = 0;           // (its place in the line)
        std::vector<int> cut;          // (what its conversation held past the start it goes on from, and its pictures: put
        std::vector<Held> cut_held;    //  back where the engine refuses the read with nothing moved)
        unsigned long long cut_used = 0;   // (... and when it last ran)
        std::vector<std::unique_ptr<ChatGen>> joined;
        const long long ex_run = (long long) m.stats().experts, cpu_run = (long long) m.stats().cpu_experts;
        run0_ex = ex_run;
        run0_cpu = cpu_run;
        ended_now.clear();
        auto tell_ended = [&] {   // (this thread; the token lines' thread adds to the list)
            std::vector<ChatGen*> v;
            {
                std::lock_guard<std::mutex> lk(ended_mu);
                v.swap(ended_now);
            }
            for (ChatGen* g : v)
                if (!g->done) finish(*g, "", true);
        };
        auto back_in_line = [&] {   // (the woven request waits again, where it stood: read as before once the others park)
            std::lock_guard<std::mutex> lk(wait_mu);
            waiting.insert(waiting.begin() + (long) woven_at, std::move(woven));
            park.store(true);
        };
        hy4::ChatJoin cj;
        cj.line = &in.line_waits;
        cj.ask = [&](hy4::ChatRead& r, bool can_read) -> bool {
            in.line_waits.store(false);   // (before the lines are taken: one that comes now sets it again)
            std::string l;
            while (in.try_next(l)) {
                if (l == "QUIT") quit = true, park.store(true);
                else handle(l);
            }
            tell_ended();   // (their conversations free from here: a follow-up turn may go on there)
            std::unique_lock<std::mutex> lk(wait_mu);
            for (size_t w = 0; w < waiting.size();) {   // (stopped while they wait, wherever in the line, also beside a read)
                if (!waiting[w]->on.stop.load()) {
                    ++w;
                    continue;
                }
                no_answer(*waiting[w], 0.0);
                waiting.erase(waiting.begin() + (long) w);
                if (w < woven_at) --woven_at;
            }
            if (quit || one_only || !can_read || !point.read_begins(park)) return false;   // (!can_read: join asks again if one waits)
            std::vector<char> kept(conv.size(), 0);   // (the first one that finds a conversation, as the main loop takes them)
            size_t w = 0;
            int c = -1;
            for (; w < waiting.size() && (c = weave_pick(*waiting[w], kept)) == -1; ++w) keep_for(*waiting[w], kept);
            if (c < 0) point.read_ended();   // (none begins)
            if (c == -2) park.store(true);   // (a conversation is free, its read cannot go between the windows)
            if (c < 0) return false;         // (none free: they wait)
            woven = std::move(waiting[w]);
            waiting.erase(waiting.begin() + (long) w);
            woven_at = w;
            ChatGen& g = *woven;
            lk.unlock();
            Conv& C = conv[(size_t) c];
            const std::vector<int>& ids = g.ans.r.ids;
            g.chat = c;
            g.t0 = now() * 1e3;
            g.from = usable(g, (size_t) c);
            C.busy = true;
            cut_used = C.used;
            C.used = ++clock;   // (as read_prompt)
            cut.assign(C.state.begin() + (long) g.from, C.state.end());
            cut_held = std::move(C.held);
            C.state.resize(g.from);
            C.held.clear();
            r.chat = c;
            r.ids.assign(ids.begin() + (long) g.from, ids.end() - 1);
            r.pos = (int64_t) g.from;
            r.stop = &g.on.stop;
            std::fprintf(stderr, "maya hy4 serve: request %d read between answers' windows (conversation %d, %zu reused, %zu tokens)\n",
                         g.rid, c, g.from, r.ids.size());
            return true;
        };
        // (a line for each chunk, as read_prompt's: the server ends a request it hears nothing of, MAYA_REQUEST_QUIET_S.
        //  The waiting ones too: no token lines speak for them where the last answer has ended beside the read)
        cj.told = [&](int read) {
            const ChatGen& g = *woven;
            const double ms = now() * 1e3 - g.t0;
            std::printf("PP %d %zu %zu %.1f %.1f %zu\n", g.rid, g.from + (size_t) read, g.ans.r.ids.size(), ms,
                        ms > 0 ? 1000.0 * (double) read / ms : 0.0, g.from);
            waits();
            std::fflush(stdout);
        };
        auto next_one = [&] {   // (one that came during the read: asked for at the next step)
            point.read_ended();   // (however it ended)
            std::lock_guard<std::mutex> lk(wait_mu);
            if (!waiting.empty()) in.line_waits.store(true);
        };
        cj.join = [&](const hy4::ChatRead& r, int read, bool on, hy4::ChatJob& j) -> bool {
            struct Next {
                std::function<void()> f;
                ~Next() { f(); }
            } next{next_one};
            ChatGen& g = *woven;
            Conv& C = conv[(size_t) g.chat];
            const std::vector<int>& ids = g.ans.r.ids;
            if (read > 0) C.state.insert(C.state.end(), r.ids.begin(), r.ids.begin() + read);
            if (read > 0 || (read == 0 && !cut.empty())) C.dirty = true;
            if (read < 0) {            // (refused, the engine's end as it was: so is the conversation, its turn untouched)
                C.state.insert(C.state.end(), cut.begin(), cut.end());
                C.held = std::move(cut_held);
                C.used = cut_used;
            } else if (slots.on) {     // (the books of the kept conversations, as read_prompt's: Slots::begin, take, stay)
                slots_of((size_t) g.chat);
                slots.begin();
                if (read > 0) {
                    size_t len = g.from;
                    slots.old = 0;
                    (void) slots.find(ids, asked_of(g), len, &slots.old);   // (none goes further: in_place)
                    slots.last = ids.size();
                } else {
                    slots.stay(C.state.size());
                }
                C.turn = slots;
            }
            const double ms = now() * 1e3 - g.t0;
            if (on && read == (int) r.ids.size() && !g.on.stop.load()) {
                std::printf("PP %d %zu %zu %.1f %.1f %zu\n", g.rid, ids.size() - 1, ids.size(), ms,
                            ms > 0 ? 1000.0 * (double) read / ms : 0.0, g.from);
                std::fflush(stdout);
                ++counter;
                g.n_prompt = ids.size();
                hy4::Answer& a = g.ans;
                a.state = &C.state;
                a.eos = &eos;
                a.stop = &g.on.stop;
                a.wrap = &g.on.wrap;
                a.max_ctx = m.chat_ctx(g.chat);
                a.V = (int) V;
                a.n_draft = n_draft;
                if (inside.on() && inside_most > 0 && m.can_swap()) a.swaps = hy4::InsideCursor(&inside);
                g.ex0 = ex_run;   // (the counts of the run it joined: shared with the others' anyway)
                g.cpu0 = cpu_run;
                j = job_of(g, true, point, park);
                who.push_back(&g);
                joined.push_back(std::move(woven));
                ++n_joined;
                return true;
            }
            C.busy = false;
            if (on && read >= 0 && g.on.stop.load()) {   // (its STOP: as read_prompt's, what was read stays)
                no_answer(g, ms);
                woven.reset();
                return false;
            }
            if (!on) {   // (the run failed: its caches unknown, read again)
                C.state.clear();
                C.held.clear();
            } else {     // (refused - its rings no longer hold the start it goes on from, say - or cut: read as before)
                g.apart = true;
                std::fprintf(stderr, "maya hy4 serve: request %d: not read between the answers' windows (%d of %zu tokens): "
                             "read as before\n", g.rid, read, r.ids.size());
            }
            back_in_line();
            return false;
        };
        if (join_now) in.line_waits.store(true);   // (the runner asks at its first step)
        settle();
        const bool ok = m.chats_go(jobs, hy4::ChatRun::kOverlap, 0, err, &park, weave ? &cj : nullptr);
        two_put_off += point.put_off;
        if (woven) back_in_line();   // (never expected: the engine joins or tells every read it was asked for)
        for (auto& p : joined) run.push_back(std::move(p));
        n_joined = 0;
        ended_now.clear();             // (told below, with the engine's counts)
        if (!ok && err.empty()) err = "the run of two ended without a reason";   // (finish: no text is a good end)
        for (ChatGen* g : who) {
            if (g->done) continue;     // (told during the run)
            bool ended = false;        // (its entry: the one with its tag - an entry reused by another names that one)
            for (const hy4::ChatJob& j : jobs) ended = ended || (j.tag == g->rid && j.ended);
            if (ok && ended) finish(*g, "");
            else if (!ok) {                  // (a window half way on both GPUs: both are read again)
                Conv& C = conv[(size_t) g->chat];
                finish(*g, ended ? "" : err);   // (one that had written its last token is whole)
                C.state.clear();
                C.held.clear();
            }
        }
        if (!ok || !point.take || std::all_of(who.begin(), who.end(), [](const ChatGen* g) { return g->done; })) return;
        counts();                      // (no stage runs: the STAT lines' shares)
        const double t0 = now();
        const long long n0 = m.swaps();
        const int b = m.chat_bound();  // (the picks of both are counted by now, chats_go did that)
        if (!m.swap_inside((int64_t) conv[(size_t) std::max(0, b)].state.size(), inside_most, err)) {
            for (ChatGen* g : who)
                if (!g->done) finish(*g, err);
            return;
        }
        ++two_points;
        two_moved += m.swaps() - n0;
        two_ms = std::max(two_ms, (now() - t0) * 1e3);
    };

    for (;;) {
        if (run.empty() && waiting.empty()) {
            if (quit || !in.next(line)) break;
            if (line == "QUIT") break;
            (void) m.late_check(false);
            handle(line);
        }
        in.line_waits.store(false);          // (before the lines are taken: one that comes now sets it again)
        while (in.try_next(line)) {
            if (line == "QUIT") quit = true;   // (the answers that run or wait are finished first, as in serve())
            else handle(line);
        }
        std::vector<char> kept(conv.size(), 0);   // (the conversations a request that stays in the line waits for)
        bool join_now = false;         // (weave: one is read between the running answers' windows - ask finds the same one)
        for (size_t w = 0; w < waiting.size();) {
            ChatGen& g = *waiting[w];
            if (g.on.stop.load()) {
                no_answer(g, 0.0);
                waiting.erase(waiting.begin() + (long) w);
                continue;
            }
            if (one_only && !run.empty()) {
                ++w;
                continue;
            }
            const int c = pick(g, kept);
            if (std::string why; c >= 0 && !run.empty() && !m.chats_ready(why)) {   // (asked before its prompt is read)
                one_only = true;
                std::fprintf(stderr, "maya hy4 serve: no pinned memory for several answers at once (%s): one request at a time from now on\n",
                             why.c_str());
                ++w;
                continue;
            }
            if (weave && c >= 0 && !run.empty() && weave_pick(g, kept) >= 0) {
                join_now = true;
                break;
            }
            if (c < 0) {
                if (!g.told)
                    std::fprintf(stderr, "maya hy4 serve: request %d waits: %s\n", g.rid,
                                 g.pics_in || std::any_of(run.begin(), run.end(), [](const auto& o) { return o->pics_in; })
                                     ? "a conversation with pictures runs alone (--parallel)"
                                     : "its prompt does not fit the conversation that is free, or none is");
                g.told = true;
                keep_for(g, kept);
                ++w;
                continue;
            }
            std::unique_ptr<ChatGen> p = std::move(waiting[w]);
            waiting.erase(waiting.begin() + (long) w);
            if (read_prompt(g, c)) {
                conv[(size_t) c].busy = true;
                run.push_back(std::move(p));
            }
            end_if_broken();
        }
        if (run.size() > 1 || join_now) together(join_now);
        else if (run.size() == 1) alone(*run[0]);
        const bool ended = std::any_of(run.begin(), run.end(), [](const auto& p) { return p->done; });
        const int last = ended ? run.back()->chat : -1;
        const int64_t last_end = ended ? (int64_t) conv[(size_t) last].state.size() : 0;
        if (!m.broken().empty()) {
            for (auto& p : run)
                if (!p->done) finish(*p, m.broken());
            after_end();
        }
        run.erase(std::remove_if(run.begin(), run.end(), [](const auto& p) { return p->done; }), run.end());
        if (ended && run.empty()) {    // (nobody writes: the experts move, HY4_HOT)
            std::string err;
            if (last == m.chat_bound()) m.answered(last_end);
            if (!m.save_profile(err)) std::fprintf(stderr, "hy4: the expert profile: %s\n", err.c_str());
            m.idle([&] { return in.waiting() || !waiting.empty(); });
            end_if_broken();
        }
    }
    if (slots.on && slots.files) {     // (QUIT: the conversations to the folder, as in serve())
        std::string err;
        for (size_t c = 0; c < conv.size(); ++c)
            if (bind((int) c, err)) {
                slots_of(c);
                slots.put(conv[c].state, conv[c].held, conv[c].dirty, " as the engine ended");
            }
        bool none = false;
        slots.finish({}, {}, none);
    }
    if (move_two)
        std::fprintf(stderr, "maya hy4 serve: %lld moves at %lld points while two wrote, the longest pause %.0f ms, %lld points put off by a read\n",
                     two_moved, two_points, two_ms, two_put_off);
    return 0;
}
