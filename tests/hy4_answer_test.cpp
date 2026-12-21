// maya-hy4's answer on the host (src/hy4/hy4_answer.hpp) beside the serve loop it was taken from: the same tokens, the same
// end, the same counts and the same calls to the model, with a made-up model and random requests - temperatures, top_k,
// top_p, min_p, penalties, thinking budgets, drafts, points of HY4_HOT_INSIDE, STOP and WRAP at any moment.  No GPU.
// In some of them the model repeats itself and the copy drafts (--lookup) are on, in both loops; greedy ones have the
// same tokens with them and without.  Then the same answers with end_unread (--parallel above 1): the same calls and
// tokens, the last token never in the conversation's, and greedy ones the same conversation with 0 to 5 drafts a window.
//   hy4_answer_test [answers]      (--time: a round's host time by both, on rows of 120,832)
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

#include "hy4_answer.hpp"

using hy4::plain_sampling;
using hy4::row_dist;
using hy4::Weights;
using mm3::sample::Req;

namespace {

struct Flags {
    std::atomic<bool> stop{false}, wrap{false};
};
struct Case {
    Req r;
    uint64_t seed = 1, salt = 0;
    int V = 0, n_draft = 2, n_more = 0, need = 1, prompt = 4;
    int64_t ctx = 1 << 20;
    float flat = 1.0f;
    long long stop_at = -1, wrap_at = -1;   // (the flag set at the n-th thing that happens)
    bool spec = true, tops = true;
    bool loops = false, copy = false;       // (a model that repeats itself; the copy drafts on)
    hy4::LookupArgs la;
    std::vector<int> eos;
    hy4::InsidePoints points;
};
// what a loop did: the tokens written, the model's calls, its end
struct Trace {
    std::vector<long long> v;
    void add(long long x) { v.push_back(x); }
    bool operator==(const Trace& o) const { return v == o.v; }
};
uint64_t mix(uint64_t h, uint64_t x) {
    h ^= x + 0x9E3779B97F4A7C15ull + (h << 6) + (h >> 2);
    h *= 0xBF58476D1CE4E5B9ull;
    return h ^ (h >> 29);
}
// the model: a row depends on the last three tokens read and the position alone, so a history that differs shows
struct Fake {
    const Case& c;
    Flags& in;
    Trace& t;
    std::vector<int> hist;
    std::vector<int> tops;
    long long n = 0;
    void happens() {
        if (n == c.stop_at) in.stop.store(true);
        if (n == c.wrap_at) in.wrap.store(true);
        ++n;
    }
    uint64_t key(size_t upto) const {
        uint64_t h = mix(c.salt, c.loops ? 0 : upto);
        for (size_t i = upto > 3 ? upto - (c.loops ? 1 : 3) : 0; i < upto; ++i) h = mix(h, (uint64_t) hist[i]);
        return h;
    }
    void row(size_t upto, float* out, int at) {
        uint64_t h = key(upto);
        for (int i = 0; i < c.V; ++i) {
            h = h * 6364136223846793005ull + 1442695040888963407ull;
            out[i] = c.flat * ((float) (h >> 40) / 16777216.0f);
            out[i] *= out[i] * 12.0f;
        }
        tops[(size_t) at] = hy4::argmax(out, c.V);
    }
    int vocab() const { return c.V; }
    int64_t max_ctx() const { return c.ctx; }
    int row_top(int i) const { return c.tops ? tops[(size_t) i] : -1; }
    bool forward(const int* ids, int k, int64_t pos, int want, float* lg, std::string&) {
        happens();
        t.add(-2);
        t.add(pos);
        hist.resize((size_t) pos);
        for (int i = 0; i < k; ++i) t.add(ids[i]), hist.push_back(ids[i]);
        tops.assign((size_t) want, -1);
        for (int i = 0; i < want; ++i) row((size_t) pos + (size_t) i + 1, lg + (size_t) i * (size_t) c.V, i);
        return true;
    }
    bool draft(int tok, int64_t pos, int n_, float, std::vector<int>& d, std::vector<float>& conf, std::string&, int, float) {
        happens();
        t.add(-3);
        t.add(n_);
        hist.resize((size_t) pos);
        hist.push_back(tok);
        d.clear();
        conf.clear();
        std::vector<float> r((size_t) c.V);
        for (int i = 0; i < n_; ++i) {   // (mostly the model's own top, at times another, at times below the floor)
            const uint64_t h = mix(key(hist.size()), 77);
            tops.assign(1, 0);
            row(hist.size(), r.data(), 0);
            const int x = h % 5 == 0 ? (int) (h / 5 % (uint64_t) c.V) : tops[0];
            d.push_back(x);
            conf.push_back(h % 11 == 0 ? 0.1f : 0.9f);
            hist.push_back(x);
        }
        return true;
    }
    bool swap_inside(int64_t pos, int, std::string&) {
        t.add(-4);
        t.add(pos);
        return true;
    }
};
struct Result {
    Trace t;
    std::vector<int> state, wrote;   // (wrote: now_ alone)
    std::string finish;
    long long produced = 0, offered = 0, kept = 0;
    long long copy_rounds = 0, copy_off = 0, copy_acc = 0;
};
void set_copy(hy4::Lookup& lk, const Case& c, const std::vector<int>& state) {
    lk.on = c.copy && c.la.cap_max > 0;
    lk.cap_max = c.la.cap_max;
    lk.need = c.la.need;
    lk.hot_need = c.la.hot_need;
    lk.start(state.data(), state.size());
}
std::vector<int> prompt_of(const Case& c) {
    std::vector<int> p;
    for (int i = 0; i < c.prompt; ++i) p.push_back((int) (mix(c.salt, (uint64_t) i) % (uint64_t) c.V));
    return p;
}

// ---- the serve loop before hy4_answer.hpp, its lines as they were
using Extra = hy4::Extra;
Result reference(const Case& c) {
    Result out;
    Flags in;
    Fake m{c, in, out.t, {}, {}};
    Req r = c.r;
    const std::vector<int>& eos = c.eos;
    std::vector<int> state = prompt_of(c);
    const int n_draft = c.n_draft, n_more = c.n_more, need = c.need, inside_most = 1;
    const float floor = 0.5f, sure = 2.0f;
    std::string err, fail;
    hy4::Lookup lk;
    set_copy(lk, c, state);
    const int win_rows = std::max(n_draft + n_more + 1, lk.on ? lk.cap_max + 1 : 0);
    std::vector<float> lg((size_t) c.V), lgw((size_t) win_rows * (size_t) c.V);
    m.hist = state;
    m.tops.assign(1, -1);
    m.row(state.size(), lg.data(), 0);
    auto printf_T = [&](int t) { out.t.add(t), m.happens(); };
    auto stat_line = [] {};
    std::mt19937_64 rng(c.seed);
    long long produced = 0;
    const char* finish = "length";
    bool in_think = r.think_budget > 0 && r.think_end >= 0;
    hy4::Penalties pen;
    pen.take(r, m.vocab());
    auto row_top = [&](float* row, int i) { return pen.apply(row, state, m.row_top(i)); };
    int top = row_top(lg.data(), 0);
    int tok = mm3::sample::draw(row_dist(lg.data(), m.vocab(), r, state, top), rng);
    long long d_off = 0, d_acc = 0;
    Extra extra;
    extra.n_more = n_more;
    extra.need = need;
    const bool spec = c.spec;
    std::vector<int> drafts;
    Weights wts;
    std::vector<float> confs;
    hy4::InsideCursor swaps(c.points.on() ? &c.points : nullptr);
    auto emit = [&](int t) -> bool {
        printf_T(t);
        ++produced;
        lk.add(t);
        if (in_think && t == r.think_end) in_think = false;
        if (produced % 8 == 0) stat_line();
            if (std::find(eos.begin(), eos.end(), t) != eos.end()) {
            finish = "stop";
            return false;
        }
        return produced < r.max_new && (int64_t) state.size() + 2 < m.max_ctx();
    };
    for (;;) {
        if (in.stop.load()) {
            finish = "cancel";
            break;
        }
        if (in_think && (produced >= r.think_budget || in.wrap.load()) && tok != r.think_end) tok = r.think_end;
        if (!emit(tok)) break;
        const int64_t pos = (int64_t) state.size();
        // (HY4_HOT_INSIDE: `tok` is out and not read yet, the rows before it are the prompt's and the answer's)
        if (swaps.due(produced) && !in.stop.load() && !m.swap_inside(pos, inside_most, err)) {
            fail = err;
            break;
        }
        // the drafts that can still be answer tokens (max_new, the context, the thinking budget)
        long long room = std::min<long long>(r.max_new - produced, m.max_ctx() - pos - 2);
        if (in_think) room = std::min<long long>(room, r.think_budget - produced);
        if (in_think && in.wrap.load()) room = 0;
        room = swaps.drafts(produced, room);   // (no window crosses a point)
        int k = 0;
        const int nl = lk.propose(room);
        drafts.clear();
        bool lk_round = nl > 0 && lk.take(nl, false, spec, drafts, k);
        if (!lk_round && spec && room > 0) {
            if (!m.draft(tok, pos, (int) std::min<long long>(room, n_draft + extra.now()), floor,
                         drafts, confs, err, n_draft, sure)) {
                fail = err;
                break;
            }
            while (k < (int) drafts.size() && confs[(size_t) k] >= floor) ++k;
            lk_round = lk.take(nl, true, true, drafts, k);
        }
        if (k == 0) {
            extra.seen(0, 0, n_draft);
            if (!m.forward(&tok, 1, pos, 1, lg.data(), err)) {
                fail = err;
                break;
            }
            state.push_back(tok);
            top = row_top(lg.data(), 0);
            if (plain_sampling(r)) {
                wts.of(lg.data(), m.vocab(), r.temperature, top);
                tok = wts.draw(std::uniform_real_distribution<double>(0.0, 1.0)(rng));
            } else {
                tok = mm3::sample::draw(row_dist(lg.data(), m.vocab(), r, state, top), rng);
            }
            lk.judge(nl, nullptr, 0, tok);
            continue;
        }
        std::vector<int> win(1, tok);
        win.insert(win.end(), drafts.begin(), drafts.begin() + k);
        if (!m.forward(win.data(), k + 1, pos, k + 1, lgw.data(), err)) {
            fail = err;
            break;
        }
        state.push_back(tok);
        d_off += k;
        const long long acc0 = d_acc;
        bool more = true;
        int next = -1;
        const bool plain = plain_sampling(r);
        for (int i = 0; i <= k && more && plain; ++i) {   // (plain sampling: the rows' weights, no copies)
            float* const row = lgw.data() + (size_t) i * m.vocab();
            wts.of(row, m.vocab(), r.temperature, row_top(row, i));
            std::uniform_real_distribution<double> u01(0.0, 1.0);
            if (i == k) {
                next = wts.draw(u01(rng));
                break;
            }
            const int x = drafts[(size_t) i];
            if (!(u01(rng) < wts.p(x))) {
                next = wts.draw(u01(rng), x);
                break;
            }
            ++d_acc;
            if (in.stop.load()) {
                finish = "cancel";
                more = false;
                break;
            }
            if (in_think && x == r.think_end) in_think = false;
            more = emit(x);
            state.push_back(x);
        }
        for (int i = 0; i <= k && more && !plain; ++i) {
            float* const row = lgw.data() + (size_t) i * m.vocab();
            const auto d = row_dist(row, m.vocab(), r, state, row_top(row, i));
            if (i == k) {   // every draft kept: the model's token after them
                next = mm3::sample::draw(d, rng);
                break;
            }
            const int x = drafts[(size_t) i];
            double px = 0;
            for (const auto& [t, q] : d)
                if (t == x) px = q;
            const bool keep = r.temperature > 0.0f ? std::uniform_real_distribution<double>(0.0, 1.0)(rng) < px
                                                   : d[0].first == x;
            if (!keep) {
                next = r.temperature > 0.0f ? mm3::sample::draw(d, rng, x) : d[0].first;
                break;
            }
            ++d_acc;
            if (in.stop.load()) {
                finish = "cancel";
                more = false;
                break;
            }
            if (in_think && x == r.think_end) in_think = false;
            more = emit(x);
            state.push_back(x);
        }
        if (lk_round) lk.seen(k, (int) (d_acc - acc0));
        else extra.seen(k, (int) (d_acc - acc0), n_draft);
        lk.judge(nl, drafts.data(), (int) (d_acc - acc0), more ? next : -1);
        if (!more) break;
        tok = next;
    }
    out.state = state;
    out.finish = finish;
    out.produced = produced;
    out.offered = d_off;
    out.kept = d_acc;
    out.copy_rounds = lk.rounds, out.copy_off = lk.off, out.copy_acc = lk.acc;
    return out;
}

// ---- the same through hy4::Answer, as the serve loop does it now
Result now_(const Case& c, bool end_unread = false) {
    Result out;
    Flags in;
    Fake m{c, in, out.t, {}, {}};
    std::vector<int> state = prompt_of(c);
    std::string err;
    hy4::Lookup lk;
    set_copy(lk, c, state);
    const int win_rows = std::max(c.n_draft + c.n_more + 1, lk.on ? lk.cap_max + 1 : 0);
    std::vector<float> lg((size_t) c.V), lgw((size_t) win_rows * (size_t) c.V);
    m.hist = state;
    m.tops.assign(1, -1);
    m.row(state.size(), lg.data(), 0);
    hy4::Answer ans;
    ans.r = c.r;
    ans.state = &state;
    ans.eos = &c.eos;
    ans.stop = &in.stop;
    ans.wrap = &in.wrap;
    ans.max_ctx = c.ctx;
    ans.V = c.V;
    ans.n_draft = c.n_draft;
    ans.end_unread = end_unread;
    ans.extra.n_more = c.n_more;
    ans.extra.need = c.need;
    if (lk.on) ans.copy = &lk;
    if (c.points.on()) ans.swaps = hy4::InsideCursor(&c.points);
    auto row_top = [&](int i) { return m.row_top(i); };
    auto tell = [&](int t) { out.t.add(t), out.wrote.push_back(t), m.happens(); };
    ans.begin(c.seed, lg.data(), row_top);
    std::vector<int> drafts, win;
    std::vector<float> confs;
    while (ans.show(tell)) {
        if (c.salt % 3 == 0 && !in.stop.load() && !ans.show(tell)) break;   // (asked twice: a chat handed over there)
        const int64_t pos = (int64_t) state.size();
        if (ans.swaps.due(ans.produced) && !in.stop.load()) m.swap_inside(pos, 1, err);
        const long long room = ans.room();
        int k = 0;
        drafts.clear();
        if (!ans.copy_first(room, c.spec, drafts, k) && c.spec && room > 0) {
            m.draft(ans.tok, pos, (int) std::min<long long>(room, c.n_draft + ans.extra.now()), 0.5f, drafts, confs, err, 0, 0);
            while (k < (int) drafts.size() && confs[(size_t) k] >= 0.5f) ++k;
            ans.copy_after(drafts, k);
        }
        win.assign(1, ans.tok);
        win.insert(win.end(), drafts.begin(), drafts.begin() + k);
        float* const rows = k > 0 ? lgw.data() : lg.data();
        m.forward(win.data(), k + 1, pos, k + 1, rows, err);
        if (!ans.take(win.data() + 1, k, rows, row_top, tell)) break;
    }
    out.state = state;
    out.finish = ans.finish;
    out.produced = ans.produced;
    out.offered = ans.offered;
    out.kept = ans.kept;
    out.copy_rounds = lk.rounds, out.copy_off = lk.off, out.copy_acc = lk.acc;
    return out;
}

Case random_case(std::mt19937_64& g) {
    auto in = [&](long long a, long long b) { return a + (long long) (g() % (uint64_t) (b - a + 1)); };
    auto one = [&](int n) { return g() % (uint64_t) n == 0; };
    Case c;
    c.V = (int) in(40, 400);
    c.salt = g();
    c.seed = g();
    c.prompt = (int) in(2, 30);
    c.r.max_new = in(1, 90);
    c.r.temperature = one(4) ? 0.0f : (float) in(1, 15) / 10.0f;
    c.r.top_k = one(2) ? 0 : (int) in(1, 80);
    c.r.top_p = one(2) ? 1.0f : 0.9f;
    c.r.min_p = one(3) ? 0.05f : 0.0f;
    if (one(3)) {
        c.r.pen_n = one(3) ? -1 : (int) in(1, 40);
        c.r.pen_repeat = one(2) ? 1.0f : 1.2f;
        c.r.pen_freq = one(2) ? 0.0f : 0.3f;
        c.r.pen_present = one(2) ? 0.0f : 0.4f;
    }
    if (one(2)) c.r.think_budget = in(1, 40), c.r.think_end = (int) in(0, c.V - 1);
    if (one(3)) c.ctx = c.prompt + in(3, 60);
    c.n_draft = (int) in(1, 5);
    c.n_more = one(2) ? 0 : (int) in(1, 4);
    c.need = (int) in(0, 2);
    c.spec = !one(5);
    c.tops = !one(4);
    for (int i = (int) in(0, 2); i > 0; --i) c.eos.push_back((int) in(0, c.V - 1));
    if (one(3)) c.stop_at = in(0, 80);
    if (one(4)) c.wrap_at = in(0, 80);
    if (one(3)) hy4::InsidePoints::parse("5,12,+20", c.points);
    c.flat = one(3) ? 0.4f : 1.0f;
    c.copy = one(2);
    c.loops = c.copy && !one(4);
    if (c.loops) c.V = (int) in(12, 60), c.r.max_new = in(1, 300);
    if (c.loops) c.r.think_end = std::min(c.r.think_end, c.V - 1);
    if (c.loops && one(2)) c.r.temperature = 0.0f;
    if (one(3)) c.la.cap_max = (int) in(1, 15);
    if (one(3)) c.la.need = (int) in(3, 12), c.la.hot_need = (int) in(1, 6);
    return c;
}

// end_unread: "" or what is wrong.  b: the same case without it
std::string unread_wrong(const Case& c, const Result& b, long long& was_read) {
    const Result u = now_(c, true);
    if (!(u.t == b.t) || u.wrote != b.wrote || u.finish != b.finish || u.produced != b.produced || u.offered != b.offered ||
        u.kept != b.kept)
        return "another answer";
    if (u.finish == "cancel") return u.state == b.state ? "" : "another conversation after a STOP";
    std::vector<int> want = prompt_of(c);
    want.insert(want.end(), u.wrote.begin(), u.wrote.end() - 1);
    if (u.state != want)
        return std::to_string(u.state.size()) + " tokens in the conversation, not " + std::to_string(want.size());
    was_read += b.state.size() > want.size();
    return "";
}
// a greedy answer with 0 to 5 drafts a window: the same tokens, the same end, the same conversation.  moved: answers whose
// conversation would not be the same without end_unread
std::string cuts_wrong(Case c, long long& moved) {
    c.r.temperature = 0.0f;
    c.stop_at = c.wrap_at = -1;   // (they count what happens, and that is another number with other windows)
    c.n_more = 0;
    c.spec = true;
    Result first;
    bool other = false;
    size_t off = 0;
    for (c.n_draft = 0; c.n_draft <= 5; ++c.n_draft) {
        const Result u = now_(c, true);
        const size_t n = now_(c).state.size();
        if (c.n_draft == 0) {
            first = u;
            off = n;
            continue;
        }
        other = other || n != off;
        if (u.wrote != first.wrote || u.finish != first.finish || u.state != first.state)
            return std::to_string(c.n_draft) + " drafts: " + std::to_string(u.wrote.size()) + " tokens, " +
                   std::to_string(u.state.size()) + " in the conversation / none: " + std::to_string(first.wrote.size()) + ", " +
                   std::to_string(first.state.size());
    }
    moved += other;
    return "";
}

// a greedy answer with the copy drafts and without: the same tokens, the same end
std::string copy_wrong(Case c, long long& windows) {
    c.r.temperature = 0.0f;
    c.stop_at = c.wrap_at = -1;
    c.copy = true;
    const Result a = now_(c);
    c.copy = false;
    const Result b = now_(c);
    windows += a.copy_rounds;
    return a.wrote == b.wrote && a.finish == b.finish ? "" : "other tokens with the copy drafts";
}

double ms_now() {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

}  // namespace

int main(int argc, char** argv) {
    if (argc > 1 && !std::strcmp(argv[1], "--time")) {
        // (the made-up model's own time is in both, its rows made anew each time: the smallest of 7 runs)
        for (const int kind : {0, 1, 2}) {
            Case c;
            c.V = 120832;
            c.salt = 5;
            c.r.max_new = 150;
            c.r.temperature = kind ? 0.9f : 0.0f;
            c.r.top_k = kind == 2 ? 64 : 0;
            double best[2] = {1e9, 1e9};
            for (int i = 0; i < 14; ++i) {
                const double t0 = ms_now();
                const Result x = i % 2 ? now_(c) : reference(c);
                best[i % 2] = std::min(best[i % 2], (ms_now() - t0) / (double) x.produced);
            }
            std::printf("%s: before %.4f, now %.4f ms a token (the made-up model in both)\n",
                        kind == 0 ? "greedy" : kind == 1 ? "temperature 0.9" : "temperature 0.9, top_k 64", best[0], best[1]);
        }
        return 0;
    }
    const int N = argc > 1 ? std::atoi(argv[1]) : 20000;
    std::mt19937_64 g(20261216);
    long long tokens = 0, kept = 0, ends[3] = {0, 0, 0}, think = 0, was_read = 0, moved = 0;
    long long copied = 0, copy_kept = 0, full = 0, greedy_copied = 0;
    for (int i = 0; i < N; ++i) {
        const Case c = random_case(g);
        const Result a = reference(c), b = now_(c);
        if (!(a.t == b.t) || a.state != b.state || a.finish != b.finish || a.produced != b.produced || a.offered != b.offered ||
            a.kept != b.kept || a.copy_rounds != b.copy_rounds || a.copy_off != b.copy_off || a.copy_acc != b.copy_acc) {
            std::fprintf(stderr, "answer %d differs: %lld tokens, %s (before) / %lld tokens, %s (now)\n", i, a.produced,
                         a.finish.c_str(), b.produced, b.finish.c_str());
            return 1;
        }
        std::string bad = unread_wrong(c, b, was_read);
        if (bad.empty() && i % 4 == 0) bad = cuts_wrong(c, moved);
        if (!bad.empty()) {
            std::fprintf(stderr, "answer %d with end_unread: %s\n", i, bad.c_str());
            return 1;
        }
        if (c.copy) bad = copy_wrong(c, greedy_copied);
        if (!bad.empty()) {
            std::fprintf(stderr, "answer %d: %s\n", i, bad.c_str());
            return 1;
        }
        copied += a.copy_rounds;
        copy_kept += a.copy_acc;
        full += a.copy_off > 7 * a.copy_rounds;   // (a window of more than 8 tokens among them)
        tokens += a.produced;
        kept += a.kept;
        think += c.r.think_budget > 0;
        ++ends[a.finish == "stop" ? 0 : a.finish == "cancel" ? 1 : 2];
    }
    std::printf("hy4_answer_test: %d answers, %lld tokens (%lld of them drafts), %lld with a thinking budget, ends: %lld stop, %lld "
                "cancel, %lld length - all the same\n", N, tokens, kept, think, ends[0], ends[1], ends[2]);
    std::printf("hy4_answer_test: end_unread leaves out the last token of %lld answers, %lld of %d greedy ones depended on the "
                "drafts without it\n", was_read, moved, (N + 3) / 4);
    std::printf("hy4_answer_test: %lld windows of copy drafts, %lld of them kept, %lld answers with windows of more than 8 tokens, "
                "%lld windows in greedy answers that are the same without\n", copied, copy_kept, full, greedy_copied);
    return ends[0] && ends[1] && ends[2] && kept && was_read && moved && copied && copy_kept && full && greedy_copied ? 0 : 1;
}
