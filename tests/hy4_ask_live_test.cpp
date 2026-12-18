// tests/hy4_ask_live_test.cpp - a request asked for between answers (--parallel N, two GPUs) while the last answer ends.
// The first stage's thread lets go of the runner's lock while the serving side takes the lines (ChatJoin::ask).  Were the
// answers' end alone counted then, the second stage's thread would leave, and the read that ask gives would wait for it for
// ever.  The engine's own lines: tools/test_hy4_ask_live.py cuts rows_stage, rd_turn, rd_run_end and what they look at out
// of src/hy4 and builds this with them, once as they are and once with the count taken after ask (ASK_LIVE_HANGS: then
// exactly the reads given after the last answer's end have to hang).  A round's and a chunk's work is made up.  No GPU,
// no model
#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <deque>
#include <mutex>
#include <string>
#include <thread>
#include <unistd.h>
#include <utility>
#include <vector>

#include "hy4_chats.hpp"
#include "hy4_read_items.hpp"

using namespace hy4;

static double now_s() { return 0; }
static void nap(int ms) { std::this_thread::sleep_for(std::chrono::milliseconds(ms)); }

enum Gives { kRead, kRefused, kEmpty, kNothing };   // (ask: a read, one the engine refuses, one without tokens, none)
enum Meanwhile { kQuiet, kStop, kFailure };         // (while ask runs: nothing, the request's STOP, a round that fails)

struct Case {
    int ask_ms;
    Gives gives;
    Meanwhile meanwhile;
    bool other;     // (a second answer writes on in the other slot)
    bool stopped;   // (the answer ends by its STOP, the next request right behind it: somebody stops it and writes on)
    // ask ends before the round that ends the answer does (0 and 5 ms), or after the runner has taken that end in
    bool late() const { return ask_ms > 5; }
    bool hangs() const { return late() && !other && gives == kRead && meanwhile != kFailure; }   // (without the repair)
};

struct Engine {
    struct Tm { double acc = 0, draft = 0; };
    struct RowsBuf {
        Rows r;
        std::vector<int> jobs;
        bool idle = true;
        Tm tm;
    };
    struct {
        RowsBuf b[kRowSlots];
        std::vector<ChatJob>* run = nullptr;
        std::vector<int> joining;
        std::vector<char> free;
        double idle[2] = {};
    } rr;
    struct {
        std::mutex mu;
        std::condition_variable cv;
        std::deque<int> q[2];
        int live = 0;
        bool fail = false;
        std::string err;
        const std::atomic<bool>* pause = nullptr;
        const ChatJoin* join = nullptr;
    } runner;
    struct {
        int stop_at = 0;
        std::vector<int> cT{1000, 1000}, off{0, 1000};   // (the read's chunks)
    } pp;
    struct RdJob {
        ReadItems it;
        int place = -1, N = 0, done = 0;
        bool on = false, due = false, ok = false, asked = false;
        ChatRead req;
        double held = 0;
        const std::atomic<bool>* stop = nullptr;
    } rd;
    struct RdWant {
        bool on = false;
        int place = -1;
        std::vector<int> ids;
        int64_t pos0 = 0;
        const std::atomic<bool>* stop = nullptr;
        ChatRead req;
    } rdw;

    // ---- made up: the rounds, the read's chunks (two, of 1000 tokens), the books
    static constexpr int kChunks = 2, kChunk = 1000, kRounds = 3, kMore = 5;
    Case c{};
    std::vector<ChatJob> jobs;
    std::atomic<bool> line{false}, asked{false}, stop{false}, over{false}, answer_stop{false};
    int told = 0, read = -2;
    bool on = false;

    bool rows_times() const { return false; }
    void chats_core() {}
    void rows_time_segs(const Rows&) {}
    void rows_time_line(int, int64_t, bool) {}
    void pp_post(int&, int) {}
    void rd_abort(const std::string&) {}
    bool rows_join(ChatJob&&, std::string&) { return false; }   // (join takes no read here)
    bool rows_held(int ji) const {
        for (const RowsBuf& b : rr.b)
            if (std::count(b.jobs.begin(), b.jobs.end(), ji)) return true;
        return false;
    }
    bool rows_free_place(int place, std::string&) { return rd_place_free(place); }
    int rd_begin(int place, const int*, int, int64_t, int, float*, const std::atomic<bool>* s, std::string& err) {
        if (c.gives == kRefused) {
            err = "refused";
            return 0;
        }
        rd = RdJob();
        rd.place = place;
        rd.N = kChunks;
        rd.stop = s;
        rd.it.begin(kChunks);
        rd.on = true;
        return kChunks;
    }
    bool rd_stage0(int, std::string&) { return nap(1), true; }
    bool rd_stage1(int, std::string&) { return nap(1), ++rd.done, true; }
    bool rd_end(bool ok, std::string&) {
        rd.on = false;
        return rd.ok = ok;
    }
    int rd_settle() {
        const int n = rd.ok ? rd.done * kChunk : 0;
        rd = RdJob();
        return n;
    }
    bool last_round(int s) const { return s == 0 && jobs[0].rounds == kRounds - 1; }
    bool rows_stage0(int s, std::string&) {
        if (last_round(s)) {   // (so ask runs as soon as this half is done, beside the round's other half)
            if (c.stopped) answer_stop = true;
            line = true;
        }
        nap(1);
        return true;
    }
    bool rows_stage1(int s, std::string& err) {
        nap(last_round(s) ? 20 : 1);
        if (!last_round(s)) return true;
        while (!c.late() && !asked) nap(1);
        if (c.meanwhile == kFailure) err = "made-up: a round that fails";
        return c.meanwhile != kFailure;
    }
    bool rows_accept(int s, std::vector<ChatJob>& js, std::string&) {
        ChatJob& j = js[(size_t) s];   // (a slot an answer)
        const int most = s == 0 && !c.stopped ? kRounds : kRounds + kMore;
        j.ended = ++j.rounds >= most || (s == 0 && answer_stop);
        return true;
    }
    bool rows_next(int s, std::vector<ChatJob>& js, std::string&) {
        std::lock_guard<std::mutex> lk(runner.mu);
        rr.b[s].r = Rows();
        if (js[(size_t) s].ended) rr.b[s].jobs.clear();
        else rr.b[s].r.n = 1;
        return true;
    }
#include "ask_live.inc"

    // the serving side
    bool ask(ChatRead& r) {
        line = false;
        nap(c.ask_ms);
        while (c.late()) {   // (until the runner has taken the round's end in, and its thread had the time to leave)
            {
                std::lock_guard<std::mutex> lk(runner.mu);
                if (runner.fail || rr.b[0].idle) break;
            }
            nap(1);
        }
        if (c.late()) nap(20);
        if (c.meanwhile == kStop) stop = true;
        asked = true;
        if (c.gives == kNothing) return false;
        r.chat = 2;
        r.stop = &stop;
        if (c.gives != kEmpty) r.ids.assign(kChunks * kChunk, 1);
        return true;
    }
    ChatJoin cj;
    void start(std::atomic<int>* done) {
        cj.line = &line;
        cj.ask = [this](ChatRead& r, bool) { return ask(r); };
        cj.join = [this](const ChatRead&, int n, bool run, ChatJob&) {
            ++told, read = n, on = run;
            return false;
        };
        runner.join = &cj;
        jobs.resize(c.other ? 2 : 1);
        rr.run = &jobs;
        rr.free.assign(jobs.size(), 0);
        for (int s = 0; s < (int) jobs.size(); ++s) {
            jobs[(size_t) s].chat = s;
            rr.b[s].jobs = {s};
            rr.b[s].idle = false;
            ++runner.live;
            runner.q[1].push_back(s);
        }
        std::thread([this, done] {   // (rows_go)
            std::thread t([this] { rows_stage(1, jobs); });
            rows_stage(0, jobs);
            t.join();
            rd_run_end();
            over = true;
            ++*done;
        }).detach();
    }
    // the request told once, with what was read of it, and nothing left behind
    const char* wrong() const {
        if (told != (c.gives == kNothing ? 0 : 1)) return "its request was not told once";
        if (rd.place >= 0 || rd.due || rdw.on) return "a read is left behind";
        if (c.meanwhile == kFailure) return runner.fail ? (read > 0 ? "a read said done beside a failure" : nullptr) : "no failure";
        if (runner.fail || runner.live != 0) return "the slots and reads in flight do not add up";
        if (c.gives == kNothing) return nullptr;
        const int want = c.gives != kRead ? -1 : c.meanwhile == kStop ? kChunk : kChunks * kChunk;
        if (read != want || !on) return "told with another count than it read";
        for (const ChatJob& j : jobs)
            if (!j.ended) return "an answer did not end";
        return nullptr;
    }
};

int main() {
#ifdef ASK_LIVE_HANGS
    const bool old = true;
#else
    const bool old = false;
#endif
    std::vector<Engine*> v;   // (left behind: the threads of one that hangs use it)
    auto* done = new std::atomic<int>(0);
    int want = 0, hung = 0, bad = 0;
    for (int ms : {0, 5, 60})
        for (Gives g : {kRead, kRefused, kEmpty, kNothing})
            for (Meanwhile w : {kQuiet, kStop, kFailure})
                for (bool other : {false, true})
                    for (bool stopped : {false, true}) {
                        v.push_back(new Engine);
                        v.back()->c = Case{ms, g, w, other, stopped};
                        want += !(old && v.back()->c.hangs());
                    }
    for (Engine* e : v) e->start(done);
    for (int i = 0; i < 3000 && done->load() < want; ++i) nap(10);
    if (old) nap(300);   // (the others stay where they are)
    for (const Engine* e : v) {
        const bool over = e->over, should = !(old && e->c.hangs());
        hung += !over;
        const char* why = over != should ? (over ? "it ended, but has to hang" : "the run never ends") : over ? e->wrong() : nullptr;
        if (why && ++bad <= 5)
            std::fprintf(stderr, "FAIL ask %d ms, gives %d, meanwhile %d, other %d, stopped %d: %s (told %d, read %d)\n",
                         e->c.ask_ms, (int) e->c.gives, (int) e->c.meanwhile, (int) e->c.other, (int) e->c.stopped, why,
                         over ? e->told : -1, over ? e->read : -1);
    }
    std::printf("hy4_ask_live_test: %d runs, %d hang, %d not as they should: %s\n", (int) v.size(), hung, bad, bad ? "FAILED" : "OK");
    std::fflush(stdout);
    _exit(bad ? 1 : 0);
}
