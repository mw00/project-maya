// tests/hy4_read_stop_test.cpp - a prompt read between answers (--parallel N, two GPUs) that is stopped: its end comes back.
// rd_end joins the thread that looks the chunks' Engram rows up (HY4_EG_PIPE), so a wait there for a chunk that the STOP
// left out stands for ever, and every running answer with it.  The engine's own lines: tools/test_hy4_read_stop.py cuts
// the lookups' thread, the handshakes (read_stop_waits.inc) and what rd_turn does after a chunk's half (read_stop_turn.inc)
// out of src/hy4/hy4_model.cu and builds this with them, once as they are and once without the repair (READ_STOP_HANGS:
// then exactly the reads with three chunks or more after the STOP have to hang).  GPU events are done at once, the
// lookups take a moment, the two stages are two threads.  No GPU, no model
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <deque>
#include <functional>
#include <mutex>
#include <string>
#include <thread>
#include <unistd.h>
#include <utility>
#include <vector>

#include "hy4_read_items.hpp"

using namespace hy4;

enum { cudaSuccess = 0 };
static int cudaEventSynchronize(int) { return cudaSuccess; }
static double now_s() { return 0; }
static void unpin_this_thread() {}
static void pause_us(int us) {
    if (us > 0) std::this_thread::sleep_for(std::chrono::microseconds(us));
}

struct Engine {
    struct EgJob { int T; int64_t p0; int set; };
    struct { struct { int modules = 4; } eg; } pk;
    struct { int64_t p0 = 0; } rk;
    struct { int64_t eg_want = 0; } sh[2];
    struct { double engram_ms = 0; } st;
    double eg_last_s = 0;
    struct {
        std::thread th;
        std::mutex mu;
        std::condition_variable cv;
        int64_t ready[2] = {0, 0}, seq = 0, seq0 = 0;
        bool live = false, stop = false;
        double s = 0;
    } egp;
    struct {
        std::mutex mu;
        std::condition_variable cv;
        int ready = -1, copied = -1, egq = -1, stop_at = 0;
        bool fail = false, quit = false;
        std::string err;
        std::vector<int> cT, off;
        int ev_eg[2] = {}, ev_s0[2] = {};
    } pp;
    struct Join {
        std::function<void(int)> told;
    } join;
    std::vector<int> far;   // (what the read told)
    struct {
        std::mutex mu;
        std::condition_variable cv;
        std::deque<int> q[2];
        const Join* join = nullptr;
    } runner;
    struct {
        ReadItems it;
        const std::atomic<bool>* stop = nullptr;
    } rd;
    int look_us = 0, stage_us[2] = {0, 0};
    template <typename F>
    void engram_chunk(const EgJob&, int e0, int e1, F&& done) {
        pause_us(look_us);
        for (int e = e0; e < e1; ++e) done(e);
    }
#include "read_stop_waits.inc"

    // the runner's thread of one stage with a read of N chunks, its STOP set while chunk K's stage 0 runs
    std::atomic<bool> stopped{false}, over{false};
    int ran[2] = {0, 0};
    void stage_thread(int stage, int K) {
        std::unique_lock<std::mutex> lk(runner.mu);
        while (true) {
            runner.cv.wait(lk, [&] { return over.load() || !runner.q[stage].empty(); });
            if (runner.q[stage].empty()) return;
            const int k = ReadItems::chunk(runner.q[stage].front());
            runner.q[stage].pop_front();
            const bool alone1 = stage == 1 && rd.it.last(k);
            lk.unlock();
            bool ok = true, last = false;
            if (stage == 0) {   // (rd_stage0)
                if (k >= 2) ok = pp_wait(pp.copied, k - 2);
                ok = ok && eg_pipe_wait(k & 1, egp.seq0 + k, 0);
                pause_us(stage_us[0]);
                if (k == K) stopped = true;
                pp_post(pp.ready, k);
            } else {            // (pp_chunk1, the Engram layers' rows waited for)
                ok = pp_wait(pp.ready, k);
                pp_post(pp.copied, k);
                ok = ok && eg_pipe_wait(k & 1, egp.seq0 + k, pk.eg.modules - 1);
                pause_us(stage_us[1]);
                pp_post(pp.egq, k);
            }
            ++ran[stage];
#include "read_stop_told.inc"
            lk.lock();
#include "read_stop_turn.inc"
            if (last) {
                lk.unlock();
                eg_pipe_end();   // (rd_end)
                lk.lock();
                over = true;
            }
            runner.cv.notify_all();
        }
    }
};

struct Case {
    int N, K;   // (chunks, the one whose stage 0 sees the STOP, N: none)
    Engine* m;  // (left behind: a thread of one that hangs uses it)
    std::atomic<int>* done;
};

static void run(const Case& c, int speed) {
    Engine& m = *c.m;
    m.look_us = speed == 1 ? 400 : 20;
    m.stage_us[0] = speed == 2 ? 300 : 10;
    m.stage_us[1] = speed == 3 ? 300 : 10;
    m.pp.stop_at = c.N;   // (rd_begin)
    m.rd.stop = &m.stopped;
    for (int k = 0; k < c.N; ++k) m.pp.cT.push_back(2048), m.pp.off.push_back(k * 2048);
    m.join.told = [&m](int read) { m.far.push_back(read); };
    m.runner.join = &m.join;
    std::vector<Engine::EgJob> jobs;
    for (int k = 0; k < c.N; ++k) jobs.push_back({2048, (int64_t) k * 2048, k & 1});
    m.eg_pipe_begin(std::move(jobs), true);
    m.rd.it.begin(c.N);
    m.runner.q[0].push_back(ReadItems::item(0));
    std::thread([c] {
        std::thread a([&] { c.m->stage_thread(0, c.K); }), b([&] { c.m->stage_thread(1, c.K); });
        a.join();
        b.join();
        ++*c.done;
    }).detach();
}

int main() {
#ifdef READ_STOP_HANGS
    const bool hangs = true;
#else
    const bool hangs = false;
#endif
    int cases = 0, bad = 0, hung = 0;
    for (int speed = 0; speed < 4; ++speed) {   // (even, slow lookups, slow stage 0, slow stage 1)
        std::vector<Case> v;
        auto* done = new std::atomic<int>(0);
        int want = 0;
        for (int N = 1; N <= 12; ++N)
            for (int K = 0; K <= N; ++K) {
                v.push_back({N, K, new Engine, done});
                want += !(hangs && N >= K + 4);
            }
        for (const Case& c : v) run(c, speed);
        for (int i = 0; i < 3000 && done->load() < want; ++i) std::this_thread::sleep_for(std::chrono::milliseconds(10));
        if (hangs) std::this_thread::sleep_for(std::chrono::milliseconds(300));   // (the others stay where they are)
        for (const Case& c : v) {
            ++cases;
            const bool over = c.m->over.load(), should = !(hangs && c.N >= c.K + 4);
            const int chunks = c.K < c.N ? c.K + 1 : c.N;
            hung += !over;
            std::vector<int> far;   // (every chunk but the last one)
            for (int k = 1; k < chunks; ++k) far.push_back(k * 2048);
            if (over != should || (over && (c.m->ran[0] != chunks || c.m->ran[1] != chunks || c.m->far != far))) {
                if (++bad <= 5)
                    std::fprintf(stderr, "FAIL %d chunks, STOP at chunk %d, speed %d: %s\n", c.N, c.K, speed,
                                 over ? "it ended, but not as it should" : "the read's end never comes back");
            }
        }
    }
    std::printf("hy4_read_stop_test: %d reads, %d hang, %d not as they should: %s\n", cases, hung, bad, bad ? "FAILED" : "OK");
    std::fflush(stdout);
    _exit(bad ? 1 : 0);   // (threads that hang are left behind)
}
