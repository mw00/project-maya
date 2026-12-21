// maya-hy4 --serve --parallel N without a GPU and without a model: the server loop as it is (src/hy4/hy4_serve_chats.inc)
// around a made-up engine.  tools/test_hy4_serve_chats.py builds and drives it; main_parts.inc is what it takes word for
// word out of src/hy4/hy4_main.cpp (parse_ids, parse_gen, shared_start, the kept conversations, serve_settings).
//
// A row of this engine's logits depends on all a conversation holds: its length, its first and its last tokens.  So an
// answer that reads a token of the other conversation, or goes on from a wrong place, comes out differently.  And the
// engine ends the process (FAULT ..., exit code 9) when the loop asks for what the real one cannot do: a conversation
// changed, saved or read while two write, a window whose ring rows are gone, a context overrun.
//
// Settings: FAKE_FAIL=1 the first joint run ends with an error, 2: without a text.  FAKE_EARLY=n the first n fail before they begin.
// FAKE_NOPIN=n no pinned memory from the n-th buffer on (1: none at all).  FAKE_ROWS=1 with HY4_ROWS: its buffers too
// (src/hy4/hy4_chats_bufs.inc, as it is), FAKE_GPUS=1: as one GPU asks for them.
// FAKE_LOADFAIL=n every n-th load of a kept conversation stops half way.
// FAKE_SAVE_US=n what a save takes.  FAKE_BADPOINTS=1 restore points come back with another sequence's hash.
// FAKE_CHATS=n so many conversations (2).  FAKE_SAY_MOVES=1 a NOTE line for each move inside answers.
// FAKE_MIXED=1 a wrong engine, for the test of the test: while two write, a row depends on the other conversation too.
// FAKE_DRAFTS=n a step's usual drafts (2, at most 7).  FAKE_SHARE=1 the answers that write share a round's rows as the engine
// deals them out (share_rows of hy4_rows.hpp), so each gets fewer drafts the more there are.
// FAKE_ALONE_MS=n each chunk of a prompt that stops the answers takes so long.
// FAKE_LATER=n the context of each conversation after the first (12,000, the first one's is 100,000).
// FAKE_SURE=1 every draft is the right one and sure.
// FAKE_HOLD=n each conversation goes on for n windows, and a read beside answers (with FAKE_ALONE_MS one that stops them too) for
// n chunks, for every line that has come, and then stands; from FAKE_LINES=m lines on (STOP lines count) nothing is held any
// more.  So what a test sends meets the answers while they write, however late it comes.  Experts that have to move go first.
// FAKE_STEP=n the k-th chunk of a read beside answers stands until n + k lines have come (k from 0): a test lets them go one by one.
// FAKE_NOEND=1 no answer ends before the tokens asked for (7, the end token, is never drawn).
// FAKE_WEAVE=1 a request that comes while others write is read between their windows and joins them (ChatJoin, HY4_ROWS on
// two GPUs): the read runs beside the answers, in chunks as forward() reads a prompt.  FAKE_WEAVE=2: for the test of the test,
// such a read leaves out its last chunk's last token.  FAKE_READ_MS=n each of its chunks takes so long.  FAKE_WEAVE=4: every such read is refused,
// nothing moved.  FAKE_ONE=1 with it: one GPU's way (rd1_turn), the answers' rounds
// and the read's chunks one after the other on chats_go's thread, ask and join called there.
#include <algorithm>
#include <atomic>
#include <chrono>
#include <clocale>
#include <cmath>
#include <condition_variable>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <filesystem>
#include <fstream>
#include <functional>
#include <memory>
#include <mutex>
#include <random>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#include "hy4_answer.hpp"
#include "hy4_chats.hpp"
#include "hy4_eg_sets.hpp"
#include "hy4_inside.hpp"
#include "hy4_lines.hpp"
#include "hy4_pick.hpp"
#include "hy4_rows.hpp"
#include "mm3_os.hpp"
#include "mm3_sample.hpp"
#include "mm3_slots.hpp"

static double now() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}
static void nap(int us) { std::this_thread::sleep_for(std::chrono::microseconds(us)); }
static int set_to(const char* name, int otherwise) {
    const char* v = std::getenv(name);
    return v && *v ? std::atoi(v) : otherwise;
}
// FAKE_HOLD: the lines that have come, counted where the loop's reader takes them.  It comes back for more only when it has
// handed over all it had, so a line counted here is one the loop knows of.  At the end of the input nobody is held
static std::atomic<int> lines_in{0};
namespace mm3::os {
inline long read_stdin_counted(char* p, size_t n) {
    static int got = 0;
    lines_in.store(got);
    const long r = read_stdin(p, n);
    if (r > 0) got += (int) std::count(p, p + r, '\n');
    else lines_in.store(1 << 20);
    return r;
}
}   // namespace mm3::os
[[noreturn]] static void fault(const char* what) {
    std::printf("FAULT %s\n", what);
    std::fflush(stdout);
    std::_Exit(9);
}
static uint64_t mix(uint64_t h, uint64_t x) {
    h ^= x + 0x9E3779B97F4A7C15ull + (h << 6) + (h >> 2);
    h *= 0xBF58476D1CE4E5B9ull;
    return h ^ (h >> 29);
}

// ---- the host's pinned memory, as much of it as FAKE_NOPIN leaves
enum cudaError_t { cudaSuccess = 0, cudaErrorMemoryAllocation = 2 };
enum { cudaEventDisableTiming = 2 };
static int pins_asked = 0, pins_live = 0, events_live = 0;
static const char* cudaGetErrorString(cudaError_t) { return "made-up: no memory"; }
static volatile int device = 0;
static cudaError_t cudaSetDevice(int d) {   // (the number is used: a checker sees where it was read from)
    device = d;
    return cudaSuccess;
}
static cudaError_t cudaMallocHost(void** p, size_t n) {
    static const int none_from = set_to("FAKE_NOPIN", 0);
    if (++pins_asked >= none_from && none_from > 0) return cudaErrorMemoryAllocation;
    ++pins_live;
    *p = std::malloc(n);
    return cudaSuccess;
}
static void cudaFreeHost(void* p) {
    --pins_live;
    std::free(p);
}
static cudaError_t cudaEventCreateWithFlags(cudaEvent_t* e, unsigned) {
    ++events_live;
    *e = (cudaEvent_t) std::malloc(1);
    return cudaSuccess;
}
static void cudaEventDestroy(cudaEvent_t e) {
    --events_live;
    std::free(e);
}
#define CK(x)                                                     \
    do {                                                          \
        const cudaError_t e_ = (x);                               \
        if (e_ != cudaSuccess) {                                  \
            err = std::string(#x) + ": " + cudaGetErrorString(e_); \
            return false;                                         \
        }                                                         \
    } while (0)

namespace hy4 {
// the engine's buffers for several answers, made by its own code in a model of a few numbers
struct Impl {
    static constexpr int W = 16;
    struct Gpu {
        int dev = 0;
    };
    struct Eg {
        int modules = 2, head_dim = 4;
        int cols() const { return 3; }
    };
    struct RowsBuf {
        int* pos = nullptr;
        float *hx = nullptr, *logits = nullptr;
        cudaEvent_t ev_read = nullptr, ev_out = nullptr;
        WindowPicks pend;
    };
    struct RowsRun {
        RowsBuf b[kRowSlots];
        bool made = false;
        std::vector<void*> pinned;
        size_t pinned_b = 0;
        std::vector<cudaEvent_t> evs;
    } rr;
    struct {
        std::vector<ChatWin> w;
        std::vector<void*> pinned;
        std::vector<cudaEvent_t> evs;
        size_t pinned_b = 0;
    } runner;
    static bool one_gpu() { return set_to("FAKE_GPUS", 2) == 1; }
    struct {
        bool on = !one_gpu();
        int g0 = on ? 0 : -1;          // (as pp_init leaves it on one GPU)
    } pp;
    struct {
        int hc = 2, n_embd = 8, n_vocab = 300, n_layer = 4, n_used = 2;
    } g;
    struct {
        Eg eg;
    } pk;
    std::vector<Gpu> G = std::vector<Gpu>(one_gpu() ? 1 : 2);
    int Tc = 64, head_gpu = one_gpu() ? 0 : 1, chat_break = 0;
    EgSet eg_sets[kEgSets];
    const float* eg_scale = nullptr;
    ~Impl() { chats_free(); }
    static bool rows_env() { return set_to("FAKE_ROWS", 0) != 0; }
#include "hy4_chats_bufs.inc"
};

struct PicSpan {};
struct VisionGeo {
    int image_token = -5;
};

class Model {
  public:
    struct Stats {
        double experts = 0, cpu_experts = 0;
    };
    struct Image {};
    int saves = 0, loads = 0, fails = 0, moved = 0;

    // ---- what it is
    int64_t max_ctx() const { return kFirst; }
    int64_t chat_ctx(int c) const { return c ? later : kFirst; }
    int64_t chat_back(int c) const { return c ? 2048 : INT64_MAX; }
    int chat_bound() const { return bound; }
    int vocab() const { return V; }
    int chunk() const { return kChunk; }
    bool pipelines(int n) const { return n > kChunk; }
    bool chunks(int, std::vector<int>&) const { return false; }
    bool has_draft() const { return true; }
    const Stats& stats() const { return st; }
    const VisionGeo* vision() const { return nullptr; }
    const std::string& broken() const { return broke; }
    int row_top(int) const { return -1; }
    int late_check(bool) { return 0; }
    static bool pin(void*, size_t) { return false; }
    static void unpin(void*) {}
    void reading(int64_t, int64_t) {}
    void set_images(std::vector<Image>) {}
    void snap_pictures(std::vector<SnapPic>) {}
    bool set_pictures(std::vector<PicSpan>, std::string&) { return true; }
    bool save_profile(std::string&) { return true; }
    void watch(const std::atomic<bool>* s, std::function<void(int)> f) { stop = s, told = std::move(f); }

    // ---- what the loop may do only while no two write
    void answered(int64_t) { alone("answered"); }
    void idle(const std::function<bool()>&) { alone("idle"), nap(300); }
    bool chat_bind(int c, std::string&) {
        alone("chat_bind");
        bound = c;
        return true;
    }
    bool can_swap() const { return true; }
    long long swaps() const { return moved; }
    bool swap_inside(int64_t, int, std::string&) {
        alone("swap_inside"), nap(200);
        ++moved;
        if (say_moves) std::printf("NOTE moved\n"), std::fflush(stdout);
        return true;
    }

    // ---- a conversation's rows: the first one's rings with restore points, the second one's shorter and without
    int64_t end() const { return (int64_t) h[bound].size(); }
    int64_t ring_rows() const { return ring(bound); }
    bool resumable(int64_t p) const {
        return p <= end() && (p == 0 || std::max<int64_t>(0, p - 511) >= std::max(lo[bound], end() - ring(bound)));
    }
    int64_t restorable(const int* ids, int64_t upto, const std::vector<SnapPic>&) const {
        const int64_t i = bound ? -1 : snap_pick(points, ids, upto, end());
        return i < 0 ? 0 : points[(size_t) i].at;
    }
    int64_t restore(const int* ids, int64_t upto, const std::vector<SnapPic>& pics, std::string&) {
        const int64_t s = restorable(ids, upto, pics);
        if (s <= 0) return s;
        if (!std::equal(ids, ids + s, h[0].begin())) fault("a restore point of another sequence");
        snap_drop(points, s);
        h[0].resize((size_t) s);
        lo[0] = s - 512;
        return s;
    }

    // ---- kept conversations: the slot's head as the engine writes it (magic, identity, tokens, rows, MTP), the tokens,
    //      then the ring's rows, here one number a position made of the position and its token
    std::string kv_spill_file() const { return ""; }
    std::string slot_identity() const { return "fake"; }
    uint64_t slot_bytes(int64_t n, int64_t keep) const { return kHead + 4 * n + 8 * keep; }
    uint64_t snap_copies_bytes(int64_t) const { return 0; }
    std::vector<SnapCopy> snap_copies(int64_t n) const {
        std::vector<SnapCopy> v;
        if (bound == 0)
            for (size_t i : snap_keep(points, n, kStep)) v.push_back({points[i], rows_of(i)});
        return v;
    }
    void snap_put_back(const std::vector<SnapCopy>& v) {
        if (bound && !v.empty()) fault("restore points into the second conversation");
        for (const SnapCopy& c : v) {
            const size_t i = (size_t) (c.p.at / kStep - 1);
            if (c.rows != rows_of(i)) fault("a restore point's rows");
            points[i] = c.p;
            if (bad_points) points[i].hash = 1;
        }
    }
    uint64_t slot_save(const std::vector<int>& t, int64_t keep, std::vector<uint8_t>& out, std::string& err) {
        alone("slot_save");
        const int64_t n = (int64_t) t.size();
        if (n <= 0 || n > end() || !std::equal(t.begin(), t.end(), h[bound].begin())) fault("slot_save: not its tokens");
        keep = std::min({keep, n, n - std::max(lo[bound], end() - ring(bound))});
        if (keep < std::min<int64_t>(n, 512)) {
            err = "made-up: the rings no longer hold its end";
            return 0;
        }
        nap(save_us);
        ++saves;
        out.assign(slot_bytes(n, keep), 0);
        uint8_t* o = out.data();
        const auto put = [&](const void* p, size_t b) { std::memcpy(o, p, b), o += b; };
        const auto num = [&](uint64_t v) { put(&v, 8); };
        num(1), num(4), put("fake", 4), num((uint64_t) n), num((uint64_t) keep), num(0);
        put(t.data(), 4 * (size_t) n);
        for (int64_t p = n - keep; p < n; ++p) num(mix((uint64_t) p, (uint64_t) t[(size_t) p]));
        return out.size();
    }
    bool slot_load(const uint8_t* d, size_t bytes, std::vector<int>& t, int64_t& keep, std::string& err) {
        alone("slot_load");
        uint64_t n, held;
        std::memcpy(&n, d + 20, 8);
        std::memcpy(&held, d + 28, 8);
        if ((int64_t) n > chat_ctx(bound)) fault("slot_load: longer than the conversation's context");
        if (bytes != slot_bytes((int64_t) n, (int64_t) held)) fault("slot_load: its size");
        keep = std::min<int64_t>((int64_t) held, ring(bound));
        nap(300);
        ++loads;
        if (bound == 0) snap_drop(points, 0);
        if (load_fail > 0 && loads % load_fail == 0) {
            ++fails;
            h[bound].clear();
            lo[bound] = 0;
            err = "made-up: half a load";
            return false;
        }
        t.resize(n);
        std::memcpy(t.data(), d + kHead, 4 * n);
        for (int64_t p = (int64_t) n - keep; p < (int64_t) n; ++p) {
            uint64_t v;
            std::memcpy(&v, d + kHead + 4 * n + 8 * (size_t) (p - (int64_t) (n - held)), 8);
            if (v != mix((uint64_t) p, (uint64_t) t[(size_t) p])) fault("slot_load: a row of another place");
        }
        h[bound] = t;
        lo[bound] = (int64_t) n - keep;
        return true;
    }

    // ---- one conversation alone
    bool forward(const int* ids, int n, int64_t pos, int want, float* lg, std::string&) {
        alone("forward");
        if (n <= kChunk) {
            if (want > 0) stands(wins, bound);
            nap(60);
            window(bound, ids, n, pos, want, lg);
            st.experts += 300, st.cpu_experts += 20;
            return true;
        }
        for (int a = 0; a < n; a += kChunk) {   // (a prompt, its logits are not asked for; a STOP ends it between chunks)
            const int T = std::min(kChunk, n - a);
            if (alone_ms > 0) stands(chunks_of, bound);
            nap(100 + 1000 * alone_ms);
            window(bound, ids + a, T, pos + a, 0, lg);
            if (told) told(a + T);
            if (stop && stop->load() && a + T < n) return true;
        }
        return true;
    }
    bool draft(int tok, int64_t pos, int n, float, std::vector<int>& d, std::vector<float>& conf, std::string&) {
        alone("draft");
        drafts(bound, tok, pos, n, d, conf);
        return true;
    }

    // ---- two at once: a thread a conversation, what the host does with their rows one at a time, as in the engine
    bool chats_ready(std::string& err) {
        alone("chats_ready");
        const int n = std::clamp(set_to("FAKE_CHATS", 2), 2, kChatsMax);
        if ((int) bufs.runner.w.size() == n || bufs.chats_windows(n, err)) return true;
        if (pins_live || events_live || bufs.runner.pinned_b || bufs.rr.pinned_b) fault("buffers half made are left");
        return false;
    }
    bool chats_weave() const { return weave > 0; }
    bool chats_reads(int n) const { return n > 16; }
    bool chats_go(std::vector<ChatJob>& jobs, ChatRun, uint64_t, std::string& err, const std::atomic<bool>* pause,
                  const ChatJoin* join = nullptr) {
        if (bufs.runner.w.empty()) fault("two at once without buffers");
        if (bufs.rows_env() && !bufs.rows_windows(err)) return false;   // (as rows_go begins)
        if (early > 0) {   // (whatever is bound stays bound)
            --early;
            err = "made-up: a fault before the run";
            return false;
        }
        if (busy.exchange(true)) fault("chats_go twice");
        ++runs;
        if (join && !weave) fault("a join where the engine does not weave");
        constexpr size_t kMost = 64;   // (entries of a run: those of answers that ended and were followed up stay)
        jobs.reserve(kMost);           // (as the engine: a request that joins moves none that runs)
        std::mutex mu;
        std::vector<std::thread> th;
        std::atomic<int> live{0};
        std::unique_ptr<std::atomic<bool>[]> running(new std::atomic<bool>[kMost]);
        std::vector<char> freed(jobs.size(), 0);   // (an ended entry whose place a follow-up read took: rows_free_place)
        auto go = [&](size_t i) {
            ++live;
            running[i] = true;
            th.emplace_back([&, i, job = &jobs[i]] {   // (its entry stays where it is: reserved.  Looked up here: the list grows beside it)
                ChatJob& j = *job;
                std::vector<float> lg((size_t) V * 8), conf;
                std::vector<int> d, w;
                while (!j.ended && !j.parked) {
                    {
                        std::lock_guard<std::mutex> lk(mu);
                        int n = j.drafts();
                        if (n < 0 || n > j.n_draft) fault("more drafts than there is room for");
                        n = shared_drafts(n, live);
                        drafts(j.chat, j.tok, j.pos, n, d, conf);
                    }
                    w.assign(1, j.tok);
                    for (size_t i = 0; i < d.size() && conf[i] >= j.floor; ++i) w.push_back(d[i]);
                    stands(wins, j.chat, pause);
                    nap(30 + (int) (j.rounds * 37 % 90));
                    if (mixed) {
                        std::lock_guard<std::mutex> lk(mu);
                        other = j.rounds + 1;
                    }
                    window(j.chat, w.data(), (int) w.size(), j.pos, (int) w.size(), lg.data());
                    std::lock_guard<std::mutex> lk(mu);
                    int kept = 0;
                    ++j.rounds;
                    j.ended = !j.accept(lg.data(), w.data(), (int) w.size(), kept, j.tok);
                    if (kept < 1 || kept > (int) w.size()) fault("a window's kept rows");
                    j.pos += kept;
                    j.parked = !j.ended && pause->load();
                }
                running[i] = false;
                --live;
            });
        };
        if (join && one) {   // (ONE GPU: rows_go's one-slot loop on this thread, rd1_turn between two rounds)
            go_one(jobs, freed, pause, join);
        } else {
            for (size_t i = 0; i < jobs.size(); ++i) go(i);
        }
        auto no_second = [&] {   // (a line while a read waits or runs: ask may not give another one)
            if (!join->line->load()) return;
            ChatRead r2;
            if (join->ask(r2, false)) fault("a second read asked for while one is under way");
        };
        // (the first stage's turn between steps, beside the answers: a line asked for, a read in chunks, its join)
        while (join && !one && live.load() > 0) {
            if (!join->line->load()) {
                nap(40);
                continue;
            }
            ChatRead r;
            if (!join->ask(r, true)) continue;
            if (r.ids.empty() || r.chat < 0) fault("an empty read asked for");
            // (rows_free_place: an entry at its place - a follow-up turn of an answer that ended - waits until that answer
            //  is through its last window, then its place is cut to its kept end; one parked there: refused)
            bool parked = false;
            for (size_t i = 0; i < jobs.size() && !parked; ++i) {
                if (freed[i] || jobs[i].chat != r.chat) continue;
                for (;;) {
                    {
                        std::lock_guard<std::mutex> lk(mu);
                        if (!running[i] && jobs[i].ended) break;
                        if (!running[i]) {
                            parked = true;
                            break;
                        }
                    }
                    nap(40);
                    no_second();
                }
                if (parked) break;
                h[r.chat].resize((size_t) std::min<int64_t>(jobs[i].pos, (int64_t) h[r.chat].size()));
                freed[i] = 1;
                ++followed;
            }
            int read = -1;
            const int64_t held = (int64_t) h[r.chat].size();
            if (!parked && weave != 4 && r.pos <= held && (r.pos == 0 || std::max<int64_t>(0, r.pos - 511) >= std::max(lo[r.chat], held - ring(r.chat)))) {
                const int n = (int) r.ids.size() - (weave == 2 ? 1 : 0);
                std::vector<float> lg((size_t) V);
                read = 0;
                for (int a = 0; a < n; a += kChunk) {
                    const int T = std::min(kChunk, n - a);
                    while (!goes_on(chunks_of, r.chat) && !pause->load()) {   // (an answer that ends meanwhile is told)
                        nap(100);
                        no_second();
                    }
                    ++chunks_of[r.chat];
                    nap(100 + 1000 * read_ms);
                    window(r.chat, r.ids.data() + a, T, r.pos + a, 0, lg.data());
                    read = a + T;
                    no_second();
                    if (r.stop && r.stop->load() && read < n) break;
                    if (read < n && join->told) join->told(read);
                }
                if (weave == 2) read = (int) r.ids.size();   // (its last token said read, not read)
                ++woven;
            }
            ChatJob j;
            if (join->join(r, read, true, j)) {
                if (read != (int) r.ids.size()) fault("a request joined whose prompt was not read");
                if (std::count(freed.begin(), freed.end(), 0) >= kChatsMax) fault("more requests at once than there are conversations");
                if (jobs.size() >= kMost) fault("more entries in a run than the fake holds");
                if (j.chat != r.chat || j.pos != r.pos + read || j.drafts() != 0) fault("a joined request not at its read's end");
                jobs.push_back(std::move(j));
                freed.push_back(0);
                go(jobs.size() - 1);
            }
        }
        for (std::thread& t : th) t.join();
        for (size_t i = 0; i < jobs.size(); ++i)
            if (!freed[i]) h[jobs[i].chat].resize((size_t) std::min<int64_t>(jobs[i].pos, (int64_t) h[jobs[i].chat].size()));
        bound = 0;
        other = 0;
        busy = false;
        if (!fail) return true;
        err = fail == 2 ? "" : "made-up: a fault in the run";
        fail = 0;
        return false;
    }

  private:
    // FAKE_ONE: one GPU's Rows - every running answer's window in one round, then rd1_turn: the line asked for (no second
    // read while one is under way), the read's next chunk on its place once the answer that ended there is through, its
    // join.  The loop goes on while a read is under way, with no answers left too
    void go_one(std::vector<ChatJob>& jobs, std::vector<char>& freed, const std::atomic<bool>* pause, const ChatJoin* join) {
        ++ones;
        std::vector<float> lg((size_t) V * 8), conf;
        std::vector<int> d, w;
        struct Read {
            bool on = false;
            ChatRead r;
            int done = 0;
        } rd;
        auto running = [&] {
            for (const ChatJob& j : jobs)
                if (!j.ended && !j.parked) return true;
            return false;
        };
        while (running() || rd.on) {
            for (size_t i = 0; i < jobs.size(); ++i) {   // (a round: each running answer's window)
                ChatJob& j = jobs[i];
                if (j.ended || j.parked || freed[i] || (!goes_on(wins, j.chat) && !pause->load())) continue;
                ++wins[j.chat];
                int n = j.drafts();
                if (n < 0 || n > j.n_draft) fault("more drafts than there is room for");
                n = shared_drafts(n, (int) std::count_if(jobs.begin(), jobs.end(), [](const ChatJob& x) { return !x.ended && !x.parked; }));
                drafts(j.chat, j.tok, j.pos, n, d, conf);
                w.assign(1, j.tok);
                for (size_t x = 0; x < d.size() && conf[x] >= j.floor; ++x) w.push_back(d[x]);
                window(j.chat, w.data(), (int) w.size(), j.pos, (int) w.size(), lg.data());
                int kept = 0;
                ++j.rounds;
                j.ended = !j.accept(lg.data(), w.data(), (int) w.size(), kept, j.tok);
                if (kept < 1 || kept > (int) w.size()) fault("a window's kept rows");
                j.pos += kept;
                j.parked = !j.ended && pause->load();
            }
            nap(60);
            if (join->line->load()) {   // (rd1_turn: the lines)
                ChatRead r;
                const bool can = !rd.on;
                if (join->ask(r, can)) {
                    if (!can) fault("a second read asked for while one is under way");
                    if (r.ids.empty() || r.chat < 0) fault("an empty read asked for");
                    rd = Read();
                    rd.on = true;
                    rd.r = std::move(r);
                }
            }
            if (!rd.on) continue;
            ChatRead& r = rd.r;
            if (rd.done == 0) {
                bool parked = false;   // (the answers park: a read not begun told as refused)
                for (size_t i = 0; i < jobs.size(); ++i)
                    if (!freed[i] && jobs[i].chat == r.chat) {
                        if (!jobs[i].ended) parked = true;
                        if (jobs[i].ended && !jobs[i].parked) {   // (rows_free_place: through its last window, cut)
                            h[r.chat].resize((size_t) std::min<int64_t>(jobs[i].pos, (int64_t) h[r.chat].size()));
                            freed[i] = 1;
                            ++followed;
                        }
                    }
                parked = parked || pause->load() || weave == 4;
                const int64_t held = (int64_t) h[r.chat].size();
                if (parked || r.pos > held ||
                    (r.pos > 0 && std::max<int64_t>(0, r.pos - 511) < std::max(lo[r.chat], held - ring(r.chat)))) {
                    ChatJob j;
                    (void) join->join(r, -1, true, j);
                    rd = Read();
                    continue;
                }
            }
            const int n = (int) r.ids.size() - (weave == 2 ? 1 : 0);
            const bool stopped = r.stop && r.stop->load();
            if (!stopped && rd.done < n) {   // (one chunk a turn)
                if (!goes_on(chunks_of, r.chat) && !pause->load()) continue;
                ++chunks_of[r.chat];
                const int T = std::min(kChunk, n - rd.done);
                nap(1000 * read_ms);
                window(r.chat, r.ids.data() + rd.done, T, r.pos + rd.done, 0, lg.data());
                rd.done += T;
                if (rd.done < n && !(r.stop && r.stop->load())) {
                    if (join->told) join->told(rd.done);
                    continue;
                }
            }
            const int read = weave == 2 && rd.done == n ? (int) r.ids.size() : rd.done;
            ++woven;
            ChatJob j;
            if (join->join(r, read, true, j)) {
                if (read != (int) r.ids.size()) fault("a request joined whose prompt was not read");
                if (std::count(freed.begin(), freed.end(), 0) >= kChatsMax) fault("more requests at once than there are conversations");
                if (jobs.size() >= 64) fault("more entries in a run than the fake holds");
                if (j.chat != r.chat || j.pos != r.pos + read || j.drafts() != 0) fault("a joined request not at its read's end");
                jobs.push_back(std::move(j));
                freed.push_back(0);
            }
            rd = Read();
        }
    }
    static constexpr int V = 300, kChunk = 64;
    static constexpr int64_t kStep = 2048, kFirst = 100000;
    const int64_t later = set_to("FAKE_LATER", 12000);
    static constexpr size_t kHead = 8 * 5 + 4;
    std::vector<int> h[kChatsMax];    // what each conversation holds (may reach past the kept drafts)
    int64_t lo[kChatsMax] = {};       // the first position whose ring row is there
    std::vector<SnapPoint> points = std::vector<SnapPoint>(48);
    int bound = 0;
    std::atomic<bool> busy{false};
    std::atomic<int> other{0};
    const std::atomic<bool>* stop = nullptr;
    std::function<void(int)> told;
    Stats st;
    std::string broke;
    int fail = set_to("FAKE_FAIL", 0);
    int early = set_to("FAKE_EARLY", 0);
    Impl bufs;
    const bool bad_points = set_to("FAKE_BADPOINTS", 0) != 0;
    const bool mixed = set_to("FAKE_MIXED", 0) != 0;
    const bool no_end = set_to("FAKE_NOEND", 0) != 0;
    const bool say_moves = set_to("FAKE_SAY_MOVES", 0) != 0;
    const int weave = set_to("FAKE_WEAVE", 0), read_ms = set_to("FAKE_READ_MS", 0), alone_ms = set_to("FAKE_ALONE_MS", 0);
    const bool one = set_to("FAKE_ONE", 0) != 0;   // (with FAKE_WEAVE: one GPU's loop, everything on chats_go's thread)

  public:
    int woven = 0, followed = 0;      // (reads between the answers' windows; of them at the place of an answer that ended)
    int fewer = 0;                    // (FAKE_SHARE: windows with fewer drafts than their answer asked for)
    int ones = 0;                     // (FAKE_ONE: runs through one GPU's loop)
    int runs = 0;                     // (runs of several answers: how often they stood is one less)

  private:
    const int save_us = set_to("FAKE_SAVE_US", 300), load_fail = set_to("FAKE_LOADFAIL", 0);

    const bool share = set_to("FAKE_SHARE", 0) != 0, sure = set_to("FAKE_SURE", 0) != 0;
    const int hold = set_to("FAKE_HOLD", 0), hold_lines = set_to("FAKE_LINES", 2), step = set_to("FAKE_STEP", 0);
    std::atomic<int> wins[kChatsMax] = {}, chunks_of[kChatsMax] = {};   // (FAKE_HOLD: what each conversation has done of both)

    bool goes_on(const std::atomic<int>* done, int c) const {
        const int lines = lines_in.load();
        if (step > 0 && done == chunks_of && lines < step + done[c].load()) return false;
        return hold <= 0 || lines >= hold_lines || done[c].load() < hold * lines;
    }
    // one more window or chunk of conversation c, when it may (pause: the others wait for it to park)
    void stands(std::atomic<int>* done, int c, const std::atomic<bool>* pause = nullptr) {
        while (!goes_on(done, c) && !(pause && pause->load())) nap(100);
        ++done[c];
    }

    // the drafts an answer gets that wants n, beside others that want as many (writing: how many there are, itself too)
    int shared_drafts(int n, int writing) {
        if (!share || writing < 2) return n;
        const int got = share_rows(std::vector<int>((size_t) writing, n)).front() - 1;
        fewer += got < n;
        return got;
    }
    void alone(const char* what) const {
        if (busy) fault((std::string(what) + " while two write").c_str());
    }
    static int64_t ring(int c) { return c ? 2560 : 16896; }
    static std::vector<uint8_t> rows_of(size_t point) { return std::vector<uint8_t>(64, (uint8_t) point); }
    uint64_t key(int c) const {
        const std::vector<int>& x = h[c];
        uint64_t k = x.size();
        for (size_t i = x.size() > 4 ? x.size() - 4 : 0; i < x.size(); ++i) k = mix(k, (uint64_t) x[i]);
        return mix(k, x.empty() ? 0 : (uint64_t) x[0]);
    }
    void row(int c, float* out) const {
        uint64_t k = key(c) + (uint64_t) other.load();
        for (int i = 0; i < V; ++i) {
            k = k * 6364136223846793005ull + 1442695040888963407ull;
            const float u = (float) (k >> 40) / 16777216.0f;
            out[i] = 14.0f * u * u * u;
        }
        if (no_end) out[7] = -1000.0f;
    }
    void window(int c, const int* ids, int n, int64_t pos, int want, float* lg) {
        const int64_t held = (int64_t) h[c].size(), first = std::max(lo[c], held - ring(c));
        if (pos > held || pos + n > chat_ctx(c)) fault("a window past the conversation's end");
        if (pos > 0 && std::max<int64_t>(0, pos - 511) < first) fault("a window whose ring rows are gone");
        lo[c] = pos == 0 ? 0 : first;
        if (c == 0) snap_drop(points, pos);
        h[c].resize((size_t) pos);
        for (int i = 0; i < n; ++i) {
            h[c].push_back(ids[i]);
            if (i >= n - want) row(c, lg + (size_t) (i - (n - want)) * V);
        }
        if (c != 0) return;
        for (int64_t s = (pos / kStep + 1) * kStep; s <= pos + n && s / kStep <= (int64_t) points.size(); s += kStep)
            points[(size_t) (s / kStep - 1)] = {s, snap_hash(h[0].data(), s)};
    }
    void drafts(int c, int tok, int64_t pos, int n, std::vector<int>& d, std::vector<float>& conf) {
        const std::vector<int> before = h[c];
        h[c].resize((size_t) pos);
        h[c].push_back(tok);
        d.clear(), conf.clear();
        std::vector<float> r(V);
        for (int i = 0; i < n; ++i) {   // (three of four the row's own top token, one of nine not sure enough)
            const uint64_t k = mix(key(c), 7);
            row(c, r.data());
            d.push_back(k % 4 == 0 && !sure ? (int) (k / 4 % V) : argmax(r.data(), V));
            conf.push_back(k % 9 == 0 && !sure ? 0.1f : 0.95f);
            h[c].push_back(d.back());
        }
        h[c] = before;
    }
};
}   // namespace hy4

// ---- what the loop uses of hy4_main.cpp and needs no text of: pictures (one made-up picture, its rows are never asked)
using Held = hy4::SnapPic;
struct Pic {
    long long start;
    uint64_t hash;
};
struct PicKeep {
    size_t cap;
};
struct Unpin {
    void* p;
    bool on;
    ~Unpin() {
        if (on) hy4::Model::unpin(p);
    }
};
static bool picture_rows(hy4::Model&, const std::vector<Pic>&, const std::vector<int>&, size_t,
                         std::vector<hy4::Model::Image>&, std::string&, PicKeep*, int*, const std::atomic<bool>*) {
    return true;
}
static std::vector<hy4::PicSpan> spans_of(const hy4::Model&, const std::vector<Pic>&) { return {}; }
static bool read_pics(const std::string&, std::vector<Pic>& p, std::string&) {
    p.push_back({1, 42});
    return true;
}
static void serve_header(hy4::Model&, int) {}
static void say_end(hy4::Model&) { std::printf("END\n"); }
[[noreturn]] static void after_end() {
    std::fflush(stdout);
    std::_Exit(3);
}

#include "main_parts.inc"
#define HY4_WAITS_EVERY 0.002
#define read_stdin read_stdin_counted
#include "hy4_serve_chats.inc"
#undef read_stdin

int main() {
    static hy4::Model m;
    const int rc = serve_chats(m, {7}, std::clamp(set_to("FAKE_DRAFTS", 2), 1, 7), 0.8f, std::clamp(set_to("FAKE_CHATS", 2), 2, hy4::kChatsMax), "/nowhere");
    std::fprintf(stderr, "slots: %d saves %d loads %d failed, moved %d times, %d read between answers (%d where one ended, %d runs on one thread)\n",
                 m.saves, m.loads, m.fails, m.moved, m.woven, m.followed, m.ones);
    std::fprintf(stderr, "buffers: %d asked for, %d there\n", pins_asked, pins_live);
    std::fprintf(stderr, "runs: %d\n", m.runs);
    std::fprintf(stderr, "windows with fewer drafts: %d\n", m.fewer);
    return rc;
}
