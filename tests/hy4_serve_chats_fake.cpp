// maya-hy4 --serve --parallel 2 without a GPU and without a model: the server loop as it is (src/hy4/hy4_serve_chats.inc)
// around a made-up engine.  tools/test_hy4_serve_chats.py builds and drives it; main_parts.inc is what it takes word for
// word out of src/hy4/hy4_main.cpp (parse_ids, parse_gen, shared_start, the kept conversations, serve_settings).
//
// A row of this engine's logits depends on all a conversation holds: its length, its first and its last tokens.  So an
// answer that reads a token of the other conversation, or goes on from a wrong place, comes out differently.  And the
// engine ends the process (FAULT ..., exit code 9) when the loop asks for what the real one cannot do: a conversation
// changed, saved or read while two write, a window whose ring rows are gone, a context overrun.
//
// Settings: FAKE_FAIL=1 the first joint run ends with an error, 2: without a text.  FAKE_EARLY=n the first n fail before they begin.
// FAKE_NOPIN=1 no memory for the windows of two.  FAKE_LOADFAIL=n every n-th load of a kept conversation stops half way.
// FAKE_SAVE_US=n what a save takes.  FAKE_BADPOINTS=1 restore points come back with another sequence's hash.
// FAKE_CHATS=n so many conversations (2).
// FAKE_MIXED=1 a wrong engine, for the test of the test: while two write, a row depends on the other conversation too.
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
#include "hy4_inside.hpp"
#include "hy4_lines.hpp"
#include "hy4_pick.hpp"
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

namespace hy4 {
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
    int64_t chat_ctx(int c) const { return c ? kLater : kFirst; }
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
            nap(60);
            window(bound, ids, n, pos, want, lg);
            st.experts += 300, st.cpu_experts += 20;
            return true;
        }
        for (int a = 0; a < n; a += kChunk) {   // (a prompt, its logits are not asked for; a STOP ends it between chunks)
            const int T = std::min(kChunk, n - a);
            nap(100);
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
        if (!no_pin) return true;
        err = "made-up: no memory";
        return false;
    }
    bool chats_go(std::vector<ChatJob>& jobs, ChatRun, uint64_t, std::string& err, const std::atomic<bool>* pause) {
        if (no_pin) fault("two at once without buffers");
        if (early > 0) {   // (whatever is bound stays bound)
            --early;
            err = "made-up: a fault before the run";
            return false;
        }
        if (busy.exchange(true)) fault("chats_go twice");
        std::mutex mu;
        std::vector<std::thread> th;
        for (ChatJob& j : jobs)
            th.emplace_back([&] {
                std::vector<float> lg((size_t) V * 8), conf;
                std::vector<int> d, w;
                while (!j.ended && !j.parked) {
                    {
                        std::lock_guard<std::mutex> lk(mu);
                        const int n = j.drafts();
                        if (n < 0 || n > j.n_draft) fault("more drafts than there is room for");
                        drafts(j.chat, j.tok, j.pos, n, d, conf);
                    }
                    w.assign(1, j.tok);
                    for (size_t i = 0; i < d.size() && conf[i] >= j.floor; ++i) w.push_back(d[i]);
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
            });
        for (std::thread& t : th) t.join();
        for (ChatJob& j : jobs) h[j.chat].resize((size_t) std::min<int64_t>(j.pos, (int64_t) h[j.chat].size()));
        bound = 0;
        other = 0;
        busy = false;
        if (!fail) return true;
        err = fail == 2 ? "" : "made-up: a fault in the run";
        fail = 0;
        return false;
    }

  private:
    static constexpr int V = 300, kChunk = 64;
    static constexpr int64_t kStep = 2048, kFirst = 100000, kLater = 12000;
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
    const bool no_pin = set_to("FAKE_NOPIN", 0) != 0, bad_points = set_to("FAKE_BADPOINTS", 0) != 0;
    const bool mixed = set_to("FAKE_MIXED", 0) != 0;
    const int save_us = set_to("FAKE_SAVE_US", 300), load_fail = set_to("FAKE_LOADFAIL", 0);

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
            d.push_back(k % 4 == 0 ? (int) (k / 4 % V) : argmax(r.data(), V));
            conf.push_back(k % 9 == 0 ? 0.1f : 0.95f);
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
#include "hy4_serve_chats.inc"

int main() {
    static hy4::Model m;
    const int rc = serve_chats(m, {7}, 2, 0.8f, std::clamp(set_to("FAKE_CHATS", 2), 2, hy4::kChatsMax), "/nowhere");
    std::fprintf(stderr, "slots: %d saves %d loads %d failed, moved %d times\n", m.saves, m.loads, m.fails, m.moved);
    return rc;
}
