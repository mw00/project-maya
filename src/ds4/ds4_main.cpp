// src/ds4/ds4_main.cpp - maya-ds4: DeepSeek-V4.1-Flash on Maya.
//
//   maya-ds4 --pack <model>/maya-ds4 --ids 0,128803,... --n 16          greedy tokens after the ids
//   maya-ds4 --pack ... --ids ... --dump-logits out.f32                every position's logits (the oracle's check)
//   maya-ds4 --pack ... --ids ... --graphs-check 64 [--n 0]            the same-state graphs check (MAYA_DS4_GRAPHS)
//   maya-ds4 --pack ... --serve                                       Maya's engine protocol on stdin / stdout
//
// --serve speaks what serve/server.py's StrataEngine expects: INFO lines, then `READY <context> stop`; per request
// `GEN <max_new> [key=value ...] <id,id,...>` answered by `T <id>` lines and `DONE <generated> <prompt> <prompt ms>
// <decode ms> <stop|length|cancel> <accepted> <offered> <reused> <hits> <lookups>` (the drafts; the decode's routed
// experts in VRAM / all); `STOP` ends a request early, `QUIT` the engine.  Right before a request's DONE, a
// `DP kept=<n> offered=<n> ds_kept=<n> ds_offered=<n> lk_kept=<n> lk_offered=<n> rounds=<n> [pos=1:k/r,...]` line
// splits the same drafts by source (#590): DSpark's kept/offered (the sums less the prompt lookup's), the lookup's
// own drafts and rounds, and per draft position kept/reached (the single-conversation path only - with several
// decoding, the per-position counters are the engine's over every conversation, so DP there carries no pos=).  A prompt that
// continues the state (the conversation so far) reuses it; one that only shares the last prompt's start goes back to
// that prompt's end; anything else starts over.  `GENI <max_new> [keys] <file> <ids>` carries the prompt's pictures
// (the file: see read_pics); the state is shared only where the same picture sits at the same place.  With
// MAYA_DS4_SLOT_KEEP=1 the conversations are kept when another one takes the model (a slot each: the state, the
// compressed KV included), and across runs in MAYA_DS4_SLOT_DIR - so a request that does not continue the state but
// does continue a kept conversation reads only its new tokens.  A kept conversation holds its pictures' marks too (a
// span's start, its pixels' fingerprint, its length): it comes back only for a prompt whose pictures are the same at
// the same places.  `marks=<pos>,...` and `shared=<pos>` on a GEN ask for restore points besides the end of the last
// prompt (the server's MAYA_DS4_RESTORE_POINTS: the start of the last user message, a point near the prompt's tail,
// the end of the system prompt and tools): the read stops at each to keep the state there, and a later prompt that
// leaves this one past one of them goes back to it (ds4_marks.hpp).  `logprobs=<k>` (0 .. 20) asks for an
// `LP <id> <logprob> <id>:<logprob> ...` line after each T line: the token's log-probability and its row's k most likely
// (ds4_logprobs.hpp; INFO logprobs=20 says the engine has them).
#include "ds4_admit.hpp"
#include "ds4_evt.hpp"
#include "ds4_logprobs.hpp"
#include "ds4_marks.hpp"
#include "ds4_gguf.cuh"       // (--pack-info: the types the kernels take, asked of them)
#include "ds4_iq.cuh"
#include "ds4_model.hpp"
#include "ds4_parallel_lookup.hpp"
#include "ds4_packinfo.hpp"
#include "ds4_watchdog.hpp"
#include "maya/core/vram_mark.hpp"
#include "maya/platform/env_alias.hpp"
#include "maya/platform/idle_gate.hpp"
#include "maya/spec/draft_policy.hpp"
#include "maya/spec/suffix_drafter.hpp"

#include <cuda_profiler_api.h>

// the commit and the release this binary was built from (--version, the --verbose "ds4: build" line):
// cmake/build_id.cmake writes them at every build
#if __has_include("maya_build_id.h")
#include "maya_build_id.h"
#endif
#ifndef MAYA_BUILD_ID
#define MAYA_BUILD_ID "unknown"
#endif
#ifndef MAYA_RELEASE
#define MAYA_RELEASE "?"
#endif

#include <algorithm>
#include <atomic>
#include <chrono>
#include <climits>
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
#include <iostream>
#include <iterator>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_set>
#include <vector>
#if defined(_WIN32)
#include <io.h>
#define NOMINMAX
#include <windows.h>
#include <timeapi.h>
#pragma comment(lib, "winmm.lib")
#else
#include <unistd.h>
#include <cerrno>
#if defined(__linux__)
#include <sys/syscall.h>
#endif
#endif

namespace {

double now_ms() {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

// the bytes this process had the storage read for it (Linux's /proc/self/io; -1 where there is none): the Monitor's
// disk reads a token, the experts read in place from the model's files included
long long io_read_bytes() {
#ifdef __linux__
    std::FILE* f = std::fopen("/proc/self/io", "r");
    if (f == nullptr) return -1;
    char line[128];
    long long v = -1;
    while (std::fgets(line, sizeof line, f) != nullptr)
        if (std::sscanf(line, "read_bytes: %lld", &v) == 1) break;
    std::fclose(f);
    return v;
#else
    return -1;
#endif
}

std::vector<int> parse_ids(const std::string& s) {
    std::vector<int> v;
    const char* p = s.c_str();
    while (*p) {
        char* e = nullptr;
        const long x = std::strtol(p, &e, 10);
        if (e == p) break;
        v.push_back((int) x);
        p = e;
        while (*p == ',' || *p == ' ') ++p;
    }
    return v;
}

void usage() {
    std::fprintf(stderr,
                 "maya-ds4 --pack <model>/maya-ds4 [--gpus 0,1,...] [--max-context N] [--reserve-mib N]\n"
                 "           [--vram-experts F] [--cpu-threads N] [--expert-profile FILE|none] [--no-expert-cache] [--repeatable] [--verbose]\n"
                 "           [--tp N] [--threads on|off] [--prefill-chunk N] [--dspark on|off|none] [--dspark-conf F]\n"
                 "           [--suffix-draft N]\n"
                 "           [--vision on|off] [--mmap-experts on|off|auto] [--experts N (lossy: the router's top N)]\n"
                 "           [--parallel N (--serve: N conversations at once)]\n"
                 "           [--ssd-cache GB|auto|off [--ssd-policy lru|lfu]]   (the in-place experts in a RAM store; opt-in)\n"
                 "           [--ablate DIRECTION.gguf|ADAPTER.gguf [--ablate-layer N] [--ablate-scale F]\n"
                 "            [--ablate-default on|off]]   (--serve: GEN ablate=0|1 per request)\n"
                 "           (--ids I,J,... | @FILE [--images FILE] [--n N] [--dump-logits FILE] | --ppl FILE | --serve\n"
                 "           | --encode-image FILE.rgb --size WxH --dump-image OUT)\n"
                 "maya-ds4 --pack <model>/maya-ds4 --pack-info [--expert-profile FILE]   the pack described: no GPU, no "
                 "weights read\n"
                 "maya-ds4 --version   the release and the commit it was built from\n"
                 "maya-ds4 --pack ... --profile-run FILE [--profile-out OUT]   an expert profile from a corpus (a line "
                 "of ids each)\n"
                 "           [--profile-readonly] [--profile-out OUT]   any run: the profile never written back; this "
                 "run's counts alone to OUT\n"
                 "maya-ds4 --pack ... --spec-eval FILE [--n N]   the drafter's acceptance over prompts, every draft "
                 "verified (DS4_ROUND_LOG=<file>: a line a round)\n"
                 "maya-ds4 --pack ... --sampler-test N --ids I,J,...   speculative sampling against the model's own "
                 "draws\n");
}

// --pack-info: the types the kernels take, asked of them (ds4_gguf / ds4_iq: the routed experts' and the dense GEMVs'
// ggml types; the EXL3 kernels' bitrates with the mul1 codebook)
maya::ds4::KernelTypes kernel_types() {
    namespace gg = maya::ds4::gguf;
    maya::ds4::KernelTypes kt;
    kt.name = [](int t) { return gg::type_name(t); };
    kt.expert = [](int t) { return gg::expert_type_ok(t); };
    kt.dense = [](int t) { return t != gg::kTypeMXFP4 && gg::iq::mv_supported(t); };
    kt.exl3_k2 = [](int k2) { return maya::kernels::exl3::k2_supported(k2, 2); };
    return kt;
}

// stdin lines on a thread, so a request can see STOP while it decodes.  read(2), not std::cin - glibc's exit()
// flushes stdio and waits on stdin's lock, which getline holds while it waits for input (the GLM serve's pattern)
struct Lines {
    std::mutex mu;
    std::condition_variable cv;
    std::deque<std::string> q;
    bool eof = false;
    std::atomic<bool> stop{false};
    // --parallel: `STOP <rid>` ends that request alone (stop_rids), a bare STOP, QUIT or the input's end all of them
    std::vector<long long> stop_rids;
    std::atomic<bool> stop_all{false};
    bool stopped(long long rid) {
        if (stop_all.load()) return true;
        std::lock_guard<std::mutex> lk(mu);
        return std::find(stop_rids.begin(), stop_rids.end(), rid) != stop_rids.end();
    }
    void forget(long long rid) {   // (the request is over: a late STOP of it changes nothing)
        std::lock_guard<std::mutex> lk(mu);
        stop_rids.erase(std::remove(stop_rids.begin(), stop_rids.end(), rid), stop_rids.end());
    }
    void start() {
        std::thread([this] {
            std::string l, buf;
            char chunk[4096];
            auto getline_fd = [&](std::string& out) -> bool {
                for (;;) {
                    const size_t nlpos = buf.find('\n');
                    if (nlpos != std::string::npos) {
                        out.assign(buf, 0, nlpos);
                        buf.erase(0, nlpos + 1);
                        return true;
                    }
#if defined(_WIN32)
                    const int n = _read(0, chunk, (unsigned) sizeof chunk);
#else
                    const ssize_t n = ::read(0, chunk, sizeof chunk);
                    if (n < 0 && errno == EINTR) continue;
#endif
                    if (n <= 0) {
                        if (buf.empty()) return false;
                        out.swap(buf);
                        buf.clear();
                        return true;
                    }
                    buf.append(chunk, (size_t) n);
                }
            };
            while (getline_fd(l)) {
                maya::platform::idle_poke();   // (the service threads asleep after a long quiet wake for this line)
                if (!l.empty() && l.back() == '\r') l.pop_back();
                std::lock_guard<std::mutex> lk(mu);
                if (l == "STOP" || l.rfind("STOP ", 0) == 0) {
                    stop.store(true);
                    if (l == "STOP") stop_all.store(true);
                    else stop_rids.push_back(std::atoll(l.c_str() + 5));
                    cv.notify_all();
                    continue;
                }
                if (l == "QUIT") stop.store(true), stop_all.store(true);
                q.push_back(l);
                cv.notify_all();
            }
            std::lock_guard<std::mutex> lk(mu);
            eof = true;
            stop.store(true);
            stop_all.store(true);
            cv.notify_all();
        }).detach();
    }
    bool next(std::string& l) {
        std::unique_lock<std::mutex> lk(mu);
        cv.wait(lk, [&] { return !q.empty() || eof; });
        if (q.empty()) return false;
        l = q.front();
        q.pop_front();
        return true;
    }
};

// DS4_PROF: the GPU's time by stage between two snapshots - the CLI's run, or a serve request's decode (one line a
// request whose decode was profiled, so a caller can count them).  Every decode window counts (a verify window of
// T rows as much as a plain step): the segments per window, and per row of them - the old per-token reading was the
// T==1-only era's, and under DSpark it profiled the drafter's rare resting steps alone
void prof_line(const maya::ds4::Stats& s0, const maya::ds4::Stats& s) {
    if (s.prof_tokens <= s0.prof_tokens) return;
    const double pw = (double) (s.prof_tokens - s0.prof_tokens);           // windows
    const double pr = std::max(1.0, (double) (s.prof_rows - s0.prof_rows));  // their rows
    double sum = 0;
    for (int i = 0; i < 12; ++i) sum += (s.prof_ms[i] - s0.prof_ms[i]) / pw;   // (6-7 the prompt chunks' own, 0 here)
    // (the attention whole: stage 1 the output projections alone, 8 the hc entry / engram, 9 the input GEMVs and q's
    //  norm, 10 the core - the KV rows' finish, the compressor, the indexer, the sparse attention)
    const double att_w = (s.prof_ms[1] - s0.prof_ms[1]) + (s.prof_ms[8] - s0.prof_ms[8]) +
                         (s.prof_ms[9] - s0.prof_ms[9]) + (s.prof_ms[10] - s0.prof_ms[10]);
    const double rw = pr / pw;   // rows a window
    std::fprintf(stderr, "GPU per window (DS4_PROF): %.2f ms (%.2f rows: %.2f ms a row) - between layers %.2f, "
                         "attention %.2f, routing + shared expert %.2f, experts gate/up %.2f, waiting for the CPU "
                         "lane %.2f, down + post %.2f; %lld windows, %.2f rows a window\n",
                 sum, rw, sum / rw, (s.prof_ms[0] - s0.prof_ms[0]) / pw, att_w / pw,
                 (s.prof_ms[2] - s0.prof_ms[2]) / pw, (s.prof_ms[3] - s0.prof_ms[3]) / pw,
                 (s.prof_ms[4] - s0.prof_ms[4]) / pw, (s.prof_ms[5] - s0.prof_ms[5]) / pw,
                 (long long) (s.prof_tokens - s0.prof_tokens), rw);
    std::fprintf(stderr, "GPU per row (DS4_PROF): %.3f ms - between layers %.3f, attention %.3f, routing + shared "
                         "expert %.3f, experts gate/up %.3f, waiting for the CPU lane %.3f, down + post %.3f\n",
                 sum / rw, (s.prof_ms[0] - s0.prof_ms[0]) / pr, att_w / pr,
                 (s.prof_ms[2] - s0.prof_ms[2]) / pr, (s.prof_ms[3] - s0.prof_ms[3]) / pr,
                 (s.prof_ms[4] - s0.prof_ms[4]) / pr, (s.prof_ms[5] - s0.prof_ms[5]) / pr);
    // (each GPU apart, a step - a window now, plain or verify alike - and its rows)
    const double rows = pr / pw;
    for (int dv = 0; dv < 2; ++dv) {
        double d[6], sd = 0;
        for (int i = 0; i < 6; ++i) sd += (d[i] = (s.prof_dev_ms[dv][i] - s0.prof_dev_ms[dv][i]) / pw);
        if (sd <= 0) continue;
        std::fprintf(stderr, "GPU%d per window (DS4_PROF): %.3f ms - between layers %.3f, attention %.3f, routing + "
                             "shared expert %.3f, experts gate/up %.3f, waiting for the CPU lane %.3f, down + post "
                             "%.3f; %.2f rows a window, %lld windows\n",
                     dv, sd, d[0], d[1], d[2], d[3], d[4], d[5], rows,
                     (long long) (s.prof_tokens - s0.prof_tokens));
    }
    // (the attention's detail, where the whole profiled window had the stages: what the old stage 1 missed - the hc
    //  entry and the inputs sat between the layers, the core inside it)
    if (s.prof_ms[8] + s.prof_ms[9] + s.prof_ms[10] > s0.prof_ms[8] + s0.prof_ms[9] + s0.prof_ms[10])
        std::fprintf(stderr, "GPU per window, attention detail (DS4_PROF): hc entry / engram %.2f, in GEMVs + q's norm "
                             "+ wq_b %.2f, core (kv + indexer + sparse) %.2f, out projections %.2f\n",
                     (s.prof_ms[8] - s0.prof_ms[8]) / pw, (s.prof_ms[9] - s0.prof_ms[9]) / pw,
                     (s.prof_ms[10] - s0.prof_ms[10]) / pw, (s.prof_ms[1] - s0.prof_ms[1]) / pw);
}

// The drafts between two stats: each draft position (1st, 2nd, ..) - how often it was verified with every draft
// before it kept, and how often it was kept then
std::string per_position(const maya::ds4::Stats& s0, const maya::ds4::Stats& s1) {
    std::string pp = "per position (kept / reached):";
    for (int i = 0; i < 8; ++i) {
        const long long r = s1.draft_reached[i] - s0.draft_reached[i], k = s1.draft_kept[i] - s0.draft_kept[i];
        if (r <= 0) break;
        char b[64];
        std::snprintf(b, sizeof b, " %d: %lld/%lld %.0f%%", i + 1, k, r, 100.0 * (double) k / (double) r);
        pp += b;
    }
    return pp;
}

// The same per-position counters as per_position(), in the DP line's key=value form (" pos=1:k/r,2:k/r", empty
// when no draft was verified): one pair per position reached in this request's verify windows
std::string positions_kv(const maya::ds4::Stats& s0, const maya::ds4::Stats& s1) {
    std::string out;
    for (int i = 0; i < 8; ++i) {
        const long long r = s1.draft_reached[i] - s0.draft_reached[i], k = s1.draft_kept[i] - s0.draft_kept[i];
        if (r <= 0) break;
        char b[48];
        std::snprintf(b, sizeof b, "%s%d:%lld/%lld", i == 0 ? " pos=" : ",", i + 1, k, r);
        out += b;
    }
    return out;
}

// The drafts' cut on the product of their confidences (DeepInfer's cumulative rule, GLM's spec_cum): a draft is
// verified while the chance that it and every draft before it are kept stays at least this - a long window whose later
// drafts are likely lost is not verified whole.  MAYA_DS4_DSPARK_CUM=F, a request's dspark_cum
// key; 0: off, only the floor on each draft's own confidence (dspark_conf).  0.5 by default: a Radeon 8065S, Maya-S,
// greedy over code / chat / a list, two runs: decode 12.04 -> 12.82 tok/s (+6.5%), the same tokens
float dspark_cum_default() {
    static const float v = [] {
        const char* e = std::getenv("MAYA_DS4_DSPARK_CUM");
        return e != nullptr ? (float) std::atof(e) : 0.5f;
    }();
    return v;
}

// Prompt lookup beside DSpark (the suffix drafter: the tokens that followed an earlier repeat of the context - code
// edits, quoted text, a list that comes back): a round whose lookup proposal starts with DSpark's first draft verifies
// the lookup's tokens instead where the draft policy (maya/spec/draft_policy.hpp) expects more committed tokens a
// millisecond from them - from this PC's round times by window size and the lookup drafts' acceptance, both measured
// as it decodes - so a lookup window may run past DSpark's block, up to verify_max().  Only which drafts are verified
// changes: verify() keeps a draft the drafter did not draw with probability p(d) (q a point at it), so every token is
// still the model's own draw.  With DS4_DSPARK_SAMPLE=1 (drawn drafts) a round with a lookup proposal takes the
// drafter's argmax as without it, so the choice hangs on no draw; the rounds without one draw their drafts.
// A round with no drafter window (--dspark none or off, or DSpark resting after drafts below its confidence) weighs
// the lookup's drafts against a plain step the same way.  --suffix-draft N: the shortest match it proposes from (3; 0:
// off).  A proposal the policy trusts (DraftPolicy::trust: a long match whose windows measured hold) is verified alone,
// DSpark's draft not made that round (verify() seeds the drafter with the kept tokens as after any window, so the next
// drafted round is current); such a round's time counts with the draft's measured time added, so the policy keeps
// comparing rounds that drafted.  MAYA_DS4_LOOKUP_TRUST=0: every round drafts first (a request's lookup_trust=0|1 key
// over it)
struct LookupShared {
    maya::spec::DraftPolicy policy;                 // solo lookup policy (round times are solo steps only)
    std::vector<maya::spec::DraftPolicy> par_cost;  // --parallel batch cost by active count [nn - 2] (when DS4_DRAFT_COST=0)
    maya::ds4::ParLookupGate par_lk;                // unbiased continuation-rate gate for parallel and solo lookup
    long long windows = 0, offered = 0, accepted = 0;   // lookup rounds and drafts across all slots
    long long trusted = 0;                               // ... of them verified alone (solo trust)
    double draft_ms = 0.0;                               // solo draft() time (EMA)
    int last_t_mtp = 3;                                  // last non-trivial DSpark window (keep + 1 >= 2)
    explicit LookupShared(int max_t)
        : policy(max_t), par_cost(7, maya::spec::DraftPolicy(max_t)) {}
};

struct Lookup {
    maya::spec::SuffixDrafter sfx;
    std::shared_ptr<LookupShared> shared;
    std::vector<int32_t> buf;
    int t_mtp = 1;                                       // this slot's last drafted window's tokens
    int trust_req = -1;                                  // the request's lookup_trust key (-1: MAYA_DS4_LOOKUP_TRUST)
    int min_match = 3;
    Lookup(int min_match_, int max_t, size_t cap, std::shared_ptr<LookupShared> shared_ = nullptr)
        : sfx(min_match_, 64, cap),
          shared(shared_ ? std::move(shared_) : std::make_shared<LookupShared>(max_t)),
          buf((size_t) max_t),
          min_match(min_match_) {}
    void start(const std::vector<int32_t>& ctx) {   // a request's history: what the state has consumed
        sfx.reset();
        sfx.append(ctx.data(), ctx.size());
        t_mtp = 1;
    }
};

// DS4_ROUND_LOG=<file>: a line a decoding round that drafted (appended) - the tag (ids: the CLI's run, p<n>: a
// --spec-eval prompt, r<n> / rid<n>: a serve request), the position, the drafts' source (dspark / lookup), how many
// were made, verified and kept, and the drafter's confidences for its drafts (- for the lookup's): the drafter's
// acceptance read off afterwards, for any confidence floor.  The rounds of one conversation at a time (a --parallel
// step of several is not logged).  --spec-eval reads the last round's note (record) without a file too
struct RoundLog {
    std::FILE* f = nullptr;
    bool record = false;
    std::string tag = "-";
    // the last round's note: drafts made (-1: no drafter round), verified, kept; the drafter's confidences
    int made = -1, verified = 0, kept = 0;
    bool lookup = false;
    std::vector<float> conf;
    bool on() const { return f != nullptr || record; }
    void note(long long pos, bool lk, int made_, int verified_, int kept_, const std::vector<float>& c) {
        made = made_, verified = verified_, kept = kept_, lookup = lk;
        conf = c;
        if (f == nullptr) return;
        std::fprintf(f, "%s\t%lld\t%s\t%d\t%d\t%d\t", tag.c_str(), pos, lk ? "lookup" : "dspark", made_, verified_, kept_);
        if (lk || c.empty()) std::fputc('-', f);
        for (size_t i = 0; !lk && i < c.size(); ++i) std::fprintf(f, "%s%.4f", i ? "," : "", c[i]);
        std::fputc('\n', f);
        std::fflush(f);
    }
};
RoundLog& round_log() {
    static RoundLog r = [] {
        RoundLog x;
        if (const char* p = std::getenv("DS4_ROUND_LOG")) {
            x.f = std::fopen(p, "a");
            if (x.f == nullptr) std::fprintf(stderr, "maya-ds4: DS4_ROUND_LOG=%s: cannot open it\n", p);
            else std::fprintf(x.f, "# tag\tposition\tsource\tmade\tverified\tkept\tconfidences\n");
        }
        return x;
    }();
    return r;
}

// a DS4_ setting as MAYA_DS4_* sets it, else the DS4_* name itself (the model's ds4_env)
const char* ds4_env(const char* name) {
    const char* v = std::getenv((std::string("MAYA_") + name).c_str());
    return v != nullptr ? v : std::getenv(name);
}

// DS4_REUSE_CHECK=1 (MAYA_DS4_REUSE_CHECK): one line a request saying where its prompt meets the states the engine
// holds - `ds4 reuse-check rid=<id> prompt=<n> reused=<n> from=<state|slot|prefix|restore|none> best_match=<n>
// first_diff=<n> cand_len=<n> cand=<state|seq|slot|prefix|none> cands=<n> scan_ms=<x>` on stderr, and the same after
// `NOTE ` on stdout (the server prints it; with MAYA_REUSE_CHECK=1 it also names the turn of the rendered
// conversation first_diff falls in).  first_diff: the longest common prefix of the prompt with any state held - the
// state itself, --parallel's other conversations, the slots (their stored ids) and the kept shared starts -, i.e.
// the token where the prompt first differs from the state that agrees with it longest (cand: which; cand_len: its
// tokens; first_diff == cand_len: the prompt continues it whole).  best_match: the most any of them could give back -
// a state the prompt continues whole, else its latest restore point at or before its first difference (slot_best's
// and prefix_find's rules without their floors).  reused / from: what the engine took (restore: the state's own
// restore point, restore()).  first_diff - reused: the matching history read again; first_diff - best_match: the
// part no restore point held.  Host-side id compares only (at most one more pass of slot_best's), no GPU work;
// counts only - no token ids, no text.  Off: nothing (a static bool)
static bool reuse_check_on() {
    static const bool on = [] {
        const char* v = ds4_env("DS4_REUSE_CHECK");
        return v != nullptr && v[0] == '1';
    }();
    return on;
}

// DS4_DRAFT_COST=1 (MAYA_DS4_DRAFT_COST): DSpark's window by what a verified row costs on this PC, in place of the
// fixed cut on the product of the confidences (MAYA_DS4_DSPARK_CUM) - the cost-aware window of
// maya/spec/draft_policy.hpp.  Under the floor on each draft's own confidence (dspark_conf), a request alone verifies
// the drafts that commit the most tokens a millisecond at the measured round time of its window's rows; with
// --parallel the windows of a step are planned together at the measured time of a step of that many requests by its
// rows in all, so a request's extra rows are charged for the time they add to the others' tokens too, and a request
// whose drafts are likelier to hold may take more than an even share of the 16 rows.  Every draft is still verified:
// the same tokens, only the speed moves.  A request's own dspark_cum key keeps the fixed cut for it.  Off by default
// (opt-in until measured on GPUs: a choice made from timings)
struct DraftCost {
    maya::spec::DraftPolicy alone;                 // a request alone (and the drafter's acceptance table for all)
    std::vector<maya::spec::DraftPolicy> shared;   // --parallel: steps of n requests at [n - 2], by their rows in all
    explicit DraftCost(int max_t) : alone(max_t), shared(7, maya::spec::DraftPolicy(max_t)) {}
    std::string text() const {   // (the log's line: the measured round times by rows, ms (rounds))
        std::string s = "alone " + alone.cost_text();
        for (size_t i = 0; i < shared.size(); ++i)
            if (!shared[i].cost_text().empty()) s += "; " + std::to_string(i + 2) + " at once " + shared[i].cost_text();
        return s;
    }
};

// One round of decoding after `tok` (the token at pos(), not fed yet): with the drafter, its drafts while their
// confidence holds (at most `room` - 1 of them) - or the lookup's (lk, above) - verified together; else a plain step.
// `out` gets the tokens that follow tok (the accepted drafts, then the trunk's next), the last of them the next round's
// tok.  dc (DS4_DRAFT_COST, above): how many of the drafts by their cost
bool round(maya::ds4::Model& m, int tok, int room, bool spec, float conf_min, float temperature, float top_p, int top_k,
           float min_p, unsigned long long seed, unsigned long long& counter, std::vector<int>& out, int& offered,
           int& accepted, std::string& err, float cum_min = -1.0f, Lookup* lk = nullptr, DraftCost* dc = nullptr, bool* made_none = nullptr) {
    out.clear();
    offered = accepted = 0;
    if (made_none != nullptr) *made_none = false;
    const double t0 = now_ms();
    int match = 0;
    const bool drafter = spec && room > 1 && m.draft_block() > 0;
    RoundLog& rl = round_log();   // (DS4_ROUND_LOG, --spec-eval)
    const long long pos0 = rl.on() ? (long long) m.pos() : 0;
    if (rl.on()) rl.made = -1;
    if (drafter) {
        if (dc != nullptr) dc->alone.set_context(m.pos());
        std::vector<int> drafts;
        std::vector<float> conf;
        // (the lookup's proposal first: with one, the drafter makes its first row even past the cut - the lazy head
        //  would skip it at a cut first draft, leaving none to weigh the lookup against; past it, the lazy cut)
        const int k = lk != nullptr ? lk->sfx.propose(std::min(room, m.verify_max()) - 1, lk->buf.data()) : 0;
        const int lk_m = (lk != nullptr && k > 0) ? lk->sfx.last_match() : 0;
        const int eff_t_mtp = (lk != nullptr && m.draft_block() > 0 && lk->t_mtp <= 1)
                                  ? lk->shared->last_t_mtp
                                  : (lk != nullptr ? lk->t_mtp : 1);
        const bool par_ok = lk != nullptr && k >= 2 && lk->shared->par_lk.rate(lk_m) >= maya::ds4::ParLookupGate::kMinQ;
        // a trusted lookup (Lookup, above): its window verified alone, no draft this round
        static const bool trust_on = [] {
            const char* e = ds4_env("DS4_LOOKUP_TRUST");
            return e == nullptr || std::atoi(e) != 0;
        }();
        const bool trust = par_ok && (lk->trust_req < 0 ? trust_on : lk->trust_req != 0);
        if (trust && lk->shared->draft_ms > 0.0 && lk->shared->policy.trust(eff_t_mtp, k, lk_m)) {
            match = lk_m;
            const int t = lk->shared->policy.choose(eff_t_mtp, k, match).t;
            const std::vector<int> lw(lk->buf.begin(), lk->buf.begin() + (t - 1));
            int acc = 0, next = -1;
            if (!m.verify(tok, lw, temperature, top_p, top_k, min_p, seed, counter, acc, next, err)) return false;
            if (rl.on()) rl.note(pos0, true, t - 1, t - 1, acc, {});
            counter += (unsigned long long) acc + 1;
            for (int i = 0; i < acc; ++i) out.push_back(lw[(size_t) i]);
            out.push_back(next);
            offered = t - 1;
            accepted = acc;
            const double ms = now_ms() - t0 + lk->shared->draft_ms;   // (as a round that drafted: the policy's costs stay alike)
            if (dc != nullptr) dc->alone.observe_cost(t, ms, (double) acc + 1.0);
            lk->shared->policy.observe(true, t, acc, match, ms);
            lk->shared->par_lk.observe(match, t - 1, acc);
            ++lk->shared->windows;
            ++lk->shared->trusted;
            lk->shared->offered += t - 1;
            lk->shared->accepted += acc;
            return true;
        }
        // Pre-draft lookup eligibility (depends only on prior state, preserving exact speculative sampling).
        const bool pol_wants = par_ok && lk->shared->policy.choose(eff_t_mtp, k, lk_m).lookup;
        const int draft_min_n = temperature <= 0.0f ? (k > 0 ? 1 : 0) : (pol_wants ? 1 : 0);
        // the round's cut for the lazy drafter: the drafts-cost window keeps the drafts under the floor alone (no
        // running product), the plain cut the product too
        const bool dc_win = dc != nullptr && cum_min < 0;
        const float eff_conf = conf_min >= 0.0f ? conf_min : 0.5f;
        if (!dc_win && cum_min < 0) cum_min = dspark_cum_default();
        const int max_n = dc_win ? std::min(room - 1, maya::spec::DraftPolicy::kMaxT - 1) : room - 1;
        const double td = now_ms();
        if (!m.draft(tok, drafts, conf, err, temperature, top_p, top_k, min_p, seed, counter, max_n, eff_conf,
                     dc_win ? 0.0f : cum_min, draft_min_n))
            return false;
        if (lk != nullptr)
            lk->shared->draft_ms =
                lk->shared->draft_ms > 0.0 ? 0.9 * lk->shared->draft_ms + 0.1 * (now_ms() - td) : now_ms() - td;
        const int made = (int) drafts.size();
        int keep = 0;
        if (dc != nullptr && cum_min < 0) {   // (the drafts under the floor; of those, the window that pays best)
            int n = 0;
            while (n < (int) drafts.size() && n < room - 1 && n < maya::spec::DraftPolicy::kMaxT - 1 &&
                   conf[(size_t) n] >= eff_conf)
                ++n;
            if (made_none != nullptr) *made_none = (n == 0);
            double q[maya::spec::DraftPolicy::kMaxT];
            dc->alone.chain(conf.data(), n, q);
            keep = dc->alone.window(q, n, room) - 1;
        } else {
            if (cum_min < 0) cum_min = dspark_cum_default();
            float cum = 1.0f;
            while (keep < (int) drafts.size() && keep < room - 1 && conf[(size_t) keep] >= eff_conf &&
                   (cum *= conf[(size_t) keep]) >= cum_min)
                ++keep;
        }
        bool from_lk = false;
        int lk_div = 0;
        if (lk != nullptr) {
            lk->t_mtp = keep + 1;
            if (keep > 0) lk->shared->last_t_mtp = keep + 1;
        }
        if (lk != nullptr && !drafts.empty() && !m.drafts_sampled()) {
            match = lk_m;
            if (k > 0 && lk->buf[0] == drafts[0]) {
                if (par_ok) {
                    int agree_kept = 0;
                    const int agree_lim = std::min(keep, k);
                    while (agree_kept < agree_lim && lk->buf[(size_t) agree_kept] == drafts[(size_t) agree_kept])
                        ++agree_kept;
                    const maya::spec::DraftPolicy::Pick pk = lk->shared->policy.choose(keep + 1, k, match);
                    const int min_div = std::max(1, agree_kept);
                    if (pk.lookup && pk.t - 1 > min_div) {
                        keep = pk.t - 1;
                        drafts.assign(lk->buf.begin(), lk->buf.begin() + keep);
                        from_lk = true;
                        lk_div = min_div;
                    }
                }
            } else if (k > 0 && match >= 4 && lk->buf[0] != drafts[0]) {
                m.set_tree_lookup(lk->buf.data(), k, match);
            }
        }
        if (lk != nullptr && k >= 2 && !from_lk && !pol_wants && k >= eff_t_mtp) {
            lk->shared->par_lk.fade_if_below_prior(lk_m);
            lk->shared->policy.fade_lookup(lk_m);
        }
        // Suffix-extend DSpark chain when [..hist, tok, d0..d_{keep-1}] matches an earlier suffix (opt-in: DS4_SFX_EXT=1).
        static const bool sfx_ext_on = [] {
            const char* e = ds4_env("DS4_SFX_EXT");
            return e != nullptr && std::atoi(e) != 0;
        }();
        bool sfx_extended = false;
        if (sfx_ext_on && lk != nullptr && !from_lk && !m.drafts_sampled() && keep >= 3 &&
            keep < std::min(room, m.verify_max()) - 1 && (int) conf.size() >= keep && conf[(size_t) (keep - 1)] >= 0.55f) {
            int32_t ext_buf[16];
            int ext_match = 0;
            const int max_ext = std::min(std::min(room, m.verify_max()) - 1 - keep, 4);
            const int ek = lk->sfx.propose_after(drafts.data(), keep, max_ext, ext_buf, ext_match);
            if (ek > 0 && ext_match >= 4) {
                drafts.resize((size_t) keep);
                for (int i = 0; i < ek; ++i) drafts.push_back(ext_buf[i]);
                keep += ek;
                sfx_extended = true;
            }
        }
        // When DS4_TREE_SPEC is active and DraftCost cut keep==0, verify the tree only if room allows a branch.
        if (keep == 0 && room > 1 && !from_lk && !drafts.empty() && temperature <= 0.0f && m.has_tree_draft()) keep = 1;
        if (keep > 0) {
            drafts.resize((size_t) keep);
            int acc = 0, next = -1;
            std::vector<int> acc_toks;
            if (!m.verify(tok, drafts, temperature, top_p, top_k, min_p, seed, counter, acc, next, err, &acc_toks, room))
                return false;
            if (rl.on()) rl.note(pos0, from_lk, from_lk ? keep : made, keep, acc, conf);
            counter += (unsigned long long) acc + 1;
            if ((int) acc_toks.size() == acc) {
                for (int i = 0; i < acc; ++i) out.push_back(acc_toks[(size_t) i]);
            } else {
                for (int i = 0; i < acc; ++i) out.push_back(drafts[(size_t) i]);
            }
            out.push_back(next);
            offered = m.last_verify_was_tree() ? (m.last_verify_T() - 1) : keep;
            accepted = acc;
            if (dc != nullptr) {   // (the round's time by its true rows; DSpark's drafts' verdicts when linear)
                dc->alone.observe_cost(m.last_verify_T(), now_ms() - t0, (double) acc + 1.0);
                if (!from_lk && !sfx_extended && !m.last_verify_was_tree())
                    dc->alone.observe_drafts(conf.data(), keep, acc);
            }
            if (lk != nullptr) {
                if (!from_lk) {
                    lk->shared->policy.observe(false, m.last_verify_T(), acc, match, now_ms() - t0);
                } else {
                    lk->shared->policy.observe_round_ms(m.last_verify_T(), now_ms() - t0);
                    if (!m.last_verify_was_tree() && acc >= lk_div && keep > lk_div) {
                        const int cont_off = keep - lk_div;
                        const int cont_acc = acc - lk_div;
                        lk->shared->par_lk.observe(match, cont_off, cont_acc);
                        lk->shared->policy.observe(true, cont_off + 1, cont_acc, match, 0.0);
                    }
                    ++lk->shared->windows;
                    lk->shared->offered += keep;
                    lk->shared->accepted += acc;
                }
            }
            return true;
        }
        if (rl.on() && made > 0) rl.note(pos0, false, made, 0, 0, conf);   // (drafts made, none confident enough)
    }
    // no drafter this round (DSpark not loaded or off, or resting after a round of drafts below its confidence): the
    // lookup's drafts alone, where the policy expects more committed tokens a millisecond from them than from a plain
    // step - each a point to verify(), as beside DSpark
    if (lk != nullptr && !drafter && room > 1) {
        const int k = lk->sfx.propose(std::min(room, m.verify_max()) - 1, lk->buf.data());
        match = lk->sfx.last_match();
        maya::spec::DraftPolicy::Pick pk;
        if (k > 0) pk = lk->shared->policy.choose(1, k, match);
        if (pk.lookup && pk.t > 1) {
            const std::vector<int> drafts(lk->buf.begin(), lk->buf.begin() + (pk.t - 1));
            int acc = 0, next = -1;
            if (!m.verify(tok, drafts, temperature, top_p, top_k, min_p, seed, counter, acc, next, err)) return false;
            if (rl.on()) rl.note(pos0, true, k, (int) drafts.size(), acc, {});
            counter += (unsigned long long) acc + 1;
            for (int i = 0; i < acc; ++i) out.push_back(drafts[(size_t) i]);
            out.push_back(next);
            offered = (int) drafts.size();
            accepted = acc;
            lk->shared->policy.observe(true, pk.t, acc, match, now_ms() - t0);
            lk->shared->par_lk.observe(match, offered, acc);
            ++lk->shared->windows;
            lk->shared->offered += offered;
            lk->shared->accepted += acc;
            return true;
        }
    }
    if (!m.step(tok, true, err)) return false;
    out.push_back(m.sample(temperature, top_p, top_k, min_p, seed, counter++));
    if (lk != nullptr) lk->shared->policy.observe(false, 1, 0, match, now_ms() - t0);
    if (dc != nullptr && drafter) dc->alone.observe_cost(1, now_ms() - t0, 1.0);   // (drafted, none verified)
    return true;
}

struct Req {
    long long max_new = 0;
    float temperature = 0.0f, top_p = 1.0f, min_p = 0.0f;
    int top_k = 64;
    unsigned long long seed = 0;
    int spec = -1;          // spec=0|1: this request drafts or not (-1: as the engine was started)
    float conf = -1.0f;     // dspark_conf=F: the drafts' confidence floor for this request (-1: the engine's)
    float cum = -1.0f;      // dspark_cum=F: the cut on the product of the confidences (-1: the engine's, dspark_cum_default)
    int lookup = -1;        // suffix_draft=0|1: this request's prompt lookup off / on (-1: as the engine was started)
    int trust = -1;         // lookup_trust=0|1: its trusted rounds without a draft off / on (-1: MAYA_DS4_LOOKUP_TRUST)
    // the penalties (penalty_last_n / _repeat / _freq / _present, llama.cpp's): over the last pen_n tokens of the state
    // (-1: the whole context, which the engine caps at its window; 0: none)
    int pen_n = 0;
    float pen_repeat = 1.0f, pen_freq = 0.0f, pen_present = 0.0f;
    // the thinking budget (think_budget=<n> think_end=<id>, the server's run config `thinking_budget`): a reasoning
    // block still open after n tokens of the answer is closed - its next token is think_end - and the answer follows
    long long think_budget = 0;
    int think_end = -1;
    // the soft close (#746; think_soft=<n> think_stop=<ids> think_weak=<ids> think_dig=<ids>, the server's THINK_GRACE
    // close): past n tokens, the first token that ends a sentence or line (think_stop; think_weak: a bare . ! ? that
    // does not follow a token ending in a digit or a dot, think_dig) ends the reasoning as the budget does - the
    // rounds are cut at n and are single steps past it, so the state ends at that token and the next token is
    // think_end: the prompt that follows is a continuation of the state (no re-read of the thinking)
    long long think_soft = 0;
    std::unordered_set<int> soft_stop, soft_weak, soft_dig;
    int soft_prev = -1;
    bool soft_hit = false;
    bool soft_check(int tok, long long produced) {
        bool hit = false;
        if (think_soft > 0 && produced >= think_soft)
            hit = soft_stop.count(tok) != 0 || (soft_weak.count(tok) != 0 && soft_dig.count(soft_prev) == 0);
        soft_prev = tok;
        return hit;
    }
    // a round's room under the soft close: cut at the soft point, single steps past it
    long long soft_room(long long room, long long produced) const {
        if (think_soft <= 0) return room;
        return produced < think_soft ? std::min(room, think_soft - produced) : std::min<long long>(room, 1);
    }
    std::string file;   // GENI: the pictures
    std::vector<int> ids;
    long long rid = -1;   // rid=<id> (--parallel: every request's, its lines tagged with it)
    // marks=<pos>,... and shared=<pos>: restore points the read keeps (the server's: the start of the last user
    // message, a point near the prompt's tail; the end of a start other conversations share, given up last) - a later
    // prompt that leaves this one past one of them goes back there (ds4_marks.hpp); none: as before
    std::vector<int64_t> marks;
    long long shared = -1;
    // tail=<pos>: the point near the prompt's tail (MAYA_DS4_RESTORE_TAIL), kept as the marks are unless its read stop
    // costs more on this PC than reading its tokens again (TailCost, ds4_marks.hpp); -1: none
    long long tail = -1;
    // logprobs=<k> (0 .. 20; the server's OpenAI logprobs / top_logprobs): after each T line an LP line - the token's
    // logprob and its row's k most likely (ds4_logprobs.hpp); -1: none, the request exactly as without
    int logprobs = -1;
    // logit_bias=<id>:<bias>,... (OpenAI's logit_bias; the server's ignore_eos bans the end tokens with -100): added to
    // the logits of every pick of the answer (Model::set_logit_bias); none: the picks exactly as without
    std::vector<std::pair<int, float>> bias;
    // ablate=0|1 (the server's per-request switch, INFO ablate=1): this request's passes project the --ablate direction
    // out or not; -1: as the engine started (--ablate-default).  Without a direction: ignored
    int ablate = -1;
    // cold=1: the prompt is read from its first token - nothing kept is taken back (the state in the model, its
    // checkpoints, the conversation slots, a kept shared start); the experts' placement and heat stay as they are.
    // For measuring a prompt read again (a repeated prompt is otherwise taken back, not read).  One conversation
    // only; without it, as before
    bool cold = false;
};

// A prompt's picture: where its span starts, its pixels (the server's resize: RGB rows, both sides multiples of the
// patch size), a hash of them; once encoded, its span's rows
struct Pic {
    int64_t start = 0;
    int width = 0, height = 0;
    uint64_t hash = 0;
    size_t len = 0;   // the span (0: not known yet)
    std::vector<uint8_t> rgb;
};

// a GENI request's pictures as admission compares them (the first read's keys; a file that does not parse: a picture
// span that no state shares - the request is not held for one, and prompt_begin refuses it)
std::vector<maya::ds4::PicKey> pic_keys(const std::vector<Pic>& v) {
    std::vector<maya::ds4::PicKey> k;
    k.reserve(v.size());
    for (const Pic& q : v) k.push_back({q.start, q.hash});
    return k;
}

// the same picture at the same place (start and pixel hash): `v` holds `q`
bool pic_same(const std::vector<Pic>& v, const Pic& q) {
    for (const Pic& x : v)
        if (x.start == q.start && x.hash == q.hash) return true;
    return false;
}

// do `have` and `want` agree on every picture that starts before `c` - both ways (no picture in one, none missed in
// the other): the states up to `c` share their pictures
bool pics_match(const std::vector<Pic>& have, const std::vector<Pic>& want, size_t c) {
    for (const Pic& q : want)
        if ((size_t) q.start < c && !pic_same(have, q)) return false;
    for (const Pic& q : have)
        if ((size_t) q.start < c && !pic_same(want, q)) return false;
    return true;
}

// GENI's file: int32 'DSI1', int32 count, then per picture int64 start, int32 width, int32 height and its
// height x width x 3 RGB bytes, in prompt order
bool read_pics(const std::string& path, std::vector<Pic>& v, std::string& err) {
    std::FILE* f = std::fopen(path.c_str(), "rb");
    if (f == nullptr) {
        err = "cannot open the pictures' file " + path;
        return false;
    }
    char magic[4] = {};
    int32_t n = 0;
    bool ok = std::fread(magic, 1, 4, f) == 4 && std::memcmp(magic, "DSI1", 4) == 0 && std::fread(&n, 4, 1, f) == 1 &&
              n >= 0 && n <= 4096;
    for (int i = 0; ok && i < n; ++i) {
        Pic p;
        int32_t wh[2] = {};
        ok = std::fread(&p.start, 8, 1, f) == 1 && std::fread(wh, 4, 2, f) == 2 && wh[0] > 0 && wh[1] > 0 &&
             (int64_t) wh[0] * wh[1] <= (64 << 20);
        if (!ok) break;
        p.width = wh[0], p.height = wh[1];
        p.rgb.resize((size_t) p.width * p.height * 3);
        ok = std::fread(p.rgb.data(), 1, p.rgb.size(), f) == p.rgb.size();
        uint64_t h = 1469598103934665603ull;   // FNV-1a over the size and the pixels
        for (int32_t x : wh)
            for (int b = 0; b < 4; ++b) h = (h ^ (uint8_t) (x >> (8 * b))) * 1099511628211ull;
        for (uint8_t b : p.rgb) h = (h ^ b) * 1099511628211ull;
        p.hash = h;
        v.push_back(std::move(p));
    }
    std::fclose(f);
    if (!ok) err = path + ": not a pictures' file (DSI1)";
    return ok;
}

// the encoded spans, the latest few (a conversation sends its pictures with every turn)
struct SpanCache {
    std::deque<std::pair<uint64_t, std::shared_ptr<const std::vector<uint16_t>>>> q;
    std::shared_ptr<const std::vector<uint16_t>> get(maya::ds4::Model& m, const Pic& p, std::string& err) {
        for (size_t i = 0; i < q.size(); ++i)
            if (q[i].first == p.hash) {
                auto r = q[i].second;
                q.erase(q.begin() + (long) i);
                q.emplace_front(p.hash, r);
                return r;
            }
        auto rows = std::make_shared<std::vector<uint16_t>>();
        if (!m.encode_image(p.rgb.data(), p.width, p.height, *rows, err)) return nullptr;
        q.emplace_front(p.hash, rows);
        if (q.size() > 8) q.pop_back();
        return rows;
    }
};

bool parse_gen(const std::string& line, Req& r, bool geni) {
    const char* p = line.c_str() + (geni ? 5 : 4);
    char* e = nullptr;
    r.max_new = std::strtoll(p, &e, 10);
    if (e == p) return false;
    p = e;
    for (;;) {
        while (*p == ' ') ++p;
        const char* s = p;
        while (*p && *p != ' ') ++p;
        if (p == s) break;
        const std::string tok(s, (size_t) (p - s));
        const size_t eq = tok.find('=');
        if (eq == std::string::npos && geni && r.file.empty()) {
            r.file = tok;
            continue;
        }
        if (eq == std::string::npos) {
            r.ids = parse_ids(tok);
            break;
        }
        const std::string k = tok.substr(0, eq), v = tok.substr(eq + 1);
        if (k == "temperature") r.temperature = std::strtof(v.c_str(), nullptr);
        else if (k == "top_p") r.top_p = std::strtof(v.c_str(), nullptr);
        else if (k == "top_k") r.top_k = std::atoi(v.c_str());
        else if (k == "min_p") r.min_p = std::strtof(v.c_str(), nullptr);
        else if (k == "seed") r.seed = std::strtoull(v.c_str(), nullptr, 10);
        else if (k == "spec") r.spec = std::atoi(v.c_str()) != 0;
        else if (k == "dspark_conf") r.conf = std::strtof(v.c_str(), nullptr);
        else if (k == "dspark_cum" || k == "spec_cum") r.cum = std::strtof(v.c_str(), nullptr);
        else if (k == "spec_min_p") r.conf = std::strtof(v.c_str(), nullptr);   // (the server's strata_tune names)
        else if (k == "suffix_draft") r.lookup = std::atoi(v.c_str()) != 0;
        else if (k == "lookup_trust") r.trust = std::atoi(v.c_str()) != 0;
        else if (k == "penalty_last_n") r.pen_n = std::atoi(v.c_str());
        else if (k == "penalty_repeat") r.pen_repeat = std::strtof(v.c_str(), nullptr);
        else if (k == "penalty_freq") r.pen_freq = std::strtof(v.c_str(), nullptr);
        else if (k == "penalty_present") r.pen_present = std::strtof(v.c_str(), nullptr);
        else if (k == "think_budget") r.think_budget = std::atoll(v.c_str());
        else if (k == "think_end") r.think_end = std::atoi(v.c_str());
        else if (k == "think_soft") r.think_soft = std::atoll(v.c_str());
        else if (k == "think_stop") { for (int x : parse_ids(v)) r.soft_stop.insert(x); }
        else if (k == "think_weak") { for (int x : parse_ids(v)) r.soft_weak.insert(x); }
        else if (k == "think_dig") { for (int x : parse_ids(v)) r.soft_dig.insert(x); }
        else if (k == "rid") r.rid = std::atoll(v.c_str());
        else if (k == "ablate") r.ablate = std::atoi(v.c_str()) != 0;
        else if (k == "cold") r.cold = std::atoi(v.c_str()) != 0;
        else if (k == "marks") {
            for (int x : parse_ids(v))
                if (x > 0) r.marks.push_back(x);
        } else if (k == "shared") r.shared = std::atoll(v.c_str());
        else if (k == "tail") r.tail = std::atoll(v.c_str());
        else if (k == "logprobs") {
            const int n = std::atoi(v.c_str());
            r.logprobs = n < 0 ? -1 : std::min(n, maya::ds4::kTopLogprobs);
        } else if (k == "logit_bias") {   // <id>:<bias>,... (the server checked them: ids in the vocabulary, -100..100)
            size_t at = 0;
            while (at < v.size()) {
                const size_t end = std::min(v.find(',', at), v.size()), colon = v.find(':', at);
                if (colon != std::string::npos && colon < end)
                    r.bias.emplace_back(std::atoi(v.substr(at, colon - at).c_str()),
                                        std::strtof(v.substr(colon + 1, end - colon - 1).c_str(), nullptr));
                at = end + 1;
            }
        }
    }
    return !r.ids.empty() && (!geni || !r.file.empty());
}

// logprobs=<k>: a pick's rows for its n tokens, the last first (as the serve loop keeps a round's tokens); a row the
// pick did not leave is empty (id -1), and its token gets no LP line
std::vector<maya::ds4::LogprobRow> lp_take(const maya::ds4::Model& m, size_t n) {
    std::vector<maya::ds4::LogprobRow> v = m.logprobs();
    v.resize(n);
    std::reverse(v.begin(), v.end());
    return v;
}
// ... and a token's LP line after its T line (rid >= 0: --parallel's tag)
void lp_out(long long rid, int tok, const maya::ds4::LogprobRow& row) {
    if (row.id == tok) std::printf("%s\n", maya::ds4::lp_line(rid, row).c_str());
}

// the serve watchdog (#539, #494): a request whose heartbeat - its prompt's progress, its tokens, the steps between -
// stops for MAYA_DS4_WATCHDOG_S seconds (600; 0: off) ends the engine with a line saying where each device's thread
// was, and the server starts it again for the next request (a run that never ends otherwise holds every request behind
// it until someone restarts the engine by hand).  A healthy request beats every few seconds - a prompt every chunk, a
// slow PC's chunk of a long prompt a minute or two
std::atomic<uint64_t> g_beats{0};
std::atomic<bool> g_busy{false};
void beat() { g_beats.fetch_add(1, std::memory_order_relaxed); }
void start_watchdog(const maya::ds4::Model& m) {
    const char* v = std::getenv("MAYA_DS4_WATCHDOG_S");
    const int limit = v != nullptr ? std::atoi(v) : 600;
    if (limit <= 0) return;
    std::thread([&m, limit] {
        maya::ds4::StallRule rule;   // (ds4_watchdog.hpp: the time since the last beat, never the request's length)
        rule.limit_s = limit;
        const auto t0 = std::chrono::steady_clock::now();
        for (;;) {
            std::this_thread::sleep_for(std::chrono::seconds(1));
            const double now = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            if (!rule.stalled(g_busy.load(), g_beats.load(), now)) continue;
            std::fprintf(stderr, "maya ds4 serve: where it stopped: %s\n", m.where().c_str());
            // (the server reads the line with "issue #29" as the engine's own watchdog, not a lack of RAM)
            std::fprintf(stderr, "maya ds4 serve: no progress for %d s during a request - stopping the engine so the "
                                 "server starts it again (issue #29, #539; MAYA_DS4_WATCHDOG_S)\n", limit);
            std::fflush(stderr);
            std::_Exit(3);   // (not abort(): a core dump of the pinned expert tiers takes minutes)
        }
    }).detach();
}

std::vector<int> g_vram_gpus;   // --gpus (empty: every visible GPU): the cards the prompt line's free VRAM is asked of

int serve(maya::ds4::Model& m, const std::string& eos_list, bool spec, float conf_min, const std::string& pack,
          Lookup* lk, DraftCost* dc, bool repeatable = false) {
    const maya::ds4::Stats s_serve0 = m.stats();   // (DS4_PROF: the whole serve's windows, the shutdown line)
    std::vector<int> eos = parse_ids(eos_list);
    // (MAYA_MIXED_FRONT: the first layers here, the rest in a second engine - pictures and log-probabilities are not
    //  carried through it: the server is told there are none, and a request that asks is refused below)
    const bool mixed = m.pool_front();
    // (serve/mixed_gpus.py runs a request with pictures or log-probabilities on the AMD GPU alone, whose INFO lines
    //  these are - one that reaches this engine anyway is refused below)
    for (const std::string& l : m.info_lines()) std::printf("%s\n", l.c_str());
    std::printf("INFO logprobs=%d\n", maya::ds4::kTopLogprobs);   // (GEN logprobs=<k>: LP lines, k at most this)
    std::printf("INFO logit_bias=1\n");   // (GEN logit_bias=<id>:<bias>,...: added to the logits of every pick)
    // (#1026: this start came out short of --reserve-mib - the server starts the engine once more, which keeps it)
    if (m.reserve_short_mib() > 0) std::printf("INFO reserve_short=%d\n", m.reserve_short_mib());
    if (m.ablate_loaded())   // (--ablate: GEN ablate=0|1 turns its projection off / on for the request)
        std::printf("INFO ablate=1 ablate_default=%d\n", m.ablating() ? 1 : 0);
    const bool abl_default = m.ablating();   // (a GEN without ablate=: as the engine started)
    if (m.seq_count() > 1)   // (--parallel: n conversations at once, GEN rid=<id>)
        std::printf("READY %lld stop multi=%d\n", (long long) m.max_context(), m.seq_count());
    else
        std::printf("READY %lld stop\n", (long long) m.max_context());
    std::fflush(stdout);
    start_watchdog(m);
    std::fprintf(stderr, "maya ds4 serve: GEN <max_new> [keys] <ids>; GENI <max_new> [keys] <pictures> <ids>; STOP, QUIT\n");
    Lines in;
    in.start();
    std::string line;
    unsigned long long counter = 0;
    long long log_req = 0;   // (DS4_ROUND_LOG's tags)
    std::vector<Pic> held;   // the pictures the state holds (start, hash, span)
    // a request that leaves a GPU's state unknown - a layer GPU's context took a fault inside a kernel (an illegal
    // address, ...), or the prompt path's room was not handed back (Model::broken): its last lines say so, END ahead of
    // its DONE (the server then takes this engine as ended, and the next request, even one already waiting, starts a
    // fresh one), and once that DONE is out the engine ends (exit 3, as its watchdog does).  Staying up, it refused
    // every later request until a restart by hand
    bool ending = false;
    // (#827: the decode's own reason - the failed call, the position - went to this log only, and the console read
    //  just "a GPU's state is unknown" or, a request later, the next call's error: END carries it now)
    std::string fault_why;
    const auto end_note = [&m, &ending, &fault_why] {   // (before a request's DONE)
        const std::string why = std::move(fault_why);
        fault_why.clear();
        if (ending || !m.broken()) return;
        ending = true;
        if (m.pool_lost()) {   // (MAYA_MIXED_FRONT: its second engine is gone - the server goes on without it)
            std::printf("END the second GPU's engine (--mixed-gpus) is gone - this engine ends (exit 4); the next "
                        "request starts the model on one GPU\n");
            std::fprintf(stderr, "maya ds4 serve: the second GPU's engine is gone - the engine ends (exit 4)\n");
            return;
        }
        std::printf("END a GPU's state is unknown after this request%s%s%s - the engine ends (exit 3); the next "
                    "request starts a fresh one\n", why.empty() ? "" : " (", why.c_str(), why.empty() ? "" : ")");
        std::fprintf(stderr, "maya ds4 serve: a GPU's state is unknown after this request - the engine ends (exit 3) "
                             "so the server starts it again for the next request\n");
    };
    const auto end_if_broken = [&ending, &m] {   // (after it)
        if (!ending) return;
        std::fflush(stdout);
        std::fflush(stderr);
        std::_Exit(m.pool_lost() ? 4 : 3);   // (not abort(): a core dump of the pinned expert tiers takes minutes)
    };
    // (DS4_SERVE_DUMP=<prefix>, tests: request i's logits - the prompt's last row, then every decode step's rows - into
    //  <prefix>.<i>.f32, to compare a request's logits byte for byte across processes and histories)
    const char* dump_prefix = std::getenv("DS4_SERVE_DUMP");
    int n_req = 0;
    std::vector<float> dump_lg;
    std::FILE* dump_f = nullptr;
    auto dump_rows = [&]() {
        if (dump_f != nullptr && m.logits(dump_lg)) std::fwrite(dump_lg.data(), 4, dump_lg.size(), dump_f);
    };
    SpanCache spans;
    const int img_tok = m.image_token();
    // the vision tower's room taken for a request's pictures and given back: the VRAM lines again, so the server's
    // Monitor shows the tower only while it reads them
    m.set_vision_note([&m] {
        for (const std::string& l : m.info_lines())
            if (l.rfind("VRAM ", 0) == 0) std::printf("%s\n", l.c_str());
        std::fflush(stdout);
    });
    // CONVERSATION SLOTS: a request that does not continue the conversation in the model first sets that one aside
    // (Model::slot_save: its window rings, the compressors' partial groups and every source's compressed KV and index
    // keys), then takes back the kept conversation this prompt does continue (slot_load) - chats, and an agent's side
    // requests, that interleave no longer re-read each other's prompts (70k and 185k tokens alternating: 75-200 s a
    // switch at ~930 tok/s).  MAYA_DS4_SLOT_KEEP=1 turns them on and keeps them across runs, in MAYA_DS4_SLOT_DIR
    // (default <pack>/slots): a slot is a .bin (the state) and a .meta (this model's identity, the conversation's
    // tokens and its size), both written under a temporary name first; a slot whose .meta is missing, foreign or does
    // not match its file, or unused for MAYA_DS4_SLOT_DAYS (7) days, is removed at start.  MAYA_DS4_SLOT_CAP (4) is
    // the conversations kept in RAM; past it the least recently used is written to the folder and read back from there
    // (RAM first, the folder past the cap), and the engine's end writes the ones in RAM to the folder, so the next run
    // reads on from them.  MAYA_DS4_SLOT_RAM_GB (0, off) additionally caps their bytes in RAM after each save: the
    // incoming state is serialized first (the peak can exceed the cap), then the least recently used spills to the
    // folder, with one RAM conversation kept even when it alone is over the cap.  MAYA_DS4_SLOT_GB
    // (16) caps the folder's .bin files: at start, and after every write, the folder's least recently used conversation
    // is removed while they are over it (never the one just written, so a conversation bigger than the cap stays).
    // MAYA_DS4_SLOT_MIN (1024) is the shortest conversation set aside (a
    // shorter one is read again in about the time its slot would take).  Pictures travel as their marks: where a span
    // starts, the fingerprint of its pixels, its length - not the pixels, not the rows (the KV of the span is what the
    // rows did).  A conversation is taken back for a prompt whose pictures are the same at the same places; another
    // picture, or the same one elsewhere, shares no state past that place.
    const auto env_num = [](const char* k, double d) { const char* v = std::getenv(k); return v ? std::atof(v) : d; };
    const bool slot_keep =
        std::getenv("MAYA_DS4_SLOT_KEEP") != nullptr && std::atoi(std::getenv("MAYA_DS4_SLOT_KEEP")) != 0;
    int slot_max = slot_keep ? std::max(0, (int) env_num("MAYA_DS4_SLOT_CAP", 4)) : 0;
    const size_t slot_min = (size_t) std::max(1.0, env_num("MAYA_DS4_SLOT_MIN", 1024));
    const double slot_days = env_num("MAYA_DS4_SLOT_DAYS", 7);
    const uint64_t slot_budget = (uint64_t) (env_num("MAYA_DS4_SLOT_GB", 16) * 1073741824.0);
    const uint64_t slot_ram_budget = [] {
        const char* k = "MAYA_DS4_SLOT_RAM_GB", *v = std::getenv(k);
        if (v == nullptr) return (uint64_t) 0;
        char* end = nullptr;
        const double gb = std::strtod(v, &end);
        while (end != nullptr && (*end == ' ' || *end == '\t')) ++end;
        const double max_gb = (double) (~(uint64_t) 0) / 1073741824.0;
        if (end == nullptr || end == v || *end != '\0' || !std::isfinite(gb) || gb < 0 || gb >= max_gb) {
            std::fprintf(stderr, "ds4 slots: invalid %s=%s, using 0 (count-limited only)\n", k, v);
            return (uint64_t) 0;
        }
        return (uint64_t) (gb * 1073741824.0);
    }();
    namespace fs = std::filesystem;
    std::filesystem::path slot_dir;
    struct Slot {
        std::vector<int32_t> tokens;
        std::string path;                            // empty: the state is in data (RAM)
        uint64_t bytes = 0, used = 0;
        std::shared_ptr<std::vector<uint8_t>> data;   // the RAM slot's bytes (null: a file slot)
        std::vector<int64_t> cks;                     // the positions short of its end it can be taken back at
        std::vector<Pic> pics;                        // the pictures it holds (start, hash; len once it is loaded)
        bool ablated = false;
    };
    std::vector<Slot> slots;
    uint64_t slot_clock = 0, slot_seq = 0;
    const std::string slot_id_plain = m.slot_identity_for(false);
    const std::string slot_id_abl = m.ablate_loaded() ? m.slot_identity_for(true) : std::string();
    constexpr uint64_t kMetaMagic = 0x334154454d345344ull;   // "DS4META3" (little endian)
    const auto note = [&](const std::string& msg) {
        std::fprintf(stderr, "ds4 slots: %s\n", msg.c_str());
        std::printf("NOTE sessions: %s\n", msg.c_str());
        std::fflush(stdout);
    };
    const auto gb = [](uint64_t b) {
        char s[32];
        std::snprintf(s, sizeof s, "%.2f GB", (double) b / 1e9);
        return std::string(s);
    };
    const auto meta_of = [](const std::string& bin) { return bin.substr(0, bin.size() - 4) + ".meta"; };
    const auto meta_write = [&](const std::string& path, const std::vector<int32_t>& toks, uint64_t bytes,
                                const std::vector<int64_t>& cks, const std::vector<Pic>& pics, bool ablated) -> bool {
        const std::string& sid = ablated ? slot_id_abl : slot_id_plain;
        if (sid.empty()) return false;
        const std::string tmp = path + ".tmp";
        {
            std::ofstream f(tmp, std::ios::binary | std::ios::trunc);
            const uint64_t il = sid.size(), nt = toks.size();
            f.write((const char*) &kMetaMagic, 8);
            f.write((const char*) &il, 8);
            f.write(sid.data(), (std::streamsize) il);
            f.write((const char*) &bytes, 8);
            f.write((const char*) &nt, 8);
            f.write((const char*) toks.data(), (std::streamsize) (nt * sizeof(int32_t)));
            const uint64_t nc = cks.size();
            f.write((const char*) &nc, 8);
            f.write((const char*) cks.data(), (std::streamsize) (nc * sizeof(int64_t)));
            const uint64_t np = pics.size();   // (the pictures: where they start and their pixels' hash - the match
            f.write((const char*) &np, 8);      //  is judged from here, before the .bin is read)
            for (const Pic& q : pics) {
                f.write((const char*) &q.start, 8);
                f.write((const char*) &q.hash, 8);
            }
            f.write((const char*) &kMetaMagic, 8);
            f.flush();
            if (!f) return false;
        }
        std::error_code ec;
        fs::rename(tmp, path, ec);
        return !ec;
    };
    // a .meta of this model -> its tokens, the slot's size and its pictures (false: foreign, damaged or not this
    // model's)
    const auto meta_read = [&](const std::string& path, std::vector<int32_t>& toks, uint64_t& bytes,
                               std::vector<int64_t>& cks, std::vector<Pic>& pics, bool& ablated) -> bool {
        std::ifstream f(path, std::ios::binary);
        uint64_t m0 = 0, il = 0, nt = 0, nc = 0, np = 0, m1 = 0;
        if (!f.read((char*) &m0, 8) || m0 != kMetaMagic || !f.read((char*) &il, 8) || il == 0 || il > (1u << 20))
            return false;
        std::string id(il, '\0');
        if (!f.read(id.data(), (std::streamsize) il)) return false;
        if (id == slot_id_plain) ablated = false;
        else if (!slot_id_abl.empty() && id == slot_id_abl) ablated = true;
        else return false;
        if (!f.read((char*) &bytes, 8) || !f.read((char*) &nt, 8) || nt == 0 || nt > (uint64_t) m.max_context())
            return false;
        toks.resize(nt);
        if (!f.read((char*) toks.data(), (std::streamsize) (nt * sizeof(int32_t))) || !f.read((char*) &nc, 8) ||
            nc > 3 + (uint64_t) maya::ds4::kMarksMax)   // (the three checkpoints and the marks)
            return false;
        cks.resize(nc);
        if (!f.read((char*) cks.data(), (std::streamsize) (nc * sizeof(int64_t))) || !f.read((char*) &np, 8)) return false;
        if (np > 4096) return false;
        pics.clear();
        for (uint64_t k = 0; k < np; ++k) {
            Pic q;
            if (!f.read((char*) &q.start, 8) || !f.read((char*) &q.hash, 8)) return false;
            if (q.start < 0 || (uint64_t) q.start >= nt || (k > 0 && q.start <= pics.back().start)) return false;
            pics.push_back(q);
        }
        if (!f.read((char*) &m1, 8) || m1 != kMetaMagic) return false;
        for (int64_t c : cks)
            if (c <= 0 || (uint64_t) c > nt) return false;
        return true;
    };
    const auto slot_age_days = [](const std::string& p) {
        std::error_code ec;
        const auto t = fs::last_write_time(p, ec);
        if (ec) return 1e9;
        return std::chrono::duration<double>(fs::file_time_type::clock::now() - t).count() / 86400.0;
    };
    const auto slot_drop = [&](size_t i) {
        if (slots[i].data)   // a RAM slot: its buffer simply dies
            slots[i].data.reset();
        else {
            std::error_code ec;
            std::filesystem::remove(slots[i].path, ec);
            std::filesystem::remove(meta_of(slots[i].path), ec);
        }
        slots.erase(slots.begin() + (long) i);
    };
    const auto slot_count = [&](int& ram, int& disk) {
        ram = disk = 0;
        for (const Slot& s : slots) (s.data ? ram : disk) += 1;
    };
    const auto slot_ram_bytes = [&]() {
        uint64_t total = 0;
        for (const Slot& s : slots)
            if (s.data) total += s.data->size();
        return total;
    };
    // the folder's conversations (their .bin; a .meta beside each is a few KB: identity and tokens)
    const auto slot_folder_bytes = [&]() {
        uint64_t total = 0;
        std::error_code ec;
        for (const auto& de : std::filesystem::directory_iterator(slot_dir, ec)) {
            const std::string fn = de.path().filename().string();
            if (fn.rfind("slot-", 0) == 0 && fn.size() > 9 && fn.compare(fn.size() - 4, 4, ".bin") == 0) {
                const uint64_t bytes = (uint64_t) std::filesystem::file_size(de.path(), ec);
                if (!ec) total += bytes;
            }
        }
        return total;
    };
    // the folder over MAYA_DS4_SLOT_GB: its least recently used conversation goes first, and never `keep` (the one just
    // written), so a conversation bigger than the cap stays
    const auto slot_trim = [&](const std::string& keep) {
        const uint64_t before = slot_folder_bytes();
        size_t dropped = 0;
        while (slot_folder_bytes() > slot_budget) {
            size_t lru = SIZE_MAX;
            for (size_t i = 0; i < slots.size(); ++i)
                if (!slots[i].data && slots[i].path != keep && (lru == SIZE_MAX || slots[i].used < slots[lru].used))
                    lru = i;
            if (lru == SIZE_MAX) break;
            slot_drop(lru);
            ++dropped;
        }
        if (dropped > 0) {
            char msg[256];
            std::snprintf(msg, sizeof msg, "the folder held %s (over MAYA_DS4_SLOT_GB, %s): %zu least recently used "
                          "conversation(s) removed, %s left", gb(before).c_str(), gb(slot_budget).c_str(), dropped,
                          gb(slot_folder_bytes()).c_str());
            note(msg);
        }
    };
    // a RAM slot into the folder (its bytes, then its .meta); false: not written (its bytes go, then)
    const auto slot_write_file = [&](Slot& s) -> bool {
        std::error_code ec;
        const auto space = std::filesystem::space(slot_dir, ec);
        if (!ec && space.available < ((uint64_t) 8 << 30)) {   // (8 GB free, the GLM engine's guard)
            std::fprintf(stderr, "ds4 slots: under 8 GB free in %s - the conversation is not written\n",
                         slot_dir.string().c_str());
            return false;
        }
        const auto stamp = std::chrono::duration_cast<std::chrono::milliseconds>(
                               std::chrono::system_clock::now().time_since_epoch()).count();
        const std::string path =
            (slot_dir / ("slot-" + std::to_string(stamp) + "-" + std::to_string(++slot_seq) + ".bin")).string();
        {
            std::ofstream f(path + ".tmp", std::ios::binary | std::ios::trunc);
            f.write((const char*) s.data->data(), (std::streamsize) s.data->size());
            f.flush();
            if (!f) {
                std::filesystem::remove(path + ".tmp", ec);
                std::fprintf(stderr, "ds4 slots: writing %s.tmp failed (disk full?)\n", path.c_str());
                return false;
            }
        }
        fs::rename(path + ".tmp", path, ec);
        if (ec || !meta_write(meta_of(path), s.tokens, s.data->size(), s.cks, s.pics, s.ablated)) {
            std::filesystem::remove(path + ".tmp", ec);
            std::filesystem::remove(path, ec);
            std::fprintf(stderr, "ds4 slots: writing %s failed\n", path.c_str());
            return false;
        }
        s.path = path;
        s.bytes = s.data->size();
        s.data.reset();
        slot_trim(path);   // (the folder over its cap: the least recently used conversation goes, not this one)
        return true;
    };
    // the conversation in the model into a slot (the state is lost otherwise: another one takes the model)
    const auto slot_put = [&](const char* why) {
        if (slot_max <= 0) return;
        const bool cur_abl = m.ablating();
        const std::vector<int32_t>& t = m.tokens();
        if (t.size() < slot_min) return;   // (a fresh engine's 0-token state is no conversation: nothing to set aside)
        std::vector<maya::ds4::PicMark> marks;   // (the state's pictures: what the slot keeps of them - no pixels,
                                                   //  no rows)
        for (const Pic& x : held)
            if (x.len > 0 && x.start >= 0 && (size_t) x.start + x.len <= (size_t) m.pos())
                marks.push_back({x.start, x.hash, (uint64_t) x.len});
        const auto t0 = std::chrono::steady_clock::now();
        auto buf = std::make_shared<std::vector<uint8_t>>();
        std::string e;
        const uint64_t bytes = m.slot_save(*buf, e, marks);   // (a state unchanged since it was taken refuses here:
        if (bytes == 0) {                                     // nothing changes, its slot stays)
            if (e != "it is already set aside")
                std::fprintf(stderr, "ds4 slots: setting the conversation aside failed (%s) - it is read from token 0 "
                                     "when it comes back\n", e.c_str());
            return;
        }
        for (size_t i = slots.size(); i-- > 0;)   // an earlier state of this conversation is superseded
            if (slots[i].ablated == cur_abl && slots[i].tokens.size() <= t.size() &&
                std::equal(slots[i].tokens.begin(), slots[i].tokens.end(), t.begin()))
                slot_drop(i);
        slots.push_back({t, "", bytes, ++slot_clock, nullptr, m.check_positions(), {}, cur_abl});
        slots.back().data = buf;
        slots.back().pics.clear();
        for (const auto& k : marks)
            slots.back().pics.push_back({k.start, 0, 0, k.hash, (size_t) k.len, {}});   // (start, hash, span: the
                                                                                       //  .meta keeps start and hash)
        while (true) {   // past either cap: the least recently used conversation in RAM to the folder, or gone
            int ram = 0, disk = 0;
            slot_count(ram, disk);
            const bool over_bytes = slot_ram_budget > 0 && ram > 1 && slot_ram_bytes() > slot_ram_budget;
            if (ram <= slot_max && !over_bytes) break;
            size_t lru = SIZE_MAX;
            for (size_t i = 0; i < slots.size(); ++i)
                if (slots[i].data && (lru == SIZE_MAX || slots[i].used < slots[lru].used)) lru = i;
            if (lru == SIZE_MAX) break;
            if (!slot_write_file(slots[lru])) slot_drop(lru);
        }
        int ram = 0, disk = 0;
        slot_count(ram, disk);
        char msg[256];
        std::snprintf(msg, sizeof msg, "saved a %zu-token conversation%s (%s in RAM in %.1f s); %d in RAM, %d in %s",
                      t.size(), why, gb(bytes).c_str(),
                      std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(), ram, disk,
                      slot_dir.string().c_str());
        note(msg);
        if (slot_ram_budget > 0) {
            std::snprintf(msg, sizeof msg, "RAM conversations: %s / %s; %d in RAM, %d in the folder",
                          gb(slot_ram_bytes()).c_str(), gb(slot_ram_budget).c_str(), ram, disk);
            note(msg);
        }
    };
    // the kept conversation this prompt shares the most of - past `floor` tokens, what the model itself can go back
    // to - back in the model: the tokens it covers (0: none).  A conversation the prompt continues whole comes back
    // whole (`whole`); one it leaves part way - a retried prompt, a history the client renders again without the
    // earlier reasoning - comes back at its latest checkpoint the prompt still agrees with (the end of a prompt, the
    // position before it, the anchor where its run of continued prompts began).  A conversation whose pictures (their
    // places, their pixels) the prompt agrees with up to that point comes back too: the KV of a picture's span needs
    // the same picture (the tokens alone are all the image token, whatever the image).
    // slot_best: the one slot_take takes back - its index (SIZE_MAX: none) and the tokens it covers (len) - nothing
    // loaded (prompt_begin asks it first where the state itself continues: #1272)
    const auto slot_best = [&](const std::vector<int>& prompt, const std::vector<Pic>& want, size_t floor,
                               bool want_abl, size_t& len) -> size_t {
        size_t best = SIZE_MAX;
        len = 0;
        if (slot_max <= 0 || prompt.size() < 2) return best;
        for (size_t i = 0; i < slots.size(); ++i) {
            if (slots[i].ablated != want_abl) continue;
            const auto& t = slots[i].tokens;
            const size_t lim = std::min(t.size(), prompt.size() - 1);   // (a prompt always reads its last token)
            size_t c = 0;
            while (c < lim && t[c] == prompt[c]) ++c;
            size_t u = c == t.size() ? c : 0;
            if (u == 0)
                for (int64_t k : slots[i].cks)
                    if ((size_t) k <= c && (size_t) k > u) u = (size_t) k;
            if (u == 0 || u <= len || u <= floor) continue;
            if (!pics_match(slots[i].pics, want, u)) continue;   // (another picture, another place: not this state)
            best = i;
            len = u;
        }
        return best;
    };
    const auto slot_take = [&](const std::vector<int>& prompt, const std::vector<Pic>& want, size_t floor,
                               bool want_abl, bool& whole) -> size_t {
        whole = false;
        size_t len = 0;
        const size_t best = slot_best(prompt, want, floor, want_abl, len);
        if (best == SIZE_MAX) return 0;
        const size_t whole_len = slots[best].tokens.size();
        const auto t0 = std::chrono::steady_clock::now();
        const bool ram = slots[best].data != nullptr;
        std::string e;
        bool back = false;
        std::vector<maya::ds4::PicMark> marks;
        if (ram) back = m.slot_load(slots[best].data->data(), slots[best].data->size(), (int64_t) whole_len, e, &marks);
        else {
            std::ifstream f(slots[best].path, std::ios::binary);
            std::vector<uint8_t> file;
            if (f) {
                f.seekg(0, std::ios::end);
                const std::streamoff n = f.tellg();
                f.seekg(0, std::ios::beg);
                if (n > 0) {
                    file.resize((size_t) n);
                    if (f.read((char*) file.data(), n))
                        back = m.slot_load(file.data(), file.size(), (int64_t) whole_len, e, &marks);
                    else e = "reading " + slots[best].path + " failed";
                } else e = slots[best].path + " is empty";
            } else e = "cannot read " + slots[best].path;
        }
        if (!back) {
            note("taking a conversation back failed (" + (e.empty() ? std::string("it did not load") : e) +
                 ") - reading its prompt again");
            slot_drop(best);
            return 0;
        }
        {
            const auto& lt = m.tokens();   // (the slot's bytes and the .meta kept beside them must agree)
            if (lt.size() != whole_len || !std::equal(lt.begin(), lt.end(), slots[best].tokens.begin())) {
                note("taking a conversation back failed (its tokens are not the ones kept with it) - reading its prompt again");
                m.reset();
                slot_drop(best);
                return 0;
            }
        }
        if (len < whole_len && !(m.restore((int64_t) len) && (size_t) m.pos() == len)) {
            note("going back to token " + std::to_string(len) + " of a kept conversation failed - reading its prompt again");
            m.reset();
            return 0;
        }
        {   // the pictures the state holds now (the ones past `len` went with the tokens the restore dropped)
            std::vector<Pic> hp;
            for (const maya::ds4::PicMark& k : marks)
                if (k.start >= 0 && k.len > 0 && (size_t) k.start + (size_t) k.len <= len)
                    hp.push_back({k.start, 0, 0, k.hash, (size_t) k.len, {}});
            held = std::move(hp);   // (the prompt's pictures that `from` no longer covers are encoded again below)
        }
        whole = len == whole_len;
        slots[best].used = ++slot_clock;
        if (!ram) {   // its age counts from its last use (a file slot's only)
            std::error_code ec;
            fs::last_write_time(meta_of(slots[best].path), fs::file_time_type::clock::now(), ec);
        }
        char msg[256];
        std::string part;
        if (!whole) part = " at token " + std::to_string(len) + " of " + std::to_string(whole_len);
        std::snprintf(msg, sizeof msg, "took back a %zu-token conversation%s from %s (%.1f s); %zu new tokens to read",
                      len, part.c_str(), ram ? "RAM" : "the folder",
                      std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(),
                      prompt.size() - len);
        note(msg);
        return len;
    };
    // SHARED STARTS (#607): the state at the end of a system prompt and its tools (the shared= restore point of a
    // prompt read from token 0) is also kept apart from its conversation, in RAM, so a NEW conversation behind the same
    // start - after an unrelated one, in another --parallel conversation, with or without MAYA_DS4_SLOT_KEEP - takes it
    // back and reads only the rest.  It is the state the read itself keeps at that point (a whole read up to it), so
    // the rest is read as a cold read of the same prompt reads it: the same tokens.  MAYA_DS4_PREFIX_KEEP (2) starts at
    // most, the least recently used giving way, MAYA_DS4_PREFIX_GB (2) their bytes at most, MAYA_DS4_PREFIX_MIN (1024)
    // the shortest start kept; MAYA_DS4_PREFIX_KEEP=0: none.  Starts with pictures are not kept.
    struct Prefix {
        std::vector<int32_t> tokens;
        std::vector<uint8_t> data;
        uint64_t used = 0;
        bool ablated = false;
    };
    std::vector<Prefix> prefixes;
    uint64_t prefix_clock = 0;
    const int prefix_max = m.marks_cap() > 0 ? std::max(0, (int) env_num("MAYA_DS4_PREFIX_KEEP", 2)) : 0;
    const uint64_t prefix_budget = (uint64_t) (std::max(0.0, env_num("MAYA_DS4_PREFIX_GB", 2)) * 1073741824.0);
    const size_t prefix_min = (size_t) std::max(1.0, env_num("MAYA_DS4_PREFIX_MIN", 1024));
    // the longest kept start the prompt begins with, past `floor` tokens and short of its last token (none: -1)
    const auto prefix_find = [&](const std::vector<int>& prompt, const std::vector<Pic>& want, size_t floor,
                                 bool want_abl) -> int {
        int best = -1;
        for (size_t i = 0; i < prefixes.size(); ++i) {
            if (prefixes[i].ablated != want_abl) continue;
            const auto& t = prefixes[i].tokens;
            if (t.size() <= floor || t.size() + 1 > prompt.size() ||
                (best >= 0 && t.size() <= prefixes[(size_t) best].tokens.size()))
                continue;
            if (!std::equal(t.begin(), t.end(), prompt.begin())) continue;
            bool pic = false;   // (a picture inside the start: its KV needs that picture - none is kept)
            for (const Pic& q : want) pic = pic || (size_t) q.start < t.size();
            if (!pic) best = (int) i;
        }
        return best;
    };
    // the state as the read keeps it at a shared start: kept apart (a copy of it), unless it already is
    const auto prefix_keep = [&]() {
        const std::vector<int32_t>& t = m.tokens();
        if (prefix_max <= 0 || t.size() < prefix_min) return;
        const bool cur_abl = m.ablating();
        for (Prefix& p : prefixes)
            if (p.ablated == cur_abl && p.tokens == t) {
                p.used = ++prefix_clock;
                return;
            }
        const auto t0 = std::chrono::steady_clock::now();
        Prefix p;
        std::string e;
        const uint64_t bytes = m.slot_save(p.data, e);
        if (bytes == 0) {
            std::fprintf(stderr, "ds4: keeping the shared start failed (%s)\n", e.c_str());
            return;
        }
        if (bytes > prefix_budget) return;
        p.tokens = t;
        p.used = ++prefix_clock;
        p.ablated = cur_abl;
        prefixes.push_back(std::move(p));
        uint64_t total = 0;
        for (const Prefix& x : prefixes) total += x.data.size();
        while (prefixes.size() > 1 && ((int) prefixes.size() > prefix_max || total > prefix_budget)) {
            size_t lru = 0;
            for (size_t i = 1; i < prefixes.size(); ++i)
                if (prefixes[i].used < prefixes[lru].used) lru = i;
            total -= prefixes[lru].data.size();
            prefixes.erase(prefixes.begin() + (long) lru);
        }
        std::fprintf(stderr, "ds4: kept a %zu-token shared start (%s in RAM in %.2f s); %zu kept, %s\n", t.size(),
                     gb(bytes).c_str(), std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(),
                     prefixes.size(), gb(total).c_str());
    };
    // kept start i back in the model (false: it did not load - the state is reset, and the start is dropped)
    const auto prefix_take = [&](int i) -> bool {
        Prefix& p = prefixes[(size_t) i];
        const auto t0 = std::chrono::steady_clock::now();
        std::string e;
        std::vector<maya::ds4::PicMark> marks;
        if (!m.slot_load(p.data.data(), p.data.size(), (int64_t) p.tokens.size(), e, &marks) || !marks.empty() ||
            (size_t) m.pos() != p.tokens.size()) {
            std::fprintf(stderr, "ds4: taking a shared start back failed (%s) - reading it again\n", e.c_str());
            prefixes.erase(prefixes.begin() + i);
            m.reset();
            return false;
        }
        p.used = ++prefix_clock;
        std::fprintf(stderr, "ds4: took back a %zu-token shared start (%.2f s)\n", p.tokens.size(),
                     std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
        return true;
    };
    if (slot_max > 0) {
        slot_dir = std::getenv("MAYA_DS4_SLOT_DIR") ? std::filesystem::path(std::getenv("MAYA_DS4_SLOT_DIR"))
                                                      : std::filesystem::path(pack) / "slots";
        std::error_code ec;
        std::filesystem::create_directories(slot_dir, ec);
        if (!std::filesystem::is_directory(slot_dir, ec)) {
            std::fprintf(stderr, "ds4 slots: %s is not writable - conversations are not set aside\n",
                         slot_dir.string().c_str());
            slot_max = 0;
        } else {
            struct Found {
                std::string bin;
                std::vector<int32_t> toks;
                uint64_t bytes;
                std::vector<int64_t> cks;
                std::vector<Pic> pics;
                bool ablated;
                fs::file_time_type t;
            };
            std::vector<Found> found;
            size_t refused = 0;
            for (const auto& de : std::filesystem::directory_iterator(slot_dir, ec)) {   // a previous run's slots
                const std::string fn = de.path().filename().string(), p = de.path().string();
                if (fn.rfind("slot-", 0) != 0) continue;
                const bool is_bin = fn.size() > 9 && fn.compare(fn.size() - 4, 4, ".bin") == 0;
                const bool is_meta = fn.size() > 10 && fn.compare(fn.size() - 5, 5, ".meta") == 0;
                if (!is_bin && !is_meta) {   // a .tmp an interrupted write left
                    std::filesystem::remove(de.path(), ec);
                    continue;
                }
                if (!is_meta) continue;      // a .bin is judged by its .meta
                const std::string bin = p.substr(0, p.size() - 5) + ".bin";
                Found fd{bin, {}, 0, {}, {}, false, fs::last_write_time(de.path(), ec)};
                const uint64_t have = fs::exists(bin, ec) ? (uint64_t) fs::file_size(bin, ec) : 0;
                if (meta_read(p, fd.toks, fd.bytes, fd.cks, fd.pics, fd.ablated) && have == fd.bytes && fd.bytes > 0 &&
                    slot_age_days(p) <= slot_days)
                    found.push_back(std::move(fd));
                else {
                    ++refused;
                    std::filesystem::remove(p, ec);
                    std::filesystem::remove(bin, ec);
                }
            }
            for (const auto& de : std::filesystem::directory_iterator(slot_dir, ec)) {   // a .bin without its .meta
                const std::string p = de.path().string(), fn = de.path().filename().string();
                if (fn.rfind("slot-", 0) == 0 && fn.size() > 9 && fn.compare(fn.size() - 4, 4, ".bin") == 0 &&
                    !fs::exists(meta_of(p), ec))
                    std::filesystem::remove(de.path(), ec);
            }
            std::sort(found.begin(), found.end(), [](const Found& a, const Found& b) { return a.t < b.t; });
            uint64_t total = 0;
            for (auto& fd : found) {
                total += fd.bytes;
                slots.push_back({std::move(fd.toks), fd.bin, fd.bytes, ++slot_clock, nullptr, std::move(fd.cks),
                                 std::move(fd.pics), fd.ablated});
            }
            std::string msg = "folder " + slot_dir.string() + ": " + std::to_string(slots.size()) +
                              " conversation(s) kept from earlier runs (" + gb(total) + ")";
            if (refused) msg += ", " + std::to_string(refused) + " not this model's or incomplete - removed";
            note(msg);
            slot_trim("");   // (the folder over MAYA_DS4_SLOT_GB: the least recently used conversation goes first)
        }
    }
    if (slot_max > 0 && slot_ram_budget > 0) {
        char msg[256];
        std::snprintf(msg, sizeof msg, "RAM conversation budget: %s (LRU states spill to the folder; one RAM slot is always kept)",
                      gb(slot_ram_budget).c_str());
        note(msg);
    }
    if (slot_max > 0) {
#if !defined(_WIN32)
        // (the server ends the engine with QUIT and waits for it; a SIGTERM to the whole process group - systemd
        // stopping a service, a supervisor killing the server's group - must not end it mid-write, and a server that
        // is already gone must not end it with SIGPIPE when it writes its last lines)
        std::signal(SIGTERM, SIG_IGN);
        std::signal(SIGINT, SIG_IGN);
        std::signal(SIGPIPE, SIG_IGN);
#else
        // (Windows sends a console's Ctrl+C and Ctrl+Break to every process on it, the engine too; the server stops
        // on them and ends the engine with QUIT)
        std::signal(SIGINT, SIG_IGN);
        std::signal(SIGBREAK, SIG_IGN);
#endif
    }
    // STAT for the Monitor over a decode so far (from t1, the counters s_dec and the storage's io_dec then): the GLM
    // engine's keys (speed, the VRAM hit, promotions a token) and DeepSeek's own - experts a token on the CPU lane, MB
    // a token the storage read (Linux), the n-gram memory's (Engram) read time a token, the drafts' acceptance
    const auto stat_text = [&](double t1, const maya::ds4::Stats& s_dec, long long io_dec, long long produced,
                               long long d_off, long long d_acc) -> std::string {
        const maya::ds4::Stats& s = m.stats();
        const double ms = now_ms() - t1;
        const double fed = (double) std::max<int64_t>(1, s.tokens - s_dec.tokens);
        const double ex = (double) (s.experts - s_dec.experts), cx = (double) (s.cpu_experts - s_dec.cpu_experts),
                     sx = (double) (s.stream_experts - s_dec.stream_experts),
                     hx = (double) (s.helper_experts - s_dec.helper_experts);
        std::string out = "STAT";
        char b[160];
        std::snprintf(b, sizeof b, " tok_s=%.2f ms_tok=%.2f vram_hit=%.4f cpu=%.3f ram=%.3f promo=%.3f engram_ms=%.3f",
                      ms > 0 ? 1000.0 * (double) produced / ms : 0.0, produced > 0 ? ms / (double) produced : 0.0,
                      ex > 0 ? 1.0 - (cx + sx + hx) / ex : 1.0, cx / fed, (double) (s.ram_experts - s_dec.ram_experts) / fed,
                      (double) (s.swaps - s_dec.swaps) / fed, (s.engram_ms - s_dec.engram_ms) / fed);
        out += b;
        if (sx > 0) {   // (the PCIe lane: experts a token streamed to the GPU)
            std::snprintf(b, sizeof b, " pcie=%.3f", sx / fed);
            out += b;
        }
        if (s.store_slots > 0) {   // (--ssd-cache: a token's CPU-lane experts from the RAM store, read into it; the
                                   //  lane's wait for its reads, ms a token)
            std::snprintf(b, sizeof b, " store_hit=%.3f store_miss=%.3f store_wait_ms=%.3f",
                          (double) (s.store_hits - s_dec.store_hits) / fed, (double) (s.store_misses - s_dec.store_misses) / fed,
                          (s.store_wait_ms - s_dec.store_wait_ms) / fed);
            out += b;
        }
        if (s.helper_held > 0) {   // (DS4_HELPER: experts a token the helper GPU computed, the CPU lane for it after
                                   //  a failure; the service thread's wait for it, ms a token; its pool; failed)
            std::snprintf(b, sizeof b, " helper=%.3f helper_fb=%.3f helper_ms=%.3f helper_held=%d helper_dead=%d",
                          hx / fed, (double) (s.helper_fallback - s_dec.helper_fallback) / fed,
                          (s.helper_ms - s_dec.helper_ms) / fed, s.helper_held, s.helper_dead);
            out += b;
        }
        const long long io = io_read_bytes();
        // the GLM engine's tier keys too: where the experts live (VRAM, RAM - copies or the read-ahead -, the rest on
        // the SSD) and, a token, the CPU lane's experts from the SSD (the storage's reads over an expert's bytes, at
        // most the CPU lane's) and from RAM (the rest of them)
        const maya::ds4::Model::Tiers tr = m.tiers();
        std::snprintf(b, sizeof b, " vram_used=%d ram_used=%d cpu_n=%d vram_gb=%.2f ram_gb=%.2f disk_gb=%.2f ram_kind=%s",
                      tr.vram, tr.ram, tr.cpu, tr.vram_gb, tr.ram_gb, tr.disk_gb, tr.ram_cached ? "cache" : "owned");
        out += b;
        std::snprintf(b, sizeof b, " eg_cache_rows=%lld eg_cache_cap=%lld eg_cache_row_bytes=%lld eg_lookup_rows=%lld",
                      (long long) s.eg_cached, (long long) s.eg_cache_cap, (long long) s.eg_cache_row_bytes,
                      (long long) s.eg_rows);
        out += b;
        std::snprintf(b, sizeof b, " eg_lookup_hits=%lld eg_lookup_reads=%lld", (long long) s.eg_hits,
                      (long long) s.eg_reads);
        out += b;
        if (slot_max > 0) {
            int slot_ram = 0, slot_disk = 0;
            slot_count(slot_ram, slot_disk);
            std::snprintf(b, sizeof b, " slot_ram=%d slot_disk=%d slot_ram_bytes=%llu slot_ram_cap=%llu", slot_ram,
                          slot_disk, (unsigned long long) slot_ram_bytes(), (unsigned long long) slot_ram_budget);
            out += b;
        }
        if (s.eg_pf_rows > 0) {
            std::snprintf(b, sizeof b,
                          " eg_prefetch_rows=%lld eg_prefetch_hits=%lld eg_prefetch_reads=%lld "
                          "eg_prefetch_io_ms=%.2f eg_prefetch_wait_ms=%.2f",
                          (long long) s.eg_pf_rows, (long long) s.eg_pf_hits, (long long) s.eg_pf_reads,
                          s.eg_pf_io_ms, s.eg_pf_wait_ms);
            out += b;
        }
        if (io >= 0 && io_dec >= 0) {
            const double disk = tr.cpu_blob > 0 ? std::min(cx / fed, (double) (io - io_dec) / tr.cpu_blob / fed) : 0.0;
            std::snprintf(b, sizeof b, " disk_mb=%.3f disk=%.3f ram_fetch=%.3f", (double) (io - io_dec) / 1e6 / fed,
                          disk, std::max(0.0, cx / fed - disk));
            out += b;
        } else if (cx == 0) {   // (the storage's reads not measured here - but no expert ran on the CPU lane)
            out += " disk=0 ram_fetch=0";
        }
        // Existing host timers, over the same interval as this STAT: one request in serial mode, the engine's
        // busy interval with --parallel. These are measured regions, not GPU-only times or a wall-time breakdown.
        std::snprintf(b, sizeof b, " draft_rounds=%lld draft_ms=%.3f verify_ms=%.3f",
                      (long long) (s.drafts_rounds - s_dec.drafts_rounds), s.draft_ms - s_dec.draft_ms,
                      s.verify_ms - s_dec.verify_ms);
        out += b;
        if (d_off > 0) {
            std::snprintf(b, sizeof b, " drafts=%.3f draft_acc=%lld draft_off=%lld", (double) d_acc / (double) d_off,
                          (long long) d_acc, (long long) d_off);
            out += b;
        }
        if (s.ahead_picks > s_dec.ahead_picks) {   // (the lookahead, DS4_AHEAD: its guesses' hits on the picks, the
                                                   //  guessed experts asked for from the files - a token)
            std::snprintf(b, sizeof b, " ahead_hit=%.3f ahead_pf=%.3f",
                          (double) (s.ahead_hit - s_dec.ahead_hit) / (double) (s.ahead_picks - s_dec.ahead_picks),
                          (double) (s.ahead_pf - s_dec.ahead_pf) / fed);
            out += b;
        }
        if (s.skipped > s_dec.skipped) {   // (MAYA_DS4_DISK_SKIP_W: experts left out a token)
            std::snprintf(b, sizeof b, " skipped=%.3f", (double) (s.skipped - s_dec.skipped) / fed);
            out += b;
        }
        if (s.skip_on >= 0) {   // (... _AUTO: skipping now)
            std::snprintf(b, sizeof b, " skip_on=%d", s.skip_on);
            out += b;
        }
        return out;
    };
    // a request's prompt into the bound conversation (one conversation's requests and --parallel's alike), in three
    // steps: prompt_begin (its pictures read, the state it continues reused - in place, a checkpoint, or a kept
    // conversation), prompt_piece (the next tokens of the rest read: one conversation reads it in one piece, --parallel
    // a piece at a time with the other conversations' tokens between) and prompt_end (the state's checkpoints).  Its
    // lines carry `tag` (" <rid>" with --parallel), stop_now() is its STOP; false: it ended there (its ERR or DONE
    // written)
    struct Prompt {
        double t0 = 0;
        maya::core::VramMark v0;   // (the free VRAM when the read began: the prompt-read line at its end)
        maya::ds4::Stats s0;   // (the request's own CPU lane share)
        size_t from = 0;         // the tokens the state already held
        size_t done = 0;         // the prompt's tokens in the state so far
        size_t next_pp = 0;      // (the next PP line's)
        bool continued = false;  // (the conversation goes on - its anchor stays)
        std::vector<Pic> pics;
        std::vector<maya::ds4::MarkAt> cuts;   // the restore points the read stops at (ds4_marks.hpp)
        size_t next_cut = 0;                     // (the next of them)
        // the tail point the read stops at (-1: none) and what the read spent before it and after it (TailCost)
        int64_t tail_at = -1;
        double ms_main = 0.0, ms_tail = 0.0;
        bool tail_batched = false;
    };
    // MAYA_DS4_RESTORE_TAIL_AUTO (1): the tail point is left out where its cost is measured higher than reading its
    // tokens again; 0: kept on every read that reaches it, as before
    static const bool tail_auto = [] {
        const char* v = std::getenv("MAYA_DS4_RESTORE_TAIL_AUTO");
        return v == nullptr || std::atoi(v) != 0;
    }();
    maya::ds4::TailCost tail_cost;
    const auto prompt_begin = [&](Req& r, bool geni, const std::string& tag, Prompt& P,
                                  const std::vector<std::vector<Pic>>* seq_pics = nullptr) -> bool {
        const double t0 = now_ms();
        P.t0 = t0;
        P.v0 = maya::core::vram_mark(g_vram_gpus);
        P.s0 = m.stats();
        std::vector<Pic>& pics = P.pics;
        {
            std::string e;
            if (geni && mixed) e = "pictures are not read with two GPUs (--mixed-gpus) yet: start without it for them";
            else if (r.logprobs >= 0 && mixed)
                e = "log-probabilities are not given with two GPUs (--mixed-gpus) yet: start without it for them";
            else if (geni && img_tok < 0) e = "this engine has no vision tower, so it cannot read pictures";
            else if (geni && read_pics(r.file, pics, e))
                for (const Pic& q : pics)
                    if (q.start < 0 || (size_t) q.start >= r.ids.size() || r.ids[(size_t) q.start] != img_tok)
                        e = "a picture's span does not start at an image token of the prompt";
            if (!e.empty()) {
                std::printf("ERR%s %s\n", tag.c_str(), e.c_str());
                end_note();
                std::printf("DONE%s 0 %zu 0.0 0.0 cancel 0 0 0 0 0\n", tag.c_str(), r.ids.size());
                std::fflush(stdout);
                return false;
            }
        }
        // a prompt and its answer must fit the context: refused here, before the state is looked up, taken or set
        // aside - a request answered by ERR alone leaves a strict DONE waiter hanging and the single-session server
        // waiting out its ERR-done window, and on its way out it must not restore/reset the state or displace a held
        // conversation.  (The comparison is done on each side in long long: a huge max_new cannot wrap the sum.)
        if (std::max(0LL, r.max_new) > (long long) m.max_context() - (long long) r.ids.size()) {
            std::printf("ERR%s the prompt (%zu tokens) and max_new %lld are more than the context %lld\n", tag.c_str(),
                        r.ids.size(),
                        r.max_new, (long long) m.max_context());
            end_note();   // (as the picture paths above: END first when the state is broken, no-op otherwise)
            std::printf("DONE%s 0 %zu 0.0 0.0 cancel 0 0 0 0 0\n", tag.c_str(), r.ids.size());
            std::fflush(stdout);
            return false;
        }
        const auto& st = m.tokens();
        const size_t n_state = st.size();
        size_t c = 0;
        while (c < n_state && c < r.ids.size() && st[c] == r.ids[c]) ++c;
        // the same tokens with another picture (or none) do not share the state from that picture's span on
        for (const Pic& q : pics)
            if ((size_t) q.start < c && !pic_same(held, q)) c = (size_t) q.start;
        for (const Pic& q : held)
            if ((size_t) q.start < c && !pic_same(pics, q)) c = (size_t) q.start;
        // abliteration: a state read with the projection on shares nothing with a request that has it off, and the
        // other way round - the conversation starts over (an abliterated one is never kept as a slot or a shared start:
        // slot_put / prefix_keep, so none is taken back either)
        const bool abl = m.ablate_loaded() && (r.ablate >= 0 ? r.ablate != 0 : abl_default);
        const bool abl_flip = m.ablate_loaded() && abl != m.ablating();
        if (abl_flip || r.cold) c = 0;   // (cold=1: nothing shared with the state)
        size_t from = 0;
        bool continued = false;
        // a kept shared start is no conversation: prefix_take leaves it in the model when a prompt that begins with it
        // takes it back, and a read that a STOP ends before it wrote a token leaves it there whole.  A prompt that
        // begins with it would then "continue" the start, while the conversation it does continue sits in a slot (just
        // set aside, in RAM) and is never taken back: the whole prompt reads again (a 190K-token conversation: ~73 s)
        bool state_is_prefix = false;
        for (const Prefix& p : prefixes) {
            if (p.ablated != m.ablating() || p.tokens.size() != n_state) continue;
            state_is_prefix = std::equal(p.tokens.begin(), p.tokens.end(), st.begin());
            if (state_is_prefix) break;
        }
        // the conversation continues, reused in place - a conversation has to be in the model first: a fresh engine
        // (the start of a run, so every restart) holds 0 tokens, and every prompt "continues" that to token 0; taken
        // as a continuation, the take below would never run for the folder's conversations, the case they are for.
        // Nor when a kept conversation covers clearly more of the prompt than the state (#1272): a STOP during a read
        // leaves the conversation at the state its read began from - e.g. a start all of a client's conversations
        // share, which is no kept shared start - and the prompt that continues that state may continue a conversation
        // set aside a moment ago (597,305 tokens kept, 590K read again from a 7,022-token state).  The take below
        // brings it back, as it does on a conversation that holds another one; a gain under a prompt chunk's worth
        // (2048 tokens: the one-GPU chunk) is read in place
        const bool in_place = !state_is_prefix && n_state > 0 && c == n_state && n_state < r.ids.size();
        size_t slot_len = 0;
        const bool slot_covers_more = in_place && !r.cold &&
                                      slot_best(r.ids, pics, n_state + (size_t) 2048, abl, slot_len) != SIZE_MAX;
        // DS4_REUSE_CHECK: where the prompt meets every state held, before this prompt changes any of them
        struct ReuseScan {
            size_t first_diff = 0, cand_len = 0, best_match = 0, cands = 0;
            const char* cand = "none";
            double ms = 0.0;
        } rc;
        const char* rc_from = "none";   // (the reuse taken, below)
        size_t best_prefix_lcp = 0;
        const char* best_prefix_src = "none";
        bool exact_prefix_hit = false;
        const bool rc_on = reuse_check_on();
        const bool scan_prefix = prefix_max > 0 && !r.cold;
        if (rc_on || scan_prefix) {
            const double rc_t0 = now_ms();
            const std::vector<int>& p = r.ids;
            const size_t n = p.size();
            const bool share = !r.cold;
            const auto lcp = [&p, n](const auto& t) {
                const size_t lim = std::min(t.size(), n);
                size_t k = 0;
                while (k < lim && t[k] == p[k]) ++k;
                return k;
            };
            const auto trim_pics = [&](size_t k, const std::vector<Pic>& cand_pics) {
                for (const Pic& q : pics)
                    if ((size_t) q.start < k) k = (size_t) q.start;
                for (const Pic& q : cand_pics)
                    if ((size_t) q.start < k) k = (size_t) q.start;
                return k;
            };
            const auto note_prefix_lcp = [&](size_t k, const char* kind, bool abl_ok, const std::vector<Pic>& cp) {
                if (!scan_prefix || !abl_ok) return;
                const size_t kp = trim_pics(k, cp);
                if (kp >= prefix_min && kp + 1 <= n && kp > best_prefix_lcp) {
                    best_prefix_lcp = kp;
                    best_prefix_src = kind;
                }
            };
            // a state: its common prefix with the prompt (k), its tokens (len), what it could give back (u)
            const auto seen = [&rc, rc_on](size_t k, size_t len, size_t u, const char* kind) {
                if (!rc_on) return;
                if (rc.cands++ == 0 || k > rc.first_diff) {
                    rc.first_diff = k;
                    rc.cand_len = len;
                    rc.cand = kind;
                }
                rc.best_match = std::max(rc.best_match, u);
            };
            // the state: whole when the prompt continues it in place, else its latest restore point at or before the
            // first difference (c: as the engine reads it - pictures, cold, ablation)
            {
                const size_t k = lcp(st);
                size_t u = 0;
                if (in_place) u = n_state;
                else if (c > 0) u = (size_t) std::max<int64_t>(0, m.restorable((int64_t) std::min(c, n - 1)));
                seen(k, n_state, u, "state");
                note_prefix_lcp(k, "state", m.ablating() == abl, held);
            }
            // --parallel's other conversations (another request's, or idle: admit bound the one that reuses most)
            for (int s = 0; s < m.seq_count(); ++s) {
                if (s == m.seq_bound()) continue;
                const auto& sqt = m.seq_tokens(s);
                const size_t k = lcp(sqt);
                seen(k, sqt.size(), 0, "seq");
                static const std::vector<Pic> kNoPics;
                const auto& sp = (seq_pics != nullptr && (size_t) s < seq_pics->size()) ? (*seq_pics)[(size_t) s] : kNoPics;
                note_prefix_lcp(k, "seq", m.ablating() == abl, sp);
            }
            // the slots: slot_best's rule, without its floor
            for (const Slot& sl : slots) {
                const auto& t = sl.tokens;
                const size_t k = lcp(t);
                const size_t cc = std::min(k, std::min(t.size(), n - 1));   // (a prompt always reads its last token)
                size_t u = cc == t.size() ? cc : 0;
                if (u == 0)
                    for (int64_t q : sl.cks)
                        if ((size_t) q <= cc && (size_t) q > u) u = (size_t) q;
                if (!share || sl.ablated != abl || (u > 0 && !pics_match(sl.pics, pics, u))) u = 0;
                seen(k, t.size(), u, "slot");
                note_prefix_lcp(k, "slot", sl.ablated == abl, sl.pics);
            }
            // the kept shared starts: prefix_find's rule (whole, short of the prompt's last token, no picture in it)
            for (const Prefix& pf : prefixes) {
                const auto& t = pf.tokens;
                const size_t k = lcp(t);
                bool pic = false;
                for (const Pic& q : pics) pic = pic || (size_t) q.start < t.size();
                const bool abl_ok = pf.ablated == abl;
                if (share && abl_ok && k == t.size() && t.size() + 1 <= n && !pic) exact_prefix_hit = true;
                seen(k, t.size(), share && abl_ok && k == t.size() && t.size() + 1 <= n && !pic ? t.size() : 0, "prefix");
                static const std::vector<Pic> kNoPics;
                note_prefix_lcp(k, "prefix", abl_ok, kNoPics);
            }
            rc.ms = now_ms() - rc_t0;
        }
        if (in_place && !slot_covers_more) {
            from = n_state;
            continued = true;
            rc_from = "state";
        }
        else {
            // CONVERSATION SLOTS: this prompt does not continue the conversation in the model - that one is set aside
            // first (another one takes the model, and its state is lost otherwise), then the kept conversation this
            // prompt does continue is taken back - if it goes further back than the checkpoints the state itself holds
            if (slot_max > 0 && !state_is_prefix) slot_put("");   // (a shared start is nobody's conversation)
            beat();
            const int64_t limit = (int64_t) std::min(c, r.ids.size() - 1);
            const int64_t rs = m.restorable(limit);
            if (abl_flip) m.set_ablate(abl);   // match incoming ablation identity for slot_load / prefix_take
            bool whole = false;
            // (a kept shared start, when it covers more than the state itself can go back to; a kept conversation
            //  only when it covers more than either)
            const int pi = r.cold ? -1 : prefix_find(r.ids, pics, rs > 0 ? (size_t) rs : 0, abl);
            const size_t plen = pi >= 0 ? prefixes[(size_t) pi].tokens.size() : 0;
            const size_t back =
                r.cold ? 0 : slot_take(r.ids, pics, std::max(rs > 0 ? (size_t) rs : 0, plen), abl, whole);
            beat();
            if (back > 0) {
                from = back;
                continued = whole;
                rc_from = "slot";
            } else if (pi >= 0 && prefix_take(pi)) {
                from = plen;
                held.clear();
                rc_from = "prefix";
            } else if (!r.cold && rs >= 0 && m.restore(limit)) {
                from = (size_t) m.pos();
                rc_from = from > 0 ? "restore" : "none";
            } else m.reset();
        }
        if (reuse_check_on()) {   // (DS4_REUSE_CHECK: counts only)
            char rcb[320];
            std::snprintf(rcb, sizeof rcb, "reuse-check rid=%lld prompt=%zu reused=%zu from=%s best_match=%zu "
                                           "first_diff=%zu cand_len=%zu cand=%s cands=%zu scan_ms=%.2f",
                          r.rid, r.ids.size(), from, rc_from, rc.best_match, rc.first_diff, rc.cand_len, rc.cand,
                          rc.cands, rc.ms);
            std::fprintf(stderr, "ds4 %s\n", rcb);
            std::printf("NOTE %s\n", rcb);
            std::fflush(stdout);
        }
        if (abl_flip && from == 0 && m.pos() != 0) m.reset();
        m.set_ablate(abl);
        if (from == 0) held.clear();   // (a slot that came back set held itself: its pictures' marks, not only start
                                       //  and hash, so the spans already in the KV are not encoded again)
        std::string err;
        bool ok = true;
        // the pictures whose spans the prompt reads (the rest the state holds): encoded (or the cache's), checked
        if (!pics.empty()) {
            std::vector<maya::ds4::Image> imgs;
            const double te = now_ms();
            int encoded = 0;
            m.vision_hold();   // (one borrowing of the tower's room for all of them, given back before the prompt)
            for (Pic& q : pics) {
                for (const Pic& x : held)
                    if (x.start == q.start && x.hash == q.hash) q.len = x.len;
                if (q.len > 0 && (size_t) q.start + q.len <= from) continue;
                std::shared_ptr<const std::vector<uint16_t>> rows = spans.get(m, q, err);
                if (!rows) {
                    ok = false;
                    break;
                }
                ++encoded;
                beat();
                q.len = rows->size() / (size_t) m.dim();
                bool fits = (size_t) q.start + q.len <= r.ids.size() - 1;
                for (size_t i = 0; fits && i < q.len; ++i) fits = r.ids[(size_t) q.start + i] == img_tok;
                if (!fits) {
                    err = "a picture's span (" + std::to_string(q.len) + " tokens at " + std::to_string(q.start) +
                          ") is not a run of image tokens in the prompt";
                    ok = false;
                    break;
                }
                imgs.push_back({q.start, rows});
            }
            if (!m.vision_release() && ok) {
                ok = false;
                err = "vision: the expert slots lent for the pictures were not read back as they were";
            }
            if (ok) {
                m.set_images(std::move(imgs));
                std::fprintf(stderr, "maya ds4 serve: %zu pictures, %d read (%.0f ms)\n", pics.size(), encoded,
                             now_ms() - te);
            }
            for (Pic& q : pics) q.rgb = {};   // (only the start, hash and span stay)
        }
        if (!ok) {
            std::fprintf(stderr, "ds4: %s\n", err.c_str());
            std::printf("ERR%s %s\n", tag.c_str(), err.c_str());
            end_note();
            std::printf("DONE%s 0 %zu 0.0 0.0 cancel 0 0 0 0 0\n", tag.c_str(), r.ids.size());
            std::fflush(stdout);
            m.set_images({});
            if (!m.broken()) m.reset();
            held.clear();
            return false;
        }
        // a STOP while the prompt is read ends it there (the engine's run of chunks at a layer or chunk, windows between
        // feeds, --parallel's between pieces) and goes back to the state before this prompt - kept here first, in
        // checkpoint 1, which the prompt's own end overwrites as before - so the next request still shares the
        // conversation up to it
        if (from > 0 && from < r.ids.size()) m.checkpoint(1);
        P.from = from;
        P.done = from;
        P.next_pp = from + 64;
        P.continued = continued;
        // the read's first PP line, before a token of it is read: what the state already held (`from`) of the prompt's
        // `total` - a client knows at once how much there is to read, not only after the first chunk (#1273).  None
        // when nothing is left to read (the PP line at its end says it)
        if (from < r.ids.size()) {
            std::printf("PP%s %zu %zu 0.0 0.0 %zu\n", tag.c_str(), from, r.ids.size(), from);
            std::fflush(stdout);
        }
        // the restore points the request asks for (marks= / shared=; ds4_marks.hpp picks the ones this read reaches):
        // the read stops at each and keeps the state there.  The stretch up to each is read as runs of its own (a
        // piece ends at a point, and tells the model only of the prompt up to the next one: Model::feed's `after`),
        // so a long stretch's skip (MAYA_DS4_PROMPT_SKIP) runs every layer on its own last ~2,700 rows - the state kept at the point is the
        // one a whole read leaves (the later layers' window rings included), at the cost of up to that many rows
        // through the layers the skip leaves out (V4.1: 20-39) that one run would have skipped - as many as lie
        // between the point and the prompt's end, when that is less
        std::vector<maya::ds4::MarkAt>& cuts = P.cuts;
        cuts.clear();
        P.tail_at = -1;
        P.ms_main = P.ms_tail = 0.0;
        P.tail_batched = false;
        // the tail point (tail=): only where the read reaches it, and - once two reads measured it - where its run
        // costs no more than reading its tokens again (TailCost: most experts outside VRAM make it a whole pass)
        std::vector<int64_t> asked = r.marks;
        if (r.tail > (long long) from && r.tail < (long long) r.ids.size() - 1 && m.marks_cap() > 0) {
            const bool was = tail_cost.costly();
            if (!tail_auto || tail_cost.keep()) asked.push_back(r.tail);
            static bool said_off = false;
            if (tail_auto && was && !said_off) {
                std::fprintf(stderr, "maya ds4 serve: the tail restore point is left out on this PC: its read stop cost "
                                     "%.1fx a long read's time a token (more than reading its tokens again: the last "
                                     "tail run %zu tokens in %.0f ms, the long read %.2f ms a token); one in 32 still "
                                     "keeps it, to measure again (MAYA_DS4_RESTORE_TAIL_AUTO=0 keeps it always)\n",
                             tail_cost.ratio, tail_cost.last_tail_tokens, tail_cost.last_tail_ms,
                             tail_cost.last_main_ms_token);
                said_off = true;
            }
        }
        if ((!asked.empty() || r.shared >= 0) && m.marks_cap() > 0) {
            std::vector<std::pair<int64_t, int64_t>> spans;
            for (const Pic& q : pics) spans.push_back({q.start, (int64_t) q.len});
            cuts = maya::ds4::mark_plan(asked, r.shared, (int64_t) from, (int64_t) r.ids.size(), m.marks_cap(), 16, spans);
            for (const maya::ds4::MarkAt& c : cuts)
                if (c.pos == (int64_t) r.tail && c.pos > (int64_t) from) P.tail_at = c.pos;   // (the plan kept it there)
            static bool said = false;
            if (!said)
                std::fprintf(stderr, "maya ds4 serve: restore points a request asks for: up to %d a conversation, "
                                     "%.1f MB of RAM each (MAYA_DS4_RESTORE_POINTS)\n",
                             m.marks_cap(), (double) m.check_bytes() / 1e6);
            said = true;
        }
        if (scan_prefix && from == 0 && !exact_prefix_hit && best_prefix_lcp >= prefix_min &&
            best_prefix_lcp + 1 <= r.ids.size() && m.marks_cap() > 0) {
            bool already = false;
            for (const Prefix& pf : prefixes)
                if (pf.ablated == abl && pf.tokens.size() == best_prefix_lcp &&
                    std::equal(pf.tokens.begin(), pf.tokens.end(), r.ids.begin())) {
                    already = true;
                    break;
                }
            if (!already) {
                if (!cuts.empty() && cuts[0].pos == (int64_t) best_prefix_lcp) {
                    cuts[0].shared = true;
                } else if (cuts.empty() || best_prefix_lcp < (size_t) cuts[0].pos) {
                    cuts.insert(cuts.begin(), maya::ds4::MarkAt{(int64_t) best_prefix_lcp, true});
                    if ((int) cuts.size() > m.marks_cap()) {
                        size_t drop_i = cuts.size();
                        for (size_t i = cuts.size(); i-- > 1;)
                            if (!cuts[i].shared) {
                                drop_i = i;
                                break;
                            }
                        if (drop_i == cuts.size()) drop_i = cuts.size() - 1;
                        if (cuts[drop_i].pos == P.tail_at) P.tail_at = -1;
                        cuts.erase(cuts.begin() + (long) drop_i);
                    }
                    std::fprintf(stderr, "ds4: marking %zu-token shared prefix cut (matched %s)\n",
                                 best_prefix_lcp, best_prefix_src);
                }
            }
        }
        P.next_cut = 0;
        if (!cuts.empty() && cuts[0].pos == (int64_t) from) m.mark(cuts[P.next_cut++].shared);   // (the state as it is)
        return true;
    };
    // the prompt's next `piece` tokens (or the rest) in windows (PP <read> <total> <ms> <tok/s> <reuse> every 64
    // tokens), its last with a checkpoint before its last token and one after it: the next turn re-renders this one,
    // and shares its start up to one of them
    const auto prompt_piece = [&](Req& r, const std::string& tag, const std::function<bool()>& stop_now, Prompt& P,
                                  size_t piece) -> bool {
        const size_t total = r.ids.size();
        const size_t from = P.from;
        const double t0 = P.t0;
        const size_t start = P.done;
        int64_t beat_at = -1;   // (the run's progress at the last beat)
        int64_t reached = (int64_t) start;   // (the last token read: a cancel's run may stop before P.done + n)
        // (a run of chunks: each one through every layer)
        const std::function<void(int64_t)> progress = [&](int64_t d) {
            reached = std::max(reached, (int64_t) P.done + d);
            // (a beat only when it moved: the run calls this every 50 ms with what is done so far - a wedged chunk run
            //  repeats its last value for hours, #539, and must not look alive to the watchdog)
            if (d + (int64_t) P.done != beat_at) {
                beat_at = d + (int64_t) P.done;
                beat();
            }
            const double ms = now_ms() - t0;
            std::printf("PP%s %zu %zu %.1f %.1f %zu\n", tag.c_str(), P.done + (size_t) d, total, ms,
                        ms > 0 ? 1000.0 * (double) (P.done + (size_t) d - from) / ms : 0.0, from);
            std::fflush(stdout);
        };
        m.set_progress(progress);
        // (MAYA_DS4_LAST_WINDOW / DS4_LAST_WINDOW: run the prompt's final token in its own 1-token window after
        //  checkpoint 1 so cold prefills and warm prefix-reused runs evaluate token P-1 on the exact same decode path;
        //  auto-enabled under --repeatable or MAYA_DS4_LANE_PARITY=1 unless explicitly set to 0)
        const bool last_window =
            maya::ds4::last_window_enabled(ds4_env("DS4_LAST_WINDOW"), repeatable, ds4_env("DS4_LANE_PARITY"));
        static const bool batch_marked_tail = [] {
            const char* v = ds4_env("DS4_BATCH_MARKED_TAIL");
            return v != nullptr && std::strcmp(v, "1") == 0;
        }();
        m.set_cancel(stop_now);
        std::string err;
        bool ok = true, stopped = false;
        while (ok && P.done < total) {
            if (stop_now()) {
                stopped = true;
                break;
            }
            if (P.done - start >= piece) break;
            // (a restore point: the read stops there, and a piece tells the model of the prompt only up to it - the
            //  state kept at the point is the one a whole read up to it leaves)
            const size_t upto = P.next_cut < P.cuts.size() ? (size_t) P.cuts[P.next_cut].pos : total;
            size_t n = std::min<size_t>({(size_t) m.feed_unit(), upto - P.done, piece - (P.done - start)});
            // (the rest of the prompt in one read that keeps the restore points left on the way, where that costs
            //  at most a chunk's rows more than stopping at each - a run of chunks has a fixed cost of its own, the
            //  CPU lane's experts streamed for it: a point near the prompt's tail read alone cost as much as the rest)
            std::vector<std::pair<int64_t, bool>> inner;
            const size_t rest = total - P.done;
            // (not past a shared start a read from token 0 reaches first: the read stops there, and its state is kept
            //  apart for new conversations - prefix_keep keeps the state the model holds then)
            const bool start_kept = prefix_max > 0 && P.from == 0 && P.next_cut == 0 && P.next_cut < P.cuts.size() &&
                                    P.cuts[0].shared && (size_t) P.cuts[0].pos >= prefix_min;
            if (P.next_cut < P.cuts.size() && !start_kept && rest <= (size_t) m.feed_unit() &&
                rest <= piece - (P.done - start)) {
                const size_t span = last_window ? (rest > 1 ? rest - 1 : 0) : rest;
                if (span >= 2 && P.cuts.back().pos < (int64_t) (P.done + span - 1)) {
                    std::vector<int64_t> rel;
                    for (size_t j = P.next_cut; j < P.cuts.size(); ++j) rel.push_back(P.cuts[j].pos - (int64_t) P.done);
                    if (m.marks_inside((int) span, rel))
                        for (size_t j = P.next_cut; j < P.cuts.size(); ++j)
                            inner.push_back({P.cuts[j].pos, P.cuts[j].shared});
                }
            }
            if (!inner.empty()) {
                n = rest;
            } else if (batch_marked_tail && !last_window && P.from == 0 && P.pics.empty() &&
                       P.tail_at > (int64_t) P.done && P.next_cut + 1 == P.cuts.size() &&
                       P.cuts[P.next_cut].pos == P.tail_at && !P.cuts[P.next_cut].shared) {
                const size_t piece_rows = piece - (P.done - start);
                const size_t before_mark = upto - P.done;
                if (maya::ds4::batch_tail_in_piece(before_mark, piece_rows, rest, (size_t) m.feed_unit(),
                                                    (size_t) m.prompt_chunk()) &&
                    m.marks_inside((int) piece_rows, {(int64_t) before_mark})) {
                    inner.emplace_back(P.tail_at, false);
                    n = piece_rows;
                }
            }
            // (the prompt's end: the last token in the same run, the checkpoint before it kept on the way)
            const bool fin = P.done + n == total;
            size_t took = n;   // (fewer: a yield - the model ended the run early, the rest a later piece's)
            const double f0 = P.tail_at >= 0 ? now_ms() : 0.0;   // (TailCost: the run's wall time)
            if (!inner.empty()) {
                if (fin && last_window) {
                    ok = m.feed_marks(r.ids.data() + P.done, (int) n - 1, 0, -1, inner, err);
                    if (ok && (size_t) m.fed() < n - 1) took = (size_t) m.fed();
                    else if (ok) {
                        m.checkpoint(1);
                        ok = m.feed(r.ids.data() + P.done + n - 1, 1, 1, err);
                    }
                } else {
                    ok = m.feed_marks(r.ids.data() + P.done, (int) n, fin ? 1 : 0, fin ? 1 : -1, inner, err);
                    if (ok) {
                        took = (size_t) m.fed();
                        if (!fin && inner.front().first < (int64_t) (P.done + took)) P.tail_batched = true;
                    }
                }
                // (the points the read went past: kept by it)
                while (ok && P.next_cut < P.cuts.size() && (size_t) P.cuts[P.next_cut].pos < P.done + took) ++P.next_cut;
            } else if (fin && last_window) {
                ok = (n < 2 || m.feed(r.ids.data() + P.done, (int) n - 1, 0, err));
                if (ok && n >= 2 && (size_t) m.fed() < n - 1) took = (size_t) m.fed();
                else {
                    if (ok) m.checkpoint(1);
                    ok = ok && m.feed(r.ids.data() + P.done + n - 1, 1, 1, err);
                }
            } else {
                ok = fin ? m.feed_mark(r.ids.data() + P.done, (int) n, 1, 1, err)
                         : m.feed(r.ids.data() + P.done, (int) n, 0, err, (int) (upto - P.done - n));
                if (ok) took = (size_t) m.fed();
            }
            if (ok && P.tail_at >= 0 && !P.tail_batched) {
                const bool after = P.done >= (size_t) P.tail_at;
                (after ? P.ms_tail : P.ms_main) += now_ms() - f0;
                if (after && P.done + took == total && tail_auto) {   // (the read's end: its cost measured)
                    const bool was = tail_cost.costly(), known = tail_cost.measured();
                    if (tail_cost.add(P.ms_main, (size_t) P.tail_at - from, P.ms_tail, total - (size_t) P.tail_at) &&
                        ((was && !tail_cost.costly()) || (!known && tail_cost.measured() && !tail_cost.costly())))
                        std::fprintf(stderr, "maya ds4 serve: the tail restore point is kept%s: its read stop costs %.1fx "
                                             "a long read's time a token (2x or less: no more than reading its tokens "
                                             "again; the last tail run %zu tokens in %.0f ms, the long read %.2f ms a "
                                             "token)\n", was ? " again" : "", tail_cost.ratio, tail_cost.last_tail_tokens,
                                     tail_cost.last_tail_ms, tail_cost.last_main_ms_token);
                }
            }
            // (a run that a Stop ended mid way read no more than its progress reported: P.done is not moved by it, so a
            //  log or a check of what the read reached stays true)
            if (ok) {
                P.done += took;
                reached = (int64_t) P.done;
            } else {
                reached = std::max(reached, (int64_t) P.done);
            }
            beat();
            if (ok && P.next_cut < P.cuts.size() && P.done == (size_t) P.cuts[P.next_cut].pos) {
                const bool sh = P.cuts[P.next_cut].shared;
                m.mark(sh);
                // (a shared start read from token 0 with no stop before it: the state a cold read keeps there - kept
                //  apart for new conversations, #607)
                bool pic = false;
                for (const Pic& q : P.pics) pic = pic || (size_t) q.start < P.done;
                if (sh && P.from == 0 && P.next_cut == 0 && !pic) prefix_keep();
                ++P.next_cut;
            }
            if (ok && (P.done >= P.next_pp || P.done == total)) {
                const double ms = now_ms() - t0;
                std::printf("PP%s %zu %zu %.1f %.1f %zu\n", tag.c_str(), P.done, total, ms,
                            ms > 0 ? 1000.0 * (double) (P.done - from) / ms : 0.0, from);
                std::fflush(stdout);
                P.next_pp = P.done + 64;
            }
            if (took < n) break;
        }
        m.set_cancel(nullptr);
        m.set_progress(nullptr);
        if (stopped || (!ok && m.cancelled())) {
            m.set_images({});
            // STOP_KEEP (MAYA_DS4_STOP_KEEP, off unless set): a read stopped part way keeps what it read - to its
            // last passed restore point, none: the conversation as before.  The client's own retry of the prompt
            // (or a request sharing its start) then continues from there, not from the conversation's start: a
            // read longer than the client's patience still finishes over its retries.  The kept part is held until
            // another prompt takes the conversation (a picture the kept part read is encoded again: `held` keeps
            // the conversation's own only).
            static const bool stop_keep_read = [] {
                const char* v = ds4_env("DS4_STOP_KEEP");   // (ds4_env tries MAYA_DS4_STOP_KEEP first, then this name)
                // (an empty value is "not set", not "on": MAYA_DS4_STOP_KEEP=  on a command line or an exported
                //  empty var would otherwise turn the switch on)
                return v != nullptr && *v != '\0' && std::strcmp(v, "0") != 0;
            }();
            int64_t back_at = (int64_t) from;
            if (stop_keep_read)
                for (size_t j = 0; j < P.next_cut; ++j)
                    if ((int64_t) P.cuts[j].pos > back_at && (int64_t) P.cuts[j].pos <= reached)
                        back_at = (int64_t) P.cuts[j].pos;
            const bool back = !m.broken() && back_at > 0 && m.restore(back_at) && (size_t) m.pos() == (size_t) back_at;
            if (!back) {
                if (!m.broken()) m.reset();
                held.clear();
            }
            if (back && back_at != (int64_t) from)
                std::fprintf(stderr, "maya ds4 serve: a read stopped after at least %lld of %zu tokens: %lld kept "
                                     "(STOP_KEEP)\n", (long long) reached, total, (long long) back_at);
            std::fprintf(stderr, "maya ds4 serve: stopped while reading the prompt of %zu tokens, after %.0f ms%s\n",
                         total, now_ms() - t0, back ? "; the conversation before it is kept" : "");
            end_note();
            // (the DONE's reused count is what the request began with, as before: the part this stopped read kept for
            //  a later request is in the log above, not counted as this request's cache hit)
            std::printf("DONE%s 0 %zu %.1f 0.0 cancel 0 0 %zu 0 0\n", tag.c_str(), total, now_ms() - t0,
                        back ? from : (size_t) 0);
            std::fflush(stdout);
            return false;
        }
        if (!ok) {
            m.set_images({});
            std::fprintf(stderr, "ds4: %s\n", err.c_str());
            std::printf("ERR%s %s\n", tag.c_str(), err.c_str());
            end_note();
            std::printf("DONE%s 0 %zu 0.0 0.0 cancel 0 0 0 0 0\n", tag.c_str(), total);
            std::fflush(stdout);
            if (!m.broken()) m.reset();
            held.clear();
            return false;
        }
        return true;
    };
    const auto prompt_end = [&](Prompt& P) {
        {   // one line a prompt: the tokens read, the time, and the free VRAM before and after (issues #648, #438)
            const std::string vt = maya::core::vram_mark_text(P.v0, maya::core::vram_mark(g_vram_gpus));
            if (!vt.empty())
                std::fprintf(stderr, "maya ds4 serve: prompt read: %zu tokens in %.1f s; %s\n",
                             P.done > P.from ? P.done - P.from : (size_t) 0, (now_ms() - P.t0) / 1000.0, vt.c_str());
        }
        m.set_images({});
        {   // the pictures the state holds: the prompt's, and those the state kept short of `from` (a turn that adds no
            // picture still holds the ones the history above it has)
            std::vector<Pic> nh;
            nh.reserve(held.size() + P.pics.size());
            for (const Pic& x : held)
                if (x.len > 0 && (size_t) x.start + x.len <= P.from && !pic_same(P.pics, x)) nh.push_back(x);
            for (const Pic& x : P.pics) nh.push_back(x);
            held = std::move(nh);
        }
        m.checkpoint(0);
        if (!P.continued) m.pin();   // (a new run of prompts: where it may be rendered again from)
    };
    const auto prompt_in = [&](Req& r, bool geni, const std::string& tag, const std::function<bool()>& stop_now,
                               Prompt& P) -> bool {
        if (!prompt_begin(r, geni, tag, P) || !prompt_piece(r, tag, stop_now, P, r.ids.size())) return false;
        prompt_end(P);
        return true;
    };
    const bool multi = m.seq_count() > 1;
    while (!multi) {   // one conversation: a request at a time
        end_if_broken();   // (the last request's DONE is out, on every path that ended it)
        g_busy.store(false);   // (waiting for a request: no watchdog)
        if (!in.next(line) || line == "QUIT") break;
        static const bool turn_trace = std::getenv("DS4_TURN_TRACE") != nullptr;   // (one line a request: this clock's times)
        const double tr_got = now_ms();
        double tr_first = 0;
        beat();
        g_busy.store(true);
        const bool geni = line.rfind("GENI ", 0) == 0;
        if (!geni && line.rfind("GEN ", 0) != 0) {
            std::printf("ERR unsupported command '%s' (GEN, GENI, STOP and QUIT)\n", line.substr(0, line.find(' ')).c_str());
            std::fflush(stdout);
            continue;
        }
        in.stop.store(false);
        Req r;
        if (!parse_gen(line, r, geni)) {
            std::printf("ERR expected: GEN <max_new> [keys] <id,id,...> or GENI <max_new> [keys] <file> <id,id,...>\n");
            std::fflush(stdout);
            continue;
        }
        const double tr_parsed = now_ms();
        m.begin_request();   // (DISK_SKIP_AUTO: between requests only)
        if (round_log().f != nullptr) round_log().tag = "r" + std::to_string(++log_req);   // (DS4_ROUND_LOG)
        // a request's own seed: its draws from the start of its stream, so the same seed gives the same answer (the
        // counter ran on across requests: a seed was not reproducible); without one the stream runs on as before
        if (r.seed != 0) counter = 0;
        Prompt P;
        if (!prompt_in(r, geni, "", [&in] { return in.stop.load(); }, P)) continue;
        const double t0 = P.t0;
        const maya::ds4::Stats s0 = P.s0;
        const size_t from = P.from;
        std::string err;
        const double t1 = now_ms();
        const maya::ds4::Stats sd = m.stats();   // (the decode's own counters: STAT lines, DONE's hit fields)
        long long produced = 0;
        const char* finish = "length";
        const long long limit = r.max_new > 0 ? r.max_new : m.max_context() - (long long) r.ids.size();
        long long d_off = 0, d_acc = 0;
        bool cool = false;
        if (dump_prefix != nullptr) {
            if (dump_f != nullptr) std::fclose(dump_f);
            dump_f = std::fopen((std::string(dump_prefix) + "." + std::to_string(++n_req) + ".f32").c_str(), "wb");
            dump_rows();
        }
        // this request's penalties (a repeat penalty of 0 or below, or a value that is not a number: neutral) for every
        // pick of its answer, the drafts' verify included
        m.set_penalties(r.pen_n < 0 ? INT_MAX : r.pen_n,
                        std::isfinite(r.pen_repeat) && r.pen_repeat > 0.0f ? r.pen_repeat : 1.0f,
                        std::isfinite(r.pen_freq) ? r.pen_freq : 0.0f, std::isfinite(r.pen_present) ? r.pen_present : 0.0f);
        m.set_logit_bias(r.bias);
        m.set_logprobs(r.logprobs);   // (logprobs=<k>: each token's row, kept as its token is: tok_lp, got_lp)
        int tok = m.sample(r.temperature, r.top_p, r.top_k, r.min_p, r.seed, counter++);
        std::vector<int> got;
        maya::ds4::LogprobRow tok_lp;
        std::vector<maya::ds4::LogprobRow> got_lp;
        if (r.logprobs >= 0) tok_lp = lp_take(m, 1).back();
        if (lk) lk->start(m.tokens());
        const long long lk_w0 = lk ? lk->shared->windows : 0, lk_o0 = lk ? lk->shared->offered : 0,
                        lk_a0 = lk ? lk->shared->accepted : 0, lk_t0 = lk ? lk->shared->trusted : 0;
        // STAT for the Monitor every 8 tokens and at the end, over this answer so far: the GLM engine's keys (speed, the
        // VRAM hit, promotions a token) and DeepSeek's own - experts a token on the CPU lane, MB a token the storage
        // read (Linux), the n-gram memory's (Engram) read time a token, the drafts' acceptance
        const maya::ds4::Stats s_dec = m.stats();
        const long long io_dec = io_read_bytes();
        auto stat_line = [&]() {
            std::printf("%s\n", stat_text(t1, s_dec, io_dec, produced, d_off, d_acc).c_str());
        };
        // (#363: the budget was the GLM engine's only - DeepSeek reasoned past it to max_tokens.  A round never runs
        //  past the budget, and the round at it is a plain step whose next token, not fed yet, becomes think_end)
        bool in_think = r.think_budget > 0 && r.think_end >= 0;
        for (;;) {
            if (in.stop.load()) {
                finish = "cancel";
                break;
            }
            if (tok < 0) {   // (a sample's CUDA error, printed by the sampler: no T -1 to the client)
                std::fprintf(stderr, "ds4: the sample failed\n");
                fault_why = "the sample failed after " + std::to_string(produced) + " tokens, at position " +
                            std::to_string(m.pos()) + " of a " + std::to_string(m.max_context()) + "-token context";
                finish = "cancel";
                break;
            }
            std::printf("T %d\n", tok);
            if (tr_first == 0) tr_first = now_ms();
            if (r.logprobs >= 0) lp_out(-1, tok, tok_lp);
            beat();
            ++produced;
            if (lk) lk->sfx.append(tok);
            if (in_think && tok == r.think_end) in_think = false;   // (closed: by the model, or by the budget)
            else if (in_think && r.soft_check(tok, produced)) r.soft_hit = true;   // (#746: closed like the budget)
            if (produced % 8 == 0) stat_line();
            std::fflush(stdout);
            bool end = false;
            for (int e : eos) end = end || tok == e;
            if (end) {
                finish = "stop";
                break;
            }
            if (produced >= limit || m.pos() >= m.max_context()) break;
            if (got.empty()) {   // the next round: the drafts (if any) and the token after them
                int room = (int) std::min<long long>(limit - produced, m.max_context() - m.pos());
                const bool close_think = in_think && (produced >= r.think_budget || r.soft_hit);
                if (close_think) room = 1;
                else if (in_think) room = (int) r.soft_room(std::min<long long>(room, r.think_budget - produced), produced);
                int off = 0, acc = 0;
                // a round whose drafts were all below the confidence floor: the next one does without the drafter
                // (a request's spec / dspark_conf keys over the engine's: the speed calibration measures both ways)
                const bool try_spec = (r.spec < 0 ? spec : r.spec != 0) && !cool;
                m.set_logprobs(r.logprobs, close_think ? r.think_end : -1);
                if (lk != nullptr) lk->trust_req = r.trust;
                bool mn = false;
                if (!round(m, tok, room, try_spec, r.conf >= 0 ? r.conf : conf_min, r.temperature, r.top_p, r.top_k,
                           r.min_p, r.seed, counter, got,
                           off, acc, err, r.cum, r.lookup == 0 ? nullptr : lk, dc, &mn)) {
                    std::fprintf(stderr, "ds4: %s\n", err.c_str());
                    fault_why = err + " - after " + std::to_string(produced) + " tokens, at position " +
                                std::to_string(m.pos()) + " of a " + std::to_string(m.max_context()) +
                                "-token context, a round of up to " + std::to_string(room) + " tokens" +
                                (try_spec ? " with drafts" : "");
                    std::fprintf(stderr, "ds4: the decode stopped: %s\n", fault_why.c_str());
                    finish = "cancel";
                    break;
                }
                d_off += off;
                d_acc += acc;
                cool = try_spec && off == 0 && (dc == nullptr || r.cum >= 0 || mn);
                if (close_think && !got.empty()) got.back() = r.think_end;   // (room 1: one token, not fed yet)
                std::reverse(got.begin(), got.end());
                if (r.logprobs >= 0) got_lp = lp_take(m, got.size());
                dump_rows();
            }
            tok = got.back();
            got.pop_back();
            if (!got_lp.empty()) {
                tok_lp = got_lp.back();
                got_lp.pop_back();
            }
        }
        m.set_logprobs(-1);
        if (dump_f != nullptr) std::fflush(dump_f);
        // (a stop within accepted drafts leaves the state past it: the next prompt shares less with it, and goes back to
        //  the checkpoint at this prompt's end)
        stat_line();
        const double t2 = now_ms();
        if (turn_trace)
            std::fprintf(stderr, "maya ds4 serve: trace got=%.1f parsed=%.1f read_start=%.1f read_end=%.1f first_t=%.1f end=%.1f\n",
                         tr_got, tr_parsed, t0, t1, tr_first, t2);
        const maya::ds4::Stats& se = m.stats();   // (hits / lookups: the decode's routed experts in VRAM / all)
        end_note();
        // (#590: the drafts by source, for the server's /metrics - DONE keeps their sum, DP splits them.  DSpark's
        //  kept/offered are the sums less the prompt lookup's, whose verified drafts are part of the same rounds;
        //  pos= is per draft position, kept/reached, over this request's verify windows)
        const long long lk_w = lk ? lk->shared->windows - lk_w0 : 0,
                        lk_o = lk ? lk->shared->offered - lk_o0 : 0,
                        lk_a = lk ? lk->shared->accepted - lk_a0 : 0;
        std::printf("DP kept=%lld offered=%lld ds_kept=%lld ds_offered=%lld lk_kept=%lld lk_offered=%lld "
                    "rounds=%lld%s\n",
                    d_acc, d_off, d_acc - lk_a, d_off - lk_o, lk_a, lk_o, lk_w, positions_kv(s_dec, se).c_str());
        std::printf("DONE %lld %zu %.1f %.1f %s %lld %lld %zu %lld %lld\n", produced, r.ids.size(), t1 - t0, t2 - t1,
                    finish, d_acc, d_off, from, (long long) ((se.experts - sd.experts) - (se.cpu_experts - sd.cpu_experts)),
                    (long long) (se.experts - sd.experts));
        std::fflush(stdout);
        const auto& s = m.stats();
        std::fprintf(stderr,
                     "maya ds4 serve: prompt %zu tokens = %zu reused + %zu read in %.0f ms (%.1f tok/s), %lld generated "
                     "in %.0f ms (%.2f tok/s); CPU lane %.1f%% of the experts\n",
                     r.ids.size(), from, r.ids.size() - from, t1 - t0,
                     t1 > t0 ? 1000.0 * (double) (r.ids.size() - from) / (t1 - t0) : 0.0, produced, t2 - t1,
                     t2 > t1 ? 1000.0 * (double) produced / (t2 - t1) : 0.0,
                     s.experts > s0.experts ? 100.0 * (double) (s.cpu_experts - s0.cpu_experts) / (double) (s.experts - s0.experts)
                                            : 0.0);
        if (s.store_hits + s.store_misses > s_dec.store_hits + s_dec.store_misses || s.engram_ms > s_dec.engram_ms) {
            const int64_t sh = s.store_hits - s_dec.store_hits, sm = s.store_misses - s_dec.store_misses;
            const int64_t sx = s.stream_experts - s_dec.stream_experts;
            const double sw = s.store_wait_ms - s_dec.store_wait_ms, em = s.engram_ms - s_dec.engram_ms;
            std::fprintf(stderr, "maya ds4 serve: store hit=%.1f%% (%lld/%lld) wait=%.1f ms (%.2f ms/tok) "
                                 "engram=%.1f ms (%.2f ms/tok) stream=%lld\n",
                         sh + sm > 0 ? 100.0 * (double) sh / (double) (sh + sm) : 0.0,
                         (long long) sh, (long long) (sh + sm), sw, produced > 0 ? sw / (double) produced : 0.0,
                         em, produced > 0 ? em / (double) produced : 0.0, (long long) sx);
        }
        if (d_off > 0) std::fprintf(stderr, "maya ds4 serve: drafts %lld of %lld kept (DSpark %lld of %lld); %s\n",
                                    d_acc, d_off, d_acc - lk_a, d_off - lk_o, per_position(s_dec, s).c_str());
        if (!m.pool_line().empty()) std::fprintf(stderr, "maya ds4 serve: %s\n", m.pool_line().c_str());
        // (DS4_DRAFT_VRAM, read as MAYA_DS4_DRAFT_VRAM or DS4_DRAFT_VRAM: the cap's misses - this request's decode,
        //  the drafter's picks)
        if (std::getenv("MAYA_DS4_DRAFT_VRAM") != nullptr || std::getenv("DS4_DRAFT_VRAM") != nullptr)
            std::fprintf(stderr, "maya ds4 serve: drafter experts: %lld picks, %lld of them on the CPU lane (this "
                                 "request's decode; DS4_DRAFT_VRAM)\n",
                         (long long) (s.draft_experts - s_dec.draft_experts),
                         (long long) (s.draft_cpu - s_dec.draft_cpu));
        if (s.hr_maps + s.hr_fails + s.hr_abandoned + s.hr_hits > 0 ||
            std::getenv("MAYA_DS4_HELPER_RECENT") != nullptr || std::getenv("DS4_HELPER_RECENT") != nullptr)
            std::fprintf(stderr, "maya ds4 serve: helper recent slots: %lld picks served, %lld mapped, %lld let go, "
                                 "%lld fills not done, %lld left unmapped (this request)\n",
                         (long long) (s.hr_hits - s_dec.hr_hits), (long long) (s.hr_maps - s_dec.hr_maps),
                         (long long) (s.hr_evicts - s_dec.hr_evicts), (long long) (s.hr_fails - s_dec.hr_fails),
                         (long long) (s.hr_abandoned - s_dec.hr_abandoned));
        if (lk && lk->shared->windows > lk_w0)
            std::fprintf(stderr, "maya ds4 serve: prompt lookup: %lld rounds (%lld without a draft), %lld of its %lld "
                         "drafts kept (in the above)\n", lk->shared->windows - lk_w0, lk->shared->trusted - lk_t0,
                         lk->shared->accepted - lk_a0, lk->shared->offered - lk_o0);
        if (dc != nullptr && d_off > 0)
            std::fprintf(stderr, "maya ds4 serve: draft cost (DS4_DRAFT_COST), ms a round by its rows: %s\n", dc->text().c_str());
        prof_line(s_dec, s);   // DS4_PROF: this request's decode (the CLI's line, a request at a time)
        m.save_profile();
    }
    // ---- SEVERAL CONVERSATIONS AT ONCE (--parallel <n>: READY ... multi=<n>).  GEN lines carry rid=<id>, and every
    // line a request causes carries it after its keyword (T <rid> <id>, PP <rid> ..., DONE <rid> ..., ERR <rid> ...);
    // STOP <rid> ends that request, a bare STOP every one.  Each request runs in one of the n conversations the model
    // holds (Model::seq_bind): the idle one whose state its prompt reuses the most, else an empty one, else the least
    // recently used (whose conversation is set aside first with MAYA_DS4_SLOT_KEEP, as one conversation's is).  The
    // prompts being read take turns, a piece each (a chunk per pipeline stage: the split's stages all busy), and every
    // running request writes a token between two pieces - so a long prompt no longer holds every answer, and a short
    // question no longer waits for a long prompt read before it: a prompt whole in one piece goes ahead of the longer
    // reads (MAYA_DS4_READ_ORDER=arrival: each prompt whole as it comes, the others waiting).  A prompt read alone goes
    // in one run until a line comes (Model::set_yield: the run ends at a chunk every stage reaches), and a piece tells
    // the model how much of its prompt follows (the long prompt's skip counts from the prompt's end).  A prompt with pictures is
    // read whole (the tower borrows its room and gives it back before the prompt, with every other request between
    // two of its tokens).  A request alone decodes in its rounds as with one conversation (DSpark's drafts, the prompt
    // lookup); two or more in rounds together - each one's DSpark drafts (its share of a window), every one's token
    // and drafts through the model at once (Model::step_multi_spec, verify_multi), or with no drafts a token of each
    // (Model::step_multi).  With several running, each writes all of its round's tokens at once, so every one needs
    // the model in the same step again.
    // The loop runs on events (ds4_evt.hpp, rig's evt): the reader's lines, and the turns - a round of tokens or a
    // prompt's piece - each queueing the next as it ends; a line outranks a turn, and with nothing running it waits.
    if (multi) {
        struct Act {
            Req r;
            Prompt P;
            int seq = 0;
            double t1 = 0;
            maya::ds4::Stats sd;
            long long produced = 0, limit = 0, d_off = 0, d_acc = 0;
            long long lk_off = 0, lk_acc = 0, lk_win = 0;   // (the prompt lookup's own rounds/drafts, #590's split)
            int64_t exp_tot = 0, exp_cpu = 0;               // (this request's own decode steps, excluding concurrent prefills)
            int64_t store_hits = 0, store_misses = 0, stream_exp = 0;
            double store_wait_ms = 0.0, engram_ms = 0.0;
            int64_t solo_steps = 0, batch_steps = 0;
            const char* finish = "length";
            bool cool = false, in_think = false, done = false;
            bool reading = false;   // its prompt is being read, a piece a turn
            bool ablated = false;   // its state is read with the ablation projection on (prompt_begin's abl)
            std::vector<maya::ds4::PicKey> pics;   // its pictures as admission compares them (prompt_begin's)
            bool ended = false;     // it ended while its prompt was read (its DONE written)
            bool inflight = false;  // its token is in a pipelined step in flight (MAYA_DS4_PIPE)
            bool held = false;      // its token written, its step taken at the next round (the two groups evened)
            unsigned long long counter = 0;   // (its own: its picks the same alone or beside others)
            int tok = -1;                     // written next, not fed yet
            std::vector<int> got;             // a round's tokens still to write, the last first
            maya::ds4::LogprobRow tok_lp;   // (logprobs=<k>: tok's row, and got's rows as got)
            std::vector<maya::ds4::LogprobRow> got_lp;
        };
        const int nseq = m.seq_count();
        std::vector<long long> seq_rid((size_t) nseq, -1);   // the request in each conversation (-1: idle)
        std::vector<uint64_t> seq_used((size_t) nseq, 0);    // (the least recently used goes first)
        std::vector<std::vector<Pic>> held_of((size_t) nseq);   // the pictures each one holds (`held`: the bound one's)
        uint64_t use_clock = 0;
        std::vector<std::unique_ptr<Act>> acts;
        std::deque<std::string> waiting;   // GEN lines no conversation is free for yet
        // SERIALIZATION (MAYA_DS4_SERIAL_MIN, unset: off): GEN lines held for a request already reading a prompt
        // this one shares that much of - both reading the same start halves each, and this one then continues the
        // state that one leaves.  Kept apart from `waiting`: a held line never blocks one waiting for a place only.
        std::deque<std::string> serial_waiting;
        std::unordered_set<long long> serial_logged;   // (the held requests already logged: each line once a hold)
        bool serial_wake = false;   // a reading request stopped reading: the held lines tried again at the next settle
        // a GEN line's rid (GEN <max_new> [key=value ...] rid=<id> ...): the '=' is compared apart so the literal is
        // not taken for a protocol line's key by tools/qwen4/parity_inventory.py
        const auto line_rid = [](const std::string& g) -> long long {
            const size_t p = g.find(" rid");
            return p != std::string::npos && g[p + 4] == '=' ? std::atoll(g.c_str() + p + 5) : -1;
        };
        const auto held_stopped = [&] {   // (a held line whose STOP came: the read runs end early to act on it)
            for (const std::string& g : serial_waiting)
                if (in.stopped(line_rid(g))) return true;
            return false;
        };
        std::deque<Act*> read_line;        // the prompts being read, in turn: a piece each, then to the back
        // the long prompts waiting whole for a place in that turn (READ_SLOTS below): a burst of them round-robins
        // a piece each, which makes every one's first token wait them all - the oldest READ_SLOTS read instead, one
        // at a time, and each one of them is through before the next begins (a piece a turn still, beside the answers)
        std::deque<Act*> read_bench;
        // serve's maya_names.env_in keeps the MAYA_ alias of a config's MAYA_ setting. Accept that alias here too;
        // reading MAYA_ alone silently restored piece reads for a config that asked for arrival order.
        const auto read_env = [](const char* name) {
            if (const char* v = std::getenv(name)) return v;
            return ds4_env(name + 5);   // (these names all start MAYA_; ds4_env tries MAYA_, then the bare name)
        };
        const bool read_pieces = [&] {
            const char* v = read_env("MAYA_DS4_READ_ORDER");
            return v == nullptr || std::string(v) != "arrival";
        }();
        // MAYA_DS4_READ_PIECE=<chunks>: a piece is that many chunks a pipeline stage (1); MAYA_DS4_READ_ROUNDS=<n>: the
        // running answers write n tokens each (n rounds) between two pieces (1); MAYA_DS4_READ_SHARE=<percent>: instead,
        // they write for that share of the time, their rounds' against the last piece's (a round at least; 0: off)
        constexpr int kReadPieceChunks = 1, kReadRounds = 1, kReadShareMax = 90;
        const auto env_count = [&](const char* name, int dflt) {
            const char* v = read_env(name);
            const int x = v != nullptr ? std::atoi(v) : 0;
            return x > 0 ? x : dflt;
        };
        const size_t read_piece = m.prompt_chunk() > 0 ? (size_t) m.prompt_chunk() * (size_t) m.pipeline_stages() *
                                                             (size_t) env_count("MAYA_DS4_READ_PIECE", kReadPieceChunks)
                                                       : (size_t) m.feed_unit();
        const int read_rounds = env_count("MAYA_DS4_READ_ROUNDS", kReadRounds);
        const double read_share = std::min(env_count("MAYA_DS4_READ_SHARE", 0), kReadShareMax) / 100.0;
        // MAYA_DS4_SERIAL_MIN=<tokens> (unset: off; 0: off too): a request sharing this many tokens (and half its
        // own prompt) with one being read waits for that one's end instead of reading the same start beside it.
        // (env_count would turn a 0 into the default - read it directly: 0 is the off switch)
        const int serial_min = [&] {
            const char* v = read_env("MAYA_DS4_SERIAL_MIN");
            if (v == nullptr || *v == '\0') return 0;
            char* end = nullptr;
            const long long n = std::strtoll(v, &end, 10);   // (bare atoi took "30a" as 30 and "abc" as 0, silently)
            if (end == v || *end != '\0' || n < 0) {
                std::fprintf(stderr, "MAYA_DS4_SERIAL_MIN: a whole non-negative token count is needed, not \"%s\" (serialisation off)\n", v);
                return 0;
            }
            return n > (1 << 30) ? (1 << 30) : (int) n;
        }();
        // MAYA_DS4_READ_SLOTS=<n>: how many of the prompts being read take turns a piece at a time when several long
        // ones came at once (a burst of users each pouring a document in).  The pieces' round robin is fair, but fair
        // over many long prompts is every one's first token behind them all: 8 x 128K read a piece each finish
        // together at the whole read's end, none earlier.  <n> at most that many of them - the oldest, their
        // conversations
        // held - share the turn; the rest wait whole in the order they came until one of them is read to its end,
        // stopped or ended.  With 1 the oldest reads alone (no other prompt in the turn, no answer running: the rest
        // of its prompt in one run, the pipeline full throughout, as a lone request's read); a prompt that fits one
        // piece is never made to wait - it goes ahead of the longer reads as before.  0, the default: every reading
        // prompt a piece a cycle, as before.  MAYA_DS4_READ_PROF=1 prints a line a piece (the read's request, how
        // much of it is read, the piece's ms, the turn's shape).
        int read_slots = 0;
        if (const char* v = read_env("MAYA_DS4_READ_SLOTS")) read_slots = std::max(0, std::atoi(v));
        const bool read_prof = read_env("MAYA_DS4_READ_PROF") != nullptr;
        // the reader's lines posted and taken: one waiting, a prompt read alone yields to it
        std::atomic<long long> lines_posted{0};
        long long lines_taken = 0;
        static const bool par_lookup_on = [] {
            const char* e = ds4_env("DS4_PARALLEL_LOOKUP");
            return e == nullptr || e[0] == '\0' || std::atoi(e) != 0;
        }();
        std::vector<std::unique_ptr<Lookup>> slot_lks((size_t) nseq);   // one suffix history per --parallel slot (shared policy)
        std::vector<long long> slot_lk_owner((size_t) nseq, -1);
        const auto get_slot_lk = [&](Act& a) -> Lookup* {
            if (a.r.lookup == 0 || lk == nullptr || (!par_lookup_on && acts.size() > 1)) return nullptr;
            auto& p = slot_lks[(size_t) a.seq];
            if (!p) p = std::make_unique<Lookup>(lk->min_match, m.verify_max(), (size_t) m.max_context() + 4096,
                                                 lk->shared);
            if (slot_lk_owner[(size_t) a.seq] != a.r.rid) {
                p->start(m.seq_tokens(a.seq));
                p->sfx.append(a.tok);
                slot_lk_owner[(size_t) a.seq] = a.r.rid;
            }
            p->trust_req = a.r.trust;
            return p.get();
        };
        const auto add_step_stats = [](Act& a, const maya::ds4::Stats& s0, const maya::ds4::Stats& s1, bool batched) {
            a.exp_tot += s1.experts - s0.experts;
            a.exp_cpu += s1.cpu_experts - s0.cpu_experts;
            a.store_hits += s1.store_hits - s0.store_hits;
            a.store_misses += s1.store_misses - s0.store_misses;
            a.stream_exp += s1.stream_experts - s0.stream_experts;
            a.store_wait_ms += s1.store_wait_ms - s0.store_wait_ms;
            a.engram_ms += s1.engram_ms - s0.engram_ms;
            if (batched) ++a.batch_steps;
            else ++a.solo_steps;
        };
        // the Monitor's counters: over everything written since the engine was last idle
        double busy_t1 = 0;
        long long busy_n = 0, busy_io = -1;
        maya::ds4::Stats busy_s;
        // the turns' totals since the start (#1352), by how many answers shared them: a round's tokens and time by
        // the answers in it as it starts (dec_*_<n>), a piece of a prompt's tokens and time by the answers running
        // beside it (pp_*_<n>, 0: no answer running).  On every STAT line; the idle one has every turn
        std::vector<long long> dec_tok((size_t) nseq + 1, 0), pp_tok((size_t) nseq + 1, 0);
        std::vector<double> dec_ms((size_t) nseq + 1, 0.0), pp_ms((size_t) nseq + 1, 0.0);
        const auto answering_n = [&] {
            return (size_t) std::count_if(acts.begin(), acts.end(),
                                          [](const std::unique_ptr<Act>& x) { return !x->reading; });
        };
        const auto turns_text = [&] {
            std::string out;
            char b[96];
            for (int n = 1; n <= nseq; ++n) {
                std::snprintf(b, sizeof b, " dec_tok_%d=%lld dec_ms_%d=%.1f", n, dec_tok[(size_t) n], n,
                              dec_ms[(size_t) n]);
                out += b;
            }
            for (int n = 0; n < nseq; ++n) {
                std::snprintf(b, sizeof b, " pp_tok_%d=%lld pp_ms_%d=%.1f", n, pp_tok[(size_t) n], n, pp_ms[(size_t) n]);
                out += b;
            }
            return out;
        };
        std::string err;
        std::fprintf(stderr, "maya ds4 serve: %d conversations at once (--parallel): GEN needs rid=<id>; STOP <rid>\n",
                     nseq);
        if (read_slots > 0)
            std::fprintf(stderr, "maya ds4 serve: at most %d of the prompts being read take turns a piece at a time "
                                 "(MAYA_DS4_READ_SLOTS); the older rest wait whole, in the order they came\n",
                         read_slots);
        std::function<void()> pipe_drain_fn;   // (set below: the pipelined steps in flight, done before the model is used)
        const auto bind = [&](int s) {
            if (pipe_drain_fn) pipe_drain_fn();
            const int b = m.seq_bound();
            if (s == b) return;
            held_of[(size_t) b] = std::move(held);
            m.seq_bind(s);
            held = std::move(held_of[(size_t) s]);
            held_of[(size_t) s].clear();
        };
        const auto penalties = [&](const Req& r) {   // (and its logit_bias: the request's picks, set before each)
            m.set_penalties(r.pen_n < 0 ? INT_MAX : r.pen_n,
                            std::isfinite(r.pen_repeat) && r.pen_repeat > 0.0f ? r.pen_repeat : 1.0f,
                            std::isfinite(r.pen_freq) ? r.pen_freq : 0.0f,
                            std::isfinite(r.pen_present) ? r.pen_present : 0.0f);
            m.set_logit_bias(r.bias);
        };
        // a request's next token: the thinking budget closes its reasoning (as one conversation's round at the budget)
        const auto close_think = [](const Act& a) {
            return a.in_think && (a.produced >= a.r.think_budget || a.r.soft_hit);
        };
        // the next of a round's tokens to write (and its row: logprobs=<k>)
        const auto next_tok = [](Act& a) {
            a.tok = a.got.back();
            a.got.pop_back();
            if (!a.got_lp.empty()) {
                a.tok_lp = a.got_lp.back();
                a.got_lp.pop_back();
            }
        };
        const auto release = [&](const Act& a) {   // (its conversation free for the next request)
            seq_rid[(size_t) a.seq] = -1;
            seq_used[(size_t) a.seq] = ++use_clock;
            in.forget(a.r.rid);
            if (slot_lk_owner[(size_t) a.seq] == a.r.rid) slot_lk_owner[(size_t) a.seq] = -1;
        };
        const auto finish_act = [&](Act& a) {
            const double t2 = now_ms();
            const maya::ds4::Stats& se = m.stats();   // (the engine's over the request's decode, the others' too)
            end_note();
            // (#590: as the single path's DP, without pos= - with several decoding, the per-position counters are the
            //  engine's over every conversation, so only this request's own splits are exact and printed)
            std::printf("DP %lld kept=%lld offered=%lld ds_kept=%lld ds_offered=%lld lk_kept=%lld lk_offered=%lld "
                        "rounds=%lld\n",
                        a.r.rid, a.d_acc, a.d_off, a.d_acc - a.lk_acc, a.d_off - a.lk_off, a.lk_acc, a.lk_off,
                        a.lk_win);
            std::printf("DONE %lld %lld %zu %.1f %.1f %s %lld %lld %zu %lld %lld\n", a.r.rid, a.produced, a.r.ids.size(),
                        a.t1 - a.P.t0, t2 - a.t1, a.finish, a.d_acc, a.d_off, a.P.from,
                        (long long) (a.exp_tot - a.exp_cpu), (long long) a.exp_tot);
            std::fflush(stdout);
            std::fprintf(stderr,
                         "maya ds4 serve: request %lld: prompt %zu tokens = %zu reused + %zu read in %.0f ms (%.1f tok/s), "
                         "%lld generated in %.0f ms (%.2f tok/s, %zu conversations running; drafts %lld of %lld kept, "
                         "DSpark %lld of %lld, lookup %lld of %lld)\n",
                         a.r.rid, a.r.ids.size(), a.P.from, a.r.ids.size() - a.P.from, a.t1 - a.P.t0,
                         a.t1 > a.P.t0 ? 1000.0 * (double) (a.r.ids.size() - a.P.from) / (a.t1 - a.P.t0) : 0.0,
                         a.produced, t2 - a.t1, t2 > a.t1 ? 1000.0 * (double) a.produced / (t2 - a.t1) : 0.0, acts.size(),
                         a.d_acc, a.d_off, a.d_acc - a.lk_acc, a.d_off - a.lk_off, a.lk_acc, a.lk_off);
            if (a.store_hits + a.store_misses > 0 || a.engram_ms > 0.0)
                std::fprintf(stderr,
                             "maya ds4 serve: request %lld: store hit=%.1f%% (%lld/%lld) wait=%.1f ms (%.2f ms/tok) "
                             "engram=%.1f ms (%.2f ms/tok) stream=%lld steps=%lld+%lld\n",
                             a.r.rid,
                             a.store_hits + a.store_misses > 0
                                 ? 100.0 * (double) a.store_hits / (double) (a.store_hits + a.store_misses) : 0.0,
                             (long long) a.store_hits, (long long) (a.store_hits + a.store_misses),
                             a.store_wait_ms, a.produced > 0 ? a.store_wait_ms / (double) a.produced : 0.0,
                             a.engram_ms, a.produced > 0 ? a.engram_ms / (double) a.produced : 0.0,
                             (long long) a.stream_exp, (long long) a.solo_steps, (long long) a.batch_steps);
            if (dc != nullptr && a.d_off > 0)
                std::fprintf(stderr, "maya ds4 serve: draft cost (DS4_DRAFT_COST), ms a round by its rows: %s\n",
                             dc->text().c_str());
            prof_line(a.sd, se);   // DS4_PROF: this request's decode (the multi windows', as a single request's are)
            release(a);
        };
        // its prompt read: its first token picked, and it writes from the next turn on
        const auto start_answer = [&](Act& a) {
            prompt_end(a.P);
            a.reading = false;
            serial_wake = true;   // (a held line waited for this prompt's read, not for the answer)
            a.t1 = now_ms();
            a.sd = m.stats();
            a.limit = a.r.max_new > 0 ? a.r.max_new : m.max_context() - (long long) a.r.ids.size();
            a.in_think = a.r.think_budget > 0 && a.r.think_end >= 0;
            penalties(a.r);
            m.set_logprobs(a.r.logprobs);
            a.tok = m.sample(a.r.temperature, a.r.top_p, a.r.top_k, a.r.min_p, a.r.seed, a.counter++);
            if (a.r.logprobs >= 0) a.tok_lp = lp_take(m, 1).back();
        };
        // the next `piece` tokens of its prompt into its conversation (a STOP ends it here, its DONE written); `yield`:
        // the piece ends early at a chunk the model reaches once a line is waiting
        const auto read_turn = [&](Act& a, size_t piece, bool yield) {
            bind(a.seq);
            const long long rid = a.r.rid;
            if (yield)
                m.set_yield([&] {
                    return lines_posted.load(std::memory_order_acquire) != lines_taken || held_stopped();
                });
            const size_t beside = answering_n(), done0 = a.P.done;   // (#1352: the piece's tokens and time)
            const double t0 = now_ms();
            const bool read = prompt_piece(a.r, " " + std::to_string(rid), [&in, rid] { return in.stopped(rid); }, a.P,
                                           piece);
            if (read) {   // (a piece a STOP or an error ended is left out: P.done has its whole last run, read or not)
                pp_ms[beside] += now_ms() - t0;
                pp_tok[beside] += (long long) (a.P.done - done0);
            }
            m.set_yield(nullptr);
            if (!read) {
                a.ended = a.done = true;
                return;
            }
            if (a.P.done == a.r.ids.size()) start_answer(a);
        };
        // a prompt whole in one piece joins the line ahead of the longer reads, behind the other one-piece prompts: it
        // is through in its turn, so a short question does not wait a round of long reads' pieces
        const auto one_piece = [&](const Act* a) { return a->r.ids.size() - a->P.done <= read_piece; };
        // the prompts of more than a piece reading at once (the turn's long members, READ_SLOTS's count)
        const auto multi_reading = [&] {
            return (int) std::count_if(read_line.begin(), read_line.end(),
                                       [&](const Act* a) { return !one_piece(a); });
        };
        const auto join_read = [&](Act* a) {
            if (!read_pieces || !one_piece(a)) {   // (arrival: in the order they came)
                // the turn's width: a long prompt waits whole for a place when READ_SLOTS long ones read already
                // (0: no width, every reading prompt in the turn, as before)
                if (read_pieces && read_slots > 0 && !one_piece(a) && multi_reading() >= read_slots) {
                    read_bench.push_back(a);
                    if (read_prof)
                        std::fprintf(stderr, "maya ds4 serve: request %lld waits for the read turn (%d reading, %zu "
                                             "waiting): %zu tokens to read\n",
                                     a->r.rid, multi_reading(), read_bench.size(), a->r.ids.size() - a->P.done);
                    return;
                }
                read_line.push_back(a);
                return;
            }
            auto at = read_line.begin();
            while (at != read_line.end() && one_piece(*at)) ++at;
            read_line.insert(at, a);
        };
        // the waiting long prompts into the places the reading ones left (their prompt read to its end, stopped or
        // ended): the oldest first, in the order they came
        const auto promote_reads = [&] {
            if (read_slots <= 0) return;   // (nothing was ever benched)
            while (!read_bench.empty() && multi_reading() < read_slots) {
                Act* a = read_bench.front();
                read_bench.pop_front();
                read_line.push_back(a);   // (behind the one-piece prompts ahead of it: a piece a turn, as the rest)
                if (read_prof)
                    std::fprintf(stderr, "maya ds4 serve: request %lld joins the read turn (%d reading, %zu waiting)\n",
                                 a->r.rid, multi_reading(), read_bench.size());
            }
        };
        // a GEN line into a free conversation: its prompt begun, and read in turn (arrival, or with pictures: whole now)
        // true: the line is consumed (admitted, or refused, or queued on `waiting`); false: held for a request still
        // reading - the caller queues it on serial_waiting, to be tried again when that read ends
        const auto admit = [&](const std::string& ln) -> bool {
            const bool geni = ln.rfind("GENI ", 0) == 0;
            auto a = std::make_unique<Act>();
            Req& r = a->r;
            if (!parse_gen(ln, r, geni)) {
                std::printf("ERR expected: GEN <max_new> [keys] <id,id,...> or GENI <max_new> [keys] <file> <id,id,...>\n");
                std::fflush(stdout);
                return true;
            }
            if (r.rid < 0) {
                std::printf("ERR this engine runs several conversations: GEN needs rid=<id>\n");
                std::fflush(stdout);
                return true;
            }
            if (in.stopped(r.rid)) {   // a STOP already came for it (a held retry its client gave up on): it ends at
                                       // once - no read, no conversation taken over
                const std::string tag = " " + std::to_string(r.rid);
                in.forget(r.rid);
                serial_logged.erase(r.rid);
                end_note();
                std::printf("DONE%s 0 %zu 0.0 0.0 cancel 0 0 0 0 0\n", tag.c_str(), r.ids.size());
                std::fflush(stdout);
                end_if_broken();
                return true;
            }
            // the conversation: the idle one the prompt reuses the most of (its whole state continued, else a
            // checkpoint it can go back to), else an empty one, else the least recently used
            const bool req_abl = m.ablate_loaded() && (r.ablate >= 0 ? r.ablate != 0 : abl_default);
            int best = -1;
            int64_t best_u = -1;
            for (int s = 0; s < nseq; ++s) {
                if (seq_rid[(size_t) s] >= 0) continue;
                bind(s);
                const auto& st = m.tokens();
                int64_t u = 0;
                if (!r.cold && m.ablating() == req_abl) {
                    size_t c = 0;
                    while (c < st.size() && c < r.ids.size() && st[c] == r.ids[c]) ++c;
                    if (!st.empty() && c == st.size() && st.size() < r.ids.size()) u = (int64_t) st.size();
                    else if (c > 0) u = std::max<int64_t>(0, m.restorable((int64_t) std::min(c, r.ids.size() - 1)));
                }
                const bool better = best < 0 || u > best_u ||
                                    (u == best_u && (st.empty() != m.seq_tokens(best).empty()
                                                         ? st.empty()
                                                         : seq_used[(size_t) s] < seq_used[(size_t) best]));
                if (better) best = s, best_u = u;
            }
            // SERIALIZATION (MAYA_DS4_SERIAL_MIN): while a request is reading its prompt, one whose prompt would reuse
            // that one's state - its whole prompt when it continues it, else its latest restore point at or before
            // where they first differ (the rule prompt_begin follows) - waits for the read's end, so the two do not
            // read the same start beside each other at half speed.  A request only answering holds no one (its
            // prompt is through; re-judged when its read ended, start_answer).  The wait pays only where it offers
            // clearly more than a conversation free now, a kept conversation or a shared start (`free` below): waiting
            // for less is a loss.  A cold request reads from token 0 by ask; a stopped one goes on to end.
            if (serial_min > 0) {
                std::vector<maya::ds4::SerialAct> readers;
                for (const std::unique_ptr<Act>& x : acts) {
                    if (!x->reading) continue;
                    maya::ds4::SerialAct s;
                    s.ids = &x->r.ids;
                    s.reading = true;
                    s.ablated = x->ablated;
                    s.pics = x->pics;
                    const int64_t tot = (int64_t) x->r.ids.size();
                    for (const maya::ds4::MarkAt& c : x->P.cuts) s.points.push_back(c.pos);
                    // (the points the read will hold at its end: the marks it stops at, the end (checkpoint 0) and
                    //  the position before its last token (checkpoint 1); the anchor a continued run may hold is
                    //  not counted - nothing beyond what the read surely keeps)
                    s.points.push_back(tot);
                    if (tot > 0) s.points.push_back(tot - 1);
                    readers.push_back(std::move(s));
                }
                const bool abl = m.ablate_loaded() && (r.ablate >= 0 ? r.ablate != 0 : abl_default);
                std::vector<Pic> rpics;
                std::string e;
                if (geni && !readers.empty() && !read_pics(r.file, rpics, e))
                    rpics.clear();   // (unreadable: prompt_begin refuses it; it shares no picture with anyone)
                int64_t free_max = best < 0 ? 0 : best_u;
                if (!abl && !r.cold) {
                    size_t sl = 0;
                    if (slot_max > 0 && slot_best(r.ids, rpics, 0, sl) != SIZE_MAX)
                        free_max = std::max(free_max, (int64_t) sl);
                    const int pi = prefix_find(r.ids, rpics, 0);
                    if (pi >= 0) free_max = std::max(free_max, (int64_t) prefixes[(size_t) pi].tokens.size());
                }
                maya::ds4::SerialAsk ask;
                ask.ids = &r.ids;
                ask.ablated = abl;
                ask.pics = pic_keys(rpics);
                ask.cold = r.cold;
                ask.stopped = in.stopped(r.rid);
                ask.free_ok = best >= 0;
                ask.free_reuse = free_max;
                const maya::ds4::SerialHold h = maya::ds4::serial_hold(readers, ask, serial_min);
                if (h.act >= 0) {
                    // (the caller puts the line back on serial_waiting: admit_waiting's retry does not queue it twice)
                    if (serial_logged.insert(r.rid).second)
                        std::fprintf(stderr, "ds4 serial: rid=%lld held - a request reading its prompt offers it %lld "
                                             "of its %zu tokens (a free conversation offers %lld)\n",
                                     r.rid, (long long) h.reuse, r.ids.size(), (long long) free_max);
                    return false;
                }
                serial_logged.erase(r.rid);   // (consumed: a later REQUEST with this rid logs its hold again)
            }
            if (best < 0) {   // (the server gives each conversation one request: a request over that waits)
                waiting.push_front(ln);
                return true;
            }
            bind(best);
            seq_used[(size_t) best] = ++use_clock;
            if (acts.empty()) m.begin_request();   // (DISK_SKIP_AUTO: between requests only - none runs now)
            const long long rid = r.rid;
            if (!prompt_begin(r, geni, " " + std::to_string(rid), a->P, &held_of)) {
                in.forget(rid);
                end_if_broken();
                return true;
            }
            a->seq = best;
            a->reading = true;
            a->ablated = m.ablating();   // (prompt_begin set it to this request's)
            a->pics = pic_keys(a->P.pics);
            // (arrival reads a prompt whole, unless an answer is running: it then writes tokens between the pieces)
            const bool answering_now = std::any_of(acts.begin(), acts.end(),
                                                   [](const std::unique_ptr<Act>& x) { return !x->reading; });
            if ((!read_pieces && !answering_now) || !a->P.pics.empty()) {
                read_turn(*a, r.ids.size(), false);
                if (a->ended) {
                    in.forget(rid);
                    end_if_broken();
                    return true;
                }
            }
            seq_rid[(size_t) best] = rid;
            if (acts.empty()) {
                busy_t1 = now_ms();
                busy_n = 0;
                busy_s = m.stats();
                busy_io = io_read_bytes();
            }
            if (a->reading) join_read(a.get());
            acts.push_back(std::move(a));
            return true;
        };
        // the loop's events (ds4_evt.hpp, rig's evt), run one at a time on this thread: the reader's lines, then the
        // turns - a token of every answer running (a round), or the next prompt's piece, in turn.  A line outranks a
        // turn, so every request that came is admitted before the next one; nothing polls: with no request running
        // the engine waits for a line
        enum : int { kTurn = 1, kLine = 2 };
        maya::ds4::evt::Engine eng;
        bool quit = false;
        bool turn_queued = false;   // (one turn in the queue at a time: each queues the next as it ends)
        int rounds = 0;             // (the rounds since the last piece, and their time; the last piece's time)
        double rounds_ms = 0, piece_ms = 0;
        // (with a share, a prompt whole in one piece next goes after a round: its read is short and its first token
        //  the one waited for - the share is the answers' between a long read's pieces)
        const auto piece_due = [&] {
            if (read_share <= 0) return rounds >= read_rounds;
            if (rounds > 0 && !read_line.empty() && one_piece(read_line.front())) return true;
            return rounds > 0 && rounds_ms >= piece_ms * read_share / (1.0 - read_share);
        };
        const auto admit_waiting = [&] {
            // the held lines first: the one they waited for has ended its read (or a place freed) and the state it
            // left is theirs - another waiter would take the conversation (each is tried once: one still held goes
            // to the back, and the rest are never blocked behind it).  A held line whose STOP came ends at once
            // (admit's own check): it needs no free conversation.  With none free, the rest keep their order here.
            const size_t sn = serial_waiting.size();
            for (size_t i = 0; i < sn && !quit; ++i) {
                const bool free = std::find(seq_rid.begin(), seq_rid.end(), -1LL) != seq_rid.end();
                const long long hr = line_rid(serial_waiting.front());
                if (!free && !(hr >= 0 && in.stopped(hr))) break;   // (one place: the line at the front goes first)
                const std::string g = serial_waiting.front();
                serial_waiting.pop_front();
                if (!admit(g)) serial_waiting.push_back(g);
                beat();
            }
            while (!quit && !waiting.empty() && std::find(seq_rid.begin(), seq_rid.end(), -1LL) != seq_rid.end()) {
                const std::string g = waiting.front();
                waiting.pop_front();
                if (!admit(g)) serial_waiting.push_back(g);
                beat();
            }
        };
        // MAYA_DS4_PIPE=1 (Model::pipe_ready: a layer split): several conversations' plain rounds as two groups in
        // flight - a round submits the conversations ready for their next token as one group, then waits for the other
        // group's step (submitted the round before) and picks its tokens, so one group's later layers run on the later
        // GPU while the other's earlier layers run on the first.  From MAYA_DS4_PIPE_MIN conversations (4: with fewer,
        // DSpark's drafts fit a round); not with logprobs or a logit_bias (their rows go up on the head's own stream).
        // Drained - every group's step waited for and its tokens picked - before anything else uses the model (bind).
        struct PipeGroup {
            int slot = 0;
            std::vector<Act*> acts;
            std::vector<char> closing;
        };
        std::deque<PipeGroup> pipe_q;   // in flight, oldest first (two at most)
        const int pipe_min = std::max(2, env_count("MAYA_DS4_PIPE_MIN", 4));
        const auto pipe_put = [&](const std::vector<Act*>& grp) -> bool {
            PipeGroup pg;
            pg.slot = pipe_q.empty() ? 0 : pipe_q.back().slot ^ 1;
            std::vector<int> sv, tv;
            for (Act* a : grp) {
                sv.push_back(a->seq);
                tv.push_back(a->tok);
                pg.closing.push_back(close_think(*a) ? 1 : 0);
            }
            const maya::ds4::Stats ps0 = m.stats();
            const bool pok = m.pipe_submit(pg.slot, sv.data(), tv.data(), (int) grp.size(), err);
            const maya::ds4::Stats ps1 = m.stats();
            for (Act* a : grp) add_step_stats(*a, ps0, ps1, grp.size() > 1);
            if (!pok) {
                std::fprintf(stderr, "ds4: %s\n", err.c_str());
                fault_why = err;
                for (Act* a : grp) {
                    a->finish = "cancel";
                    a->done = true;
                }
                return false;
            }
            for (Act* a : grp) a->inflight = true;
            pg.acts = grp;
            pipe_q.push_back(std::move(pg));
            return true;
        };
        const auto pipe_take = [&] {   // the oldest group in flight: its step waited for, each row's token picked
            PipeGroup pg = std::move(pipe_q.front());
            pipe_q.pop_front();
            const maya::ds4::Stats pc0 = m.stats();
            const bool ok = m.pipe_complete(pg.slot, err);
            const maya::ds4::Stats pc1 = m.stats();
            for (Act* a : pg.acts) {
                a->exp_tot += pc1.experts - pc0.experts;
                a->exp_cpu += pc1.cpu_experts - pc0.cpu_experts;
                a->store_hits += pc1.store_hits - pc0.store_hits;
                a->store_misses += pc1.store_misses - pc0.store_misses;
                a->stream_exp += pc1.stream_experts - pc0.stream_experts;
                a->store_wait_ms += pc1.store_wait_ms - pc0.store_wait_ms;
                a->engram_ms += pc1.engram_ms - pc0.engram_ms;
            }
            if (!ok) {
                std::fprintf(stderr, "ds4: %s\n", err.c_str());
                fault_why = err;
            }
            bool sample_failed = false;
            for (size_t i = 0; i < pg.acts.size(); ++i) {
                Act& a = *pg.acts[i];
                a.inflight = false;
                if (!ok || sample_failed) {
                    a.finish = "cancel";
                    a.done = true;
                    continue;
                }
                penalties(a.r);
                m.set_logprobs(a.r.logprobs, pg.closing[i] ? a.r.think_end : -1);
                a.tok = m.pipe_sample(pg.slot, (int) i, a.r.temperature, a.r.top_p, a.r.top_k, a.r.min_p, a.r.seed,
                                      a.counter++);
                if (a.tok < 0) {
                    sample_failed = true;
                    if (fault_why.empty()) fault_why = "pipelined sampling failed";
                    for (size_t j = 0; j <= i; ++j) {
                        pg.acts[j]->finish = "cancel";
                        pg.acts[j]->done = true;
                    }
                    continue;
                }
                if (pg.closing[i]) a.tok = a.r.think_end;
                a.cool = false;
            }
        };
        const auto pipe_drain = [&] {
            while (!pipe_q.empty()) pipe_take();
        };
        pipe_drain_fn = pipe_drain;
        // each running request writes its next token; those whose next one the model must make go below (with
        // several running, a round's tokens all at once: every one then needs the model in the same step, so
        // their rounds go through it together)
        const auto round_turn = [&] {
            std::vector<Act*> need;
            const long long n0 = busy_n;
            const bool several = acts.size() > 1;
            for (auto& ap : acts) {
                Act& a = *ap;
                if (a.reading || a.inflight) continue;
                if (a.held) {   // (its token written last round: its step now)
                    a.held = false;
                    if (in.stopped(a.r.rid)) {
                        a.finish = "cancel";
                        a.done = true;
                    } else
                        need.push_back(&a);
                    continue;
                }
                for (;;) {
                    if (in.stopped(a.r.rid)) {
                        a.finish = "cancel";
                        a.done = true;
                        break;
                    }
                    if (a.tok < 0) {   // (a sample's CUDA error, printed by the sampler: no T -1 to the client)
                        std::fprintf(stderr, "ds4: the sample failed\n");
                        a.finish = "cancel";
                        a.done = true;
                        break;
                    }
                    std::printf("T %lld %d\n", a.r.rid, a.tok);
                    if (a.r.logprobs >= 0) lp_out(a.r.rid, a.tok, a.tok_lp);
                    beat();
                    ++a.produced;
                    ++busy_n;
                    if (lk != nullptr && slot_lks[(size_t) a.seq] && slot_lk_owner[(size_t) a.seq] == a.r.rid)
                        slot_lks[(size_t) a.seq]->sfx.append(a.tok);
                    if (a.in_think && a.tok == a.r.think_end) a.in_think = false;
                    else if (a.in_think && a.r.soft_check(a.tok, a.produced)) a.r.soft_hit = true;
                    bool eos_tok = false;
                    for (int e : eos) eos_tok = eos_tok || a.tok == e;
                    if (eos_tok) {
                        a.finish = "stop";
                        a.done = true;
                        break;
                    }
                    if (a.produced >= a.limit || m.seq_pos(a.seq) >= m.max_context()) {
                        a.done = true;
                        break;
                    }
                    if (!a.got.empty()) {
                        next_tok(a);
                        if (several) continue;
                        break;
                    }
                    need.push_back(&a);
                    break;
                }
            }
            if (busy_n / 8 != n0 / 8) {   // the Monitor's line, every 8 tokens of all of them
                std::string st = stat_text(busy_t1, busy_s, busy_io, busy_n, 0, 0);
                st += " active=" + std::to_string(acts.size()) + turns_text();
                std::printf("%s\n", st.c_str());
            }
            std::fflush(stdout);
            // pipelined rounds (MAYA_DS4_PIPE, above): this round's ready conversations submitted, the older group taken
            size_t in_air = 0;
            for (const PipeGroup& pg : pipe_q) in_air += pg.acts.size();
            bool pipe_go = need.size() + in_air >= (size_t) pipe_min && m.pipe_ready();
            for (size_t i = 0; pipe_go && i < acts.size(); ++i) {
                const Act& a = *acts[i];
                if (!a.reading && !a.done && (a.r.logprobs >= 0 || !a.r.bias.empty())) pipe_go = false;
            }
            if (pipe_go) {
                if (m.pipe_tick_due()) {   // (the expert cache's tick: with none in flight - then two even groups again)
                    for (Act* a : need) a->held = true;
                    pipe_drain();
                    m.pipe_tick();
                    return;
                }
                if (!pipe_q.empty() && !need.empty() && need.size() + 1 < pipe_q.front().acts.size()) {
                    // (far fewer ready than in flight: they wait for that group - both then go as even halves)
                    for (Act* a : need) a->held = true;
                    pipe_take();
                    return;
                }
                if (pipe_q.empty()) {   // (none in flight: the ready ones as two groups)
                    const size_t h = need.size() / 2;
                    const std::vector<Act*> ga(need.begin(), need.begin() + (long) h);
                    const std::vector<Act*> gb(need.begin() + (long) h, need.end());
                    if (pipe_put(ga) && pipe_put(gb)) pipe_take();
                    else pipe_drain();
                    return;
                }
                if (!need.empty() && !pipe_put(need)) {
                    pipe_drain();
                    return;
                }
                pipe_take();   // (the older group: its later layers ran beside this round's earlier ones)
                return;
            }
            pipe_drain();   // (not pipelined: any group in flight first)
            if (need.size() == 1) {   // alone (or the last of several still running): its rounds, as with one conversation
                Act& a = *need[0];
                bind(a.seq);
                if (round_log().f != nullptr) round_log().tag = "rid" + std::to_string(a.r.rid);   // (DS4_ROUND_LOG)
                int room = (int) std::min<long long>(a.limit - a.produced, m.max_context() - m.pos());
                const bool closing = close_think(a);
                if (closing) room = 1;
                else if (a.in_think)
                    room = (int) a.r.soft_room(std::min<long long>(room, a.r.think_budget - a.produced), a.produced);
                Lookup* L = get_slot_lk(a);
                penalties(a.r);
                m.set_logprobs(a.r.logprobs, closing ? a.r.think_end : -1);
                int off = 0, acc = 0;
                const bool try_spec = (a.r.spec < 0 ? spec : a.r.spec != 0) && !a.cool;
                const long long lw0 = L ? L->shared->windows : 0, lo0 = L ? L->shared->offered : 0,
                                la0 = L ? L->shared->accepted : 0;
                const maya::ds4::Stats rs0 = m.stats();
                bool mn = false;
                const bool rok = round(m, a.tok, room, try_spec, a.r.conf >= 0 ? a.r.conf : conf_min, a.r.temperature,
                                       a.r.top_p, a.r.top_k, a.r.min_p, a.r.seed, a.counter, a.got, off, acc, err,
                                       a.r.cum, L, dc, &mn);
                add_step_stats(a, rs0, m.stats(), false);
                if (!rok) {
                    std::fprintf(stderr, "ds4: %s\n", err.c_str());
                    fault_why = err;
                    a.finish = "cancel";
                    a.done = true;
                } else {
                    a.d_off += off;
                    a.d_acc += acc;
                    if (L != nullptr) {   // (this round's lookup drafts, to split them from DSpark's at DONE)
                        a.lk_win += L->shared->windows - lw0;
                        a.lk_off += L->shared->offered - lo0;
                        a.lk_acc += L->shared->accepted - la0;
                    }
                    a.cool = try_spec && off == 0 && (dc == nullptr || a.r.cum >= 0 || mn);
                    if (closing && !a.got.empty()) a.got.back() = a.r.think_end;
                    std::reverse(a.got.begin(), a.got.end());
                    if (a.r.logprobs >= 0) a.got_lp = lp_take(m, a.got.size());
                    next_tok(a);
                }
            } else if (need.size() > 1) {   // several: a round of each through the model together
                // each one's drafts (DSpark, a conversation at a time: its own drafter rings) while their confidence
                // holds, its share of a window at most; then every one's token and drafts through the model at once
                // (step_multi_spec) and each its verdict (verify_multi).  No drafts this round: a token of each.
                // DS4_DRAFT_COST (DraftCost): the windows planned together instead, the rows in all a window at most
                const int nn = (int) need.size(), share = m.verify_max() / nn;
                const int max_rows = std::min(m.verify_max(), maya::spec::DraftPolicy::kMaxT);
                const double t_step = now_ms();   // (DS4_DRAFT_COST / par_cost: the step's time, its drafting included)
                const maya::ds4::Stats ms0 = m.stats();
                const auto cancel_all = [&] {
                    std::fprintf(stderr, "ds4: %s\n", err.c_str());
                    fault_why = err;
                    for (Act* a : need) {
                        a->finish = "cancel";
                        a->done = true;
                    }
                };
                std::vector<std::vector<int>> drafts((size_t) nn);
                std::vector<std::vector<float>> confs((size_t) nn);
                std::vector<char> tried((size_t) nn, 0), closing((size_t) nn, 0);
                std::vector<Lookup*> lks((size_t) nn, nullptr);
                std::vector<int> lk_k((size_t) nn, 0), lk_match((size_t) nn, 0), lk_div((size_t) nn, 0);
                std::vector<char> from_lk((size_t) nn, 0);
                std::vector<int> rooms((size_t) nn, 1), dsv, dys, dix;   // (the ones that draft: conversation, y, index)
                std::vector<int> room_all((size_t) nn, 1);   // (DS4_DRAFT_COST / lookup extension past the even share)
                bool any = false, failed = false, stepped = false;
                for (int i = 0; i < nn; ++i) {
                    Act& a = *need[(size_t) i];
                    int room = (int) std::min<long long>(a.limit - a.produced, m.max_context() - m.seq_pos(a.seq));
                    closing[(size_t) i] = close_think(a);
                    if (closing[(size_t) i]) room = 1;
                    else if (a.in_think)
                        room = (int) a.r.soft_room(std::min<long long>(room, a.r.think_budget - a.produced), a.produced);
                    room_all[(size_t) i] = room;
                    rooms[(size_t) i] = room = std::min(room, share);
                    Lookup* L = get_slot_lk(a);
                    lks[(size_t) i] = L;
                    const bool spec_on = (a.r.spec < 0 ? spec : a.r.spec != 0) && !a.cool && room > 1;
                    if (!(spec_on && m.draft_block() > 0)) continue;
                    if (L != nullptr) {
                        const int lk_cap = std::min({room_all[(size_t) i] - 1, max_rows - 1, (int) L->buf.size()});
                        if (lk_cap >= 2) {
                            lk_k[(size_t) i] = L->sfx.propose(lk_cap, L->buf.data());
                            lk_match[(size_t) i] = L->sfx.last_match();
                        }
                    }
                    tried[(size_t) i] = 1;
                    dsv.push_back(a.seq);
                    dys.push_back(a.tok);
                    dix.push_back(i);
                }
                // their drafts: in one drafter pass where they fit one (Model::draft_multi), else passes in groups of
                // what one holds, the last of a group that still does not fit drafting alone (as nd == 1 does)
                // (the drafter's argmax either way: verify_multi takes each draft as a point)
                const int nd = (int) dsv.size();
                const bool one_pass = nd > 1 && m.can_draft_multi(dsv.data(), nd);
                int cap = 0;   // (the conversations one drafter pass holds: n * T <= the window, n * (T + 1) <= it + 2)
                if (nd > 1 && !one_pass && m.draft_block() >= 1)
                    for (cap = std::min(nd, m.verify_max() / m.draft_block()); cap >= 2; --cap)
                        if (cap * (m.draft_block() + 1) <= m.verify_max() + 2) break;
                // MAYA_DS4_DRAFT_MAX=<n> (opt-in, 0: no limit): at most n conversations draft in a step. With more
                // wanting a draft the round drops every draft (a token of each), as when no group fits a pass - the
                // cost gate under --parallel: on a TP4 host with a CPU lane, grouped drafting gained 38% at one
                // conversation but cost 8-21% aggregate at 4-8 conversations
                const char* dmax = ds4_env("DS4_DRAFT_MAX");
                const int draft_max = dmax != nullptr ? std::atoi(dmax) : 0;
                if (draft_max > 0 && nd > draft_max) {
                    for (int j : dix) tried[(size_t) j] = 0;
                } else if (nd > 1 && !one_pass && cap < 2) {   // (no group a pass holds - a drafter pass each cost more
                    for (int j : dix) tried[(size_t) j] = 0;   //  than their drafts won, so a token of each)
                } else if (one_pass) {
                    std::vector<std::vector<int>> dd;
                    std::vector<std::vector<float>> cc;
                    failed = !m.draft_multi(dsv.data(), dys.data(), nd, dd, cc, err);
                    for (int j = 0; j < nd && !failed; ++j) {
                        drafts[(size_t) dix[(size_t) j]] = std::move(dd[(size_t) j]);
                        confs[(size_t) dix[(size_t) j]] = std::move(cc[(size_t) j]);
                    }
                } else if (nd > 1) {
                    for (int j0 = 0; j0 < nd && !failed;) {
                        int n = std::min(nd - j0, cap);
                        while (n >= 2 && !m.can_draft_multi(&dsv[(size_t) j0], n)) --n;
                        if (n >= 2) {
                            std::vector<std::vector<int>> dd;
                            std::vector<std::vector<float>> cc;
                            failed = !m.draft_multi(&dsv[(size_t) j0], &dys[(size_t) j0], n, dd, cc, err);
                            for (int j = 0; j < n && !failed; ++j) {
                                drafts[(size_t) dix[(size_t) (j0 + j)]] = std::move(dd[(size_t) j]);
                                confs[(size_t) dix[(size_t) (j0 + j)]] = std::move(cc[(size_t) j]);
                            }
                            j0 += n;
                        } else {   // (one a group does not hold: alone, as nd == 1 drafts)
                            bind(dsv[(size_t) j0]);
                            failed = !m.draft(dys[(size_t) j0], drafts[(size_t) dix[(size_t) j0]],
                                              confs[(size_t) dix[(size_t) j0]], err);
                            ++j0;
                        }
                    }
                } else
                    for (int j = 0; j < nd && !failed; ++j) {
                        bind(dsv[(size_t) j]);
                        failed = !m.draft(dys[(size_t) j], drafts[(size_t) dix[(size_t) j]], confs[(size_t) dix[(size_t) j]], err);
                    }
                bool any_tried = false;
                for (int i = 0; i < nn; ++i) any_tried = any_tried || (tried[(size_t) i] != 0);
                // DS4_DRAFT_COST: each drafting request's drafts under its floor (their chain from the drafter's
                // acceptance table), planned together at the measured time of a step of nn requests by its rows in
                // all; a request with its own dspark_cum keeps its cut, beside the plan as one that does not draft
                maya::spec::DraftPolicy* sp = dc != nullptr && !failed && nd > 0
                                                    ? &dc->shared[(size_t) (std::min(nn, (int) dc->shared.size() + 1) - 2)]
                                                    : nullptr;
                maya::spec::DraftPolicy* pc =
                    (sp == nullptr && !failed && any_tried && par_lookup_on && lk != nullptr)
                        ? &lk->shared->par_cost[(size_t) (std::min(nn, (int) lk->shared->par_cost.size() + 1) - 2)]
                        : nullptr;
                if (!failed && (sp != nullptr || pc != nullptr)) {
                    int64_t ctx = 0;   // (the band: the longest context of the step)
                    for (Act* a : need) ctx = std::max<int64_t>(ctx, m.seq_pos(a->seq));
                    if (sp != nullptr) sp->set_context(ctx);
                    if (pc != nullptr) pc->set_context(ctx);
                }
                std::vector<std::vector<double>> qs_ds((size_t) nn), qs_plan((size_t) nn);
                std::vector<int> pix;
                std::vector<char> in_pix((size_t) nn, 0);
                int fixed_rows = 0;
                double fixed_tok = 0.0;
                std::vector<uint8_t> made_none((size_t) nn, 0);
                for (int i = 0; i < nn && !failed; ++i) {
                    if (!tried[(size_t) i]) {
                        ++fixed_rows;   // (its token: a row, a token)
                        fixed_tok += 1.0;
                        continue;
                    }
                    Act& a = *need[(size_t) i];
                    const int room = rooms[(size_t) i];
                    std::vector<int>& d = drafts[(size_t) i];
                    const std::vector<float>& conf = confs[(size_t) i];
                    const float raw_cmin = a.r.conf >= 0 ? a.r.conf : conf_min;
                    if (sp != nullptr && a.r.cum < 0) {
                        const float cmin = raw_cmin >= 0.0f ? raw_cmin : 0.05f;
                        const float cool_floor = raw_cmin >= 0.0f ? raw_cmin : 0.5f;
                        if (d.empty() || conf.empty() || room_all[(size_t) i] <= 1 || !(conf[0] >= cool_floor))
                            made_none[(size_t) i] = 1;
                        int n = 0;
                        while (n < (int) d.size() && n < room_all[(size_t) i] - 1 &&
                               n < maya::spec::DraftPolicy::kMaxT - 1 && conf[(size_t) n] >= cmin)
                            ++n;
                        qs_ds[(size_t) i].resize((size_t) n);
                        dc->alone.chain(conf.data(), n, qs_ds[(size_t) i].data());
                        pix.push_back(i);
                        in_pix[(size_t) i] = 1;
                        continue;
                    }
                    const float cmin = raw_cmin >= 0.0f ? raw_cmin : 0.5f;
                    const float cum_min = a.r.cum >= 0 ? a.r.cum : dspark_cum_default();
                    int keep = 0;
                    float cum = 1.0f;
                    while (keep < (int) d.size() && keep < room - 1 && conf[(size_t) keep] >= cmin &&
                           (cum *= conf[(size_t) keep]) >= cum_min)
                        ++keep;
                    d.resize((size_t) keep);
                    any = any || keep > 0;
                    qs_ds[(size_t) i].resize((size_t) keep);
                    if (dc != nullptr) dc->alone.chain(conf.data(), keep, qs_ds[(size_t) i].data());
                    else maya::ds4::ParLookupGate::conf_chain(conf.data(), keep, qs_ds[(size_t) i].data());
                    if (sp != nullptr) {   // (its own cut: its rows, and the tokens they likely commit)
                        fixed_rows += keep + 1;
                        fixed_tok += maya::spec::DraftPolicy::tokens(qs_ds[(size_t) i].data(), keep);
                    }
                }
                const auto prefix_matches = [&](int i, int n_ds) {
                    const Lookup* L = lks[(size_t) i];
                    if (L == nullptr || n_ds < 1 || lk_k[(size_t) i] <= n_ds || (int) drafts[(size_t) i].size() < n_ds)
                        return false;
                    for (int u = 0; u < n_ds; ++u)
                        if (L->buf[(size_t) u] != drafts[(size_t) i][(size_t) u]) return false;
                    return true;
                };
                // Cost-planned streams (DS4_DRAFT_COST=1): pure lookup extensions past the planned DSpark prefix
                // are scored directly inside a single optional DraftPolicy::plan pass.
                if (sp != nullptr && !failed && !pix.empty()) {
                    const auto run_plan = [&](const std::vector<std::vector<double>>& qsrc, std::vector<int>& out_rows) {
                        std::vector<const double*> pq(pix.size());
                        std::vector<int> plen(pix.size()), pcap(pix.size());
                        for (size_t j = 0; j < pix.size(); ++j) {
                            const int idx = pix[j];
                            pq[j] = qsrc[(size_t) idx].data();
                            plen[j] = (int) qsrc[(size_t) idx].size();
                            pcap[j] = room_all[(size_t) idx];
                        }
                        out_rows.assign(pix.size(), 1);
                        sp->plan(pq.data(), plen.data(), pcap.data(), (int) pix.size(), m.verify_max(), fixed_rows,
                                 fixed_tok, out_rows.data());
                    };
                    std::vector<int> prow_ds;
                    run_plan(qs_ds, prow_ds);
                    std::vector<int> prow = prow_ds;
                    qs_plan = qs_ds;

                    int base_rows = fixed_rows;
                    double base_tokens = fixed_tok;
                    double q_evict = 1.0;
                    for (size_t j = 0; j < pix.size(); ++j) {
                        const int idx = pix[j];
                        base_rows += prow_ds[j];
                        base_tokens += maya::spec::DraftPolicy::tokens(qs_ds[(size_t) idx].data(), prow_ds[j] - 1);
                        if (prow_ds[j] > 1) q_evict = std::min(q_evict, qs_ds[(size_t) idx][(size_t) (prow_ds[j] - 2)]);
                    }
                    const double tau_raw = sp->marginal_row_cost(base_rows, base_tokens);
                    const double tau_eff = std::max(maya::ds4::ParLookupGate::kTauFloor,
                                                    base_rows >= max_rows ? std::max(tau_raw, q_evict) : tau_raw);

                    std::vector<int> cand_div((size_t) nn, 0);
                    bool any_ext = false;
                    for (size_t j = 0; j < pix.size(); ++j) {
                        const int i = pix[j];
                        const int n_ds = prow_ds[j] - 1;
                        if (!prefix_matches(i, n_ds)) continue;
                        const int cand_k = std::min({lk_k[(size_t) i], room_all[(size_t) i] - 1, max_rows - 1});
                        std::vector<double> ext_q;
                        bool faded = false;
                        Lookup* L = lks[(size_t) i];
                        if (L->shared->par_lk.extend(qs_ds[(size_t) i].data(), n_ds, cand_k, lk_match[(size_t) i],
                                                     tau_eff, ext_q, &faded) > n_ds) {
                            qs_plan[(size_t) i] = std::move(ext_q);
                            cand_div[(size_t) i] = n_ds;
                            any_ext = true;
                        } else if (faded) {
                            L->shared->policy.fade_lookup(lk_match[(size_t) i]);
                        }
                    }
                    if (any_ext) run_plan(qs_plan, prow);
                    for (size_t j = 0; j < pix.size(); ++j) {
                        const int i = pix[j];
                        const int k_got = prow[j] - 1;
                        Lookup* L = lks[(size_t) i];
                        if (cand_div[(size_t) i] > 0 && k_got > cand_div[(size_t) i] && L != nullptr) {
                            drafts[(size_t) i].assign(L->buf.begin(), L->buf.begin() + k_got);
                            from_lk[(size_t) i] = 1;
                            lk_div[(size_t) i] = cand_div[(size_t) i];
                            L->t_mtp = cand_div[(size_t) i] + 1;
                            L->shared->last_t_mtp = cand_div[(size_t) i] + 1;
                        } else {
                            drafts[(size_t) i].resize((size_t) k_got);
                            if (L != nullptr) {
                                L->t_mtp = k_got + 1;
                                if (k_got > 0) L->shared->last_t_mtp = k_got + 1;
                            }
                        }
                        any = any || k_got > 0;
                    }
                }
                // Fixed-cut streams (DS4_DRAFT_COST=0, or explicit per-request dspark_cum beside DS4_DRAFT_COST=1).
                if (!failed) {
                    int batch_rows = 0;
                    double batch_tokens = 0.0;
                    for (int m_i = 0; m_i < nn; ++m_i) {
                        const int dk = (int) drafts[(size_t) m_i].size();
                        batch_rows += 1 + dk;
                        if (dk == 0) batch_tokens += 1.0;
                        else if (in_pix[(size_t) m_i])
                            batch_tokens += maya::spec::DraftPolicy::tokens(qs_plan[(size_t) m_i].data(), dk);
                        else
                            batch_tokens += maya::spec::DraftPolicy::tokens(qs_ds[(size_t) m_i].data(), dk);
                    }
                    maya::spec::DraftPolicy* cost_pol = sp != nullptr ? sp : pc;
                    for (int i = 0; i < nn; ++i) {
                        if (in_pix[(size_t) i] || !tried[(size_t) i] || drafts[(size_t) i].empty()) continue;
                        Lookup* L = lks[(size_t) i];
                        if (L == nullptr) continue;
                        const int n_ds = (int) drafts[(size_t) i].size();
                        L->t_mtp = n_ds + 1;
                        L->shared->last_t_mtp = n_ds + 1;
                        if (cost_pol == nullptr || !prefix_matches(i, n_ds)) continue;
                        const int free_rows = std::max(0, max_rows - batch_rows);
                        const int cand_k = std::min({lk_k[(size_t) i], room_all[(size_t) i] - 1, n_ds + free_rows,
                                                     max_rows - 1});
                        if (cand_k <= n_ds) continue;
                        const double tau_eff = std::max(maya::ds4::ParLookupGate::kTauFloor,
                                                        cost_pol->marginal_row_cost(batch_rows, batch_tokens));
                        std::vector<double> ext_q;
                        bool faded = false;
                        const int ext_k = L->shared->par_lk.extend(qs_ds[(size_t) i].data(), n_ds, cand_k,
                                                                   lk_match[(size_t) i], tau_eff, ext_q, &faded);
                        if (ext_k > n_ds) {
                            const double e_ds_i = maya::spec::DraftPolicy::tokens(qs_ds[(size_t) i].data(), n_ds);
                            drafts[(size_t) i].assign(L->buf.begin(), L->buf.begin() + ext_k);
                            from_lk[(size_t) i] = 1;
                            lk_div[(size_t) i] = n_ds;
                            batch_rows += ext_k - n_ds;
                            batch_tokens += maya::spec::DraftPolicy::tokens(ext_q.data(), ext_k) - e_ds_i;
                            any = true;
                        } else if (faded) {
                            L->shared->policy.fade_lookup(lk_match[(size_t) i]);
                        }
                    }
                }
                int toks_all = 0;
                if (failed) cancel_all();
                else if (!any) {
                    std::vector<int> sv, tv;
                    for (Act* a : need) {
                        sv.push_back(a->seq);
                        tv.push_back(a->tok);
                    }
                    if (!m.step_multi(sv.data(), tv.data(), nn, err)) cancel_all();
                    else {
                        for (int i = 0; i < nn; ++i) {
                            Act& a = *need[(size_t) i];
                            penalties(a.r);
                            m.set_logprobs(a.r.logprobs, closing[(size_t) i] ? a.r.think_end : -1);
                            a.tok = m.sample_multi(i, a.r.temperature, a.r.top_p, a.r.top_k, a.r.min_p, a.r.seed,
                                                   a.counter++);
                            if (closing[(size_t) i]) a.tok = a.r.think_end;
                            if (a.r.logprobs >= 0) a.tok_lp = lp_take(m, 1).back();
                            a.cool = tried[(size_t) i] != 0 && (dc == nullptr || a.r.cum >= 0 || made_none[(size_t) i]);
                        }
                        toks_all = nn;
                        stepped = true;
                    }
                } else {
                    std::vector<std::vector<int>> rows((size_t) nn);
                    std::vector<const int*> tp((size_t) nn);
                    std::vector<int> sv((size_t) nn), lens((size_t) nn);
                    for (int i = 0; i < nn; ++i) {
                        rows[(size_t) i].push_back(need[(size_t) i]->tok);
                        rows[(size_t) i].insert(rows[(size_t) i].end(), drafts[(size_t) i].begin(), drafts[(size_t) i].end());
                        tp[(size_t) i] = rows[(size_t) i].data();
                        lens[(size_t) i] = (int) rows[(size_t) i].size();
                        sv[(size_t) i] = need[(size_t) i]->seq;
                    }
                    if (!m.step_multi_spec(sv.data(), tp.data(), lens.data(), nn, err)) cancel_all();
                    else
                        for (int i = 0; i < nn; ++i) {
                            Act& a = *need[(size_t) i];
                            const std::vector<int>& d = drafts[(size_t) i];
                            penalties(a.r);
                            m.set_logprobs(a.r.logprobs, closing[(size_t) i] ? a.r.think_end : -1);
                            int acc = 0, next = -1;
                            if (!m.verify_multi(i, d, a.r.temperature, a.r.top_p, a.r.top_k, a.r.min_p, a.r.seed,
                                                a.counter, acc, next, err)) {
                                cancel_all();
                                break;
                            }
                            toks_all += acc + 1;
                            stepped = i == nn - 1;   // (every verdict taken)
                            if (dc != nullptr && !d.empty()) {
                                if (!from_lk[(size_t) i]) {
                                    dc->alone.observe_drafts(confs[(size_t) i].data(), (int) d.size(), acc);
                                } else if (lk_div[(size_t) i] > 0) {
                                    const int ds_off = std::min(lk_div[(size_t) i], (int) confs[(size_t) i].size());
                                    if (ds_off > 0)
                                        dc->alone.observe_drafts(confs[(size_t) i].data(), ds_off, std::min(acc, ds_off));
                                }
                            }
                            if (Lookup* L = lks[(size_t) i]; L != nullptr && from_lk[(size_t) i] && !d.empty()) {
                                ++L->shared->windows;
                                L->shared->offered += (long long) d.size();
                                L->shared->accepted += acc;
                                ++a.lk_win;
                                a.lk_off += (long long) d.size();
                                a.lk_acc += acc;
                                if (acc >= lk_div[(size_t) i] && (int) d.size() > lk_div[(size_t) i]) {
                                    const int cont_off = (int) d.size() - lk_div[(size_t) i];
                                    const int cont_acc = acc - lk_div[(size_t) i];
                                    L->shared->par_lk.observe(lk_match[(size_t) i], cont_off, cont_acc);
                                    L->shared->policy.observe(true, cont_off + 1, cont_acc, lk_match[(size_t) i], 0.0);
                                }
                            }
                            a.counter += (unsigned long long) acc + 1;
                            a.d_off += (long long) d.size();
                            a.d_acc += acc;
                            a.cool = tried[(size_t) i] && d.empty() && (dc == nullptr || a.r.cum >= 0 || made_none[(size_t) i]);
                            a.got.assign(d.begin(), d.begin() + acc);
                            a.got.push_back(next);
                            if (closing[(size_t) i]) a.got.back() = a.r.think_end;
                            std::reverse(a.got.begin(), a.got.end());
                            if (a.r.logprobs >= 0) a.got_lp = lp_take(m, a.got.size());
                            next_tok(a);
                        }
                }
                {
                    const maya::ds4::Stats ms1 = m.stats();
                    for (Act* a : need) add_step_stats(*a, ms0, ms1, true);
                }
                if (stepped && (sp != nullptr || pc != nullptr)) {
                    int rows_all = 0;
                    for (const std::vector<int>& d : drafts) rows_all += 1 + (int) d.size();
                    const double step_ms = now_ms() - t_step;
                    if (sp != nullptr) sp->observe_cost(rows_all, step_ms, (double) toks_all);
                    else if (pc != nullptr) pc->observe_cost(rows_all, step_ms, (double) toks_all);
                }
            }
        };
        // the next prompt in line reads a piece (its first token picked once it is all read), then goes to the back.
        // Alone - no other prompt read, no answer running - the rest of it in one run, the pipeline full throughout,
        // until a line comes (a request: the run ends at the next chunk all stages reach, and pieces again)
        const auto read_turn_next = [&](bool answering) {
            Act* a = read_line.front();
            read_line.pop_front();
            const bool alone = read_line.empty() && !answering;
            const double tp = now_ms();
            if (!a->done) read_turn(*a, alone ? a->r.ids.size() : read_piece, alone);
            if (read_prof)
                std::fprintf(stderr, "maya ds4 serve: read turn: request %lld %s, %zu of %zu read (%.1f ms this turn, "
                                     "%d reading, %zu waiting)\n",
                             a->r.rid, alone ? "alone" : "a piece", a->P.done, a->r.ids.size(), now_ms() - tp,
                             multi_reading(), read_bench.size());
            if (a->reading && !a->done) {   // (arrival: the prompt in front keeps its turn, the later ones wait for it)
                if (read_pieces) read_line.push_back(a);
                else read_line.push_front(a);
            } else {
                promote_reads();   // (its prompt read to its end or ended: a waiting long one takes its place)
            }
        };
        std::function<void()> settle;
        // the next turn: a piece once the rounds since the last one are due (piece_due) while a prompt is being read,
        // else a round while an answer runs
        const auto queue_turn = [&] {
            if (turn_queued || acts.empty()) return;
            turn_queued = true;
            eng.add([&] {
                turn_queued = false;
                const bool answering = std::any_of(acts.begin(), acts.end(),
                                                   [](const std::unique_ptr<Act>& a) { return !a->reading; });
                if (!read_line.empty() && (!answering || piece_due())) {
                    const double t = now_ms();
                    read_turn_next(answering);
                    if (answering) piece_ms = now_ms() - t;
                    rounds = 0;
                    rounds_ms = 0;
                } else if (answering) {
                    const size_t n = answering_n();   // (#1352: the round's tokens and time, by the answers in it)
                    const long long n0 = busy_n;
                    const double t = now_ms();
                    round_turn();
                    const double dt = now_ms() - t;
                    rounds_ms += dt;
                    dec_ms[n] += dt;
                    dec_tok[n] += busy_n - n0;
                    ++rounds;
                }
                settle();
            }, kTurn);
        };
        // the requests the server stopped, ended: a prompt waiting for its turn there (the conversation before it kept)
        // and - `answers` - an answer before its next token (as round_turn ends it); then every ended request's
        // conversation given back.  True: one was
        const auto reap = [&](bool answers) -> bool {
            for (auto& ap : acts)
                if (!ap->done && !ap->inflight && in.stopped(ap->r.rid)) {   // (in flight: at its next round)
                    if (ap->reading) read_turn(*ap, 0, false);
                    else if (answers) {
                        ap->finish = "cancel";
                        ap->done = true;
                    }
                }
            bool freed = false;
            for (size_t i = 0; i < acts.size();) {
                if (!acts[i]->done) {
                    ++i;
                    continue;
                }
                std::unique_ptr<Act> a = std::move(acts[i]);
                acts.erase(acts.begin() + (long) i);
                read_line.erase(std::remove(read_line.begin(), read_line.end(), a.get()), read_line.end());
                read_bench.erase(std::remove(read_bench.begin(), read_bench.end(), a.get()), read_bench.end());
                if (a->ended) release(*a);   // (its DONE written as its prompt was read)
                else finish_act(*a);
                freed = true;
            }
            if (freed) end_if_broken();   // (the other conversations' state is the same GPUs': lost with it)
            return freed;
        };
        // a held request whose STOP came is tried again at the next settle: it ends at once, not at the end of the read
        // it waited for
        const auto serial_stopped = [&] { return held_stopped(); };
        // after every event: the stopped prompts and the ended requests (their conversations to the requests waiting),
        // then the next turn - or, none running, idle
        settle = [&] {
            // (a read that ended - a request to answering, or one finished - wakes the serialisation's held lines: they
            // waited for that read, not for the request's answer)
            const bool woke = serial_wake;
            serial_wake = false;
            if (reap(false) || woke || (!serial_waiting.empty() && serial_stopped())) admit_waiting();
            promote_reads();   // (the waiting long prompts into places freed since the turn's last look)
            if (!acts.empty()) {
                queue_turn();
                return;
            }
            if (busy_t1 > 0) {   // (idle again: the totals as they end, #1352 - the last STAT can be up to 7 tokens old)
                std::printf("%s active=0%s\n", stat_text(busy_t1, busy_s, busy_io, busy_n, 0, 0).c_str(),
                            turns_text().c_str());
                std::fflush(stdout);
                busy_t1 = 0;
            }
            if (quit) {
                eng.stop();
                return;
            }
            if (waiting.empty()) {
                g_busy.store(false);   // (waiting for a request: no watchdog)
                m.save_profile();
            }
        };
        // a line: a request (admitted when a conversation is free), QUIT (every request stopped, the engine's end once
        // they are), anything else answered at once (STOP <rid> is the reader's)
        const auto on_line = [&](const std::string& ln) {
            ++lines_taken;
            g_busy.store(true);
            beat();
            if (ln == "QUIT") {
                quit = true;
                in.stop_all.store(true);
            } else if (ln.rfind("GEN ", 0) == 0 || ln.rfind("GENI ", 0) == 0) {
                // the requests whose STOP came before this line end first: a conversation they held is then idle for
                // it - often the same conversation sent again after the client gave up on the last one.  Placed
                // before them, it took another conversation and read its prompt from the shared start (#1057)
                reap(true);
                waiting.push_back(ln);
                admit_waiting();
            } else {
                std::printf("ERR unsupported command '%s' (GEN, GENI, STOP and QUIT)\n",
                            ln.substr(0, ln.find(' ')).c_str());
                std::fflush(stdout);
            }
            settle();
        };
        std::thread reader([&] {   // (the reader's lines into the loop; the input's end is a QUIT)
            std::string l;
            bool quit_seen = false;
            while (!quit_seen && in.next(l)) {
                quit_seen = l == "QUIT";
                lines_posted.fetch_add(1, std::memory_order_release);
                eng.add([&, l] { on_line(l); }, kLine);
            }
            if (!quit_seen) {
                lines_posted.fetch_add(1, std::memory_order_release);
                eng.add([&] { on_line("QUIT"); }, kLine);
            }
        });
        eng.run();
        reader.join();
        // Each idle sequence still owns its conversation when the parallel scheduler exits.
        if (slot_max > 0) {
            for (int s = 0; s < nseq; ++s) {
                bind(s);
                slot_put(" as the parallel engine ended");
            }
        }
    }
    // the engine ends (QUIT or the end of its input): the conversation in the model is set aside, and every one in
    // RAM is written to the folder, so the next run reads on from them
    if (slot_max > 0) {
        if (!multi) slot_put(" as the engine ended");
        size_t written = 0;
        while (true) {   // (a write can take the folder's least recently used conversation away: the list is asked again)
            size_t i = SIZE_MAX;
            for (size_t k = 0; k < slots.size(); ++k)
                if (slots[k].data) {
                    i = k;
                    break;
                }
            if (i == SIZE_MAX) break;
            if (slot_write_file(slots[i])) ++written;
            else slot_drop(i);   // (its state could not be written: there is nothing more to do at the engine's end)
        }
        if (written > 0) {
            int ram = 0, disk = 0;
            slot_count(ram, disk);
            char msg[256];
            std::snprintf(msg, sizeof msg, "wrote %zu conversation(s) to %s; %d there in all", written,
                          slot_dir.string().c_str(), disk);
            note(msg);
        }
    }
    prof_line(s_serve0, m.stats());   // DS4_PROF: every window the serve ran (its requests' lines are per-request)
    m.save_profile();
    return 0;
}

// --multi-check (tests, with --parallel N): N conversations - the first len - 5 i tokens of the --ids prompt each -
// decode n greedy tokens alone (a plain step at a time, one conversation after another), then all of them together
// (Model::step_multi).  Each row's logits must be its own step's alone bit for bit, its tokens the same.  (The times
// are the steps' alone and together on tiers the first pass warmed; the server's real questions are the measure.)
// --profile-run FILE: an expert profile from a corpus - each line of FILE a run of ids (BOS + text, as --ppl's) fed
// from a fresh state, no logits but its last row; what the runs route is counted, and saved as it goes (every 10 lines
// or minute, and at the end) to --profile-out: this run's counts alone, while the pack's profile places the experts and
// stays as it was.  A line longer than the context is cut there.  tools/ds4/profile.py make takes such files
int profile_run(maya::ds4::Model& m, const std::string& path, const std::string& out) {
    std::ifstream in(path);
    if (!in) {
        std::fprintf(stderr, "maya-ds4: --profile-run: cannot open %s\n", path.c_str());
        return 1;
    }
    std::string line, err;
    long long lines = 0, tokens = 0, cut = 0;
    const double t0 = now_ms();
    double saved = t0;
    while (std::getline(in, line)) {
        std::vector<int> seq = parse_ids(line);
        if (seq.empty()) continue;
        if (seq.size() > (size_t) m.max_context()) {
            seq.resize((size_t) m.max_context());
            ++cut;
        }
        m.reset();
        for (size_t done = 0; done < seq.size();) {
            const size_t k = std::min<size_t>((size_t) m.feed_unit(), seq.size() - done);
            if (!m.feed(seq.data() + done, (int) k, done + k == seq.size() ? 1 : 0, err)) {
                std::fprintf(stderr, "maya-ds4: --profile-run, line %lld: %s\n", lines + 1, err.c_str());
                m.save_profile();
                return 1;
            }
            done += k;
        }
        ++lines;
        tokens += (long long) seq.size();
        const double now = now_ms();
        std::fprintf(stderr, "profile-run %lld: %zu tokens, %lld in all, %.0f s, %.0f tok/s\n", lines, seq.size(), tokens,
                     (now - t0) / 1000.0, 1000.0 * (double) tokens / std::max(1.0, now - t0));
        if (lines % 10 == 0 || now - saved > 60000.0) {
            m.save_profile();
            saved = now;
        }
    }
    m.save_profile();
    std::fprintf(stderr, "profile-run: %lld lines, %lld tokens (%lld lines cut at the context) in %.0f s; the counts in %s "
                         "(python tools/ds4/profile.py make --pack <pack> --out <profile> %s ...)\n",
                 lines, tokens, cut, (now_ms() - t0) / 1000.0, out.c_str(), out.c_str());
    return lines > 0 ? 0 : 1;
}

// a prompt from a fresh state, its last row's logits kept (mark: the state before its last token kept in checkpoint 1)
bool feed_prompt(maya::ds4::Model& m, const std::vector<int>& ids, bool mark, std::string& err) {
    m.reset();
    for (size_t done = 0; done < ids.size();) {
        const size_t k = std::min<size_t>((size_t) m.feed_unit(), ids.size() - done);
        const bool fin = done + k == ids.size();
        if (!(fin && mark ? m.feed_mark(ids.data() + done, (int) k, 1, 1, err)
                          : m.feed(ids.data() + done, (int) k, fin ? 1 : 0, err)))
            return false;
        done += k;
    }
    return true;
}

// --spec-eval FILE --n N: the drafter's acceptance over prompts (a line of ids each, BOS and text as --ppl's), each from
// a fresh state, N tokens decoded after it (greedy, or --temperature / --seed) with every draft verified - no
// confidence floor or cut, no prompt lookup - so what a floor would have kept can be read off afterwards.  Per prompt
// and in all: rounds, tokens a round, the drafts kept per position and by the drafter's confidence; DS4_ROUND_LOG gets
// a line a round
int spec_eval(maya::ds4::Model& m, const std::string& path, int n, float temp, unsigned long long seed) {
    if (m.draft_block() <= 0) {
        std::fprintf(stderr, "maya-ds4: --spec-eval needs the DSpark drafter (a pack with it, --dspark on)\n");
        return 2;
    }
    std::ifstream in(path);
    if (!in) {
        std::fprintf(stderr, "maya-ds4: --spec-eval: cannot open %s\n", path.c_str());
        return 1;
    }
    RoundLog& rl = round_log();
    rl.record = true;
    const int top_k = temp > 0 ? 64 : 1;
    const maya::ds4::Stats s0 = m.stats();
    long long prompts = 0, all_tok = 0, all_rounds = 0, all_off = 0, all_acc = 0;
    long long reach[10] = {}, kept[10] = {};   // drafts by the drafter's confidence (tenths): verified with all before
                                              // them kept, and kept
    std::string line, err;
    const double t_all = now_ms();
    while (std::getline(in, line)) {
        const std::vector<int> ids = parse_ids(line);
        if (ids.empty()) continue;
        if ((long long) ids.size() + n + 16 > m.max_context()) {
            std::fprintf(stderr, "spec-eval: a prompt of %zu tokens and %d more do not fit the context: left out\n",
                         ids.size(), n);
            continue;
        }
        rl.tag = "p" + std::to_string(++prompts);
        if (!feed_prompt(m, ids, false, err)) {
            std::fprintf(stderr, "maya-ds4: --spec-eval, prompt %lld: %s\n", prompts, err.c_str());
            return 1;
        }
        unsigned long long counter = 0;
        int tok = m.sample(temp, 1.0f, top_k, 0.0f, seed, counter++);
        long long produced = 1, rounds = 0, off_p = 0, acc_p = 0;
        std::vector<int> got;
        const double t0 = now_ms();
        bool end = tok == 1;
        while (!end && produced < n) {
            int off = 0, acc = 0;
            if (!round(m, tok, (int) (n - produced), true, 0.0f, temp, 1.0f, top_k, 0.0f, seed, counter, got, off, acc,
                       err, 0.0f, nullptr)) {
                std::fprintf(stderr, "maya-ds4: --spec-eval, prompt %lld: %s\n", prompts, err.c_str());
                return 1;
            }
            ++rounds;
            off_p += off;
            acc_p += acc;
            for (int i = 0; rl.made > 0 && !rl.lookup && i < rl.verified && i < (int) rl.conf.size(); ++i) {
                const int b = std::min(9, std::max(0, (int) (rl.conf[(size_t) i] * 10.0f)));
                reach[b] += i <= rl.kept;
                kept[b] += i < rl.kept;
            }
            for (int t : got) {
                ++produced;
                if (t == 1) {
                    end = true;
                    break;
                }
            }
            tok = got.back();
        }
        const double ms = now_ms() - t0;
        std::fprintf(stderr, "spec-eval %lld: prompt %zu tokens, %lld written in %lld rounds (%.2f a round), %lld of %lld "
                             "drafts kept (%.0f%%), %.1f tok/s\n",
                     prompts, ids.size(), produced, rounds, rounds > 0 ? (double) (produced - 1) / (double) rounds : 0.0,
                     acc_p, off_p, off_p > 0 ? 100.0 * (double) acc_p / (double) off_p : 0.0,
                     ms > 0 ? 1000.0 * (double) (produced - 1) / ms : 0.0);
        all_tok += produced - 1;
        all_rounds += rounds;
        all_off += off_p;
        all_acc += acc_p;
    }
    rl.record = false;
    const maya::ds4::Stats& s1 = m.stats();
    const double nr = (double) std::max<int64_t>(1, s1.drafts_rounds - s0.drafts_rounds);
    std::printf("spec-eval: %lld prompts, %lld tokens after their first in %lld rounds (%.2f a round), %lld of %lld drafts "
                "kept (%.1f%%); drafting %.2f ms a round, verifying %.2f ms a round; %.0f s\n",
                prompts, all_tok, all_rounds, all_rounds > 0 ? (double) all_tok / (double) all_rounds : 0.0, all_acc,
                all_off, all_off > 0 ? 100.0 * (double) all_acc / (double) all_off : 0.0, (s1.draft_ms - s0.draft_ms) / nr,
                (s1.verify_ms - s0.verify_ms) / nr, (now_ms() - t_all) / 1000.0);
    std::printf("spec-eval %s\n", per_position(s0, s1).c_str());
    std::string bc = "spec-eval by the drafter's confidence (kept / reached):";
    for (int b = 0; b < 10; ++b) {
        if (reach[b] == 0) continue;
        char s[96];
        std::snprintf(s, sizeof s, " %.1f-%.1f %lld/%lld %.0f%%", b / 10.0, (b + 1) / 10.0, kept[b], reach[b],
                      100.0 * (double) kept[b] / (double) reach[b]);
        bc += s;
    }
    std::printf("%s\n", bc.c_str());
    return prompts > 0 ? 0 : 1;
}

// the chi-square distribution's upper tail at x with df degrees of freedom: Q(df / 2, x / 2), the regularized upper
// incomplete gamma function - its series below a + 1, its continued fraction (Lentz) above
double chi2_tail(double x, int df) {
    const double a = 0.5 * df, z = 0.5 * x;
    if (df <= 0 || z <= 0) return 1.0;
    const double front = std::exp(-z + a * std::log(z) - std::lgamma(a));
    if (z < a + 1.0) {
        double term = 1.0 / a, sum = term;
        for (int i = 1; i < 10000 && term > sum * 1e-15; ++i) {
            term *= z / (a + i);
            sum += term;
        }
        return std::min(1.0, std::max(0.0, 1.0 - front * sum));
    }
    const double tiny = 1e-300;
    double b = z + 1.0 - a, c = 1.0 / tiny, d = 1.0 / b, h = d;
    for (int i = 1; i < 10000; ++i) {
        const double an = -i * (i - a);
        b += 2.0;
        d = an * d + b;
        if (std::fabs(d) < tiny) d = tiny;
        c = b + an / c;
        if (std::fabs(c) < tiny) c = tiny;
        d = 1.0 / d;
        h *= d * c;
        if (std::fabs(d * c - 1.0) < 1e-15) break;
    }
    return std::min(1.0, std::max(0.0, front * h));
}

// whether two samples of tokens come from one distribution: the two-sample chi-square over the tokens they drew (those
// whose expected count in the smaller sample is under 5 pooled into one group), its groups and p-value
struct Chi {
    double x = 0.0, p = 1.0;
    int groups = 0;
};
Chi two_sample(const std::vector<int>& a, const std::vector<int>& b) {
    std::map<int, std::pair<double, double>> n;
    for (int t : a) n[t].first += 1.0;
    for (int t : b) n[t].second += 1.0;
    const double na = (double) a.size(), nb = (double) b.size(), fewer = std::min(na, nb);
    std::vector<std::pair<double, double>> g;
    double ra = 0.0, rb = 0.0;
    for (const auto& kv : n) {
        const auto& c = kv.second;
        if ((c.first + c.second) * fewer / (na + nb) >= 5.0) {
            g.push_back(c);
        } else {
            ra += c.first;
            rb += c.second;
        }
    }
    if (ra + rb > 0.0) g.emplace_back(ra, rb);
    Chi r;
    if (na <= 0.0 || nb <= 0.0) return r;
    const double ka = std::sqrt(nb / na), kb = std::sqrt(na / nb);
    for (const auto& [x, y] : g) r.x += (ka * x - kb * y) * (ka * x - kb * y) / (x + y);
    r.groups = (int) g.size();
    r.p = chi2_tail(r.x, r.groups - 1);
    return r;
}

// --sampler-test N --ids I,J,...: speculative sampling against the model's own draws.  After the prompt and its greedy
// next token y, the token after y is drawn 20 N times from the model's own row (sample(): a plain step's draw), and N
// times as a drafted round writes it - the drafter's drafts (drawn from its own distribution with DS4_DSPARK_SAMPLE=1,
// set unless given; else its argmax) verified by verify()'s rule, the state taken back to the prompt each time
// (checkpoint 1, its last token fed again).  The two samples are compared with a chi-square test for four sampling
// chains, the last with penalties (its drafts are the argmax: points); a p-value under 0.001 is a mismatch (exit 1).
// The plain draws' two halves are the test's own reference.  A prompt whose next token is nearly certain is said: the
// test then sees little.
// The plain draws all come from ONE pass's row, the drafted rounds each from a window computed afresh.  Where a pass's
// logits differ run to run (the PCIe lane: which of a token's experts the GPU computes is decided token by token, and
// the GPU and the CPU round differently - an RTX 4070 Ti with Maya-XS saw a logit move 1.37 between two steps of the same
// token, 0 with MAYA_DS4_STREAM=0), the two samples differ by that alone and a correct verify reads as a mismatch.
// DS4_SAMPLER_FRESH=1: N plain draws more, each from a step computed afresh as the rounds' windows are, and the verdict
// is theirs against the drafted rounds (the one row's draws against them, and against the fresh ones, said too)
int sampler_test(maya::ds4::Model& m, const std::vector<int>& ids, int n, unsigned long long seed) {
    if (m.draft_block() <= 0) {
        std::fprintf(stderr, "maya-ds4: --sampler-test needs the DSpark drafter (a pack with it, --dspark on)\n");
        return 2;
    }
    if (ids.size() < 2 || n < 50) {
        std::fprintf(stderr, "maya-ds4: --sampler-test N (50 or more) needs --ids of two tokens or more\n");
        return 2;
    }
    std::string err;
    const int64_t P = (int64_t) ids.size();
    if (!feed_prompt(m, ids, true, err)) {
        std::fprintf(stderr, "maya-ds4: --sampler-test: %s\n", err.c_str());
        return 1;
    }
    const int y = m.sample(0.0f, 1.0f, 1, 0.0f, 0, 0);
    // back to the prompt's end: the state before its last token, that token fed again (y's logits)
    const auto back = [&]() -> bool {
        if (!m.restore(P - 1) || m.pos() != P - 1) {
            err = "the state before the prompt's last token did not come back";
            return false;
        }
        return m.feed(ids.data() + P - 1, 1, 1, err);
    };
    struct Chain {
        float t, top_p, min_p;
        int top_k, pen_n;
        float rep, freq, pres;
    };
    const Chain chains[] = {{1.0f, 1.0f, 0.0f, 64, 0, 1.0f, 0.0f, 0.0f},
                            {0.8f, 0.95f, 0.0f, 20, 0, 1.0f, 0.0f, 0.0f},
                            {0.7f, 0.9f, 0.05f, 40, 0, 1.0f, 0.0f, 0.0f},
                            {0.8f, 0.95f, 0.0f, 20, 64, 1.3f, 0.1f, 0.1f}};
    int bad = 0, cases = 0;
    std::fprintf(stderr, "sampler-test: prompt %lld tokens, y = %d; %d plain draws and %d drafted rounds a chain\n",
                 (long long) P, y, 20 * n, n);
    for (const Chain& c : chains) {
        m.set_penalties(c.pen_n, c.rep, c.freq, c.pres);
        if (!back() || !m.step(y, true, err)) {
            std::fprintf(stderr, "maya-ds4: --sampler-test: %s\n", err.c_str());
            return 1;
        }
        std::vector<int> plain((size_t) 20 * n), spec;
        std::map<int, int> seen;
        for (size_t i = 0; i < plain.size(); ++i) {
            plain[i] = m.sample(c.t, c.top_p, c.top_k, c.min_p, seed, i);
            ++seen[plain[i]];
        }
        int top = 0;
        for (const auto& kv : seen) top = std::max(top, kv.second);
        long long first_kept = 0, no_draft = 0;
        bool drawn = false;
        const bool fresh_on = std::getenv("DS4_SAMPLER_FRESH") != nullptr;
        std::vector<int> fresh;   // (DS4_SAMPLER_FRESH) a plain draw a round, from a step computed afresh
        for (int i = 0; i < n; ++i) {
            const uint64_t ctr = (1ull << 32) + (uint64_t) i * 64;   // (apart from the plain draws' and each other's)
            if (fresh_on) {
                if (!back() || !m.step(y, true, err)) {
                    std::fprintf(stderr, "maya-ds4: --sampler-test: %s\n", err.c_str());
                    return 1;
                }
                fresh.push_back(m.sample(c.t, c.top_p, c.top_k, c.min_p, seed, (2ull << 32) + (uint64_t) i));
            }
            std::vector<int> drafts;
            std::vector<float> conf;
            int acc = 0, next = -1;
            if (!back() || !m.draft(y, drafts, conf, err, c.t, c.top_p, c.top_k, c.min_p, seed, ctr)) {
                std::fprintf(stderr, "maya-ds4: --sampler-test: %s\n", err.c_str());
                return 1;
            }
            drawn = drawn || m.drafts_sampled();
            if (drafts.empty()) {
                ++no_draft;
                continue;
            }
            if ((int) drafts.size() > m.verify_max() - 1) drafts.resize((size_t) (m.verify_max() - 1));
            if (!m.verify(y, drafts, c.t, c.top_p, c.top_k, c.min_p, seed, ctr, acc, next, err)) {
                std::fprintf(stderr, "maya-ds4: --sampler-test: %s\n", err.c_str());
                return 1;
            }
            spec.push_back(acc > 0 ? drafts[0] : next);
            first_kept += acc > 0;
        }
        const Chi x = two_sample(plain, spec);
        const std::vector<int> h0(plain.begin(), plain.begin() + (long) (plain.size() / 2)),
            h1(plain.begin() + (long) (plain.size() / 2), plain.end());
        const Chi ref = two_sample(h0, h1);
        const Chi fx = fresh_on ? two_sample(fresh, spec) : Chi{};
        const bool ok = (fresh_on ? fx.p : x.p) >= 1e-3;
        ++cases;
        bad += !ok;
        std::printf("sampler-test T %.2f top_k %d top_p %.2f min_p %.2f%s: %zu plain draws of %zu tokens (the most drawn "
                    "%.0f%%%s), %zu drafted rounds (%s drafts, the first kept %lld times%s): chi-square %.1f over %d "
                    "groups, p %.4f (the plain halves: p %.4f)%s\n",
                    c.t, c.top_k, c.top_p, c.min_p, c.pen_n > 0 ? " penalties" : "", plain.size(), seen.size(),
                    100.0 * top / (double) plain.size(), top > 0.95 * (double) plain.size() ? ": nearly certain" : "",
                    spec.size(), drawn ? "drawn" : "argmax", first_kept,
                    no_draft > 0 ? (", " + std::to_string(no_draft) + " without drafts").c_str() : "", x.x, x.groups,
                    x.p, ref.p, fresh_on ? "" : (ok ? " - the same distribution" : " - MISMATCH"));
        if (fresh_on) {
            const Chi fp = two_sample(fresh, plain);
            std::printf("sampler-test   %zu plain draws each from a step computed afresh: against the drafted rounds "
                        "chi-square %.1f over %d groups, p %.4f; against the one row's draws p %.4f (a low p: the passes' "
                        "logits differ run to run) - %s\n",
                        fresh.size(), fx.x, fx.groups, fx.p, fp.p, ok ? "the same distribution" : "MISMATCH");
        }
        std::fflush(stdout);
    }
    m.set_penalties(0, 1.0f, 0.0f, 0.0f);
    std::printf("sampler-test: %s\n", bad == 0 ? "speculative sampling gave the model's own draws in every chain"
                                                : (std::to_string(bad) + " of " + std::to_string(cases) +
                                                   " chains MISMATCH").c_str());
    return bad == 0 ? 0 : 1;
}

int check_multi(maya::ds4::Model& m, const std::vector<int>& ids, int n) {
    const int N = m.seq_count(), V = m.vocab();
    std::string err;
    std::vector<std::vector<int>> prompts((size_t) N);
    for (int i = 0; i < N; ++i) {
        const size_t len = ids.size() > (size_t) (5 * i + 2) ? ids.size() - (size_t) (5 * i) : ids.size();
        prompts[(size_t) i].assign(ids.begin(), ids.begin() + (long) len);
    }
    const auto prompt = [&](int i) -> bool {
        m.seq_bind(i);
        m.reset();
        const std::vector<int>& p = prompts[(size_t) i];
        for (size_t done = 0; done < p.size();) {
            const size_t k = std::min<size_t>((size_t) m.feed_unit(), p.size() - done);
            if (!m.feed(p.data() + done, (int) k, done + k == p.size() ? 1 : 0, err)) return false;
            done += k;
        }
        return true;
    };
    std::vector<std::vector<int>> alone((size_t) N), together((size_t) N);
    std::vector<std::vector<std::vector<float>>> lg_alone((size_t) N);
    std::vector<float> lg;
    double ms_alone = 0, ms_together = 0;
    for (int i = 0; i < N; ++i) {
        if (!prompt(i)) {
            std::fprintf(stderr, "multi check: %s\n", err.c_str());
            return 1;
        }
        int tok = m.sample(0.0f, 1.0f, 0, 0.0f, 0, 0);
        alone[(size_t) i].push_back(tok);
        const double t0 = now_ms();
        for (int k = 1; k < n; ++k) {
            if (!m.step(tok, true, err) || !m.logits(lg)) {
                std::fprintf(stderr, "multi check: %s\n", err.c_str());
                return 1;
            }
            lg_alone[(size_t) i].push_back(lg);
            tok = m.sample(0.0f, 1.0f, 0, 0.0f, 0, 0);
            alone[(size_t) i].push_back(tok);
        }
        ms_alone += now_ms() - t0;
    }
    for (int i = 0; i < N; ++i) {
        if (!prompt(i)) {
            std::fprintf(stderr, "multi check: %s\n", err.c_str());
            return 1;
        }
        together[(size_t) i].push_back(m.sample(0.0f, 1.0f, 0, 0.0f, 0, 0));
    }
    long long rows = 0, same_rows = 0;
    double max_d = 0;
    std::vector<int> sv((size_t) N), tv((size_t) N);
    for (int k = 1; k < n; ++k) {
        for (int i = 0; i < N; ++i) {
            sv[(size_t) i] = i;
            tv[(size_t) i] = together[(size_t) i].back();
        }
        const double t0 = now_ms();
        if (!m.step_multi(sv.data(), tv.data(), N, err) || !m.logits(lg) || lg.size() < (size_t) N * V) {
            std::fprintf(stderr, "multi check: %s\n", err.empty() ? "no logits" : err.c_str());
            return 1;
        }
        for (int i = 0; i < N; ++i) together[(size_t) i].push_back(m.sample_multi(i, 0.0f, 1.0f, 0, 0.0f, 0, 0));
        ms_together += now_ms() - t0;
        for (int i = 0; i < N; ++i) {   // (while the tokens agree: the same history, so the same logits are due)
            if (together[(size_t) i][(size_t) k - 1] != alone[(size_t) i][(size_t) k - 1]) continue;
            const float* a = lg_alone[(size_t) i][(size_t) k - 1].data();
            const float* b = lg.data() + (size_t) i * V;
            ++rows;
            if (std::memcmp(a, b, (size_t) V * 4) == 0) ++same_rows;
            else
                for (int v = 0; v < V; ++v) max_d = std::max(max_d, (double) std::fabs(a[v] - b[v]));
        }
    }
    bool tokens_same = true;
    for (int i = 0; i < N; ++i) {
        size_t d = 0;
        while (d < alone[(size_t) i].size() && alone[(size_t) i][d] == together[(size_t) i][d]) ++d;
        const bool same = d == alone[(size_t) i].size();
        tokens_same = tokens_same && same;
        std::printf("multi check: conversation %d (%zu prompt tokens): %d tokens %s", i, prompts[(size_t) i].size(), n,
                    same ? "the same alone and together\n" : "");
        if (!same) std::printf("differ from token %zu on\n", d);
    }
    const double steps = (double) (n - 1);
    std::printf("multi check: %d conversations x %d tokens: logits bit for bit in %lld of %lld rows (max |d| %.3g); "
                "tokens the same: %s; alone %.2f tok/s, together %.2f tok/s in all (x%.2f)\n",
                N, n, same_rows, rows, max_d, tokens_same ? "yes" : "NO",
                ms_alone > 0 ? 1000.0 * steps * N / ms_alone : 0.0, ms_together > 0 ? 1000.0 * steps * N / ms_together : 0.0,
                ms_together > 0 ? ms_alone / ms_together : 0.0);
    // ... then with the drafter, greedy, so the tokens alone are due again - every draft verified, whatever its
    // confidence, so rejected windows are undone often: each conversation alone (draft / verify, one conversation's
    // rounds), then together (step_multi_spec / verify_multi, as the server's rounds, each conversation's drafts its
    // share of a window) with the drafts made one conversation after another, then in one drafter pass (draft_multi)
    bool spec_same = true;
    double ms_spec_alone = 0;
    for (int pass = 0; pass < 3 && m.draft_block() > 0; ++pass) {
        std::vector<std::vector<int>> spec_t((size_t) N);
        long long offered = 0, kept = 0, rounds = 0, one_pass = 0;
        double ms_spec = 0;
        for (int i = 0; i < N; ++i) {
            if (!prompt(i)) {
                std::fprintf(stderr, "multi check: %s\n", err.c_str());
                return 1;
            }
            spec_t[(size_t) i].push_back(m.sample(0.0f, 1.0f, 0, 0.0f, 0, 0));
        }
        if (pass == 0)
            for (int i = 0; i < N; ++i) {
                std::vector<int>& got = spec_t[(size_t) i];
                m.seq_bind(i);
                const double t0 = now_ms();
                while ((int) got.size() < n) {
                    const int room = std::min(m.verify_max(), n - (int) got.size());
                    std::vector<int> drafts;
                    std::vector<float> conf;
                    int acc = 0, next = -1;
                    if (room > 1 && !m.draft(got.back(), drafts, conf, err)) {
                        std::fprintf(stderr, "multi check: %s\n", err.c_str());
                        return 1;
                    }
                    if ((int) drafts.size() > room - 1) drafts.resize((size_t) std::max(0, room - 1));
                    if (drafts.empty()) {
                        if (!m.step(got.back(), true, err)) {
                            std::fprintf(stderr, "multi check: %s\n", err.c_str());
                            return 1;
                        }
                        next = m.sample(0.0f, 1.0f, 0, 0.0f, 0, 0);
                    } else if (!m.verify(got.back(), drafts, 0.0f, 1.0f, 0, 0.0f, 0, 0, acc, next, err)) {
                        std::fprintf(stderr, "multi check: %s\n", err.c_str());
                        return 1;
                    }
                    got.insert(got.end(), drafts.begin(), drafts.begin() + acc);
                    got.push_back(next);
                    offered += (long long) drafts.size();
                    kept += acc;
                    ++rounds;
                }
                ms_spec += now_ms() - t0;
            }
        else {
            const int share = m.verify_max() / N;
            const double t0 = now_ms();
            for (;;) {
                std::vector<int> sv;
                for (int i = 0; i < N; ++i)
                    if ((int) spec_t[(size_t) i].size() < n) sv.push_back(i);
                if (sv.empty()) break;
                const int k = (int) sv.size();
                std::vector<std::vector<int>> rws((size_t) k), drafts((size_t) k);
                std::vector<const int*> tp((size_t) k);
                std::vector<int> lens((size_t) k), dsv, dys, dix;
                for (int j = 0; j < k; ++j) {
                    const std::vector<int>& got = spec_t[(size_t) sv[(size_t) j]];
                    if (std::min(share, n - (int) got.size()) > 1) {
                        dsv.push_back(sv[(size_t) j]);
                        dys.push_back(got.back());
                        dix.push_back(j);
                    }
                }
                const int nd = (int) dsv.size();
                if (pass == 2 && nd > 1 && m.can_draft_multi(dsv.data(), nd)) {
                    std::vector<std::vector<int>> dd;
                    std::vector<std::vector<float>> cc;
                    if (!m.draft_multi(dsv.data(), dys.data(), nd, dd, cc, err)) {
                        std::fprintf(stderr, "multi check: %s\n", err.c_str());
                        return 1;
                    }
                    for (int j = 0; j < nd; ++j) drafts[(size_t) dix[(size_t) j]] = dd[(size_t) j];
                    ++one_pass;
                } else
                    for (int j = 0; j < nd; ++j) {
                        std::vector<float> conf;
                        m.seq_bind(dsv[(size_t) j]);
                        if (!m.draft(dys[(size_t) j], drafts[(size_t) dix[(size_t) j]], conf, err)) {
                            std::fprintf(stderr, "multi check: %s\n", err.c_str());
                            return 1;
                        }
                    }
                for (int j = 0; j < k; ++j) {
                    const std::vector<int>& got = spec_t[(size_t) sv[(size_t) j]];
                    const int room = std::min(share, n - (int) got.size());
                    if ((int) drafts[(size_t) j].size() > room - 1) drafts[(size_t) j].resize((size_t) std::max(0, room - 1));
                    rws[(size_t) j].push_back(got.back());
                    rws[(size_t) j].insert(rws[(size_t) j].end(), drafts[(size_t) j].begin(), drafts[(size_t) j].end());
                    tp[(size_t) j] = rws[(size_t) j].data();
                    lens[(size_t) j] = (int) rws[(size_t) j].size();
                }
                if (!m.step_multi_spec(sv.data(), tp.data(), lens.data(), k, err)) {
                    std::fprintf(stderr, "multi check: %s\n", err.c_str());
                    return 1;
                }
                for (int j = 0; j < k; ++j) {
                    int acc = 0, next = -1;
                    if (!m.verify_multi(j, drafts[(size_t) j], 0.0f, 1.0f, 0, 0.0f, 0, 0, acc, next, err)) {
                        std::fprintf(stderr, "multi check: %s\n", err.c_str());
                        return 1;
                    }
                    std::vector<int>& got = spec_t[(size_t) sv[(size_t) j]];
                    got.insert(got.end(), drafts[(size_t) j].begin(), drafts[(size_t) j].begin() + acc);
                    got.push_back(next);
                    offered += (long long) drafts[(size_t) j].size();
                    kept += acc;
                }
                ++rounds;
            }
            ms_spec = now_ms() - t0;
        }
        if (pass == 0) ms_spec_alone = ms_spec;
        bool same_all = true;
        for (int i = 0; i < N; ++i) {
            size_t d = 0;
            while (d < alone[(size_t) i].size() && alone[(size_t) i][d] == spec_t[(size_t) i][d]) ++d;
            const bool same = d == alone[(size_t) i].size();
            same_all = same_all && same;
            if (!same) std::printf("multi check: conversation %d with the drafter (pass %d): differs from token %zu on\n", i, pass, d);
        }
        spec_same = spec_same && same_all;
        static const char* const what[3] = {"alone with the drafter", "together, drafts one after another",
                                            "together, drafts in one pass"};
        std::printf("multi check: %d conversations x %d tokens %s: tokens the same: %s; %lld rounds%s, drafts %lld of "
                    "%lld kept; %.2f tok/s in all (x%.2f over together without, x%.2f over alone with the drafter)\n",
                    N, n, what[pass], same_all ? "yes" : "NO", rounds,
                    pass == 2 ? (" (" + std::to_string(one_pass) + " drafted in one pass)").c_str() : "", kept, offered,
                    ms_spec > 0 ? 1000.0 * steps * N / ms_spec : 0.0, ms_spec > 0 ? ms_together / ms_spec : 0.0,
                    ms_spec > 0 ? ms_spec_alone / ms_spec : 0.0);
    }
    return tokens_same && spec_same && same_rows == rows ? 0 : 1;
}

// --parts-check (tests): the --ids prompt read as the server reads it - in one call (feed_mark: the last row's logits,
// the checkpoint before the last token) - then again in parts of one chunk (Model::feed_plan / feed_part), with
// --parallel 2 or more another conversation read and stepped between every two parts, as a prompt read beside a
// running request.  The last row's logits must be the same bit for bit, the n greedy tokens after them the same, and
// the state before the last token too (the last token stepped again from that checkpoint: the same logits).
// (--no-expert-cache keeps the experts where the load put them, so the flow sums a chunk's experts in the same order
// in both reads.)
int check_parts(maya::ds4::Model& m, const std::vector<int>& ids, int n) {
    std::string err;
    const int N = (int) ids.size();
    if (N < 2) {
        std::fprintf(stderr, "parts check: --ids needs two tokens at least\n");
        return 2;
    }
    struct Read {
        std::vector<float> last, again;
        std::vector<int> toks;
        int parts = 0;
        double eg_ms = 0;   // (the devices' waits for Engram rows while the prompt was fed)
    };
    // the other conversation: its prompt (the --ids' first 300 tokens at most) read at the first pause, a greedy step
    // at each one after
    const bool beside = m.seq_count() > 1;
    const std::vector<int> other(ids.begin(), ids.begin() + std::min(N - 1, 300));
    int other_tok = -1, other_steps = 0;
    // (its tokens between the parts: the first pause reads its prompt - the room a GGUF's GPUs lend handed back for
    //  it - the later ones step it beside the kept room)
    std::vector<int> other_toks;
    const auto pause = [&]() -> bool {
        if (!beside) return true;
        m.seq_bind(1);
        bool ok = true;
        if (other_tok < 0) {
            m.reset();
            ok = m.feed(other.data(), (int) other.size(), 1, err);
        } else {
            ok = m.step(other_tok, true, err);
            ++other_steps;
        }
        if (ok) other_tok = m.sample(0.0f, 1.0f, 0, 0.0f, 0, 0);
        if (ok) other_toks.push_back(other_tok);
        m.seq_bind(0);
        return ok;
    };
    const auto read = [&](bool in_parts, Read& rd) -> bool {
        m.seq_bind(0);
        m.reset();
        if (!in_parts) {
            const double eg0 = m.stats().engram_ms;
            if (!m.feed_mark(ids.data(), N, 1, 1, err)) return false;
            rd.eg_ms = m.stats().engram_ms - eg0;
            rd.parts = 1;
        } else {
            maya::ds4::FeedPlan plan;
            if (!m.feed_plan(N, 1, 1, plan)) {
                err = "the prompt is not a run of two chunks or more here (a longer --ids, or a smaller "
                      "--prefill-chunk)";
                return false;
            }
            const int nk = (int) plan.ends.size();
            for (int k = 0; k < nk; ++k) {
                const double eg0 = m.stats().engram_ms;
                if (!m.feed_part(plan, ids.data(), k, k + 1, err)) return false;
                rd.eg_ms += m.stats().engram_ms - eg0;
                if (k + 1 < nk && !pause()) return false;
            }
            rd.parts = nk;
        }
        if (!m.logits(rd.last)) {
            err = "no logits";
            return false;
        }
        int tok = m.sample(0.0f, 1.0f, 0, 0.0f, 0, 0);
        rd.toks.push_back(tok);
        for (int k = 1; k < n; ++k) {
            if (!m.step(tok, true, err)) return false;
            tok = m.sample(0.0f, 1.0f, 0, 0.0f, 0, 0);
            rd.toks.push_back(tok);
        }
        // the checkpoint the prompt's end kept, before its last token: back there, and the last token again
        if (!m.restore(N - 1) || m.pos() != N - 1) {
            err = "the checkpoint before the prompt's last token is not there";
            return false;
        }
        if (!m.step(ids.back(), true, err) || !m.logits(rd.again)) {
            if (err.empty()) err = "no logits";
            return false;
        }
        return true;
    };
    Read one, parts;
    if (!read(false, one)) {
        std::fprintf(stderr, "parts check: %s\n", err.c_str());
        return 1;
    }
    const maya::ds4::Stats s0 = m.stats();
    if (!read(true, parts)) {
        std::fprintf(stderr, "parts check: %s\n", err.c_str());
        return 1;
    }
    const maya::ds4::Stats s1 = m.stats();
    // the other conversation alone: its prompt, then as many greedy steps - its tokens beside the parts against these
    // (informational: between the parts the experts kept lent ran on the CPU lane, whose rounding can differ in the
    // last bits, as between two runs)
    size_t ot = 0;
    if (beside && !other_toks.empty()) {
        std::vector<int> alone;
        m.seq_bind(1);
        m.reset();
        bool ok = m.feed(other.data(), (int) other.size(), 1, err);
        int tok = ok ? m.sample(0.0f, 1.0f, 0, 0.0f, 0, 0) : -1;
        if (ok) alone.push_back(tok);
        while (ok && alone.size() < other_toks.size()) {
            ok = m.step(tok, true, err);
            if (ok) alone.push_back(tok = m.sample(0.0f, 1.0f, 0, 0.0f, 0, 0));
        }
        m.seq_bind(0);
        if (!ok) {
            std::fprintf(stderr, "parts check: %s\n", err.c_str());
            return 1;
        }
        while (ot < alone.size() && other_toks[ot] == alone[ot]) ++ot;
    }
    const auto diff = [](const std::vector<float>& a, const std::vector<float>& b, bool& same) {
        same = a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * 4) == 0;
        double d = 0;
        for (size_t i = 0; i < std::min(a.size(), b.size()); ++i) d = std::max(d, (double) std::fabs(a[i] - b[i]));
        return d;
    };
    bool same_last = false, same_again = false;
    const double d_last = diff(one.last, parts.last, same_last), d_again = diff(one.again, parts.again, same_again);
    size_t t = 0;
    while (t < one.toks.size() && t < parts.toks.size() && one.toks[t] == parts.toks[t]) ++t;
    const bool same_toks = t == one.toks.size() && t == parts.toks.size();
    std::printf("parts check: %d prompt tokens in one call and in %d parts%s: the last row's logits %s (max |d| %.3g); "
                "the state before the last token %s (max |d| %.3g); %d greedy tokens %s\n",
                N, parts.parts, beside ? (", another conversation stepped " + std::to_string(other_steps) +
                                          " times between them").c_str() : "",
                same_last ? "bit for bit" : "DIFFER", d_last, same_again ? "bit for bit" : "DIFFERS", d_again, n,
                same_toks ? "the same" : ("differ from token " + std::to_string(t) + " on").c_str());
    if (beside && !other_toks.empty())
        std::printf("parts check: the other conversation's %zu tokens between the parts %s its own alone\n",
                    other_toks.size(),
                    ot == other_toks.size() ? "the same as"
                                            : ("differ from token " + std::to_string(ot) + " on from").c_str());
    std::printf("parts check: the prompt path's room: %lld experts kept out of VRAM between the parts (summed over the "
                "pauses), %lld of the other conversation's picks on them, %lld experts read back in %.0f ms; %lld "
                "Engram lookups read ahead for the parts' first chunks, the devices' Engram waits %.0f ms (one call: "
                "%.0f ms)\n",
                (long long) (s1.lend_kept - s0.lend_kept), (long long) (s1.lend_picks - s0.lend_picks),
                (long long) (s1.lent_back - s0.lent_back), s1.lent_back_ms - s0.lent_back_ms,
                (long long) (s1.eg_ahead - s0.eg_ahead), parts.eg_ms, one.eg_ms);
    return same_last && same_again && same_toks ? 0 : 1;
}

// --marks-check (tests): the --ids prompt with restore points at every whole chunk short of its end, read as the server
// reads such a prompt - in one call that keeps them on the way (feed_marks) - and as it stopped at each before (feed()
// up to it, mark() there, feed_mark() of the rest).  With the points on the chunks' bounds both reads take the same
// chunks: the last row's logits must be the same bit for bit, the n greedy tokens after them the same, and from each
// point the prompt's rest read again must give the same logits too (the state kept there is the same).
// (--no-expert-cache keeps the experts where the load put them.)
int check_marks(maya::ds4::Model& m, const std::vector<int>& ids, int n) {
    std::string err;
    const int N = (int) ids.size(), C = m.prompt_chunk();
    std::vector<std::pair<int64_t, bool>> at;
    for (int p = C; C > 0 && p < N - 1 && at.size() < 4; p += C) at.push_back({p, false});
    if (at.empty()) {
        std::fprintf(stderr, "marks check: --ids needs more than one chunk of tokens (--prefill-chunk %d)\n", C);
        return 2;
    }
    struct Read {
        std::vector<float> last;
        std::vector<std::vector<float>> again;   // (from each point, the rest read again)
        std::vector<int> toks;
    };
    const auto read = [&](bool inside, Read& rd) -> bool {
        m.reset();
        if (inside) {
            if (!m.feed_marks(ids.data(), N, 1, 1, at, err)) return false;
        } else {
            int done = 0;
            for (const auto& a : at) {
                if (!m.feed(ids.data() + done, (int) a.first - done, 0, err)) return false;
                done = (int) a.first;
                m.mark(a.second);
            }
            if (!m.feed_mark(ids.data() + done, N - done, 1, 1, err)) return false;
        }
        if (!m.logits(rd.last)) {
            err = "no logits";
            return false;
        }
        int tok = m.sample(0.0f, 1.0f, 0, 0.0f, 0, 0);
        rd.toks.push_back(tok);
        for (int k = 1; k < n; ++k) {
            if (!m.step(tok, true, err)) return false;
            tok = m.sample(0.0f, 1.0f, 0, 0.0f, 0, 0);
            rd.toks.push_back(tok);
        }
        for (auto it = at.rbegin(); it != at.rend(); ++it) {   // (latest first: going back drops the later ones)
            const int p = (int) it->first;
            if (!m.restore(p) || m.pos() != p) {
                err = "the restore point at " + std::to_string(p) + " is not there";
                return false;
            }
            rd.again.emplace_back();
            if (!m.feed_mark(ids.data() + p, N - p, 1, 1, err) || !m.logits(rd.again.back())) {
                if (err.empty()) err = "no logits";
                return false;
            }
        }
        return true;
    };
    Read one, split;
    const double t0 = now_ms();
    if (!read(true, one)) {
        std::fprintf(stderr, "marks check: %s\n", err.c_str());
        return 1;
    }
    const double t1 = now_ms();
    if (!read(false, split)) {
        std::fprintf(stderr, "marks check: %s\n", err.c_str());
        return 1;
    }
    const double t2 = now_ms();
    const auto diff = [](const std::vector<float>& a, const std::vector<float>& b) {
        double d = a.size() == b.size() ? 0.0 : 1e30;
        for (size_t i = 0; i < a.size() && i < b.size(); ++i) d = std::max(d, (double) std::fabs(a[i] - b[i]));
        return d;
    };
    const bool same_last = one.last == split.last;
    bool same_again = one.again.size() == split.again.size();
    double d_again = 0;
    for (size_t i = 0; same_again && i < one.again.size(); ++i) {
        same_again = one.again[i] == split.again[i];
        d_again = std::max(d_again, diff(one.again[i], split.again[i]));
    }
    size_t t = 0;
    while (t < one.toks.size() && t < split.toks.size() && one.toks[t] == split.toks[t]) ++t;
    const bool same_toks = t == one.toks.size() && t == split.toks.size();
    // (the distributions' KL, one read's against the other's: the size of a difference, rounding or not)
    const auto kl = [](const std::vector<float>& a, const std::vector<float>& b) {
        if (a.size() != b.size() || a.empty()) return -1.0;
        const double ma = *std::max_element(a.begin(), a.end()), mb = *std::max_element(b.begin(), b.end());
        double za = 0, zb = 0;
        for (size_t i = 0; i < a.size(); ++i) za += std::exp(a[i] - ma), zb += std::exp(b[i] - mb);
        double k = 0;
        for (size_t i = 0; i < a.size(); ++i) {
            const double pa = std::exp(a[i] - ma) / za;
            if (pa > 0) k += pa * ((a[i] - ma - std::log(za)) - (b[i] - mb - std::log(zb)));
        }
        return k;
    };
    double kl_again = 0;
    for (size_t i = 0; i < one.again.size() && i < split.again.size(); ++i) kl_again = std::max(kl_again, kl(one.again[i], split.again[i]));
    std::printf("marks check: %d tokens, %zu restore points (every %d); the last row's logits %s (max diff %.3g, KL "
                "%.3g), from each point the rest again %s (max diff %.3g, KL %.3g), %d greedy tokens %s; one read %.0f "
                "ms, stopping at each %.0f ms (each with the reads again)\n",
                N, at.size(), C, same_last ? "bit for bit" : "DIFFER", diff(one.last, split.last), kl(one.last, split.last),
                same_again ? "bit for bit" : "DIFFER", d_again, kl_again, n,
                same_toks ? "the same" : ("differ from token " + std::to_string(t) + " on").c_str(), t1 - t0, t2 - t1);
    if (const char* f = std::getenv("DS4_MARKS_DUMP")) {   // (the last rows' logits of both reads: <f>.one, <f>.split)
        for (const auto& w : {std::make_pair(std::string(".one"), &one.last), std::make_pair(std::string(".split"), &split.last)})
            if (FILE* fp = std::fopen((std::string(f) + w.first).c_str(), "wb")) {
                std::fwrite(w.second->data(), 4, w.second->size(), fp);
                std::fclose(fp);
            }
    }
    return same_last && same_again && same_toks ? 0 : 1;
}

// DeepSeek's shipped expert profile (data/expert-profile-ds4.bin, tools/ds4/profile.py), found from this program's own
// path (build-*/maya-ds4 beside data/) or the working folder; "" where there is none
std::string shipped_profile(const char* argv0) {
    namespace fs = std::filesystem;
    std::string self;
#if defined(_WIN32)
    char buf[MAX_PATH * 4];
    const DWORD n = GetModuleFileNameA(nullptr, buf, (DWORD) sizeof buf);
    if (n > 0 && n < sizeof buf) self.assign(buf, n);
#else
    char buf[4096];
    const ssize_t n = readlink("/proc/self/exe", buf, sizeof buf - 1);
    if (n > 0) self.assign(buf, (size_t) n);
#endif
    if (self.empty() && argv0 != nullptr) self = argv0;
    std::vector<fs::path> at;
    std::error_code ec;
    if (!self.empty()) {
        const fs::path dir = fs::path(self).parent_path();
        for (const fs::path& up : {dir, dir.parent_path(), dir.parent_path().parent_path()})
            if (!up.empty()) at.push_back(up / "data" / "expert-profile-ds4.bin");
    }
    at.push_back(fs::path("data") / "expert-profile-ds4.bin");
    for (const fs::path& p : at)
        if (fs::is_regular_file(p, ec)) return p.string();
    return "";
}

}  // namespace

int main(int argc, char** argv) {
    maya::platform::env_aliases();   // (MAYA_* settings under their older names too)
#if defined(__linux__)
    // the kernel's NUMA balancing (kernel.numa_balancing=1) scans memory whose policy migrates on fault: every thread
    // then takes hinting faults - the launch thread hundreds a second, the CPU lane's workers on their shared scratch,
    // each phase as slow as its straggler (a 2-socket Xeon: 3k faults/s decoding).  MPOL_LOCAL as the task policy,
    // before any thread (they inherit it), allocates as the default does but takes the process out of the scan.
    // DS4_NUMA_BALANCE=1: left to the kernel.  (A container needs SYS_NICE for set_mempolicy / mbind.)
    // A policy the user set (numactl --interleave / --membind around the engine) is left as it is: only the default one
    // is replaced.
    int pol_mode = 0;
    const bool pol_default = syscall(SYS_get_mempolicy, &pol_mode, nullptr, 0, nullptr, 0) != 0 || pol_mode == 0;
    if (const char* nb = std::getenv("DS4_NUMA_BALANCE"); pol_default && (nb == nullptr || std::atoi(nb) == 0))
        if (syscall(SYS_set_mempolicy, 4 /* MPOL_LOCAL */, nullptr, 0) != 0)
            std::fprintf(stderr, "ds4: set_mempolicy(MPOL_LOCAL) failed (%s): NUMA balancing still scans the engine\n",
                         std::strerror(errno));
#endif
    // cuBLAS gives the same bits run after run only with one stream active or with its workspace pinned (its notes on
    // reproducibility): the chunked prompt path's GEMMs run beside the copy and hc streams, and without this each
    // process could pick other kernels - a long prompt's logits differing from one start to the next.  Before any
    // cuBLAS handle; a setting the caller made stays
    if (std::getenv("CUBLAS_WORKSPACE_CONFIG") == nullptr) {
#if defined(_WIN32)
        _putenv_s("CUBLAS_WORKSPACE_CONFIG", ":4096:8");
#else
        setenv("CUBLAS_WORKSPACE_CONFIG", ":4096:8", 0);
#endif
    }
#if defined(_WIN32)
    // Windows sleeps in 15.6 ms ticks unless a process asks for finer ones: the CPU lane's service thread naps
    // (sleep_for 20 us) between tokens, and the device's first wait of the next token then waits out the tick.
    // MAYA_DS4_TIMER_MS=0: leave the system's resolution alone.
    {
        const char* v = std::getenv("MAYA_DS4_TIMER_MS");
        const int ms = v != nullptr ? std::atoi(v) : 1;
        if (ms > 0) timeBeginPeriod((UINT) ms);
    }
#endif
    maya::ds4::Options o;
    std::string ids_s, dump, eos = "1", ppl;
    int n = 0, window = 16, suffix_draft = 3;
    int graphs_check = 0;   // (--graphs-check N: the same-state graphs check - decode N eager, restore, N replayed)
    bool spec = true;
    bool dspark_conf_set = false;
    bool dspark_on_asked = false;   // (--dspark on given: a pack without drafter blocks is then told)
    float temp = 0.0f;   // the CLI's sampling (0: greedy)
    unsigned long long cli_seed = 1;
    int part_port = 0;
    bool mixed_plan = false;   // (--mixed-plan: the front's layer count for this GPU, printed; nothing loaded)
    bool serve_mode = false, multi_check = false, parts_check = false, marks_check = false, describe = false, dspark_set = false;
    std::string prof_run, prof_out, spec_eval_path;
    int sampler_n = 0;
    std::string images, enc_rgb, enc_out;
    int enc_w = 0, enc_h = 0;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto val = [&](const char* what) -> std::string {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "%s needs a value\n", what);
                std::exit(2);
            }
            return argv[++i];
        };
        // a number that really is one, in [lo, hi]: atof("abc") is 0, and 0 means "the file's own scale" - a typo (or
        // a 1e-50 that rounds to float 0) must not quietly become a default-strength run
        auto num = [&](const char* what, double lo, double hi, bool whole) -> double {
            const std::string v = val(what);
            char* end = nullptr;
            const double d = std::strtod(v.c_str(), &end);
            if (v.empty() || end == v.c_str() || *end != '\0' || !(d >= lo && d <= hi) || (whole && std::trunc(d) != d)) {
                std::fprintf(stderr, "%s needs a %s from %g to %g, not \"%s\"\n", what, whole ? "whole number" : "number",
                             lo, hi, v.c_str());
                std::exit(2);
            }
            return d;
        };
        if (a == "--pack") o.pack = val("--pack");
        else if (a == "--gpus") {
            for (int g : parse_ids(val("--gpus"))) o.gpus.push_back(g);
        } else if (a == "--max-context") o.max_context = (int64_t) num("--max-context", 1, 1e12, true);
        else if (a == "--reserve-mib") o.reserve_mib = (int64_t) num("--reserve-mib", 0, 1e8, true), o.reserve_given = true;
        else if (a == "--vram-experts") o.vram_experts = num("--vram-experts", 0, 1e4, false);
        else if (a == "--cpu-threads") o.cpu_threads = (int) num("--cpu-threads", 0, 100000, true);
        else if (a == "--expert-profile") o.profile = val("--expert-profile");
        else if (a == "--eos") eos = val("--eos");
        else if (a == "--no-expert-cache") o.expert_cache = false;
        else if (a == "--repeatable") {
            o.repeatable = true;
            o.expert_cache = false;
            o.profile_readonly = true;
        }
        else if (a == "--dspark") {
            const std::string v = val("--dspark");
            spec = v != "off";
            o.dspark = v != "none";   // none: not even loaded
            dspark_on_asked = v == "on";
            dspark_set = true;
        } else if (a == "--dspark-conf") { o.dspark_conf = (float) num("--dspark-conf", 0, 1, false); dspark_conf_set = true; }
        else if (a == "--suffix-draft") suffix_draft = std::max(0, std::atoi(val("--suffix-draft").c_str()));
        else if (a == "--tp") {
            o.tp = (int) num("--tp", 1, 64, true);
            o.tp_given = true;   // (asked for: a width the pack's shapes do not split in is an error, not a quiet fall-back)
        }
        else if (a == "--prefill-chunk") o.prefill_chunk = (int) num("--prefill-chunk", 0, 1e9, true);
        else if (a == "--threads") o.threads = val("--threads") != "off";
        else if (a == "--vision") o.vision = val("--vision") != "off";
        else if (a == "--mmap-experts") {
            const std::string v = val("--mmap-experts");
            o.mmap_experts = v == "on" ? 1 : v == "off" ? 0 : -1;
        } else if (a == "--ssd-cache") {   // (the RAM expert store: GB, auto - the free RAM less 12 GB - or off)
            const std::string v = val("--ssd-cache");
            char* end = nullptr;
            const double gb = std::strtod(v.c_str(), &end);
            if (v == "auto") o.ssd_cache_gb = -1.0;
            else if (v == "off") o.ssd_cache_gb = 0.0;
            else if (!v.empty() && end != v.c_str() && *end == '\0' && gb >= 0.0 && gb <= 1e6) o.ssd_cache_gb = gb;
            else {
                std::fprintf(stderr, "--ssd-cache needs a size in GB, auto or off, not \"%s\"\n", v.c_str());
                return 2;
            }
        } else if (a == "--ssd-policy") {
            const std::string v = val("--ssd-policy");
            if (v != "lru" && v != "lfu") {
                std::fprintf(stderr, "--ssd-policy needs lru or lfu, not \"%s\"\n", v.c_str());
                return 2;
            }
            o.ssd_policy = v == "lfu" ? 1 : 0;
        } else if (a == "--experts") o.experts = (int) num("--experts", 1, 256, true);
        else if (a == "--images") images = val("--images");
        else if (a == "--encode-image") enc_rgb = val("--encode-image");
        else if (a == "--dump-image") enc_out = val("--dump-image");
        else if (a == "--size") {
            const std::string v = val("--size");
            enc_w = std::atoi(v.c_str());
            enc_h = v.find('x') != std::string::npos ? std::atoi(v.c_str() + v.find('x') + 1) : 0;
        }
        else if (a == "--temperature") temp = (float) std::atof(val("--temperature").c_str());
        else if (a == "--seed") cli_seed = std::strtoull(val("--seed").c_str(), nullptr, 10);
        else if (a == "--verbose" || a == "-v") o.verbose = true;
        else if (a == "--version") {
            std::printf("maya-ds4 %s (build %s)\n", MAYA_RELEASE, MAYA_BUILD_ID);
            return 0;
        }
        else if (a == "--ids") {   // (@FILE: the ids from a file - a long prompt's are more than one argument may hold)
            ids_s = val("--ids");
            if (!ids_s.empty() && ids_s[0] == '@') {
                std::ifstream f(ids_s.substr(1));
                if (!f) {
                    std::fprintf(stderr, "--ids: cannot read %s\n", ids_s.c_str() + 1);
                    return 2;
                }
                ids_s.assign(std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>());
            }
        }
        else if (a == "--n") n = std::atoi(val("--n").c_str());
        else if (a == "--window") window = std::max(1, std::atoi(val("--window").c_str()));   // (> 16: the chunked prompt path)
        else if (a == "--dump-logits") dump = val("--dump-logits");
        else if (a == "--graphs-check") graphs_check = std::max(1, std::atoi(val("--graphs-check").c_str()));
        else if (a == "--ppl") ppl = val("--ppl");
        else if (a == "--ablate") o.ablate = val("--ablate");
        else if (a == "--ablate-layer") o.ablate_layer = (int) num("--ablate-layer", 1, 4096, true);
        else if (a == "--ablate-scale") o.ablate_scale = (float) num("--ablate-scale", 1e-6, 1e6, false);
        else if (a == "--ablate-default") {   // on (as before: every pass) | off (loaded; GEN ablate=1 turns it on)
            const std::string v = val("--ablate-default");
            if (v != "on" && v != "off" && v != "1" && v != "0") {
                std::fprintf(stderr, "--ablate-default: on or off\n");
                return 2;
            }
            o.ablate_default = v == "on" || v == "1";
        }
        else if (a == "--serve") serve_mode = true;
        else if (a == "--remote-part") o.remote_part = val("--remote-part");   // the pool: host:port of the part server
        else if (a == "--part-from") o.part_from = (int) num("--part-from", 1, 1000, true);   // the pool: a part's first layer
        else if (a == "--part-serve") part_port = (int) num("--part-serve", 1, 65535, true);  // the pool: serve as a part
        else if (a == "--mixed-plan") mixed_plan = true;   // (serve/mixed_gpus.py: how many layers this GPU takes)
        else if (a == "--parallel") o.seqs = (int) num("--parallel", 1, 8, true);   // (--serve: conversations at once)
        else if (a == "--multi-check") multi_check = true;   // (tests: --parallel's rows against each alone)
        else if (a == "--parts-check") parts_check = true;   // (tests: a prompt in parts against one call)
        else if (a == "--marks-check") marks_check = true;   // (tests: restore points kept in one read, or stopping at each)
        else if (a == "--pack-info") describe = true;
        else if (a == "--profile-run") prof_run = val("--profile-run");
        else if (a == "--profile-out") prof_out = val("--profile-out");
        else if (a == "--profile-readonly") o.profile_readonly = true;
        else if (a == "--spec-eval") spec_eval_path = val("--spec-eval");
        else if (a == "--sampler-test") sampler_n = (int) num("--sampler-test", 50, 1e6, true);
        else if (a == "--layer-split") (void) val("--layer-split");   // the server's (this engine balances its own split)
        else if (a == "--help" || a == "-h") {
            usage();
            return 0;
        } else {
            std::fprintf(stderr, "unknown option %s\n", a.c_str());
            usage();
            return 2;
        }
    }
    if (o.verbose) std::fprintf(stderr, "ds4: build %s (Maya %s)\n", MAYA_BUILD_ID, MAYA_RELEASE);
    if (o.repeatable)
        std::fprintf(stderr, "ds4: --repeatable: last-token decode window on, expert placement pinned (no cache swaps or PCIe lane split, profile read-only)\n");
    if (describe) {   // the pack's description alone, before anything that would touch a GPU
        if (o.pack.empty()) {
            usage();
            return 2;
        }
        return maya::ds4::pack_info(o.pack, o.profile, kernel_types(), stdout);
    }
    if (marks_check && ids_s.empty()) {
        std::fprintf(stderr, "--marks-check needs --ids (a prompt of two chunks or more)\n");
        return 2;
    }
    if (parts_check && ids_s.empty()) {
        std::fprintf(stderr, "--parts-check needs --ids (a prompt of two chunks or more)\n");
        return 2;
    }
    if (multi_check && (o.seqs < 2 || ids_s.empty())) {
        std::fprintf(stderr, "--multi-check needs --parallel 2..8 and --ids\n");
        return 2;
    }
    if (sampler_n > 0 && ids_s.empty()) {
        std::fprintf(stderr, "--sampler-test needs --ids (a prompt whose next tokens are open)\n");
        return 2;
    }
    if (mixed_plan && !o.pack.empty()) {   // MIXED_PLAN <layers> <the numbers>: MAYA_MIXED_MARGIN_GB (1.0) is the margin
        const char* mg = std::getenv("MAYA_MIXED_MARGIN_GB");
        std::string msg, err;
        const int k = maya::ds4::Model::mixed_plan(o.pack, (int) o.reserve_mib, mg != nullptr ? std::atof(mg) : 1.0,
                                                     msg, err);
        if (k < 0) {
            std::fprintf(stderr, "maya-ds4: --mixed-plan: %s\n", err.c_str());
            return 1;
        }
        std::printf("MIXED_PLAN %d %s\n", k, msg.c_str());
        return 0;
    }
    if (!o.remote_part.empty() && o.seqs > 1) {
        std::fprintf(stderr, "maya-ds4: --remote-part runs one conversation: --parallel %d is not covered\n", o.seqs);
        return 2;
    }
    if (o.pack.empty() || (!serve_mode && part_port == 0 && ids_s.empty() && enc_rgb.empty() && ppl.empty() && prof_run.empty() &&
                           spec_eval_path.empty())) {
        usage();
        return 2;
    }
    if (o.profile.empty()) {   // the pack's own ("none": no profile); while it has none, the shipped one is read
        o.profile = o.pack + "/expert-profile.bin";
        o.profile_seed = shipped_profile(argc > 0 ? argv[0] : "");
    }
    if (o.profile == "none") o.profile.clear();
    o.profile_out = prof_out;
    if (!prof_run.empty()) {   // (a profile run: the pack's profile read only, the run's counts to their own file)
        o.profile_readonly = true;
        if (o.profile_out.empty()) o.profile_out = prof_run + ".profile.bin";
        if (!dspark_set) o.dspark = false;   // (it never drafts: the drafter's VRAM to experts)
        suffix_draft = 0;
        // every layer routes every token, as a decode's do: the prompt skip (layers 21-39 of a long run's earlier
        // tokens left out) off unless set
        const bool skip_set = std::getenv("DS4_YOCO") != nullptr || std::getenv("MAYA_DS4_PROMPT_SKIP") != nullptr;
        if (!skip_set) {
#if defined(_WIN32)
            _putenv_s("DS4_YOCO", "0");
#else
            setenv("DS4_YOCO", "0", 1);
#endif
        }
        std::fprintf(stderr, "profile-run: %s's routing counted into %s; the expert profile %s is only read%s\n",
                     prof_run.c_str(), o.profile_out.c_str(), o.profile.empty() ? "(none)" : o.profile.c_str(),
                     skip_set ? "" : "; every layer on every token (the prompt skip off)");
    }
    if (!spec_eval_path.empty() || sampler_n > 0) {   // (the drafter's tools: it loaded, no prompt lookup)
        if (!dspark_set) o.dspark = true;
        suffix_draft = 0;
    }
    if (sampler_n > 0 && std::getenv("DS4_DSPARK_SAMPLE") == nullptr) {   // (drafts drawn from the drafter's q)
#if defined(_WIN32)
        _putenv_s("DS4_DSPARK_SAMPLE", "1");
#else
        setenv("DS4_DSPARK_SAMPLE", "1", 1);
#endif
    }
    o.vision_only = !enc_rgb.empty();
    if (part_port > 0 && o.part_from <= 0) {
        std::fprintf(stderr, "maya-ds4: --part-serve needs --part-from <the first layer it runs>\n");
        return 2;
    }
    // Prompt-only runs (--ppl without DS4_PPL_STEP=1, --profile-run) never decode a token;
    // avoid reading or poisoning the shared <pack>/lane-times.txt with a sticky "lane off" verdict.
    const bool ppl_step_mode = ds4_env("DS4_PPL_STEP") != nullptr && std::atoi(ds4_env("DS4_PPL_STEP")) != 0;
    if (((!ppl.empty() && !ppl_step_mode) || !prof_run.empty()) && std::getenv("DS4_LANE_CAL") == nullptr) {
#if defined(_WIN32)
        _putenv_s("DS4_LANE_CAL", "none");
#else
        setenv("DS4_LANE_CAL", "none", 1);
#endif
    }
    // (--graphs-check: the expert cache holds still for the check's length - a swap landing in or between the
    //  two stretches changes the arithmetic an expert runs in (measured, TP2, eager against eager: with swaps
    //  free the two stretches of one state diverge ~3 of 8 times, with the swap rule beyond every expert's heat
    //  0 of 8) - the check compares engines, not placements.  Set here, before the engine reads the rule)
#if defined(_WIN32)
    if (graphs_check > 0) _putenv_s("DS4_CACHE_MARGIN", "1e9");
#else
    if (graphs_check > 0) setenv("DS4_CACHE_MARGIN", "1e9", 1);
#endif
    maya::ds4::Model m;
    std::string err;
    o.lookup = suffix_draft > 0;   // (its verify windows' buffers, with no drafter too)
    if (!m.load(o, err)) {
        std::fprintf(stderr, "maya-ds4: %s\n", err.c_str());
        return 1;
    }
    if (!o.vision_only) std::fprintf(stderr, "%s", m.describe().c_str());
    if (dspark_on_asked && !o.vision_only && !m.has_drafter())
        std::fprintf(stderr, "maya-ds4: warning: --dspark on, but this pack has no DSpark drafter blocks (mtp.* tensors): "
                             "decoding with prompt lookup only (no drafter)\n");
    std::unique_ptr<Lookup> lk;   // (prompt lookup beside DSpark, or alone: one policy over every request of this run)
    if (suffix_draft > 0)
        lk = std::make_unique<Lookup>(suffix_draft, m.verify_max(), (size_t) m.max_context() + 4096);
    std::unique_ptr<DraftCost> dc;   // (DS4_DRAFT_COST: DSpark's window by this PC's measured cost, over the run)
    {
        const char* v = ds4_env("DS4_DRAFT_COST");
#if defined(MAYA_USE_HIP)
        // Adaptive HIP default: enable when all experts are GPU-resident (ram == 0 && cpu == 0) so draft-length sizing
        // cannot perturb CPU-lane vs GPU-slot promotions; explicit DS4_DRAFT_COST=0/1 always overrides.
        const auto t_info = m.tiers();
        const bool dc_on = v == nullptr || v[0] == '\0' ? (t_info.cpu == 0 && t_info.ram == 0) : (std::atoi(v) != 0);
#else
        const bool dc_on = v != nullptr && std::atoi(v) != 0;
#endif
        if (dc_on && m.draft_block() > 0) {
            dc = std::make_unique<DraftCost>(m.verify_max());
            std::fprintf(stderr, "maya-ds4: DS4_DRAFT_COST: DSpark's window by the measured cost of its rows (the "
                                 "same tokens; DS4_DRAFT_COST=0: off)\n");
        } else if (v != nullptr && std::atoi(v) != 0)
            std::fprintf(stderr, "maya-ds4: DS4_DRAFT_COST: no DSpark drafter loaded, nothing to size\n");
    }
    if (ds4_env("DS4_RHELPER_SERVE") != nullptr) {   // MAYA_MIXED_HELPER: a lead engine's experts, then the end
        if (!m.rhelper_serve(err)) {
            std::fprintf(stderr, "maya-ds4: %s\n", err.c_str());
            return 1;
        }
        return 0;
    }
    if (part_port > 0) {   // the pool's part server: the front's layers come over the link
        if (!m.part_serve(part_port, err)) {
            std::fprintf(stderr, "maya-ds4: %s\n", err.c_str());
            return 1;
        }
        return 0;
    }
    const float eff_dspark_conf = o.dspark_conf;
    (void) dspark_conf_set;
    if (serve_mode) {
        g_vram_gpus = o.gpus;
        return serve(m, eos, spec, eff_dspark_conf, o.pack, lk.get(), dc.get(), o.repeatable);
    }
    if (!prof_run.empty()) return profile_run(m, prof_run, o.profile_out);
    if (!spec_eval_path.empty()) return spec_eval(m, spec_eval_path, n > 0 ? n : 256, temp, cli_seed);
    if (sampler_n > 0) {
        if (!ids_s.empty() && ids_s[0] == '@') {   // (--ids @FILE, as the CLI's run takes it)
            std::ifstream f(ids_s.substr(1));
            ids_s.assign(std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>());
        }
        return sampler_test(m, parse_ids(ids_s), sampler_n, cli_seed);
    }
    if (multi_check) return check_multi(m, parse_ids(ids_s), std::max(2, n));
    if (parts_check) return check_parts(m, parse_ids(ids_s), std::max(2, n));
    if (marks_check) return check_marks(m, parse_ids(ids_s), std::max(2, n));
    if (!ppl.empty()) {   // --ppl FILE: a line a sequence of ids (BOS + text), each in one forward, tokens 2.. scored
        // DS4_PPL_STEP=1 (MAYA_DS4_PPL_STEP; tests): each sequence through the decode path instead - a token a step
        // (Model::step, a one-token forward, as a decoded token's), so a change to decode alone is scored too (decode's
        // expert placement, DS4_RECENT_FIT); slow (a decoded token's time a token)
        const bool ppl_step = ds4_env("DS4_PPL_STEP") != nullptr && std::atoi(ds4_env("DS4_PPL_STEP")) != 0;
        std::ifstream in(ppl);
        std::string line;
        double nll = 0.0;
        long long scored = 0;
        int k = 0;
        std::vector<float> lg;
        const int V = m.vocab();
        while (std::getline(in, line)) {
            const std::vector<int> seq = parse_ids(line);
            if (seq.size() < 2) continue;
            m.reset();
            bool fed = true;
            if (ppl_step) {   // (the first token as a one-token read, then a step a token, each row's logits kept)
                std::vector<float> row;
                lg.assign((seq.size() - 1) * (size_t) V, 0.0f);
                for (size_t i = 0; fed && i + 1 < seq.size(); ++i) {
                    fed = (i == 0 ? m.feed(seq.data(), 1, 1, err) : m.step(seq[i], true, err)) && m.logits(row) &&
                          row.size() >= (size_t) V;
                    if (fed) std::copy(row.begin(), row.begin() + V, lg.begin() + (std::ptrdiff_t) (i * (size_t) V));
                }
            } else
                fed = m.feed(seq.data(), (int) seq.size(), (int) seq.size(), err) && m.logits(lg);
            if (!fed || lg.size() < (seq.size() - 1) * (size_t) V) {
                std::fprintf(stderr, "maya-ds4: sequence %d: %s\n", k, err.empty() ? "no logits" : err.c_str());
                return 1;
            }
            double s_nll = 0.0;
            for (size_t i = 0; i + 1 < seq.size(); ++i) {   // row i: the next token's log-probability
                const float* r = lg.data() + i * (size_t) V;
                float mx = r[0];
                for (int v = 1; v < V; ++v) mx = std::max(mx, r[v]);
                double z = 0.0;
                for (int v = 0; v < V; ++v) z += std::exp((double) (r[v] - mx));
                s_nll += (double) mx + std::log(z) - (double) r[seq[i + 1]];
            }
            nll += s_nll;
            scored += (long long) seq.size() - 1;
            std::fprintf(stderr, "ppl: sequence %d, %zu tokens: %.4f\n", k++, seq.size(), std::exp(s_nll / (double) (seq.size() - 1)));
        }
        std::printf("perplexity %.4f over %lld tokens of %d sequences\n", scored ? std::exp(nll / (double) scored) : 0.0,
                    scored, k);
        return 0;
    }

    if (!enc_rgb.empty()) {   // the vision tower alone: a picture's span rows (BF16 [rows][dim]) into --dump-image
        std::vector<uint8_t> px((size_t) std::max(0, enc_w) * std::max(0, enc_h) * 3);
        std::FILE* f = std::fopen(enc_rgb.c_str(), "rb");
        const bool got = f != nullptr && !px.empty() && std::fread(px.data(), 1, px.size(), f) == px.size();
        if (f != nullptr) std::fclose(f);
        if (!got) {
            std::fprintf(stderr, "maya-ds4: %s: expected %d x %d RGB bytes (--size WxH)\n", enc_rgb.c_str(), enc_w, enc_h);
            return 1;
        }
        std::vector<uint16_t> span;
        for (int k = 0; k < 2; ++k) {   // (the second: warm)
            const double te = now_ms();
            if (!m.encode_image(px.data(), enc_w, enc_h, span, err)) {
                std::fprintf(stderr, "maya-ds4: %s\n", err.c_str());
                return 1;
            }
            std::fprintf(stderr, "vision: %d x %d pixels -> a span of %zu rows in %.0f ms\n", enc_w, enc_h,
                         span.size() / (size_t) m.dim(), now_ms() - te);
        }
        std::FILE* o2 = enc_out.empty() ? nullptr : std::fopen(enc_out.c_str(), "wb");
        if (o2 != nullptr) {
            std::fwrite(span.data(), 2, span.size(), o2);
            std::fclose(o2);
        }
        return 0;
    }
    if (!ids_s.empty() && ids_s[0] == '@') {   // --ids @FILE: the ids from a file (a long prompt passes no argv limit)
        std::FILE* f = std::fopen(ids_s.c_str() + 1, "rb");
        if (f == nullptr) {
            std::fprintf(stderr, "maya-ds4: cannot open %s\n", ids_s.c_str() + 1);
            return 1;
        }
        std::string all;
        char buf[1 << 16];
        for (size_t n; (n = std::fread(buf, 1, sizeof buf, f)) > 0;) all.append(buf, n);
        std::fclose(f);
        ids_s = all;
    }
    const std::vector<int> ids = parse_ids(ids_s);
    if (!images.empty()) {   // --images: a GENI file's pictures, for the prompt's spans
        std::vector<Pic> pics;
        if (!read_pics(images, pics, err)) {
            std::fprintf(stderr, "maya-ds4: %s\n", err.c_str());
            return 1;
        }
        std::vector<maya::ds4::Image> imgs;
        for (const Pic& q : pics) {
            auto rows = std::make_shared<std::vector<uint16_t>>();
            const double te = now_ms();
            if (!m.encode_image(q.rgb.data(), q.width, q.height, *rows, err)) {
                std::fprintf(stderr, "maya-ds4: %s\n", err.c_str());
                return 1;
            }
            std::fprintf(stderr, "picture at %lld: %d x %d pixels, %zu tokens, %.0f ms\n", (long long) q.start, q.width,
                         q.height, rows->size() / (size_t) m.dim(), now_ms() - te);
            imgs.push_back({q.start, rows});
        }
        m.set_images(std::move(imgs));
    }
    // DS4_BENCH_REPEAT=N: the prompt and the decode N times, the state reset between them and the expert cache kept
    // (the later passes measure a warmed cache, as a server's requests run)
    const int reps = std::max(1, std::getenv("DS4_BENCH_REPEAT") ? std::atoi(std::getenv("DS4_BENCH_REPEAT")) : 1);
    for (int rep = 0; rep < reps; ++rep) {
    if (rep > 0) {
        m.reset();
        std::fprintf(stderr, "pass %d of %d\n", rep + 1, reps);
    }
    // (repeated: each pass's logits to a file of its own, <dump>.<pass> - a run's determinism, one load)
    const std::string dpath = reps > 1 ? dump + "." + std::to_string(rep) : dump;
    std::FILE* df = dump.empty() ? nullptr : std::fopen(dpath.c_str(), "wb");
    std::vector<float> lg;
    m.begin_request();
    // DS4_PROFILE_PROMPT: the prompt alone in the capture (nsys --capture-range=cudaProfilerApi), the last pass
    const bool prof_prompt = std::getenv("DS4_PROFILE_PROMPT") != nullptr && rep == reps - 1;
    const maya::ds4::Stats sp = m.stats();
    if (prof_prompt) cudaProfilerStart();
    const double t0 = now_ms();
    for (size_t a = 0; a < ids.size();) {
        const int T = (int) std::min<size_t>((size_t) window, ids.size() - a);
        const bool last = a + (size_t) T == ids.size();
        if (!m.feed(ids.data() + a, T, df != nullptr ? T : (last ? 1 : 0), err)) {
            std::fprintf(stderr, "maya-ds4: %s\n", err.c_str());
            return 1;
        }
        if (df != nullptr && m.logits(lg)) std::fwrite(lg.data(), 4, lg.size(), df);
        a += (size_t) T;
    }
    m.set_images({});
    const double t1 = now_ms();
    if (prof_prompt) cudaProfilerStop();
    std::fprintf(stderr, "prompt: %zu tokens in %.0f ms (%.2f tok/s, windows of %d)\n", ids.size(), t1 - t0,
                 1000.0 * (double) ids.size() / (t1 - t0), window);
    if (const char* dl = std::getenv("DS4_DUMP_LAST")) {   // the prompt's last row of logits, <file>.<pass>
        std::vector<float> ll;
        std::FILE* f = m.logits(ll) ? std::fopen((std::string(dl) + "." + std::to_string(rep)).c_str(), "wb") : nullptr;
        if (f != nullptr) {
            const size_t V = (size_t) m.vocab();
            std::fwrite(ll.data() + ll.size() - V, 4, V, f);
            std::fclose(f);
        }
    }
    const maya::ds4::Stats s0 = m.stats();
    if (s0.eg_rows > 0)
        std::fprintf(stderr, "prompt's Engram rows: %lld, %.1f%% without a read (repeats and the row cache), %lld read\n",
                     (long long) s0.eg_rows, 100.0 * (double) s0.eg_hits / (double) s0.eg_rows, (long long) s0.eg_reads);
    const long long io0 = io_read_bytes();
    std::fprintf(stderr, "prompt's host time: layers %.0f ms, head wait %.0f, Engram waits %.0f, CPU lane %.0f\n",
                 s0.layer_ms - sp.layer_ms, s0.head_ms - sp.head_ms, s0.engram_ms - sp.engram_ms, s0.cpu_ms - sp.cpu_ms);
    if (graphs_check > 0) {
        // (--graphs-check N, the same-state graphs check: this base's prompt path is not deterministic across runs
        // - measured, eager against eager, the FP16 GEMM experts of a multi-row prompt - so a replay is proven
        // against a reference decoded from the very state it starts from: N greedy steps eager, the state
        // slot_load'ed back, the same N steps with the graphs on, the two token streams one.  With
        // MAYA_DS4_GRAPHS unset the second stretch runs eager too, and the check proves only itself; the first
        // divergence, if any, says where)
        std::vector<uint8_t> slot;
        std::string cerr_;
        // the expert cache settles first: its swaps move experts between the lane and the GPU as the heat builds,
        // and a stretch whose cache moves under it compares placements, not engines - the warmup runs the check's
        // own length once, discarded and eager, before the state is taken (so the replayed stretch captures its
        // buckets fresh, too)
        m.graphs_arm(false);
        int wtok = -1;
        for (int i = 0; i < graphs_check; ++i) {
            if (wtok < 0) wtok = m.sample(0.0f, 1.0f, 1, 0.0f, cli_seed, 0);
            if (wtok < 0 || !m.step(wtok, true, cerr_)) {
                std::fprintf(stderr, "maya-ds4: graphs check: the warmup failed: %s\n", cerr_.c_str());
                return 1;
            }
            wtok = m.sample(0.0f, 1.0f, 1, 0.0f, cli_seed, 0);
            if (wtok < 0) return 1;
        }
        const int64_t spos = m.pos();
        if (m.slot_save(slot, cerr_) == 0) {
            std::fprintf(stderr, "maya-ds4: graphs check: the state would not save: %s\n", cerr_.c_str());
            return 1;
        }
        // the state's own next token: the logits of its last position, taken now (a slot restores the conversation,
        // not the logits buffer - sampling it after the load would read whatever the stretch before left there, and
        // the two stretches would compare that staleness, not the engines).  Greedy's own rule, the largest score
        // then the lowest index
        std::vector<float> lg;
        int tok0 = -1;
        if (m.logits(lg)) {
            float best = -1e30f;
            for (size_t i = 0; i < lg.size(); ++i)
                if (lg[i] > best) {
                    best = lg[i];
                    tok0 = (int) i;
                }
        }
        if (tok0 < 0) {
            std::fprintf(stderr, "maya-ds4: graphs check: the state's logits would not read\n");
            return 1;
        }
        unsigned long long sc = 0;
        auto stretch = [&](std::vector<int>& toks_out) {
            // the decode loop the run itself runs - the prompt lookup's rounds with their verify windows (a
            // T=3 window's every replay), the resting steps (a T=1 window's), one after another: both stretches
            // see the same proposals from the same state, and every kind of window the replay will ever meet
            toks_out.clear();
            if (lk) lk->start(m.tokens());
            int tok = tok0;   // (both stretches start from the state's own next token, not a sample)
            if (tok < 0) return false;
            std::vector<int> got;
            for (;;) {
                toks_out.push_back(tok);
                if (tok == 1 || (int) toks_out.size() >= graphs_check) break;
                if (got.empty()) {
                    int off = 0, acc = 0;
                    if (!round(m, tok, graphs_check - (int) toks_out.size(), true, o.dspark_conf, 0.0f, 1.0f, 1,
                               0.0f, cli_seed, sc, got, off, acc, cerr_, -1.0f, lk.get(), nullptr)) {
                        std::fprintf(stderr, "maya-ds4: graphs check: a round failed: %s\n", cerr_.c_str());
                        return false;
                    }
                    std::reverse(got.begin(), got.end());
                }
                tok = got.back();
                got.pop_back();
            }
            return true;
        };
        m.graphs_arm(false);
        std::vector<int> eager_toks;
        if (!stretch(eager_toks)) return 1;
        if (!m.slot_load(slot.data(), slot.size(), spos, cerr_)) {
            std::fprintf(stderr, "maya-ds4: graphs check: the state would not load back: %s\n", cerr_.c_str());
            return 1;
        }
        m.graphs_arm(true);
        std::vector<int> replayed_toks;
        if (!stretch(replayed_toks)) return 1;
        // (the check's own honesty: a replayed stretch that never ran a graph - the switch uncovered here, a disarm
        //  midway, a shape below the gate - decoded eager both times, and its two streams agreeing proves nothing.
        //  Said as such, and failed, rather than printed as IDENTICAL for two eager runs)
        const unsigned graph_wins = m.graphs_windows();
        m.graphs_arm(false);
        size_t at = 0;
        while (at < eager_toks.size() && at < replayed_toks.size() && eager_toks[at] == replayed_toks[at]) ++at;
        const bool same = at == eager_toks.size() && at == replayed_toks.size();
        if (graph_wins == 0) {
            std::fprintf(stderr, "graphs check: VACUOUS - the replayed stretch ran no graph (the switch uncovered "
                                 "here, a disarm, or too few windows), so both stretches were eager and the "
                                 "comparison says nothing (%zu tokens)\n", replayed_toks.size());
            std::printf("GC VACUOUS %zu %zu\n", eager_toks.size(), replayed_toks.size());
            std::fflush(stdout);
            return 1;
        }
        std::string verdict = same ? std::string("eager and replayed identical")
                                   : "DIVERGED: first at " + std::to_string(at) + ", eager " +
                                         std::to_string(at < eager_toks.size() ? eager_toks[at] : -1) + ", replayed " +
                                         std::to_string(at < replayed_toks.size() ? replayed_toks[at] : -1);
        std::fprintf(stderr, "graphs check: %s (%zu tokens)\n", verdict.c_str(), at);
        std::printf("GC %s %zu %zu\n", same ? "IDENTICAL" : "DIVERGED", eager_toks.size(), replayed_toks.size());
        std::fflush(stdout);
    }
    const bool prof = std::getenv("DS4_PROFILE") != nullptr;   // (nsys --capture-range=cudaProfilerApi: the decode alone)
    if (prof && rep == reps - 1) cudaProfilerStart();   // (the last pass)
    std::vector<int> out;
    unsigned long long counter = 0;
    long long d_off = 0, d_acc = 0, rounds = 0;
    bool cool = false;
    if (n > 0) {
        int tok = m.sample(temp, 1.0f, temp > 0 ? 64 : 1, 0.0f, cli_seed, counter++);
        std::vector<int> got;
        round_log().tag = "ids";   // (DS4_ROUND_LOG)
        if (lk) lk->start(m.tokens());
        const long long lk_w0 = lk ? lk->shared->windows : 0, lk_o0 = lk ? lk->shared->offered : 0,
                        lk_a0 = lk ? lk->shared->accepted : 0, lk_t0 = lk ? lk->shared->trusted : 0;
        for (;;) {
            if (tok < 0) {   // (a sample's CUDA error, printed by the sampler)
                std::fprintf(stderr, "maya-ds4: the sample failed\n");
                return 1;
            }
            out.push_back(tok);
            std::printf("%d,", tok);
            std::fflush(stdout);
            if (lk) lk->sfx.append(tok);
            if (tok == 1 || (int) out.size() >= n) break;
            if (got.empty()) {
                int off = 0, acc = 0;
                const bool try_spec = spec && !cool;
                bool mn = false;
                if (!round(m, tok, n - (int) out.size(), try_spec, eff_dspark_conf, temp, 1.0f, temp > 0 ? 64 : 1, 0.0f,
                           cli_seed, counter, got, off, acc, err, -1.0f, lk.get(), dc.get(), &mn)) {
                    std::fprintf(stderr, "maya-ds4: %s\n", err.c_str());
                    return 1;
                }
                d_off += off;
                d_acc += acc;
                ++rounds;
                cool = try_spec && off == 0 && (dc == nullptr || mn);
                std::reverse(got.begin(), got.end());
            }
            tok = got.back();
            got.pop_back();
        }
        std::printf("\n");
        if (df != nullptr && m.logits(lg)) std::fwrite(lg.data(), 4, lg.size(), df);
        if (lk && lk->shared->windows > lk_w0)
            std::fprintf(stderr, "prompt lookup: %lld rounds (%lld without a draft), %lld of its %lld drafts kept (in "
                         "the dspark line's)\n", lk->shared->windows - lk_w0, lk->shared->trusted - lk_t0,
                         lk->shared->accepted - lk_a0, lk->shared->offered - lk_o0);
        if (dc != nullptr) std::fprintf(stderr, "draft cost (DS4_DRAFT_COST), ms a round by its rows: %s\n", dc->text().c_str());
    }
    if (prof && rep == reps - 1) cudaProfilerStop();
    if (spec && rounds > 0) {
        const auto& s1 = m.stats();
        const double nv = (double) std::max<int64_t>(1, s1.drafts_rounds - s0.drafts_rounds);
        std::fprintf(stderr, "dspark: %lld rounds, %lld drafts offered, %lld accepted (%.2f tokens a round); drafting "
                             "%.2f ms a round, verifying %.1f ms in all (%lld windows)\n",
                     rounds, d_off, d_acc, (double) out.size() / (double) rounds, (s1.draft_ms - s0.draft_ms) / nv,
                     s1.verify_ms - s0.verify_ms, (long long) (s1.drafts_offered > 0 ? 0 : 0));
        std::fprintf(stderr, "dspark %s\n", per_position(s0, s1).c_str());
    }
    const double t2 = now_ms();
    const auto& s = m.stats();
    const double nt = std::max<double>(1.0, (double) (s.tokens - s0.tokens));
    if (!m.pool_line().empty()) std::fprintf(stderr, "%s\n", m.pool_line().c_str());
    std::fprintf(stderr, "decode: %zu tokens in %.0f ms (%.2f tok/s); CPU lane: %lld of %lld experts, streamed to the GPU: "
                         "%lld; the cache moved %lld (%lld in all)\n", out.size(), t2 - t1,
                 out.size() > 1 ? 1000.0 * (double) (out.size() - 1) / (t2 - t1) : 0.0,
                 (long long) (s.cpu_experts - s0.cpu_experts), (long long) (s.experts - s0.experts),
                 (long long) (s.stream_experts - s0.stream_experts), (long long) (s.swaps - s0.swaps),
                 (long long) s.swaps);
    std::fprintf(stderr, "decode per token: layers %.2f ms (of it: routing waits %.2f, CPU lane %.2f, the rest host launches), "
                         "head wait %.2f, Engram reads %.2f\n",
                 (s.layer_ms - s0.layer_ms) / nt, (s.gpu_wait_ms - s0.gpu_wait_ms) / nt, (s.cpu_ms - s0.cpu_ms) / nt,
                 (s.head_ms - s0.head_ms) / nt, (s.engram_ms - s0.engram_ms) / nt);
    if (s.store_slots > 0)   // --ssd-cache
        std::fprintf(stderr, "RAM store: a token's CPU-lane experts %.2f from it, %.2f read (%.2f of them in place: no slot); "
                             "the lane waited %.2f ms a token for its reads; %lld put in from VRAM, %lld guesses (%lld "
                             "asked for, %lld dropped unread), %lld given up, %lld reads failed; %lld of %lld slots held\n",
                     (double) (s.store_hits - s0.store_hits) / nt, (double) (s.store_misses - s0.store_misses) / nt,
                     (double) (s.store_no_slot - s0.store_no_slot) / nt, (s.store_wait_ms - s0.store_wait_ms) / nt,
                     (long long) (s.store_put - s0.store_put), (long long) (s.store_guesses - s0.store_guesses),
                     (long long) (s.store_guess_used - s0.store_guess_used),
                     (long long) (s.store_cancelled - s0.store_cancelled), (long long) (s.store_evicted - s0.store_evicted),
                     (long long) (s.store_failed - s0.store_failed), (long long) s.store_held, (long long) s.store_slots);
    if (s.helper_held > 0)   // DS4_HELPER
        std::fprintf(stderr, "decode helper: %lld experts on the helper GPU (%d held), %lld on the CPU lane after it failed%s; "
                             "waits for it %.2f ms a token\n",
                     (long long) (s.helper_experts - s0.helper_experts), s.helper_held,
                     (long long) (s.helper_fallback - s0.helper_fallback), s.helper_dead ? " (it failed)" : "",
                     (s.helper_ms - s0.helper_ms) / nt);
    if (s.eg_rows > s0.eg_rows) {   // the Engram rows: how many the row cache served, the reads' time behind the layers
        const double rows = (double) (s.eg_rows - s0.eg_rows);
        std::fprintf(stderr, "Engram per token: %.0f rows, %.1f%% without a read (the row cache holds %lld of %lld), "
                             "%.1f read, the reads %.2f ms from asking to the last one (left to wait: %.2f)\n",
                     rows / nt, 100.0 * (double) (s.eg_hits - s0.eg_hits) / rows, (long long) s.eg_cached,
                     (long long) s.eg_cache_cap, (double) (s.eg_reads - s0.eg_reads) / nt, (s.eg_io_ms - s0.eg_io_ms) / nt,
                     (s.engram_ms - s0.engram_ms) / nt);
    }
    const long long io1 = io_read_bytes();
    if (io0 >= 0 && io1 >= 0)
        std::fprintf(stderr, "decode reads from the disk: %.1f MB a token\n", (double) (io1 - io0) / 1e6 / nt);
    if (s.skipped > s0.skipped)   // MAYA_DS4_DISK_SKIP_W
        std::fprintf(stderr, "decode left out %.1f experts a token not in RAM (%.1f%% of the routed)\n",
                     (double) (s.skipped - s0.skipped) / nt,
                     100.0 * (double) (s.skipped - s0.skipped) / std::max<double>(1.0, (double) (s.experts - s0.experts)));
    if (s.skip_on >= 0)
        std::fprintf(stderr, "DISK_SKIP auto: %s at the end, %lld switches\n", s.skip_on ? "on" : "off",
                     (long long) s.skip_switches);
    if (s.ahead_picks > s0.ahead_picks) {   // lookahead
        const double p = (double) (s.ahead_picks - s0.ahead_picks), c = (double) (s.ahead_cold - s0.ahead_cold);
        std::fprintf(stderr, "lookahead: the guesses a layer before held %.1f%% of the picks (their top k %.1f%%, two layers "
                             "before %.1f%%); file-read picks asked for early %.1f%% (%lld of %lld); %.1f experts asked "
                             "for early a token\n",
                     100.0 * (double) (s.ahead_hit - s0.ahead_hit) / p, 100.0 * (double) (s.ahead_hit_k - s0.ahead_hit_k) / p,
                     100.0 * (double) (s.ahead_hit2 - s0.ahead_hit2) / p,
                     c > 0 ? 100.0 * (double) (s.ahead_cold_hit - s0.ahead_cold_hit) / c : 0.0,
                     (long long) (s.ahead_cold_hit - s0.ahead_cold_hit), (long long) (s.ahead_cold - s0.ahead_cold),
                     (double) (s.ahead_pf - s0.ahead_pf) / nt);
        std::string rk = "lookahead: picked by the guess's rank (1 ..):";
        for (int i = 0; i < 16; ++i) {
            const long long n = (long long) (s.ahead_rank_n[i] - s0.ahead_rank_n[i]);
            if (n <= 0) break;
            char b[24];
            std::snprintf(b, sizeof b, " %.0f%%", 100.0 * (double) (s.ahead_rank_hit[i] - s0.ahead_rank_hit[i]) / (double) n);
            rk += b;
        }
        std::fprintf(stderr, "%s\n", rk.c_str());
    }
    prof_line(s0, s);   // DS4_PROF
    if (df != nullptr) std::fclose(df);
    }
    m.save_profile();
    return 0;
}
