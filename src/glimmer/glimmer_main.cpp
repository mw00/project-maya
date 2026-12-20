// SPDX-License-Identifier: LicenseRef-Maya-Attribution-1.0
// Project Maya - glimmer
//
// maya-glimmer: the Muse Glimmer 1.5 30B engine (Meta Superintelligence Labs, muse-glimmer architecture): a dense
// 29.6B hybrid attention model (52 blocks: 39 sliding-window 2048 + 13 global; gated attention, GQA 32Q/2KV, head
// dim 128; SwiGLU; vocab 202,048; up to 1M context) with a ViT-G/14 perception encoder.
//
// This engine speaks Maya's stdio protocol (--serve: INFO / READY / GEN / PP / T / DONE, STOP) and runs the model
// through llama.cpp's ggml graph for the muse-glimmer architecture (third_party/llama.cpp, MIT) - the same graph
// its llama-cli runs, so the weights, the quants and the kernels are llama.cpp's own.
//
// One conversation at a time. The conversation cache is the llama.cpp KV cache: a prompt that goes on from what the
// last request left in the cache reads only its new tail (the prefix is found by comparing token ids).
//
// Usage: maya-glimmer --serve --model <file.gguf> [--max-context N] [--kv f16|q8] [--gpus 0,1] ...
//        maya-glimmer --info --model <file.gguf>
//        maya-glimmer --version | --help | --licence

#include "llama.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <iostream>
#include <mutex>
#include <random>
#include <string>
#include <thread>
#include <vector>

#ifndef GLIMMER_VERSION
#define GLIMMER_VERSION "0.1.0-dev"
#endif

// ---------------------------------------------------------------------------------------------------------------
// small helpers
static std::string fmt(const char * f, ...) {
    char buf[512];
    va_list ap;
    va_start(ap, f);
    std::vsnprintf(buf, sizeof buf, f, ap);
    va_end(ap);
    return std::string(buf);
}

static double now_ms() {
    using clk = std::chrono::steady_clock;
    return std::chrono::duration<double, std::milli>(clk::now().time_since_epoch()).count();
}

static void say(const std::string & s) {  // the log: stderr, never stdout (that is the protocol)
    std::fprintf(stderr, "%s\n", s.c_str());
    std::fflush(stderr);
}

static void emit(const std::string & s) {  // stdout: one protocol line (the caller passes the trailing \n)
    std::fwrite(s.data(), 1, s.size(), stdout);
    std::fflush(stdout);
}

static bool to_int(const std::string & s, long long & out) {
    if (s.empty()) { return false; }
    char * end = nullptr;
    errno = 0;
    const long long v = std::strtoll(s.c_str(), &end, 10);
    if (errno != 0 || end != s.c_str() + s.size()) { return false; }
    out = v;
    return true;
}

static bool to_double(const std::string & s, double & out) {
    if (s.empty()) { return false; }
    char * end = nullptr;
    errno = 0;
    const double v = std::strtod(s.c_str(), &end);
    if (errno != 0 || end != s.c_str() + s.size()) { return false; }
    out = v;
    return true;
}

// ---------------------------------------------------------------------------------------------------------------
// the options
struct options {
    bool        serve = false, info = false, help = false, version = false, licence = false;
    std::string model;
    long long   max_context = 0;      // 0: the model's trained context
    std::string kv = "f16";           // f16 | q8 | q4
    std::string gpus;
    std::string tensor_split;         // "0.5,0.5" or empty (equal)
    int         ngl = 999;            // GPU layers: 999 = all
    int         threads = 0;          // 0: llama.cpp's default
    int         threads_batch = 0;
    int         chunk = 2048;         // prompt tokens per step (also the PP line cadence)
    int         ubatch = 512;
    std::string flash_attn = "auto";
    bool        swa_full = false;
    int         parallel = 1;
    std::string mmproj;
};

static const char * USAGE =
    "usage: maya-glimmer --serve --model <file.gguf> [options]\n"
    "       maya-glimmer --info --model <file.gguf>\n"
    "\n"
    "  --serve                  speak the protocol on stdin / stdout\n"
    "  --model, --gguf, -m F    the model: a Muse Glimmer 1.5 GGUF (architecture muse-glimmer)\n"
    "  --max-context, --ctx N   positions the conversation holds (default: the trained context)\n"
    "  --kv f16|q8|q4           KV cache format (default f16)\n"
    "  --gpus LIST              GPU ids (the devices llama.cpp's CUDA backend sees)\n"
    "  --tensor-split A,B       share of the layers per GPU (default: equal)\n"
    "  --ngl, --gpu-layers N    layers kept on the GPU (default 999: all)\n"
    "  --prefill-chunk N        prompt tokens per step (default 2048)\n"
    "  --ubatch N               llama.cpp micro-batch (default 512)\n"
    "  --cpu-threads N          CPU threads (llama.cpp's default if unset)\n"
    "  --flash-attn on|off|auto flash attention (default auto)\n"
    "  --swa-full on|off        full-size sliding-window KV cache (default off: a 2048-position ring per SWA layer)\n"
    "  --mmproj F               vision projector (accepted; image input is not enabled in this engine yet)\n"
    "  --parallel N             conversations at once (only 1 supported)\n"
    "  --drafting MODE          accepted (no drafting in this engine)\n"
    "  --ablate F | --ablate-default on|off   accepted (no ablation direction in this engine)\n"
    "  --layer-split L          accepted (llama.cpp splits the layers itself: --tensor-split)\n"
    "  --reserve-gb F           accepted (ignored)\n"
    "  --info                   print what the model loader sees and exit\n"
    "  --version, --help        the version and Attribution Notice, or this text\n"
    "  --licence, --license     the engine's licence in full\n";

static bool parse_args(int argc, char ** argv, options & o, std::string & err) {

    for (int i = 0; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--serve") { o.serve = true; continue; }
        if (a == "--info") { o.info = true; continue; }
        if (a == "--help" || a == "-h") { o.help = true; continue; }
        if (a == "--version") { o.version = true; continue; }
        if (a == "--licence" || a == "--license") { o.licence = true; continue; }
        if (a == "--no-vision") { continue; }
        if (a == "--ablate-default") { if (i + 1 < argc) { ++i; } continue; }
        if (a == "--ablate" || a == "--ablate-layer" || a == "--ablate-scale" || a == "--mtp") {
            if (i + 1 < argc) { ++i; }
            continue;
        }
        if (a == "--backend") { if (i + 1 < argc) { ++i; } continue; }        // cuda or cpu: llama.cpp decides itself
        if (a == "--drafting" || a == "--draft" || a == "--spec-min-p" || a == "--prompt-cache" || a == "--mixed-gpus") {
            if (i + 1 < argc) { ++i; }
            continue;
        }
        if (a == "--layer-split") { if (i + 1 < argc) { ++i; } continue; }    // llama.cpp splits: --tensor-split
        if (a == "--reserve-gb") { if (i + 1 < argc) { ++i; } continue; }
        if (a == "--mmproj") { if (i + 1 < argc) { o.mmproj = argv[++i]; } continue; }
        if (a == "--swa-full") {
            if (i + 1 < argc) { std::string v = argv[++i]; o.swa_full = (v == "on" || v == "1" || v == "true"); }
            continue;
        }
        if (a == "--model" || a == "--gguf" || a == "-m") { if (i + 1 < argc) { o.model = argv[++i]; } else { err = "--model needs a file"; return false; } continue; }
        if (a == "--max-context" || a == "--ctx") {
            long long v = 0;
            if (i + 1 >= argc || !to_int(argv[++i], v) || v <= 0) { err = "--max-context needs a positive number"; return false; }
            o.max_context = v;
            continue;
        }
        if (a == "--kv") {
            if (i + 1 >= argc) { err = "--kv needs a format"; return false; }
            o.kv = argv[++i];
            if (o.kv == "auto") { o.kv = "f16"; }
            if (o.kv != "f16" && o.kv != "q8" && o.kv != "q4") { err = "--kv: f16, q8 or q4"; return false; }
            continue;
        }
        if (a == "--gpus") { if (i + 1 < argc) { o.gpus = argv[++i]; } continue; }
        if (a == "--tensor-split") { if (i + 1 < argc) { o.tensor_split = argv[++i]; } continue; }
        if (a == "--ngl" || a == "--gpu-layers") {
            long long v = 0;
            if (i + 1 >= argc || !to_int(argv[++i], v)) { err = a + " needs a number"; return false; }
            o.ngl = (int) v;
            continue;
        }
        if (a == "--prefill-chunk") {
            long long v = 0;
            if (i + 1 >= argc || !to_int(argv[++i], v) || v < 1) { err = "--prefill-chunk needs a positive number"; return false; }
            o.chunk = (int) v;
            continue;
        }
        if (a == "--ubatch") {
            long long v = 0;
            if (i + 1 >= argc || !to_int(argv[++i], v) || v < 1) { err = "--ubatch needs a positive number"; return false; }
            o.ubatch = (int) v;
            continue;
        }
        if (a == "--cpu-threads" || a == "--threads") {
            long long v = 0;
            if (i + 1 >= argc || !to_int(argv[++i], v) || v < 0) { err = a + " needs a number"; return false; }
            o.threads = (int) v;
            continue;
        }
        if (a == "--flash-attn") {
            if (i + 1 < argc) { o.flash_attn = argv[++i]; }
            continue;
        }
        if (a == "--parallel") {
            long long v = 0;
            if (i + 1 >= argc || !to_int(argv[++i], v) || v < 1) { err = "--parallel needs a number from 1 up"; return false; }
            o.parallel = (int) v;
            continue;
        }
        err = "unknown argument '" + a + "' (maya-glimmer --help lists the flags)";
        return false;
    }
    return true;
}

static const char * LICENCE_TEXT =
    "Project Maya Attribution License 1.0\n"
    "\n"
    "maya-glimmer (Project Maya - glimmer) is distributed under the Project Maya Attribution License 1.0 (see\n"
    "LICENSE in the Project Maya repository). The model graph it runs is llama.cpp's ggml implementation of the\n"
    "muse-glimmer architecture (third_party/llama.cpp, MIT License). Muse Glimmer 1.5 is a model by Meta\n"
    "Superintelligence Labs, released under the Apache License 2.0.\n";

// ---------------------------------------------------------------------------------------------------------------
// the engine state
struct engine_state {
    int                   chunk = 2048;
    int                   ubatch = 512;
    llama_model *         model = nullptr;
    llama_context *       ctx = nullptr;
    const llama_vocab *   vocab = nullptr;
    int32_t               n_vocab = 0;
    llama_batch           batch{};
    int                   batch_cap = 0;
    std::vector<llama_token> seq;   // prompt + generated tokens the KV cache holds (sequence 0)

    // the queue of stdin lines (a reader thread feeds it; the generation loop drains STOP between steps)
    std::mutex              q_mu;
    std::condition_variable q_cv;
    std::deque<std::string> q;
    std::atomic<bool>       q_eof{false};
};

static void stdin_reader(engine_state * S) {
    std::string line;
    for (;;) {
        if (!std::getline(std::cin, line)) { break; }
        while (!line.empty() && (line.back() == '\r' || line.back() == '\n')) { line.pop_back(); }
        {
            std::lock_guard<std::mutex> lk(S->q_mu);
            S->q.push_back(std::move(line));
        }
        S->q_cv.notify_one();
    }
    {
        std::lock_guard<std::mutex> lk(S->q_mu);
        S->q_eof = true;
    }
    S->q_cv.notify_one();
}

// blocks until a line arrives; returns false at end of input
static bool next_line(engine_state * S, std::string & out) {
    std::unique_lock<std::mutex> lk(S->q_mu);
    S->q_cv.wait(lk, [&] { return !S->q.empty() || S->q_eof.load(); });
    if (S->q.empty()) { return false; }
    out = std::move(S->q.front());
    S->q.pop_front();
    return true;
}

// while a request runs: drain lines queued since the last check. Returns true when the request must end
// (STOP or PAUSE), sets quit when QUIT was read.
static bool poll_interrupt(engine_state * S, bool & quit) {
    bool stop = false;
    std::deque<std::string> local;
    {
        std::lock_guard<std::mutex> lk(S->q_mu);
        local.swap(S->q);
    }
    for (const auto & l : local) {
        if (l == "STOP" || l == "PAUSE") { stop = true; }
        else if (l == "QUIT") { quit = true; stop = true; }
        // a GEN while one runs cannot happen with one conversation: ignore
    }
    return stop;
}

// ---------------------------------------------------------------------------------------------------------------
// the sampler (greedy argmax, or temperature / top_k / top_p / min_p with llama.cpp's penalty keys)
struct samp_params {
    double   temperature = 0.0;
    double   top_p = 1.0;
    int      top_k = 0;
    double   min_p = 0.0;
    long long seed = -1;
    double   penalty_repeat = 1.0;
    double   penalty_freq = 0.0;
    double   penalty_present = 0.0;
    int      penalty_last_n = 64;
    // the thinking budget: after `think_budget` generated tokens, if `think_end` was not written, write it
    long long think_budget = -1;
    int       think_end = -1;
    int       think_end_also = -1;

    bool penalties_on() const {
        return penalty_last_n != 0 && (penalty_repeat != 1.0 || penalty_freq != 0.0 || penalty_present != 0.0);
    }
};

static const float * logits_row(engine_state * S) {
    const float * logits = llama_get_logits_ith(S->ctx, -1);
    if (!logits) { logits = llama_get_logits(S->ctx); }
    return logits;
}

static llama_token sample_token(engine_state * S, const samp_params & sp, std::mt19937 & rng,
                                const std::vector<llama_token> & recent) {
    const int n = S->n_vocab;
    const float * src = logits_row(S);
    std::vector<float> v(src, src + n);

    if (sp.penalties_on()) {
        const int win = sp.penalty_last_n < 0 ? (int) recent.size() : std::min<int>((int) recent.size(), sp.penalty_last_n);
        // count + apply in llama.cpp's way: repeat penalty scales, freq/present subtract
        std::vector<std::pair<llama_token, int>> counts;
        for (int i = (int) recent.size() - win; i < (int) recent.size(); ++i) { counts.emplace_back(recent[(size_t) i], 1); }
        std::sort(counts.begin(), counts.end());
        for (size_t a = 0; a < counts.size();) {
            size_t b = a;
            while (b < counts.size() && counts[b].first == counts[a].first) { ++b; }
            const llama_token t = counts[a].first;
            const int c = (int) (b - a);
            if (t >= 0 && t < n) {
                if (sp.penalty_repeat != 1.0) {
                    if (v[(size_t) t] <= 0) { v[(size_t) t] = (float) (v[(size_t) t] * sp.penalty_repeat); }
                    else                    { v[(size_t) t] = (float) (v[(size_t) t] / sp.penalty_repeat); }
                }
                if (sp.penalty_freq != 0.0)    { v[(size_t) t] = (float) (v[(size_t) t] - sp.penalty_freq * c); }
                if (sp.penalty_present != 0.0) { v[(size_t) t] = (float) (v[(size_t) t] - sp.penalty_present); }
            }
            a = b;
        }
    }

    if (sp.temperature <= 0.0) {  // greedy
        int best = 0;
        for (int i = 1; i < n; ++i) { if (v[(size_t) i] > v[(size_t) best]) { best = i; } }
        return (llama_token) best;
    }

    // order by logit, top_k, then temperature, then top_p, then min_p
    std::vector<int> idx(n);
    for (int i = 0; i < n; ++i) { idx[(size_t) i] = i; }
    std::partial_sort(idx.begin(), idx.begin() + std::min<int>(n, sp.top_k > 0 ? sp.top_k : n), idx.end(),
                      [&](int a, int b) { return v[(size_t) a] > v[(size_t) b]; });
    const int k = sp.top_k > 0 ? std::min<int>(n, sp.top_k) : n;
    const double mx = v[(size_t) idx[0]];
    std::vector<double> p((size_t) k);
    double z = 0.0;
    for (int i = 0; i < k; ++i) { p[(size_t) i] = std::exp((v[(size_t) idx[(size_t) i]] - mx) / sp.temperature); z += p[(size_t) i]; }
    for (int i = 0; i < k; ++i) { p[(size_t) i] /= z; }
    // top_p: keep the smallest prefix whose mass reaches top_p
    int keep = k;
    if (sp.top_p < 1.0) {
        double c = 0.0;
        keep = 1;
        for (; keep < k; ++keep) { c += p[(size_t) (keep - 1)]; if (c >= sp.top_p) { break; } }
    }
    // min_p: drop everything below min_p * p_max
    if (sp.min_p > 0.0 && keep > 1) {
        const double floor = sp.min_p * p[0];
        int kk = 1;
        while (kk < keep && p[(size_t) kk] >= floor) { ++kk; }
        keep = kk;
    }
    double tot = 0.0;
    for (int i = 0; i < keep; ++i) { tot += p[(size_t) i]; }
    std::uniform_real_distribution<double> uni(0.0, 1.0);
    double r = uni(rng) * tot;
    for (int i = 0; i < keep; ++i) {
        r -= p[(size_t) i];
        if (r <= 0.0) { return (llama_token) idx[(size_t) i]; }
    }
    return (llama_token) idx[(size_t) (keep - 1)];
}

// ---------------------------------------------------------------------------------------------------------------
// decode: one token (or a chunk) through llama.cpp. positions are given explicitly (sequence 0)
static bool decode_chunk(engine_state * S, const std::vector<llama_token> & ids, int off, int n, bool want_logits) {
    if (n <= 0) { return true; }
    if (n > S->batch_cap) { return false; }
    llama_batch & b = S->batch;
    b.n_tokens = n;
    for (int i = 0; i < n; ++i) {
        b.token[(size_t) i]    = ids[(size_t) (off + i)];
        b.pos[(size_t) i]      = (llama_pos) (off + i);
        b.n_seq_id[(size_t) i] = 1;
        b.seq_id[(size_t) i][0] = 0;
        b.logits[(size_t) i]   = (want_logits && i == n - 1) ? 1 : 0;
    }
    const int rc = llama_decode(S->ctx, b);
    if (rc != 0) {
        say(fmt("maya-glimmer: llama_decode failed (%d) at position %d (%d tokens)", rc, off, n));
        return false;
    }
    return true;
}

// ---------------------------------------------------------------------------------------------------------------
// one GEN request
static void handle_gen(engine_state * S, const std::string & line, bool & quit) {
    // GEN <max_new> [key=value ...] <ids comma separated>
    std::vector<std::string> toks;
    {
        size_t a = 0;
        while (a < line.size()) {
            while (a < line.size() && line[a] == ' ') { ++a; }
            size_t b = a;
            while (b < line.size() && line[b] != ' ') { ++b; }
            if (b > a) { toks.push_back(line.substr(a, b - a)); }
            a = b;
        }
    }
    if (toks.size() < 3) {
        emit("ERR GEN line is too short\nDONE 0 0 0.0 0.0 cancel 0 0 0 0 0\n");
        return;
    }
    long long max_new = 0;
    if (!to_int(toks[1], max_new) || max_new < 1) {
        emit("ERR GEN max_new is not a number\nDONE 0 0 0.0 0.0 cancel 0 0 0 0 0\n");
        return;
    }
    samp_params sp;
    size_t ti = 2;
    for (; ti < toks.size(); ++ti) {
        const std::string & t = toks[ti];
        const size_t eq = t.find('=');
        if (eq == std::string::npos) { break; }
        const std::string k = t.substr(0, eq), v = t.substr(eq + 1);
        double d = 0;
        long long i64 = 0;
        if (k == "temperature") { if (to_double(v, d)) { sp.temperature = d; } }
        else if (k == "top_p") { if (to_double(v, d)) { sp.top_p = d; } }
        else if (k == "top_k") { if (to_int(v, i64)) { sp.top_k = (int) i64; } }
        else if (k == "min_p") { if (to_double(v, d)) { sp.min_p = d; } }
        else if (k == "seed") { if (to_int(v, i64)) { sp.seed = i64; } }
        else if (k == "penalty_repeat") { if (to_double(v, d)) { sp.penalty_repeat = d; } }
        else if (k == "penalty_freq") { if (to_double(v, d)) { sp.penalty_freq = d; } }
        else if (k == "penalty_present") { if (to_double(v, d)) { sp.penalty_present = d; } }
        else if (k == "penalty_last_n") { if (to_int(v, i64)) { sp.penalty_last_n = (int) i64; } }
        else if (k == "think_budget") { if (to_int(v, i64)) { sp.think_budget = i64; } }
        else if (k == "think_end") { if (to_int(v, i64)) { sp.think_end = (int) i64; } }
        else if (k == "think_end_also") { if (to_int(v, i64)) { sp.think_end_also = (int) i64; } }
        // any other key (spec=, logprobs=, ablate=, cvec=, starts=, suffix_draft=, ...) is ignored
    }
    if (ti >= toks.size()) {
        emit("ERR GEN carries no token ids\nDONE 0 0 0.0 0.0 cancel 0 0 0 0 0\n");
        return;
    }
    std::vector<llama_token> ids;
    {
        const std::string & s = toks[ti];
        size_t a = 0;
        while (a <= s.size()) {
            size_t b = s.find(',', a);
            if (b == std::string::npos) { b = s.size(); }
            if (b > a) {
                long long v = 0;
                if (!to_int(s.substr(a, b - a), v)) {
                    emit("ERR GEN token ids are malformed\nDONE 0 0 0.0 0.0 cancel 0 0 0 0 0\n");
                    return;
                }
                ids.push_back((llama_token) v);
            }
            if (b == s.size()) { break; }
            a = b + 1;
        }
    }
    const int n_prompt = (int) ids.size();
    if (n_prompt <= 0) {
        emit("ERR GEN carries an empty prompt\nDONE 0 0 0.0 0.0 cancel 0 0 0 0 0\n");
        return;
    }
    const long long n_ctx = (long long) llama_n_ctx(S->ctx);
    if ((long long) n_prompt + max_new > n_ctx) {
        emit(fmt("ERR the prompt's %lld tokens and max_new %lld do not fit the context of %lld positions\n"
                 "DONE 0 %lld 0.0 0.0 cancel 0 0 0 0 0\n", (long long) n_prompt, max_new, n_ctx, (long long) n_prompt));
        return;
    }

    // ----- prefix reuse: the longest prefix the KV cache already holds (the conversation cache) -----
    int reused = 0;
    {
        const int lim = (int) std::min<size_t>(S->seq.size(), ids.size());
        while (reused < lim && S->seq[(size_t) reused] == ids[(size_t) reused]) { ++reused; }
        if (reused < (int) S->seq.size()) {
            llama_memory_t mem = llama_get_memory(S->ctx);
            llama_memory_seq_rm(mem, 0, (llama_pos) reused, -1);
            S->seq.resize((size_t) reused);
        }
    }

    const double t0 = now_ms();
    int done = 0;

    // ----- prompt -----
    while (reused + done < n_prompt) {
        const int off = reused + done;
        const int n = std::min<int>(S->chunk, n_prompt - off);
        if (!decode_chunk(S, ids, off, n, true)) {
            emit("ERR prompt decode failed\nDONE 0 " + std::to_string(n_prompt) + " 0.0 0.0 cancel 0 0 0 0 0\n");
            return;
        }
        done += n;
        S->seq.assign(ids.begin(), ids.begin() + off + n);
        const double ms = now_ms() - t0;
        emit(fmt("PP %lld %lld %s %s %lld\n", (long long) (reused + done), (long long) n_prompt, fmt("%.1f", ms).c_str(),
                 fmt("%.1f", ms > 0.0 ? (double) done * 1000.0 / ms : 0.0).c_str(), (long long) reused));
        if (poll_interrupt(S, quit)) {
            emit("DONE 0 " + std::to_string(n_prompt) + " 0.0 0.0 cancel 0 0 0 0 0\n");
            return;
        }
    }
    const double prompt_ms = now_ms() - t0;
    const double t_dec = now_ms();

    // ----- decode -----
    std::mt19937 rng(sp.seed >= 0 ? (uint32_t) sp.seed : std::random_device{}());
    long long n_gen = 0;
    std::string finish;
    int force_next = -1;      // a token the engine must write (think_budget)
    bool think_closed = false;
    bool pending = false;     // the last sampled token is in S->seq but not in the KV cache yet (popped below)
    std::vector<llama_token> recent;  // generated tokens for the penalties (the prompt's tail is added once)
    {
        const int w = sp.penalty_last_n < 0 ? n_prompt : std::min<int>(n_prompt, sp.penalty_last_n);
        if (sp.penalties_on() && w > 0) { recent.assign(ids.end() - w, ids.end()); }
    }
    while (n_gen < max_new) {
        llama_token tok = -1;
        if (force_next >= 0) {
            tok = (llama_token) force_next;
            force_next = -1;
        } else {
            if (sp.think_budget > 0 && !think_closed && n_gen == sp.think_budget) {
                // the budget is spent and think_end did not come: write it now (PROTOCOL 6.2)
                if (sp.think_end >= 0) { tok = (llama_token) sp.think_end; think_closed = true; }
                else { tok = sample_token(S, sp, rng, recent); }
            } else {
                tok = sample_token(S, sp, rng, recent);
            }
        }
        if (tok < 0 || tok >= S->n_vocab) { finish = "cancel"; break; }
        if (tok == sp.think_end || (sp.think_end_also >= 0 && tok == sp.think_end_also)) { think_closed = true; }
        emit(fmt("T %d\n", (int) tok));
        S->seq.push_back(tok);
        recent.push_back(tok);
        ++n_gen;
        pending = true;
        if (llama_vocab_is_eog(S->vocab, tok)) { finish = "stop"; break; }
        if (n_gen >= max_new) { finish = "length"; break; }
        if (poll_interrupt(S, quit)) { finish = "cancel"; break; }
        // the next step decodes this token and asks for the logits of it
        if (!decode_chunk(S, S->seq, (int) S->seq.size() - 1, 1, true)) {
            finish = "cancel";
            break;
        }
        pending = false;
        if (poll_interrupt(S, quit)) { finish = "cancel"; break; }
    }
    if (pending && !S->seq.empty()) { S->seq.pop_back(); }   // (keep S->seq exactly what the KV cache holds)
    if (finish.empty()) { finish = "length"; }
    const double decode_ms = now_ms() - t_dec;
    say(fmt("glimmer serve: prompt %lld tokens (%lld reused) in %.1f ms, %.1f tok/s; decode %lld tokens in %.1f ms, "
            "%.1f tok/s; %s", (long long) n_prompt, (long long) reused, prompt_ms,
            prompt_ms > 0.0 ? (double) done * 1000.0 / prompt_ms : 0.0, n_gen, decode_ms,
            decode_ms > 0.0 ? (double) n_gen * 1000.0 / decode_ms : 0.0, finish.c_str()));
    emit(fmt("DONE %lld %lld %.1f %.1f %s 0 0 %lld 0 0\n", n_gen, (long long) n_prompt, prompt_ms, decode_ms,
             finish.c_str(), (long long) reused));
}

// ---------------------------------------------------------------------------------------------------------------
// model + context
static bool load_model(engine_state * S, const options & o, std::string & err) {
    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = o.ngl;
    mp.split_mode   = LLAMA_SPLIT_MODE_LAYER;

    // tensor_split: equal on every device unless given ("0.5,0.5")
    static std::vector<float> ts;
    if (!o.tensor_split.empty()) {
        size_t a = 0;
        while (a <= o.tensor_split.size()) {
            size_t b = o.tensor_split.find(',', a);
            if (b == std::string::npos) { b = o.tensor_split.size(); }
            double d = 0;
            if (b > a && to_double(o.tensor_split.substr(a, b - a), d)) { ts.push_back((float) d); }
            if (b == o.tensor_split.size()) { break; }
            a = b + 1;
        }
        if (!ts.empty()) { mp.tensor_split = ts.data(); }
    }

    S->model = llama_model_load_from_file(o.model.c_str(), mp);
    if (!S->model) {
        err = "could not load the model: " + o.model;
        return false;
    }
    S->vocab   = llama_model_get_vocab(S->model);
    S->n_vocab = llama_vocab_n_tokens(S->vocab);

    llama_context_params cp = llama_context_default_params();
    cp.n_ctx          = (uint32_t) (o.max_context > 0 ? o.max_context : llama_model_n_ctx_train(S->model));
    cp.n_batch        = (uint32_t) std::max(o.chunk, o.ubatch);
    cp.n_ubatch       = (uint32_t) o.ubatch;
    cp.n_seq_max      = 1;
    cp.n_threads      = o.threads;
    cp.n_threads_batch = o.threads;
    cp.flash_attn_type = (o.flash_attn == "off") ? LLAMA_FLASH_ATTN_TYPE_DISABLED
                         : (o.flash_attn == "on") ? LLAMA_FLASH_ATTN_TYPE_ENABLED : LLAMA_FLASH_ATTN_TYPE_AUTO;
    cp.swa_full        = o.swa_full;
    cp.offload_kqv     = true;
    if (o.kv == "q8") { cp.type_k = GGML_TYPE_Q8_0; cp.type_v = GGML_TYPE_Q8_0; }
    else if (o.kv == "q4") { cp.type_k = GGML_TYPE_Q4_0; cp.type_v = GGML_TYPE_Q4_0; }

    S->ctx = llama_init_from_model(S->model, cp);
    if (!S->ctx) {
        err = "could not create the context";
        return false;
    }

    S->chunk = o.chunk;
    S->ubatch = o.ubatch;
    S->batch = llama_batch_init(std::max(o.chunk, 1), 0, 1);
    S->batch_cap = std::max(o.chunk, 1);
    return true;
}

// ---------------------------------------------------------------------------------------------------------------
int main(int argc, char ** argv) {
    options o;
    std::string err;
    if (!parse_args(argc - 1, argv + 1, o, err)) {
        say("maya-glimmer: error: " + err);
        return 2;
    }
    if (o.help) {
        std::fputs(USAGE, stdout);
        return 0;
    }
    if (o.version) {
        std::printf("maya-glimmer %s\nMuse Glimmer 1.5 30B engine (Project Maya - glimmer) - llama.cpp muse-glimmer graph\n",
                    GLIMMER_VERSION);
        return 0;
    }
    if (o.licence) {
        std::fputs(LICENCE_TEXT, stdout);
        return 0;
    }
    if (o.model.empty()) {
        say("maya-glimmer: error: --model is needed (maya-glimmer --help)");
        return 2;
    }
    if (!o.serve && !o.info) {
        say("maya-glimmer: error: nothing to do: give --serve (the stdio protocol) or --info");
        return 2;
    }
    if (o.parallel > 1) {
        say("maya-glimmer: --parallel > 1 is not supported in this engine: one conversation at a time");
    }

    // llama.cpp's own log goes to stderr (stdout is the protocol)
    llama_log_set([](ggml_log_level, const char * text, void *) {
        if (text) { std::fputs(text, stderr); }
    }, nullptr);
    llama_backend_init();

    static engine_state S;
    if (!load_model(&S, o, err)) {
        say("maya-glimmer: error: " + err);
        return 1;
    }

    if (o.info) {
        std::printf("maya-glimmer %s\nmodel %s\narch muse-glimmer\nn_ctx %d\nn_ctx_train %d\nn_vocab %d\n"
                    "eos %d\nsize %llu\n",
                    GLIMMER_VERSION, o.model.c_str(), (int) llama_n_ctx(S.ctx), (int) llama_model_n_ctx_train(S.model),
                    (int) S.n_vocab, (int) llama_vocab_eos(S.vocab), (unsigned long long) llama_model_size(S.model));
        return 0;
    }

    // ----- the protocol: INFO, READY, then the request loop -----
    const int n_ctx = (int) llama_n_ctx(S.ctx);
    emit(fmt("INFO engine=%s engine_kind=glimmer arch=muse-glimmer context=%d kv=%s cpu_threads=%d backend=cuda "
             "vocab=%d eos=%d\n", GLIMMER_VERSION, n_ctx, o.kv.c_str(), o.threads, (int) S.n_vocab,
             (int) llama_vocab_eos(S.vocab)));
    if (!o.mmproj.empty()) {
        say("maya-glimmer: " + o.mmproj + ": image input is not enabled in this engine yet (text only)");
    }
    say(fmt("maya-glimmer: session is up (serve, context %d)", n_ctx));
    emit(fmt("READY %d stop\n", n_ctx));

    std::thread reader(stdin_reader, &S);
    reader.detach();

    bool quit = false;
    std::string line;
    while (!quit && next_line(&S, line)) {
        if (line.empty()) { continue; }
        if (line == "QUIT") { quit = true; break; }
        if (line == "STOP" || line == "PAUSE") { continue; }  // idle: nothing to stop
        if (line.rfind("GENI ", 0) == 0) {
            emit("ERR image prompts (GENI) are not enabled in this engine yet\nDONE 0 0 0.0 0.0 cancel 0 0 0 0 0\n");
            continue;
        }
        if (line.rfind("GEN ", 0) == 0) {
            handle_gen(&S, line, quit);
            continue;
        }
        // unknown control line: ignore (the server tolerates it)
    }

    llama_batch_free(S.batch);
    llama_free(S.ctx);
    llama_model_free(S.model);
    llama_backend_free();
    return 0;
}

