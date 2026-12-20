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
#include "llama-ext.h"     // staging API: DFlash target-layer inputs / nextn selector lattice (third_party/llama.cpp/src)
#include "ggml-backend.h"
#include "mtmd.h"          // the vision projector (llama.cpp's mtmd library: the ViT-G/14 mmproj)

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
    std::string draft;                // Muse Glimmer DFlash drafter GGUF (empty: no speculative decoding)
    int         draft_n = -1;         // draft tokens per block (default: the drafter's block_size - 1)
    std::string drafting = "auto";    // auto | off
    int         slots = 4;            // conversation slots: KV caches kept, matched by prompt prefix (LRU beyond)
    int         stat_every = 8;       // a STAT line every N generated tokens (0: none) - the Monitor's live figures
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
    "  --mmproj F               the vision projector GGUF (mmproj-*.gguf): reads pictures through llama.cpp's mtmd\n"
    "                           tower, on the CPU (the GPUs hold the model)\n"
    "  --draft F                DFlash drafter GGUF (dflash-Muse-Glimmer-1.5-30B-*.gguf): speculative decoding\n"
    "  --draft-n N              draft tokens per block, 1..block_size-1 (default: block_size-1)\n"
    "  --drafting auto|off      use the --draft drafter, or decode plain tokens (default auto)\n"
    "  --slots N                conversation caches kept for prefix reuse across sessions (default 4, 1..8)\n"
    "  --stat-every N           a STAT line (live decode rate, DFlash2 drafts kept) every N tokens (default 8, 0: none)\n"
    "  --parallel N             conversations at once (only 1 supported)\n"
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
        if (a == "--drafting") { if (i + 1 < argc) { o.drafting = argv[++i]; } continue; }
        if (a == "--draft" || a == "--draft-model") {
            if (i + 1 < argc) { o.draft = argv[++i]; } else { err = a + " needs a file"; return false; }
            continue;
        }
        if (a == "--draft-n") {
            long long v = 0;
            if (i + 1 >= argc || !to_int(argv[++i], v) || v < 0) { err = "--draft-n needs a number from 0 up"; return false; }
            o.draft_n = (int) v;
            continue;
        }
        if (a == "--spec-min-p" || a == "--prompt-cache" || a == "--mixed-gpus") {
            if (i + 1 < argc) { ++i; }
            continue;
        }
        if (a == "--slots") {
            long long v = 0;
            if (i + 1 >= argc || !to_int(argv[++i], v) || v < 1 || v > 8) { err = "--slots needs a number from 1 to 8"; return false; }
            o.slots = (int) v;
            continue;
        }
        if (a == "--stat-every") {
            long long v = 0;
            if (i + 1 >= argc || !to_int(argv[++i], v) || v < 0) { err = "--stat-every needs a number from 0 up"; return false; }
            o.stat_every = (int) v;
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
struct draft_state {
    bool                 enabled = false;
    llama_model *        model = nullptr;          // the DFlash drafter (2.8B: 5 layers, SWA 2048, block diffusion)
    llama_context *      ctx = nullptr;
    const llama_vocab *  vocab = nullptr;
    int                  n_embd_dec = 0;           // drafter hidden size (selector lattice row width)
    int                  n_embd_tgt = 0;           // target hidden size
    int                  n_embd_enc = 0;           // target_layers_n * n_embd_tgt (the drafter's injected input)
    const int32_t *      target_layers = nullptr;
    uint32_t             target_layers_n = 0;
    int                  block_size = 16;
    int                  selector_top_k = 0;       // DFlash2's selector lattice (0: plain DFlash)
    int                  n_max = 0;                // draft tokens per block
    int                  n_batch = 0;              // drafter context batch (also the injection chunk)
    llama_token          mask_token = 0;
    bool                 is_dflash2 = false;
    bool                 causal_attn = false;
    llama_batch          noise{};                  // [anchor, mask * n_draft]
    llama_batch          inject{};                 // draft KV injection (embd = concatenated target layer inputs)
};

struct engine_state {
    int                   chunk = 2048;
    int                   ubatch = 512;
    int                   stat_every = 8;    // a STAT line every N generated tokens (0: none)
    llama_model *         model = nullptr;
    llama_context *       ctx = nullptr;
    const llama_vocab *   vocab = nullptr;
    int32_t               n_vocab = 0;
    llama_batch           batch{};
    int                   batch_cap = 0;
    struct conv_slot {
        std::vector<llama_token> toks;   // the prompt + generated tokens this conversation's KV cache holds
        std::vector<uint8_t> tgt_state;  // parked target KV state (llama_state_seq_get_data, sequence 0)
        std::vector<uint8_t> dft_state;  // parked drafter KV state
        bool parked = false;
        uint64_t used = 0;               // last use (LRU eviction)
        std::string pic_sig;             // the pictures the cached prefix's image rows were decoded with ("" : none)
        int pic_start = -1;              // the first of those pictures' first image token (-1: none)
    };
    std::vector<conv_slot> slots;        // conversation caches: the active one in the KV context, the others parked in RAM
    int n_slots = 1;
    int active_slot = -1;
    uint64_t clock = 0;
    draft_state           draft;
    mtmd_context *        mctx = nullptr;   // the vision projector (--mmproj), nullptr: text only
    int                   cpu_layers = 0;   // model layers the start left on the CPU (--gpu-layers < all)
    // the Monitor's map of the GPUs (VRAM lines): each GPU's free bytes before the target model loaded (llama.cpp's
    // default layer split weighs the devices by them) and --tensor-split as given (empty: by free memory)
    std::vector<size_t> gpu_free_before;
    std::vector<float>  split;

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

static llama_token sample_row(const float * src, int n, const samp_params & sp, std::mt19937 & rng,
                              const std::vector<llama_token> & recent) {
    static std::vector<float> vb;
    static std::vector<std::pair<float, int>> cand;
    static std::vector<double> p;
    const float * v = src;

    if (sp.penalties_on()) {
        vb.assign(src, src + n);
        v = vb.data();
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
                    if (vb[(size_t) t] <= 0) { vb[(size_t) t] = (float) (vb[(size_t) t] * sp.penalty_repeat); }
                    else                     { vb[(size_t) t] = (float) (vb[(size_t) t] / sp.penalty_repeat); }
                }
                if (sp.penalty_freq != 0.0)    { vb[(size_t) t] = (float) (vb[(size_t) t] - sp.penalty_freq * c); }
                if (sp.penalty_present != 0.0) { vb[(size_t) t] = (float) (vb[(size_t) t] - sp.penalty_present); }
            }
            a = b;
        }
    }

    if (sp.temperature <= 0.0) {  // greedy
        int best = 0;
        for (int i = 1; i < n; ++i) { if (v[i] > v[best]) { best = i; } }
        return (llama_token) best;
    }

    // order by logit, top_k, then temperature, then top_p, then min_p
    // (top-k by nth_element over (logit, id) pairs: ~10x faster than a partial sort over 202k ids per token)
    const int k = sp.top_k > 0 ? std::min<int>(n, sp.top_k) : n;
    cand.resize((size_t) n);
    for (int i = 0; i < n; ++i) { cand[(size_t) i] = { v[i], i }; }
    const auto by_logit = [](const std::pair<float, int> & a, const std::pair<float, int> & b) {
        return a.first > b.first;
    };
    if (k < n) {
        std::nth_element(cand.begin(), cand.begin() + k, cand.end(), by_logit);
    }
    std::sort(cand.begin(), cand.begin() + k, by_logit);
    const double mx = cand[0].first;
    p.resize((size_t) k);
    double z = 0.0;
    for (int i = 0; i < k; ++i) { p[(size_t) i] = std::exp((cand[(size_t) i].first - mx) / sp.temperature); z += p[(size_t) i]; }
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
        if (r <= 0.0) { return (llama_token) cand[(size_t) i].second; }
    }
    return (llama_token) cand[(size_t) (keep - 1)].second;
}

static llama_token sample_token(engine_state * S, const samp_params & sp, std::mt19937 & rng,
                                const std::vector<llama_token> & recent) {
    return sample_row(logits_row(S), S->n_vocab, sp, rng, recent);
}

// ---------------------------------------------------------------------------------------------------------------
// decode: one token (or a chunk) through llama.cpp. positions are given explicitly (sequence 0)
static bool decode_chunk(engine_state * S, const std::vector<llama_token> & ids, int off, int n, bool want_logits,
                         llama_seq_id seq) {
    if (n <= 0) { return true; }
    if (n > S->batch_cap) { return false; }
    llama_batch & b = S->batch;
    b.n_tokens = n;
    for (int i = 0; i < n; ++i) {
        b.token[(size_t) i]    = ids[(size_t) (off + i)];
        b.pos[(size_t) i]      = (llama_pos) (off + i);
        b.n_seq_id[(size_t) i] = 1;
        b.seq_id[(size_t) i][0] = seq;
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
// DFlash speculative decoding: the drafter (2.8B, 5 layers, SWA 2048, block diffusion) reads the target model's
// layer inputs (target_layers: 2, 14, 26, 38, 50) into its own KV cache, drafts a whole block of tokens in one
// forward pass, and the target verifies the block in one batched decode.  The target still samples every emitted
// token itself (greedy or sampled), so the output distribution is the target's own; the drafter only saves decodes.
static bool load_draft(engine_state * S, const options & o, const llama_model_params & mp, std::string & err) {
    if (o.draft.empty() || o.drafting == "off" || o.drafting == "none" || o.drafting == "0" ||
        o.drafting == "false") {
        return true;                                   // (no drafter, or --drafting off)
    }
    draft_state & D = S->draft;
    if (o.draft_n == 0) {
        return true;                                   // (--draft-n 0: drafting off)
    }
    llama_model_params dmp = llama_model_default_params();
    dmp.n_gpu_layers = o.ngl;
    dmp.split_mode   = mp.split_mode;
    dmp.tensor_split = mp.tensor_split;
    // the drafter on one GPU: its 6 layers split across two cards cost a cross-device copy and sync on every draft
    // pass; take the card with the most free memory now (the target model and context are already loaded)
    static std::vector<ggml_backend_dev_t> ddevs;
    {
        ggml_backend_dev_t best = nullptr, any = nullptr;
        size_t best_free = 0, any_free = 0;
        bool first_gpu = true;                      // (GPU 0 usually draws the desktop: prefer another card when there is one)
        for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
            ggml_backend_dev_t dev = ggml_backend_dev_get(i);
            if (ggml_backend_dev_type(dev) != GGML_BACKEND_DEVICE_TYPE_GPU) { continue; }
            size_t fr = 0, tot = 0;
            ggml_backend_dev_memory(dev, &fr, &tot);
            if (!any || fr > any_free) { any = dev; any_free = fr; }
            if (!first_gpu && (!best || fr > best_free)) { best = dev; best_free = fr; }
            first_gpu = false;
        }
        if (!best) { best = any; }
        if (best) {
            ddevs.clear();
            ddevs.push_back(best);
            ddevs.push_back(nullptr);
            dmp.devices = ddevs.data();
            dmp.split_mode = LLAMA_SPLIT_MODE_LAYER;
        }
    }
    D.model = llama_model_load_from_file(o.draft.c_str(), dmp);
    if (!D.model) {
        err = "could not load the draft model: " + o.draft;
        return false;
    }
    D.vocab         = llama_model_get_vocab(D.model);
    D.n_embd_dec    = (int) llama_model_n_embd(D.model);
    D.n_embd_tgt    = (int) llama_model_n_embd(S->model);
    D.target_layers = llama_model_target_layer_ids(D.model);
    D.target_layers_n = llama_model_target_layer_ids_n(D.model);
    if (!D.target_layers || D.target_layers_n == 0) {
        err = "draft model has no target_layers: " + o.draft;
        return false;
    }
    if ((int) llama_vocab_n_tokens(D.vocab) != S->n_vocab) {
        err = "draft model's vocabulary differs from the model's: " + o.draft;
        return false;
    }
    D.n_embd_enc = (int) D.target_layers_n * D.n_embd_tgt;
    D.block_size = 16;
    {
        char buf[64] = {};
        if (llama_model_meta_val_str(D.model, "dflash.block_size", buf, sizeof buf) >= 0) {
            D.block_size = std::atoi(buf);
        }
        if (llama_model_meta_val_str(D.model, "dflash.attention.causal", buf, sizeof buf) >= 0) {
            D.causal_attn = std::strcmp(buf, "true") == 0;
        }
    }
    D.selector_top_k = llama_model_dflash_selector_top_k(D.model);
    D.is_dflash2     = D.selector_top_k > 0;
    D.mask_token     = llama_vocab_mask(D.vocab);
    D.n_max = o.draft_n > 0 ? std::min(o.draft_n, D.block_size - 1) : D.block_size - 1;
    if (D.n_max < 1) {
        say("maya-glimmer: drafting: off (--draft-n 0)");
        return true;
    }

    const int dbatch = std::max(32, o.ubatch > 0 ? o.ubatch : 512);
    llama_context_params dcp = llama_context_default_params();
    dcp.n_ctx          = (uint32_t) llama_n_ctx(S->ctx);
    dcp.n_batch        = (uint32_t) dbatch;
    dcp.n_ubatch       = (uint32_t) dbatch;
    dcp.n_seq_max      = 1;
    dcp.n_threads      = o.threads;
    dcp.n_threads_batch = o.threads;
    dcp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;   // (DFlash's block attention needs it: -fa on)
    dcp.swa_full        = o.swa_full;
    dcp.offload_kqv     = true;
    dcp.ctx_other       = S->ctx;
    dcp.n_rs_seq        = 0;
    D.ctx = llama_init_from_model(D.model, dcp);
    if (!D.ctx) {
        err = "could not create the draft context";
        return false;
    }
    for (uint32_t k = 0; k < D.target_layers_n; ++k) {
        llama_set_embeddings_layer_inp(S->ctx, (uint32_t) D.target_layers[k], true);
    }
    llama_set_embeddings_nextn(D.ctx, true, /*masked*/ !D.is_dflash2);
    llama_set_causal_attn(D.ctx, D.causal_attn);
    D.noise = llama_batch_init(D.n_max + 1, 0, 1);
    D.n_batch = dbatch;
    D.inject  = llama_batch_init(dbatch, D.n_embd_enc, 1);
    D.enabled = true;
    // (bench's drafting_choice reads the first line: "drafting: ...")
    say(fmt("drafting: DFlash%s block diffusion (%d-position block)", D.is_dflash2 ? "2" : "", D.block_size));
    say(fmt("maya-glimmer: drafting: up to %d draft tokens, %u target layers, selector top-%d", D.n_max,
            D.target_layers_n, D.selector_top_k));
    return true;
}

// target layer inputs of the last target decode -> the drafter's KV cache (the positions start at start_pos)
static bool draft_process(engine_state * S, llama_seq_id seq, int start_pos, int n_tokens) {
    draft_state & D = S->draft;
    if (!D.enabled) {
        return true;
    }
    int off = 0;
    while (off < n_tokens) {
        const int n = std::min(D.n_batch, n_tokens - off);
        llama_batch & b = D.inject;
        b.n_tokens = n;
        for (uint32_t k = 0; k < D.target_layers_n; ++k) {
            const float * layer = llama_get_embeddings_layer_inp(S->ctx, (uint32_t) D.target_layers[k]);
            if (!layer) {
                say("maya-glimmer: draft: a target layer input was not extracted; drafting off");
                D.enabled = false;
                return false;
            }
            for (int i = 0; i < n; ++i) {
                float * dst = b.embd + (size_t) i * D.n_embd_enc + (size_t) k * D.n_embd_tgt;
                const float * src = layer + (size_t) (off + i) * D.n_embd_tgt;
                std::memcpy(dst, src, (size_t) D.n_embd_tgt * sizeof(float));
            }
        }
        for (int i = 0; i < n; ++i) {
            b.pos[i] = (llama_pos) (start_pos + off + i);
            b.n_seq_id[i] = 1;
            b.seq_id[i][0] = seq;
            b.logits[i] = 0;
        }
        const int rc = llama_decode(D.ctx, b);
        if (rc != 0) {
            say(fmt("maya-glimmer: draft injection decode failed (%d) at position %d; drafting off", rc, start_pos + off));
            D.enabled = false;
            return false;
        }
        off += n;
    }
    return true;
}

// one draft block: noise = [id_last, <mask> * n_draft] at pos0.. ; DFlash2 reads its selector lattice, plain DFlash
// takes the argmax of each row's logits
static bool draft_generate(engine_state * S, llama_seq_id seq, llama_token id_last, llama_pos pos0, int n_draft,
                           std::vector<llama_token> & out) {
    draft_state & D = S->draft;
    out.clear();
    if (!D.enabled || n_draft <= 0) {
        return true;
    }
    n_draft = std::min(n_draft, D.n_max);
    const int n = n_draft + 1;
    llama_batch & b = D.noise;
    b.n_tokens = n;
    for (int i = 0; i < n; ++i) {
        b.token[i] = i == 0 ? id_last : D.mask_token;
        b.pos[i] = pos0 + i;
        b.n_seq_id[i] = 1;
        b.seq_id[i][0] = seq;
        b.logits[i] = D.is_dflash2 ? 0 : 1;
    }
    const int rc = llama_decode(D.ctx, b);
    if (rc != 0) {
        say(fmt("maya-glimmer: draft decode failed (%d); drafting off", rc));
        D.enabled = false;
        return false;
    }
    if (D.is_dflash2) {
        const float * lattice = llama_get_embeddings_nextn(D.ctx);
        if (!lattice) {
            say("maya-glimmer: draft produced no selector lattice; drafting off");
            D.enabled = false;
            return false;
        }
        int32_t predecessor = 0;
        for (int i = 1; i < n; ++i) {
            const float * row = lattice + (size_t) i * D.n_embd_dec;
            const float * scores = row + D.selector_top_k + (size_t) predecessor * D.selector_top_k;
            predecessor = (int32_t) (std::max_element(scores, scores + D.selector_top_k) - scores);
            out.push_back((llama_token) row[predecessor]);
        }
    } else {
        for (int i = 1; i < n; ++i) {
            const float * row = llama_get_logits_ith(D.ctx, i);
            llama_token best = 0;
            float bv = -INFINITY;
            for (int v = 0; v < S->n_vocab; ++v) {
                if (row[v] > bv) { bv = row[v]; best = (llama_token) v; }
            }
            out.push_back(best);
        }
    }
    return true;
}

static bool decode_batch_all(engine_state * S, const llama_token * toks, int n, int off, llama_seq_id seq) {
    if (n <= 0) { return true; }
    if (n > S->batch_cap) { return false; }
    llama_batch & b = S->batch;
    b.n_tokens = n;
    for (int i = 0; i < n; ++i) {
        b.token[(size_t) i]    = toks[i];
        b.pos[(size_t) i]      = (llama_pos) (off + i);
        b.n_seq_id[(size_t) i] = 1;
        b.seq_id[(size_t) i][0] = seq;
        b.logits[(size_t) i]   = 1;
    }
    const int rc = llama_decode(S->ctx, b);
    if (rc != 0) {
        say(fmt("maya-glimmer: llama_decode failed (%d) at position %d (%d tokens)", rc, off, n));
        return false;
    }
    return true;
}

// ---------------------------------------------------------------------------------------------------------------
// pictures (GENI, --mmproj): the vision projector through llama.cpp's mtmd library.  The server resizes each picture
// to the tower's merged-patch grid and writes the pixels in an MMI1 file with the index of its first image token;
// the prompt's span is <|image_start|> <|patch|> x n <|image_end|>.  The tower runs on the CPU (the GPUs hold the
// model); its rows are decoded at the span's positions instead of token ids.

static const int GL_VISION_PATCH = 14, GL_VISION_MERGE = 2, GL_VISION_MAX_TOKENS = 4096;

struct mmi_picture {
    long long start = 0;                    // index of its first image token in the prompt
    int       width = 0, height = 0;
    int       n = 0;                        // its image tokens (the <|patch|> run at start; set once the ids are read)
    std::vector<unsigned char> rgb;
};

static bool read_mmi1(const std::string & path, std::vector<mmi_picture> & out, std::string & err) {
    out.clear();
    FILE * f = std::fopen(path.c_str(), "rb");
    if (!f) { err = "cannot read the pictures' file: " + path; return false; }
    char magic[4];
    int32_t count = 0;
    bool ok = std::fread(magic, 1, 4, f) == 4 && std::memcmp(magic, "MMI1", 4) == 0 &&
              std::fread(&count, 4, 1, f) == 1 && count >= 0 && count <= 64;
    for (int i = 0; ok && i < count; ++i) {
        int64_t st = 0;
        int32_t w = 0, h = 0;
        ok = std::fread(&st, 8, 1, f) == 1 && std::fread(&w, 4, 1, f) == 1 && std::fread(&h, 4, 1, f) == 1 &&
             w > 0 && h > 0 && (int64_t) w * (int64_t) h <= (int64_t) 64 * 1024 * 1024;
        if (ok) {
            mmi_picture p;
            p.start = (long long) st;
            p.width = (int) w;
            p.height = (int) h;
            p.rgb.resize((size_t) w * (size_t) h * 3);
            ok = std::fread(p.rgb.data(), 1, p.rgb.size(), f) == p.rgb.size();
            if (ok) { out.push_back(std::move(p)); }
        }
    }
    std::fclose(f);
    if (!ok) { err = "the pictures' file is malformed: " + path; out.clear(); return false; }
    return true;
}

// the pictures and where they sit, as the key of a slot's image KV rows (a conversation sends the same picture with
// every turn: same bytes, same place -> the cached rows stay valid)
static std::string pictures_signature(const std::vector<mmi_picture> & pics) {
    if (pics.empty()) { return ""; }
    std::string sig;
    for (const mmi_picture & p : pics) {
        uint64_t h = 1469598103934665603ull;
        const auto eat = [&h](const void * data, size_t n) {
            const unsigned char * b = (const unsigned char *) data;
            for (size_t i = 0; i < n; ++i) { h = (h ^ b[i]) * 1099511628211ull; }
        };
        const int32_t wh[2] = { p.width, p.height };
        eat(wh, sizeof wh);
        eat(p.rgb.data(), p.rgb.size());
        sig += fmt("%lld:%d:%d:%llu;", p.start, p.width, p.height, (unsigned long long) h);
    }
    return sig;
}

static llama_token lookup_token(const llama_vocab * vocab, const char * text) {
    llama_token ids[4];
    const int n = llama_tokenize(vocab, text, (int) std::strlen(text), ids, 4, false, true);
    return n == 1 ? ids[0] : -1;
}

// the tower's rows for one picture (n_tokens x n_embd_inp), and the number of image tokens the prompt gives it: the
// two must agree (the server's grid and mtmd's preprocessor are the same rule)
static bool encode_picture(engine_state * S, const mmi_picture & pic, std::vector<float> & out, int & n_tokens,
                           int & n_embd, std::string & err) {
    out.clear();
    n_tokens = 0;
    n_embd = 0;
    mtmd_bitmap * bmp = mtmd_bitmap_init((uint32_t) pic.width, (uint32_t) pic.height, pic.rgb.data());
    if (!bmp) { err = "out of memory preparing a picture"; return false; }
    mtmd_input_chunks * chunks = mtmd_input_chunks_init();
    mtmd_input_part part{};
    part.bitmap = bmp;
    const mtmd_input_part * parts[1] = { &part };
    const int rc = mtmd_tokenize_from_parts(S->mctx, chunks, parts, 1, /*add_special*/ false);
    const mtmd_input_chunk * img = nullptr;
    if (rc == 0) {
        for (size_t i = 0; i < mtmd_input_chunks_size(chunks); ++i) {
            const mtmd_input_chunk * c = mtmd_input_chunks_get(chunks, i);
            if (mtmd_input_chunk_get_type(c) == MTMD_INPUT_CHUNK_TYPE_IMAGE) { img = c; break; }
        }
    }
    bool ok = rc == 0 && img != nullptr;
    if (!ok) { err = "the vision tower could not take the picture"; }
    if (ok) {
        const int tok = (int) mtmd_input_chunk_get_n_tokens(img);
        const int emb = (int) llama_model_n_embd_inp(S->model);
        if (mtmd_encode_chunk(S->mctx, img) != 0) {
            ok = false;
            err = "the vision tower could not encode the picture";
        } else if (tok <= 0 || tok != pic.n || emb <= 0) {
            ok = false;
            err = fmt("the vision tower reads %d image tokens for the picture where the prompt has %d", tok, pic.n);
        } else {
            const float * e = mtmd_get_output_embd(S->mctx);
            if (!e) {
                ok = false;
                err = "the vision tower produced no embeddings";
            } else {
                out.assign(e, e + (size_t) tok * (size_t) emb);
                n_tokens = tok;
                n_embd = emb;
            }
        }
    }
    mtmd_input_chunks_free(chunks);
    mtmd_bitmap_free(bmp);
    return ok;
}

// the picture's rows into the prompt at its positions: an embedding batch (no token ids) split to the batch size; the
// target's layer inputs feed the drafter's KV for these positions too, as for any prompt piece
static bool decode_image_embd(engine_state * S, const float * embd, int n, int n_embd, int pos0, bool want_logits) {
    const int step = std::max<int>(1, S->ubatch);
    for (int off = 0; off < n; off += step) {
        const int k = std::min(step, n - off);
        const bool last = off + k == n;
        std::vector<llama_pos> pos((size_t) k);
        std::vector<int32_t> n_seq((size_t) k, 1);
        llama_seq_id seq0 = 0;
        std::vector<llama_seq_id *> seqs((size_t) k);
        std::vector<int8_t> logits((size_t) k, 0);
        for (int i = 0; i < k; ++i) {
            pos[(size_t) i] = (llama_pos) (pos0 + off + i);
            seqs[(size_t) i] = &seq0;
        }
        if (want_logits && last) { logits[(size_t) k - 1] = 1; }
        llama_batch b{};
        b.n_tokens = k;
        b.token    = nullptr;
        b.embd     = const_cast<float *>(embd) + (size_t) off * (size_t) n_embd;
        b.pos      = pos.data();
        b.n_seq_id = n_seq.data();
        b.seq_id   = seqs.data();
        b.logits   = logits.data();
        const int rc = llama_decode(S->ctx, b);
        if (rc != 0) {
            say(fmt("maya-glimmer: picture decode failed (%d) at position %d (%d tokens)", rc, pos0 + off, k));
            return false;
        }
        if (S->draft.enabled) {
            draft_process(S, 0, pos0 + off, k);
        }
    }
    return true;
}

// the vision projector (--mmproj): llama.cpp's mtmd over the mmproj GGUF.  The tower runs on the CPU (the GPUs hold
// the model); its weights stay in the file's pages
static bool load_vision(engine_state * S, const options & o, std::string & err) {
    if (o.mmproj.empty()) { return true; }
    mtmd_context_params mp = mtmd_context_params_default();
    mp.use_gpu       = false;
    mp.n_threads     = o.threads > 0 ? o.threads : 4;
    mp.print_timings = false;
    mp.warmup        = false;
    S->mctx = mtmd_init_from_file(o.mmproj.c_str(), S->model, mp);
    if (!S->mctx || !mtmd_support_vision(S->mctx)) {
        err = "could not load the vision projector: " + o.mmproj;
        return false;
    }
    say("maya-glimmer: vision: " + o.mmproj + " (llama.cpp mtmd, CPU)");
    return true;
}

// ---------------------------------------------------------------------------------------------------------------
// one GEN request
static void handle_gen(engine_state * S, const std::string & line, bool & quit) {
    // GEN <max_new> [key=value ...] <ids comma separated>
    // GENI <max_new> [key=value ...] <pictures' MMI1 file> <ids comma separated>  (a prompt with pictures)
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
    const bool geni = toks[0] == "GENI";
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
    std::string pictures_path;
    if (geni) {
        if (!S->mctx) {
            emit("ERR GENI: this engine reads no pictures (it was started without --mmproj); send the prompt as text\n"
                 "DONE 0 0 0.0 0.0 cancel 0 0 0 0 0\n");
            return;
        }
        if (ti >= toks.size()) {
            emit("ERR GENI carries no pictures' file\nDONE 0 0 0.0 0.0 cancel 0 0 0 0 0\n");
            return;
        }
        pictures_path = toks[ti];
        ++ti;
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

    // ----- pictures (GENI): the MMI1 file's pictures, and each one's span in the prompt's ids -----
    // (the server writes <|image_start|> <|patch|> x n <|image_end|> for each picture, n its merged patches)
    std::vector<mmi_picture> pics;
    if (!pictures_path.empty()) {
        std::string perr;
        if (!read_mmi1(pictures_path, pics, perr)) {
            emit("ERR " + perr + "\nDONE 0 " + std::to_string(n_prompt) + " 0.0 0.0 cancel 0 0 0 0 0\n");
            return;
        }
        const llama_token img_tok = lookup_token(S->vocab, "<|patch|>"),
                          img_beg = lookup_token(S->vocab, "<|image_start|>"),
                          img_end = lookup_token(S->vocab, "<|image_end|>");
        bool ok = img_tok >= 0 && img_beg >= 0 && img_end >= 0 && !pics.empty();
        for (mmi_picture & pic : pics) {
            if (!ok || pic.start <= 0 || pic.start >= n_prompt || ids[(size_t) pic.start - 1] != img_beg) { ok = false; break; }
            int n = 0;
            while (pic.start + n < n_prompt && ids[(size_t) (pic.start + n)] == img_tok) { ++n; }
            if (n <= 0 || pic.start + n >= n_prompt || ids[(size_t) (pic.start + n)] != img_end) { ok = false; break; }
            pic.n = n;
        }
        if (!ok) {
            emit("ERR the pictures' file and the prompt do not match\nDONE 0 " + std::to_string(n_prompt) +
                 " 0.0 0.0 cancel 0 0 0 0 0\n");
            return;
        }
    }

    // ----- conversation slots: a prompt that continues a cached conversation (or shares a long prefix with one)
    // uses that slot; the active conversation's KV state is parked in host memory when another runs and restored
    // when it comes back (llama_state_seq_get_data / set_data), so switching sessions does not read them again -----
    const int kMinReuse = 256;
    int slot = -1, reused = 0;
    bool matched = false;
    for (int i = 0; i < S->n_slots; ++i) {
        const auto & t = S->slots[(size_t) i].toks;
        if (t.empty()) { continue; }
        const int lim = (int) std::min<size_t>(t.size(), ids.size());
        int c = 0;
        while (c < lim && t[(size_t) c] == ids[(size_t) c]) { ++c; }
        const bool usable = (c == (int) t.size()) || c >= kMinReuse;
        if (usable && (c > reused || (c == reused && c > 0 &&
                                      (slot < 0 || S->slots[(size_t) i].used > S->slots[(size_t) slot].used)))) {
            slot = i;
            reused = c;
            matched = true;
        }
    }
    if (!matched) {
        // a new conversation: a slot unused so far, else the least recently used one
        for (int i = 0; i < S->n_slots; ++i) { if (S->slots[(size_t) i].used == 0) { slot = i; break; } }
        if (slot < 0) {
            slot = 0;
            for (int i = 1; i < S->n_slots; ++i) {
                if (S->slots[(size_t) i].used < S->slots[(size_t) slot].used) { slot = i; }
            }
        }
        reused = 0;
    }
    // pictures: a cached prefix whose image rows were decoded from other pixels (or none) cannot be reused across
    // them - an image span's ids are the same <|patch|> tokens whatever the picture: the reuse stops before the first
    // picture whose bytes or place differ
    const std::string pics_sig = pictures_signature(pics);
    {
        engine_state::conv_slot & c = S->slots[(size_t) slot];
        if (c.pic_sig != pics_sig) {
            int cap = n_prompt;
            if (c.pic_start >= 0) { cap = std::min(cap, c.pic_start); }
            if (!pics.empty()) { cap = std::min(cap, (int) pics[0].start); }
            reused = std::max(0, std::min(reused, cap));
        }
    }
    const int prev = S->active_slot;
    if (slot != prev) {
        if (prev >= 0) {
            // park the active conversation's KV state in host memory
            engine_state::conv_slot & a = S->slots[(size_t) prev];
            const size_t nt = llama_state_seq_get_size(S->ctx, 0);
            a.tgt_state.resize(nt);
            if (nt > 0 && llama_state_seq_get_data(S->ctx, a.tgt_state.data(), nt, 0) > 0) {
                a.parked = true;
                if (S->draft.ctx) {
                    const size_t nd = llama_state_seq_get_size(S->draft.ctx, 0);
                    a.dft_state.resize(nd);
                    if (nd == 0 || llama_state_seq_get_data(S->draft.ctx, a.dft_state.data(), nd, 0) == 0) {
                        a.dft_state.clear();
                    }
                } else {
                    a.dft_state.clear();
                }
            } else {
                a.tgt_state.clear();
                a.parked = false;
                a.toks.clear();
            }
        }
        // the KV context is free for another conversation: clear it, then restore the chosen slot's parked state
        llama_memory_seq_rm(llama_get_memory(S->ctx), 0, 0, -1);
        if (S->draft.ctx) { llama_memory_seq_rm(llama_get_memory(S->draft.ctx), 0, 0, -1); }
        engine_state::conv_slot & c = S->slots[(size_t) slot];
        bool restored = false;
        if (matched && c.parked && !c.toks.empty() && !c.tgt_state.empty()) {
            restored = llama_state_seq_set_data(S->ctx, c.tgt_state.data(), c.tgt_state.size(), 0) > 0;
            if (restored && S->draft.ctx) {
                if (c.dft_state.empty()) {
                    restored = false;                  // (no drafter state for this conversation: read it again)
                } else if (llama_state_seq_set_data(S->draft.ctx, c.dft_state.data(), c.dft_state.size(), 0) == 0) {
                    restored = false;
                }
            }
        }
        if (!restored) {
            reused = 0;
            c.toks.clear();
            c.parked = false;
            c.tgt_state.clear();
            c.dft_state.clear();
            llama_memory_seq_rm(llama_get_memory(S->ctx), 0, 0, -1);
            if (S->draft.ctx) { llama_memory_seq_rm(llama_get_memory(S->draft.ctx), 0, 0, -1); }
        }
        S->active_slot = slot;
    }
    auto & seqv = S->slots[(size_t) slot].toks;
    if (reused < (int) seqv.size()) {
        // a partial prefix: keep only the matching tokens in both caches
        llama_memory_seq_rm(llama_get_memory(S->ctx), 0, (llama_pos) reused, -1);
        if (S->draft.ctx) { llama_memory_seq_rm(llama_get_memory(S->draft.ctx), 0, (llama_pos) reused, -1); }
        seqv.resize((size_t) reused);
    }
    S->slots[(size_t) slot].used = ++S->clock;

    const double t0 = now_ms();
    int done = 0;

    // ----- prompt -----
    // with pictures (GENI) each picture's span is decoded from the vision tower's rows (decode_image_embd) between
    // the text pieces; a prompt without a picture is the plain token loop of before
    int pic_i = 0;
    while (reused + done < n_prompt) {
        const int off = reused + done;
        while (pic_i < (int) pics.size() && pics[(size_t) pic_i].start < (long long) off) { ++pic_i; }
        if (pic_i < (int) pics.size() && pics[(size_t) pic_i].start == (long long) off) {
            const mmi_picture & pic = pics[(size_t) pic_i];
            std::vector<float> embd;
            int n_tok = 0, n_embd = 0;
            std::string perr;
            const double te0 = now_ms();
            if (!encode_picture(S, pic, embd, n_tok, n_embd, perr)) {
                say("maya-glimmer: " + perr);
                emit("ERR " + perr + "\nDONE 0 " + std::to_string(n_prompt) + " 0.0 0.0 cancel 0 0 0 0 0\n");
                return;
            }
            say(fmt("glimmer serve: picture %dx%d encoded in %.0f ms (%d image tokens)", pic.width, pic.height,
                    now_ms() - te0, n_tok));
            if (!decode_image_embd(S, embd.data(), n_tok, n_embd, off, off + n_tok == n_prompt)) {
                emit("ERR picture decode failed\nDONE 0 " + std::to_string(n_prompt) + " 0.0 0.0 cancel 0 0 0 0 0\n");
                return;
            }
            done += n_tok;
            ++pic_i;
            seqv.assign(ids.begin(), ids.begin() + off + n_tok);
        } else {
            const int lim = pic_i < (int) pics.size() ? (int) pics[(size_t) pic_i].start : n_prompt;
            const int n = std::min<int>(S->chunk, lim - off);
            if (!decode_chunk(S, ids, off, n, true, 0)) {
                emit("ERR prompt decode failed\nDONE 0 " + std::to_string(n_prompt) + " 0.0 0.0 cancel 0 0 0 0 0\n");
                return;
            }
            if (S->draft.enabled) {
                draft_process(S, 0, off, n);          // (the drafter's KV cache gets these tokens' target features)
            }
            done += n;
            seqv.assign(ids.begin(), ids.begin() + off + n);
        }
        const double ms = now_ms() - t0;
        emit(fmt("PP %lld %lld %s %s %lld\n", (long long) (reused + done), (long long) n_prompt, fmt("%.1f", ms).c_str(),
                 fmt("%.1f", ms > 0.0 ? (double) done * 1000.0 / ms : 0.0).c_str(), (long long) reused));
        if (poll_interrupt(S, quit)) {
            emit("DONE 0 " + std::to_string(n_prompt) + " 0.0 0.0 cancel 0 0 0 0 0\n");
            return;
        }
    }
    // the slot's pictures: what its cached prefix's image rows were decoded from (the next turn's reuse check)
    S->slots[(size_t) slot].pic_sig = pics_sig;
    S->slots[(size_t) slot].pic_start = pics.empty() ? -1 : (int) pics[0].start;
    const double prompt_ms = now_ms() - t0;
    const double t_dec = now_ms();

    // ----- decode -----
    std::mt19937 rng(sp.seed >= 0 ? (uint32_t) sp.seed : std::random_device{}());
    long long n_gen = 0;
    std::string finish;
    long long draft_accepted = 0, draft_offered = 0;
    long long spec_blocks = 0;
    double t_draft = 0.0, t_verify = 0.0, t_inject = 0.0, t_sample = 0.0;
    long long n_samples = 0;
    std::vector<llama_token> recent;  // generated tokens for the penalties (the prompt's tail is added once)
    {
        const int w = sp.penalty_last_n < 0 ? n_prompt : std::min<int>(n_prompt, sp.penalty_last_n);
        if (sp.penalties_on() && w > 0) { recent.assign(ids.end() - w, ids.end()); }
    }
    const double t_spec0 = now_ms();
    double t_trim = 0.0;
    bool spec_ran = false;
    // STAT, every stat_every tokens: the decode rate over this request and, while DFlash2 drafts, the drafts it kept
    // of those offered (the Monitor's live Speculation figure: serve/web/server.js speculationView, the GLM protocol's
    // STAT line)
    const int stat_every = S->stat_every > 0 ? S->stat_every : 0;
    auto stat_text = [&]() -> std::string {
        const double ms = now_ms() - t_dec;
        std::string st = fmt("STAT tok_s=%.2f ms_tok=%.3f",
                             ms > 0.0 ? (double) n_gen * 1000.0 / ms : 0.0,
                             n_gen > 0 ? ms / (double) n_gen : 0.0);
        if (spec_ran) {
            st += fmt(" draft_acc=%lld draft_off=%lld", draft_accepted, draft_offered);
        }
        return st + "\n";
    };
    if (S->draft.enabled && sp.think_budget <= 0 && max_new > 1) {
        // DFlash speculative decoding: the target samples every emitted token itself (the same sampler as the plain
        // loop), so the answers are the target's own; a block of drafts accepted in one batched decode is the speed.
        spec_ran = true;
        const double ts0 = now_ms();
        llama_token tok = sample_token(S, sp, rng, recent);
        t_sample += now_ms() - ts0;
        ++n_samples;
        if (tok < 0 || tok >= S->n_vocab) {
            finish = "cancel";
        } else {
            emit(fmt("T %d\n", (int) tok));
            recent.push_back(tok);
            ++n_gen;
            if (stat_every > 0 && n_gen % stat_every == 0) { emit(stat_text()); }
            if (llama_vocab_is_eog(S->vocab, tok)) { finish = "stop"; }
            else if (n_gen >= max_new) { finish = "length"; }
            else if (poll_interrupt(S, quit)) { finish = "cancel"; }
        }
        llama_token id_last = tok;                 // emitted, not decoded yet
        std::vector<llama_token> draft;
        while (finish.empty() && n_gen < max_new) {
            const int left = (int) (max_new - n_gen);
            const int off = (int) seqv.size();
            int n_draft = left > 1 && S->draft.enabled ? std::min(S->draft.n_max, left - 1) : 0;
            draft.clear();
            if (n_draft > 0) {
                const double td0 = now_ms();
                const bool ok_draft = draft_generate(S, 0, id_last, (llama_pos) off, n_draft, draft);
                t_draft += now_ms() - td0;
                if (!ok_draft) {
                    draft.clear();
                }
                if (S->draft.ctx) {
                    // the noise block's draft-side KV is not kept: the verification batch injects the target
                    // features at these positions instead
                    const double tz0 = now_ms();
                    llama_memory_seq_rm(llama_get_memory(S->draft.ctx), 0, (llama_pos) off, -1);
                    t_trim += now_ms() - tz0;
                }
                if ((int) draft.size() > n_draft) { draft.resize((size_t) n_draft); }
                n_draft = (int) draft.size();
            }
            if (n_draft <= 0) {
                // plain single step: decode id_last, sample the next token
                if (!decode_batch_all(S, &id_last, 1, off, 0)) { finish = "cancel"; break; }
                seqv.push_back(id_last);
                tok = sample_token(S, sp, rng, recent);
                if (tok < 0 || tok >= S->n_vocab) { finish = "cancel"; break; }
                emit(fmt("T %d\n", (int) tok));
                recent.push_back(tok);
                ++n_gen;
                if (stat_every > 0 && n_gen % stat_every == 0) { emit(stat_text()); }
                id_last = tok;
                if (llama_vocab_is_eog(S->vocab, tok)) { finish = "stop"; break; }
                if (n_gen >= max_new) { finish = "length"; break; }
                if (poll_interrupt(S, quit)) { finish = "cancel"; break; }
                continue;
            }
            // verify [id_last, draft...] in one target decode; the same batch's layer inputs extend the drafter KV
            std::vector<llama_token> bt;
            bt.reserve(draft.size() + 1);
            bt.push_back(id_last);
            bt.insert(bt.end(), draft.begin(), draft.end());
            const int nv = (int) bt.size();
            const double tv0 = now_ms();
            const bool ok_verify = decode_batch_all(S, bt.data(), nv, off, 0);
            t_verify += now_ms() - tv0;
            if (!ok_verify) { finish = "cancel"; break; }
            int M = 0;                             // accepted draft tokens
            const long long n_gen_before = n_gen;
            llama_token last = id_last;
            std::vector<llama_token> emitted;
            emitted.reserve((size_t) nv);
            for (int i = 0; i < nv; ++i) {
                const float * row = llama_get_logits_ith(S->ctx, i);
                if (!row) { finish = "cancel"; break; }
                const double ts1 = now_ms();
                const llama_token a = sample_row(row, S->n_vocab, sp, rng, recent);
                t_sample += now_ms() - ts1;
                ++n_samples;
                if (a < 0 || a >= S->n_vocab) { finish = "cancel"; break; }
                emitted.push_back(a);
                recent.push_back(a);
                ++n_gen;
                last = a;
                if (llama_vocab_is_eog(S->vocab, a)) { finish = "stop"; break; }
                if (n_gen >= max_new) { finish = "length"; break; }
                if (i < n_draft) {
                    if (a == draft[(size_t) i]) { ++M; continue; }
                    break;                         // the target disagreed: the token it sampled is the next one
                }
                break;                             // all drafts accepted: a is the bonus token
            }
            draft_offered += n_draft;
            draft_accepted += M;
            if (!emitted.empty()) {
                std::string tls;
                tls.reserve(emitted.size() * 12);
                for (llama_token x : emitted) { tls += fmt("T %d\n", (int) x); }
                if (stat_every > 0 && n_gen / stat_every != n_gen_before / stat_every) { tls += stat_text(); }
                emit(tls);
            }
            // keep the KV caches exactly: the decoded prefix, id_last, the M accepted drafts
            const int keep = off + 1 + M;
            const double tt0 = now_ms();
            llama_memory_seq_rm(llama_get_memory(S->ctx), 0, (llama_pos) keep, -1);
            t_trim += now_ms() - tt0;
            // only the accepted tokens' target features extend the drafter's KV (rows 0..M of the batch: id_last,
            // then the M accepted drafts) - rejected drafts were never pasted in
            const double ti0 = now_ms();
            if (S->draft.enabled) {
                draft_process(S, 0, off, M + 1);
            }
            t_inject += now_ms() - ti0;
            ++spec_blocks;
            seqv.resize((size_t) off);
            seqv.push_back(id_last);
            for (int i = 0; i < M; ++i) { seqv.push_back(draft[(size_t) i]); }
            id_last = last;
            if (finish.empty() && poll_interrupt(S, quit)) { finish = "cancel"; }
        }
    }
    if (!spec_ran) {
        int force_next = -1;      // a token the engine must write (think_budget)
        bool think_closed = false;
        bool pending = false;     // the last sampled token is in S->seq but not in the KV cache yet (popped below)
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
            seqv.push_back(tok);
            recent.push_back(tok);
            ++n_gen;
            if (stat_every > 0 && n_gen % stat_every == 0) { emit(stat_text()); }
            pending = true;
            if (llama_vocab_is_eog(S->vocab, tok)) { finish = "stop"; break; }
            if (n_gen >= max_new) { finish = "length"; break; }
            if (poll_interrupt(S, quit)) { finish = "cancel"; break; }
            // the next step decodes this token and asks for the logits of it
            if (!decode_chunk(S, seqv, (int) seqv.size() - 1, 1, true, 0)) {
                finish = "cancel";
                break;
            }
            pending = false;
            if (poll_interrupt(S, quit)) { finish = "cancel"; break; }
        }
        if (pending && !seqv.empty()) { seqv.pop_back(); }       // (keep the slot's tokens what its KV cache holds)
    }
    if (finish.empty()) { finish = "length"; }
    const double decode_ms = now_ms() - t_dec;
    std::string draft_note;
    if (draft_offered > 0) {
        draft_note = fmt("; drafts %lld/%lld accepted", draft_accepted, draft_offered);
        if (spec_blocks > 0) {
            draft_note += fmt(", %.1f ms/block (draft %.1f, verify %.1f, inject %.1f)",
                              (t_draft + t_verify + t_inject) / (double) spec_blocks,
                              t_draft / (double) spec_blocks, t_verify / (double) spec_blocks,
                              t_inject / (double) spec_blocks);
            draft_note += fmt(", sample %.2f ms x %lld", t_sample / (double) n_samples, n_samples);
            draft_note += fmt(", blocks %lld, trim %.1f ms, spec total %.0f ms", spec_blocks, t_trim, now_ms() - t_spec0);
        }
    }
    say(fmt("glimmer serve: prompt %lld tokens (%lld reused) in %.1f ms, %.1f tok/s; decode %lld tokens in %.1f ms, "
            "%.1f tok/s; %s%s", (long long) n_prompt, (long long) reused, prompt_ms,
            prompt_ms > 0.0 ? (double) done * 1000.0 / prompt_ms : 0.0, n_gen, decode_ms,
            decode_ms > 0.0 ? (double) n_gen * 1000.0 / decode_ms : 0.0, finish.c_str(),
            draft_note.c_str()));
    emit(fmt("DONE %lld %lld %.1f %.1f %s %lld %lld %lld 0 0\n", n_gen, (long long) n_prompt, prompt_ms, decode_ms,
             finish.c_str(), draft_accepted, draft_offered, (long long) reused));
}

// ---------------------------------------------------------------------------------------------------------------
// the Monitor's map of the GPUs (serve/gpu_map.py): what each part of the model holds on each card, from llama.cpp's
// own accounting (llama_get_memory_breakdown: the model's weights, the KV cache and the compute buffers each buffer
// type holds) and the layers llama.cpp gave each device (the split arithmetic of llama_model_base::load_tensors)
struct gpu_vram {
    int         dev = 0;
    std::string pci;
    bool        integrated = false;
    size_t      total = 0, free = 0;
    size_t      weights = 0, kv = 0, act = 0, drafter = 0;
    int         layer_a = -1, layer_b = -1;   // [a, b) in the model's numbering; -1: no layers
};

static int model_device_index(engine_state * S, ggml_backend_dev_t dev) {
    if (!dev) { return -1; }
    const int n = llama_model_n_devices(S->model);
    for (int i = 0; i < n; ++i) {
        if (llama_model_get_device(S->model, i) == dev) { return i; }
    }
    return -1;
}

// one context's memory onto the GPUs: the target's (weights, KV cache, compute buffers) or the drafter's, all three
// parts as the drafter's; a buffer type that is no model device's (the CPU's, the host-mapped token embedding table
// and the other host buffers: read from RAM) adds to `host`
static void add_context_memory(engine_state * S, llama_context * ctx, bool is_draft, std::vector<gpu_vram> & g,
                               size_t & host) {
    if (!ctx) { return; }
    const llama_memory_breakdown mb = llama_get_memory_breakdown(ctx);
    for (const auto & e : mb) {
        const llama_memory_breakdown_data & d = e.second;
        const int i = model_device_index(S, ggml_backend_buft_get_device(e.first));
        if (i < 0 || i >= (int) g.size()) {
            host += d.model + d.context + d.compute;
            continue;
        }
        if (is_draft) {
            g[(size_t) i].drafter += d.model + d.context + d.compute;
        } else {
            g[(size_t) i].weights += d.model;
            g[(size_t) i].kv      += d.context;
            g[(size_t) i].act     += d.compute;
        }
    }
}

// the layers llama.cpp puts on each device: cumulative splits of --tensor-split, or of the devices' free memory when
// none was given; the model's layers and its output layer (n_layer + 1) share the GPUs by those splits
static void assign_layers(engine_state * S, const options & o, std::vector<gpu_vram> & g, int & cpu_layers) {
    const int n_layer_all    = (int) llama_model_n_layer(S->model);
    cpu_layers = n_layer_all;
    const int n_dev = (int) g.size();
    if (n_dev <= 0) { return; }
    const int n_gl           = (int) o.ngl;
    const int i_gpu_start    = std::max(n_layer_all + 1 - n_gl, 0);
    const int act_gpu_layers = std::min(n_gl, n_layer_all + 1);
    if (act_gpu_layers <= 0) { return; }
    std::vector<float> splits((size_t) n_dev, 1.0f);
    for (int i = 0; i < n_dev; ++i) {
        splits[(size_t) i] = i < (int) S->split.size() && S->split[(size_t) i] > 0.0f
                                 ? S->split[(size_t) i]
                                 : (i < (int) S->gpu_free_before.size()
                                        ? (float) S->gpu_free_before[(size_t) i] : 1.0f);
    }
    float sum = 0.0f;
    for (int i = 0; i < n_dev; ++i) { sum += splits[(size_t) i]; splits[(size_t) i] = sum; }
    for (int i = 0; i < n_dev; ++i) { splits[(size_t) i] /= sum; }
    for (int il = 0; il < n_layer_all; ++il) {
        if (il < i_gpu_start) { continue; }
        const float x = (float) (il - i_gpu_start) / (float) act_gpu_layers;
        const int d = (int) (std::upper_bound(splits.begin(), splits.end(), x) - splits.begin());
        if (d >= 0 && d < n_dev) {
            gpu_vram & r = g[(size_t) d];
            if (r.layer_a < 0) { r.layer_a = il; }
            r.layer_b = il + 1;
            --cpu_layers;
        }
    }
}

// the VRAM lines before READY: what each part of the model holds on each card, measured now (the Monitor's "What fills
// the GPU" card, the GLM engine's VramReport format: serve/gpu_map.py); -> the bytes held on the host instead (the
// token embedding table, and the weights of any layers the start left on the CPU: RAM, or the model file's pages)
static size_t emit_vram_lines(engine_state * S, const options & o) {
    const int n_dev = llama_model_n_devices(S->model);
    std::vector<gpu_vram> g((size_t) std::max(n_dev, 0));
    for (int i = 0; i < n_dev; ++i) {
        ggml_backend_dev_t dev = llama_model_get_device(S->model, i);
        ggml_backend_dev_props props{};
        ggml_backend_dev_get_props(dev, &props);
        gpu_vram & r = g[(size_t) i];
        r.dev        = i;
        r.pci        = props.device_id ? props.device_id : "";
        r.integrated = props.type == GGML_BACKEND_DEVICE_TYPE_IGPU;
        r.total      = props.memory_total;
        r.free       = props.memory_free;
    }
    size_t host = 0;
    add_context_memory(S, S->ctx, false, g, host);
    add_context_memory(S, S->draft.ctx, true, g, host);
    assign_layers(S, o, g, S->cpu_layers);
    size_t on_gpus = 0;
    for (const gpu_vram & r : g) { on_gpus += r.weights + r.kv + r.act + r.drafter; }
    if (on_gpus > 0) {                          // (a CPU-only start: no VRAM lines - the Monitor draws NVML's cards)
        std::string out;
        for (const gpu_vram & r : g) {
            out += fmt("VRAM dev=%d pci=%s%s total=%llu free=%llu weights=%llu kv=%llu kv_ram=0 act=%llu drafter=%llu "
                       "window=0 pool=0 tail=0 borrow=0 vision=0 slots=0 ctx=%lld layers=%d-%d\n",
                       r.dev, r.pci.empty() ? "-" : r.pci.c_str(), r.integrated ? " integrated=1" : "",
                       (unsigned long long) r.total, (unsigned long long) r.free, (unsigned long long) r.weights,
                       (unsigned long long) r.kv, (unsigned long long) r.act, (unsigned long long) r.drafter,
                       (long long) llama_n_ctx(S->ctx), r.layer_a, r.layer_b);
        }
        emit(out);
    }
    if (host > 0) {
        say(fmt("maya-glimmer: %.2f GiB of weights on the host (RAM / the model file's pages)%s",
                (double) host / (double) (1ull << 30),
                S->cpu_layers > 0
                    ? fmt(": the token embedding table and the %d layer(s) left on the CPU", S->cpu_layers).c_str()
                    : ": the token embedding table and the CPU-side buffers, one row looked up per token"));
    }
    return host;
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
    S->split = ts;

    // the GPUs' free memory before the model loads: llama.cpp's default layer split (no --tensor-split) weighs the
    // devices by it, and the Monitor's map (assign_layers) repeats the split
    S->gpu_free_before.clear();
    for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
        ggml_backend_dev_t dev = ggml_backend_dev_get(i);
        const enum ggml_backend_dev_type t = ggml_backend_dev_type(dev);
        if (t != GGML_BACKEND_DEVICE_TYPE_GPU && t != GGML_BACKEND_DEVICE_TYPE_IGPU) { continue; }
        size_t fr = 0, tot = 0;
        ggml_backend_dev_memory(dev, &fr, &tot);
        S->gpu_free_before.push_back(fr);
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
    S->n_slots        = std::max(1, std::min(8, o.slots));
    S->slots.assign((size_t) S->n_slots, engine_state::conv_slot{});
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
    S->stat_every = o.stat_every;
    S->batch = llama_batch_init(std::max(o.chunk, 1), 0, 1);
    S->batch_cap = std::max(o.chunk, 1);
    if (!load_draft(S, o, mp, err)) {
        return false;
    }
    if (!load_vision(S, o, err)) {
        return false;
    }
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
    const size_t host_bytes = emit_vram_lines(&S, o);
    std::string info = fmt("INFO engine=%s engine_kind=glimmer arch=muse-glimmer context=%d kv=%s cpu_threads=%d "
                           "backend=cuda vocab=%d eos=%d", GLIMMER_VERSION, n_ctx, o.kv.c_str(), o.threads,
                           (int) S.n_vocab, (int) llama_vocab_eos(S.vocab));
    if (S.draft.enabled && S.draft.is_dflash2) { info += " dflash=1"; }
    if (host_bytes > 0) {                        // (weights held on the host: the token table, any CPU layers)
        info += fmt(" host_mib=%d", (int) ((host_bytes + (1u << 19)) >> 20));
    }
    if (S.cpu_layers > 0) { info += fmt(" cpu_layers=%d", S.cpu_layers); }
    if (S.mctx) {
        const int itok = lookup_token(S.vocab, "<|patch|>"), ista = lookup_token(S.vocab, "<|image_start|>"),
                  iend = lookup_token(S.vocab, "<|image_end|>");
        if (itok >= 0 && ista >= 0 && iend >= 0) {
            const int max_px = GL_VISION_MAX_TOKENS * GL_VISION_PATCH * GL_VISION_PATCH * GL_VISION_MERGE * GL_VISION_MERGE;
            info += fmt(" vision=glimmer vision_patch=%d vision_merge=%d vision_max_pixels=%d image_token=%d "
                        "image_start=%d image_end=%d", GL_VISION_PATCH, GL_VISION_MERGE, max_px, itok, ista, iend);
        } else {
            say("maya-glimmer: the picture tokens (<|patch|>, <|image_start|>, <|image_end|>) are not in this model's "
                "vocabulary: pictures are off");
        }
    }
    emit(info + "\n");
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
        if (line.rfind("GENI ", 0) == 0 || line.rfind("GEN ", 0) == 0) {
            handle_gen(&S, line, quit);
            continue;
        }
        // unknown control line: ignore (the server tolerates it)
    }

    if (S.mctx) {
        mtmd_free(S.mctx);
    }
    if (S.draft.ctx) {
        llama_batch_free(S.draft.noise);
        llama_batch_free(S.draft.inject);
        llama_free(S.draft.ctx);
    }
    if (S.draft.model) {
        llama_model_free(S.draft.model);
    }
    llama_batch_free(S.batch);
    llama_free(S.ctx);
    llama_model_free(S.model);
    llama_backend_free();
    return 0;
}

