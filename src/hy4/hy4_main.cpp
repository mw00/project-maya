// src/hy4/hy4_main.cpp - maya-hy4: Tencent's Hy4-flash (a GGUF set) on NVIDIA GPUs (CUDA) and AMD GPUs (HIP, Linux).
//
//   maya-hy4 --pack <model>/maya-hy4 --serve [--gpus 0,1,...] [--max-context N] [--chunk N] [--eos id,id,...]
//            [--drafting auto|on|off|mtp|dfly2 | --mtp | --dfly2 [--draft N] [--draft-floor P]] [--vram-experts F]
//            [--lookup on|off [--lookup-max N] [--lookup-match N] [--lookup-hot N]]
//            [--cpu-threads N] [--profile F] [--profile-out F]
//            [--tp N|auto] [--main-gpu I] [--vision on|off] [--kv auto|f16|q8|nvfp4|rq4]
//            [--kv-streaming on|off|auto] [--kv-resident N] [--kv-spill on|off|auto] [--kv-spill-dir D]
//            [--room-report] [--gpu-fetch off|auto|gpu|lane|K] [--parallel N]
//
// --gpu-fetch (HY4_FETCH; off by default): the routed experts VRAM does not hold copied into pinned RAM, and the GPU
// fetching the ones a token routes to it over the bus itself - gpu: all of them on the GPU (the experts in VRAM follow
// the routing), K: each token's first K of them a layer on the GPU and the rest on the CPU lane beside it, lane: the
// CPU lane alone (as off), auto: whichever of them a short decode at the first start measures fastest on this PC
// (remembered; HY4_FETCH_MEASURE=1 or maya --speed-calibration measures again).  gpu / K change the answers in the last
// bits against the CPU lane's (each choice's own are the same from run to run, drafting or not).
// --room-report (the server's, at a first start on a PC whose cards it has no figure for): an INFO line says, for
// each GPU, its free VRAM as the plan read it and how much less of it this start's choices would hold with (the
// cache's rows, KV streaming, the drafter's room, the pictures, the layout) - worked out on the plan alone.
//
// --kv: the latent cache's rows - F16, or q8: the latent's 512 values int8 in blocks of 32 with an F16 scale, the
// rotated part's 64 F16 (672 bytes a row against 1152), the indexer's per-position and pooled rows F16 (the reference's
// own cache type) - about 58% of the VRAM a position; nvfp4 or rq4: 4-bit latent rows (400 bytes a row, H256-rotated
// with the rotated part's 64 F16 untouched; the indexer's rows stay F32), strictly opt-in and never chosen by auto;
// auto (the default) takes F16 wherever the context fits in VRAM
// with it and the 8-bit rows where it fits only with them - on one GPU, the layer split and tensor parallel (every
// member holding the whole cache) alike; an INFO line says so.
// The routed experts that do not fit in VRAM (or beyond --vram-experts, the share of each layer's kept there) run on
// the CPU lane from the model's file, --cpu-threads workers (default: a physical core each but the first); a prompt's
// chunk sends them to the GPU instead where this PC's PCIe is measured faster than its CPU.  --profile: an expert
// profile (uint32 [layers][experts] routings) - each layer's most routed experts are the ones kept in VRAM;
// --profile-out: where the routings this run counts (with the profile's) are written, after each request when serving
// and at the end otherwise.  HY4_HOT (on; HY4_HOT=0 off - the text differs from without it): where a layer's experts
// are partly in VRAM, the ones there follow the answers' kept tokens' routing - between requests only (an answer runs
// on one placement, so drafting on or off gives the same answers) cold ones trade places with hotter CPU-lane ones
// (HY4_HOT_SWAPS: at most that many a time; all by default); a start places each
// layer's highest scored experts in VRAM by HY4_HOT_FILE (<pack>/expert-hot.bin; the server's: its data folder),
// written only by a start that found none (or HY4_HOT_LEARN=1), so every start begins the same; HY4_HOT_LOG=1 logs.
//
// --draft-more N (1) / --draft-sure P (0.8) / --draft-streak S (1): up to N drafts more in a step - one for every S
// steps in a row before it whose drafts were all kept - while every draft of the step so far, and the added one, has a
// probability of at least P.  A longer window pays where the drafts hold (code), and costs where they do not: what
// was just kept says which it is.
// --mtp: the GGUF's MTP block drafts up to --draft tokens (3) a step, each verified by the model in one window with the
// token before it; a draft below --draft-floor (0.55: the block's probability of its own pick) ends the drafts.  Greedy:
// the drafts the model's argmax agrees with are kept; sampling: a draft d is kept with the model's probability of d,
// else the token is drawn from the model's distribution without d - every token is still the model's own sample.  A
// request's spec=0|1 turns the drafts off / on for it.
// --dfly2: the pack's DFly2 drafter instead (a few dense layers over the trunk's own caches: about a quarter of the MTP
// block's VRAM and nothing added to a prompt's read) - up to --draft tokens (the drafter's own count, 5; its floor 0.8)
// from one pass, verified and kept by the same rules.  One drafter at a time; one GPU's layout for now.
// The VRAM plan counts the room of the drafter the start loads, none without one (every byte to the routed experts):
// within a start the drafts on and off (a request's spec) give the same answers; a start with another drafter, or
// none, plans otherwise and may word an answer differently.  A drafter whose room would change more than where
// experts sit (the cache's rows, KV streaming, the GPUs' layout) is not loaded (said); an auto prompt chunk and the
// prompts' dense span are the ones beside its room.  --drafting auto (the server's): no drafting, the MTP block or the
// DFly2 drafter - whichever this PC decodes fastest, each loaded once with its own plan and timed at the first start
// (before READY), remembered per PC, GPUs, model and options (HY4_DRAFT_FILE; pick_drafting); on: the faster drafter of
// the two; off / mtp / dfly2 (--mtp, --dfly2): by hand, not measured.
//
// --serve speaks what serve/server.py's StrataEngine expects (maya-mm3's protocol): INFO lines, then
// `READY <context> stop` (one conversation) - or `READY <context> stop multi=N` with --parallel N (N conversations in
// this engine, each request's line carrying its rid); per request `GEN <max_new> [key=value ...] [rid=R] <id,id,...>`
// answered by `PP [<rid>] <read> <total> <ms> <tok/s> <reused>` while the prompt is read, `T [<rid>] <id>` lines,
// `STAT ...` every 8 tokens (engine-wide, no rid) and `DONE [<rid>] <generated> <prompt> <prompt ms> <decode ms>
// <stop|length|cancel> 0 0 <reused> 0 0`; `STOP` ends a request early (with --parallel N: `STOP <rid>` that
// conversation, a bare STOP every one), `WRAP` closes a thinking block still open, `QUIT` the engine.  A prompt that
// shares a start with the state (the last conversation) reads only the rest, when the sliding-window caches still hold
// the window before it (else all of it).  Keys: temperature, top_p, top_k, min_p, seed, penalty_last_n / _repeat /
// _freq / _present, think_budget + think_end.
//
// Pictures (the pack's vision tower: on unless --vision off, `INFO vision=hy4 ...` then): `GENI <max_new> [keys] <file>
// <ids>` - the file holds the prompt's pictures (see read_pics), each one's image tokens between its start and end of
// image tokens taking its rows; the state is shared only where the same picture sits at the same place.
//
//   maya-hy4 --pack <model>/maya-hy4 --ids @prompt.txt [--gen N] [--gpus 0,1,...] [--max-context N] [--chunk N]
//
// --ids: comma- or whitespace-separated token ids, or @FILE holding them; --gen: greedy tokens after the prompt (their
// ids printed, and the top 5 of each step's logits with --top); --images FILE: the prompt's pictures (GENI's file).
//
//   maya-hy4 --pack <model>/maya-hy4 --encode-image FILE.rgb --size WxH --dump-image OUT [--gpus I]
//
// The vision tower alone (no model loaded): a picture's raw RGB bytes -> its rows, F32 [tokens][3072], into OUT.
//
//   maya-hy4 --pack <model>/maya-hy4 --kld ref.kld [--chunks N] [--kld-save OUT]
//
// The model against a reference's logits: ref.kld is a perplexity tool's --kl-divergence-base file (AngelSlim's
// hy4-flash build); each chunk's tokens are fed from position 0 and every position the file scores compared - the mean
// KL divergence (reference || this), how often the two pick the same top token, and both perplexities.  --kld-save
// OUT: this run's own log-probabilities in the same format, a base for another setting's --kld.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <exception>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

#include <atomic>
#include <condition_variable>
#include <csignal>
#include <deque>
#include <mutex>
#include <random>
#include <thread>
#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <unistd.h>
#endif
#if defined(__AVX2__)
#include <immintrin.h>
#if defined(_MSC_VER)
#include <intrin.h>
#endif
#endif

#include "hy4_kernels.cuh"
#include "hy4_lane.hpp"
#include "hy4_model.hpp"
#include "hy4_pack.hpp"
#include "mm3_os.hpp"
#include "mm3_sample.hpp"

#include "maya/spec/suffix_drafter.hpp"

namespace {

using mm3::sample::Req;

std::vector<int> parse_ids(const std::string& a) {
    std::string src = a;
    if (!a.empty() && a[0] == '@') {
        std::ifstream f(a.substr(1));
        std::stringstream ss;
        ss << f.rdbuf();
        src = ss.str();
    }
    for (char& c : src)
        if (c == ',' || c == '[' || c == ']') c = ' ';
    std::vector<int> v;
    std::istringstream is(src);
    for (long x; is >> x;) v.push_back((int) x);
    return v;
}
std::vector<int> parse_list(const std::string& a) {
    std::vector<int> v;
    std::istringstream is(a);
    for (std::string x; std::getline(is, x, ',');)
        if (!x.empty()) v.push_back(std::atoi(x.c_str()));
    return v;
}
double now() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}
// The largest value's index (of equals the lowest): the maximum first, in 16 lanes - a loop the compiler vectorizes,
// where one that carries the index goes a value at a time (a row of logits is 120 thousand, a decode round reads a few)
// - then the first index that holds it
int argmax(const float* r, int n) {
    int i = 0;
    float mx = r[0];
    if (n >= 32) {
        float m[16];
        for (int j = 0; j < 16; ++j) m[j] = r[j];
        for (i = 16; i + 16 <= n; i += 16)
            for (int j = 0; j < 16; ++j) m[j] = r[i + j] > m[j] ? r[i + j] : m[j];
        for (int j = 0; j < 16; ++j) mx = m[j] > mx ? m[j] : mx;
    }
    for (; i < n; ++i) mx = r[i] > mx ? r[i] : mx;
    for (i = 0; i + 16 <= n; i += 16) {
        int any = 0;
        for (int j = 0; j < 16; ++j) any |= r[i + j] == mx;
        if (any) break;
    }
    for (; i < n; ++i)
        if (r[i] == mx) return i;
    int b = 0;   // (a NaN among them: the plain walk)
    for (i = 1; i < n; ++i)
        if (r[i] > r[b]) b = i;
    return b;
}
// log_softmax of a row into lp (double sums)
void log_softmax(const float* r, int n, std::vector<double>& lp) {
    double mx = r[0];
    for (int i = 1; i < n; ++i) mx = std::max(mx, (double) r[i]);
    double s = 0;
    for (int i = 0; i < n; ++i) s += std::exp((double) r[i] - mx);
    const double l = mx + std::log(s);
    lp.resize((size_t) n);
    for (int i = 0; i < n; ++i) lp[(size_t) i] = (double) r[i] - l;
}

// --trace <from> (tests): the model's 5 likeliest next tokens after each position >= from of the prompt, one line a
// position on stdout: `<position> <id>:<logprob> x5` - a quant's own reference compares its top tokens with them.
// The prompt up to `from` in one call (the prompt path), then windows with every row's logits (as run_kld)
int run_trace(hy4::Model& m, const std::vector<int>& ids, int from) {
    const int n = (int) ids.size(), nv = m.vocab();
    from = std::max(1, std::min(from, n));
    std::vector<float> logits((size_t) hy4::k::kMaxWin * nv);
    std::vector<double> lp;
    std::vector<int> ix((size_t) nv);
    std::string err;
    const double t0 = now();
    if (from > 1 && !m.forward(ids.data(), from - 1, 0, 0, nullptr, err)) {
        std::fprintf(stderr, "forward: %s\n", err.c_str());
        return 1;
    }
    const double t1 = now();
    for (int p = from - 1; p < n; p += hy4::k::kMaxWin) {
        const int T = std::min(hy4::k::kMaxWin, n - p);
        if (!m.forward(ids.data() + p, T, p, T, logits.data(), err)) {
            std::fprintf(stderr, "forward at %d: %s\n", p, err.c_str());
            return 1;
        }
        for (int t = 0; t < T; ++t) {
            const float* me = logits.data() + (size_t) t * nv;
            log_softmax(me, nv, lp);
            for (int j = 0; j < nv; ++j) ix[(size_t) j] = j;
            std::partial_sort(ix.begin(), ix.begin() + 5, ix.end(), [&](int a, int b) { return me[a] > me[b]; });
            std::printf("%d", p + t);
            for (int j = 0; j < 5; ++j) std::printf(" %d:%.4f", ix[(size_t) j], lp[(size_t) ix[(size_t) j]]);
            std::printf("\n");
        }
    }
    const double t2 = now();
    std::fprintf(stderr, "trace: prompt %d tokens in %.2f s (%.1f tok/s), %d positions in windows in %.2f s (%.1f tok/s)\n",
                 from - 1, t1 - t0, from > 1 ? (from - 1) / (t1 - t0) : 0.0, n - from + 1, t2 - t1,
                 (n - from + 1) / (t2 - t1));
    return 0;
}

// (save: this run's own log-probabilities written in the same format - a base for another run's --kld, so two
//  settings of this engine are compared with each other, the reference's own noise left out)
int run_kld(hy4::Model& m, const std::string& path, int chunks, const std::string& save = "") {
    std::ifstream f(path, std::ios::binary);
    char magic[8];
    int32_t n_ctx = 0, n_vocab = 0, n_chunk = 0;
    if (!f.read(magic, 8) || std::memcmp(magic, "_logits_", 8) != 0 || !f.read((char*) &n_ctx, 4) ||
        !f.read((char*) &n_vocab, 4) || !f.read((char*) &n_chunk, 4)) {
        std::fprintf(stderr, "%s: not a --kl-divergence-base logits file\n", path.c_str());
        return 1;
    }
    if (n_vocab != m.vocab()) {
        std::fprintf(stderr, "%s: vocabulary %d, the model's %d\n", path.c_str(), n_vocab, m.vocab());
        return 1;
    }
    std::vector<int32_t> tokens((size_t) n_chunk * n_ctx);
    f.read((char*) tokens.data(), (std::streamsize) (tokens.size() * 4));
    const int first = n_ctx / 2, nrow = n_ctx - 1 - first, nv = 2 * ((n_vocab + 1) / 2) + 4;
    chunks = chunks > 0 ? std::min(chunks, n_chunk) : n_chunk;
    std::vector<uint16_t> ref((size_t) nrow * nv);
    std::vector<float> logits((size_t) hy4::k::kMaxWin * n_vocab);
    std::ofstream out;
    if (!save.empty()) {
        out.open(save, std::ios::binary);
        const int32_t hd[3] = {n_ctx, n_vocab, chunks};
        out.write("_logits_", 8);
        out.write((const char*) hd, sizeof hd);
        out.write((const char*) tokens.data(), (std::streamsize) ((size_t) chunks * n_ctx * 4));
        if (!out) {
            std::fprintf(stderr, "%s: not written\n", save.c_str());
            return 1;
        }
    }
    std::vector<uint16_t> mine(save.empty() ? 0 : (size_t) nv);
    std::vector<double> lp;
    double kl = 0, nll_me = 0, nll_ref = 0;
    long n = 0, same = 0;
    std::vector<double> kls;
    for (int c = 0; c < chunks; ++c) {
        if (!f.read((char*) ref.data(), (std::streamsize) (ref.size() * 2))) {
            std::fprintf(stderr, "%s: chunk %d cut short\n", path.c_str(), c);
            return 1;
        }
        const int* ids = tokens.data() + (size_t) c * n_ctx;
        const double t0 = now();
        // the prompt up to `first` in one call, then windows of kMaxWin with every row's logits
        std::string err;
        if (!m.forward(ids, first, 0, 0, nullptr, err)) {
            std::fprintf(stderr, "forward: %s\n", err.c_str());
            return 1;
        }
        const double t1 = now();
        for (int p = first; p < n_ctx - 1; p += hy4::k::kMaxWin) {
            const int T = std::min(hy4::k::kMaxWin, n_ctx - 1 - p);
            if (!m.forward(ids + p, T, p, T, logits.data(), err)) {
                std::fprintf(stderr, "forward at %d: %s\n", p, err.c_str());
                return 1;
            }
            for (int t = 0; t < T; ++t) {
                const int row = p + t - first;
                const float* me = logits.data() + (size_t) t * n_vocab;
                const uint16_t* rr = ref.data() + (size_t) row * nv;
                float scale, minlp;
                std::memcpy(&scale, rr, 4);
                std::memcpy(&minlp, rr + 2, 4);
                const uint16_t* q = rr + 4;
                log_softmax(me, n_vocab, lp);
                if (out.is_open()) {   // (the row: scale, min, then 65535 steps from min to max)
                    double lo = lp[0], hi = lp[0];
                    for (int i = 1; i < n_vocab; ++i) {
                        lo = std::min(lo, lp[(size_t) i]);
                        hi = std::max(hi, lp[(size_t) i]);
                    }
                    const float sc = (float) ((hi - lo) / 65535.0), mn = (float) lo;
                    std::memcpy(mine.data(), &sc, 4);
                    std::memcpy(mine.data() + 2, &mn, 4);
                    for (int i = 0; i < n_vocab; ++i)
                        mine[(size_t) 4 + i] = (uint16_t) std::lround(std::min(65535.0, std::max(0.0, (lp[(size_t) i] - mn) / sc)));
                    for (int i = n_vocab + 4; i < nv; ++i) mine[(size_t) i] = 0;
                    out.write((const char*) mine.data(), (std::streamsize) (mine.size() * 2));
                }
                double k = 0;
                int ra = 0;
                for (int i = 0; i < n_vocab; ++i) {
                    const double lr = (double) minlp + (double) scale * q[i];
                    const double pr = std::exp(lr);
                    k += pr * (lr - lp[(size_t) i]);
                    if (q[i] > q[ra]) ra = i;
                }
                const int tok = ids[p + t + 1];
                nll_me -= lp[(size_t) tok];
                nll_ref -= (double) minlp + (double) scale * q[tok];
                kl += k;
                kls.push_back(k);
                same += argmax(me, n_vocab) == ra;
                ++n;
            }
        }
        const double t2 = now();
        std::printf("chunk %d: prompt %d tokens %.1f s (%.0f tok/s), %d scored in %.1f s; running KL %.5f, top-1 same "
                    "%.2f%%\n",
                    c, first, t1 - t0, first / (t1 - t0), nrow, t2 - t1, kl / n, 100.0 * same / n);
        std::fflush(stdout);
    }
    std::sort(kls.begin(), kls.end());
    std::printf("KLD over %ld positions: mean %.6f, median %.6f, p99 %.6f, max %.6f\n", n, kl / n, kls[kls.size() / 2],
                kls[(size_t) (kls.size() * 0.99)], kls.back());
    std::printf("top-1 same: %.3f%%;  PPL this %.4f, reference %.4f\n", 100.0 * same / n, std::exp(nll_me / n),
                std::exp(nll_ref / n));
    return 0;
}

// --kld-topk FILE (tests): the model against the quants' own oracle - a top-k reference ("_hy4top_": n_ctx, k, rows;
// tokens [rows][n_ctx] int32, mask [rows][n_ctx-1] u8, logp [rows][n_ctx][k] f32, idx [rows][n_ctx][k] int32), scored
// as the quantizer scores (top-k KL with the tails lumped, the same top token), the masked positions of each row's
// second half: the first half in one call (the prompt path), then windows of kMaxWin (the token path).  save: a line
// a scored position "row pos kl same" (paired comparisons)
int run_kld_topk(hy4::Model& m, const std::string& path, int chunks, const std::string& save) {
    std::ifstream f(path, std::ios::binary);
    char magic[8];
    int32_t hd[3] = {0, 0, 0};
    if (!f.read(magic, 8) || std::memcmp(magic, "_hy4top_", 8) != 0 || !f.read((char*) hd, sizeof hd)) {
        std::fprintf(stderr, "%s: not a top-k reference\n", path.c_str());
        return 1;
    }
    const int n_ctx = hd[0], K = hd[1], rows = hd[2], nv = m.vocab();
    std::vector<int32_t> tok((size_t) rows * n_ctx);
    std::vector<uint8_t> mask((size_t) rows * (n_ctx - 1));
    std::vector<float> rlp((size_t) rows * n_ctx * K);
    std::vector<int32_t> rix((size_t) rows * n_ctx * K);
    f.read((char*) tok.data(), (std::streamsize) (tok.size() * 4));
    f.read((char*) mask.data(), (std::streamsize) mask.size());
    f.read((char*) rlp.data(), (std::streamsize) (rlp.size() * 4));
    if (!f.read((char*) rix.data(), (std::streamsize) (rix.size() * 4))) {
        std::fprintf(stderr, "%s: cut short\n", path.c_str());
        return 1;
    }
    std::FILE* out = save.empty() ? nullptr : std::fopen(save.c_str(), "w");
    const int use = chunks > 0 ? std::min(chunks, rows) : rows, first = n_ctx / 2;
    std::vector<float> logits((size_t) hy4::k::kMaxWin * nv);
    std::vector<double> lp, kls;
    double kl = 0;
    long n = 0, same = 0;
    for (int r = 0; r < use; ++r) {
        const int* ids = tok.data() + (size_t) r * n_ctx;
        std::string err;
        const double t0 = now();
        if (!m.forward(ids, first, 0, 0, nullptr, err)) {
            std::fprintf(stderr, "forward: %s\n", err.c_str());
            return 1;
        }
        for (int p = first; p < n_ctx - 1; p += hy4::k::kMaxWin) {
            const int T = std::min(hy4::k::kMaxWin, n_ctx - 1 - p);
            if (!m.forward(ids + p, T, p, T, logits.data(), err)) {
                std::fprintf(stderr, "forward at %d: %s\n", p, err.c_str());
                return 1;
            }
            for (int t = 0; t < T; ++t) {
                const int pos = p + t;
                if (!mask[(size_t) r * (n_ctx - 1) + pos]) continue;
                const float* me = logits.data() + (size_t) t * nv;
                log_softmax(me, nv, lp);
                const float* rl = rlp.data() + ((size_t) r * n_ctx + pos) * K;
                const int32_t* ri = rix.data() + ((size_t) r * n_ctx + pos) * K;
                double k = 0, pr_s = 0, q_s = 0;
                for (int j = 0; j < K; ++j) {
                    const double pr = std::exp((double) rl[j]), q = lp[(size_t) ri[j]];
                    k += pr * ((double) rl[j] - q);
                    pr_s += pr;
                    q_s += std::exp(q);
                }
                const double pt = std::max(1e-9, 1.0 - pr_s), qt = std::max(1e-9, 1.0 - q_s);
                k += pt * (std::log(pt) - std::log(qt));
                const int s = argmax(me, nv) == ri[0];
                kl += k;
                same += s;
                ++n;
                kls.push_back(k);
                if (out) std::fprintf(out, "%d %d %.6g %d\n", r, pos, k, s);
            }
        }
        std::printf("row %d: %.1f s; running KL %.5f, top-1 same %.2f%% (%ld positions)\n", r, now() - t0,
                    n ? kl / n : 0.0, n ? 100.0 * same / n : 0.0, n);
        std::fflush(stdout);
    }
    if (out) std::fclose(out);
    if (kls.empty()) return 1;
    std::sort(kls.begin(), kls.end());
    std::printf("KLD-topk over %ld positions: mean %.6f, median %.6f, p99 %.6f; top-1 same %.3f%%\n", n, kl / n,
                kls[kls.size() / 2], kls[(size_t) (kls.size() * 0.99)], 100.0 * same / n);
    return 0;
}

// stdin's lines on a thread of their own: STOP / WRAP are seen while a request runs
struct Lines {
    std::mutex mu;
    std::condition_variable cv;
    std::deque<std::string> q;
    bool eof = false;
    std::atomic<bool> stop{false}, wrap{false};
    std::atomic<bool> stop_all{false};   // (PR2) a bare STOP with --parallel: every conversation (stop: N=1's flag)
    // (PR2) --parallel: STOP <rid> is per conversation.
    mutable std::mutex rid_mu;
    std::vector<int> rid_stop;
    void note_stop(int rid) {
        if (rid <= 0) return;
        std::lock_guard<std::mutex> lk(rid_mu);
        if (std::find(rid_stop.begin(), rid_stop.end(), rid) == rid_stop.end()) rid_stop.push_back(rid);
    }
    bool asked_stop(int rid) const {
        if (rid <= 0) return stop.load();
        if (stop_all.load()) return true;
        std::lock_guard<std::mutex> lk(rid_mu);
        return std::find(rid_stop.begin(), rid_stop.end(), rid) != rid_stop.end();
    }
    void forget(int rid) {   // (PR2) a finished request's STOP is dropped (a direct client may reuse its rid)
        std::lock_guard<std::mutex> lk(rid_mu);
        rid_stop.erase(std::remove(rid_stop.begin(), rid_stop.end(), rid), rid_stop.end());
    }
    void start() {
        std::thread([this] {
            std::string buf;
            char chunk[4096];
            for (;;) {
                const long n = mm3::os::read_stdin(chunk, sizeof chunk);
                if (n <= 0) break;
                buf.append(chunk, (size_t) n);
                for (size_t nl; (nl = buf.find('\n')) != std::string::npos;) {
                    std::string l = buf.substr(0, nl);
                    buf.erase(0, nl + 1);
                    if (!l.empty() && l.back() == '\r') l.pop_back();
                    if (l == "STOP" || l.rfind("STOP ", 0) == 0) {
                        stop.store(true);   // (N=1) either form ends the one conversation
                        if (l == "STOP") stop_all.store(true);   // (multi) a bare STOP ends every conversation
                        else note_stop(std::atoi(l.c_str() + 5));   // STOP <rid>: that conversation alone
                        continue;
                    }
                    if (l == "WRAP") {
                        wrap.store(true);
                        continue;
                    }
                    std::lock_guard<std::mutex> lk(mu);
                    q.push_back(std::move(l));
                    cv.notify_one();
                }
            }
            std::lock_guard<std::mutex> lk(mu);
            eof = true;
            cv.notify_one();
        }).detach();
    }
    bool next(std::string& out) {
        std::unique_lock<std::mutex> lk(mu);
        cv.wait(lk, [&] { return !q.empty() || eof; });
        if (q.empty()) return false;
        out = std::move(q.front());
        q.pop_front();
        return true;
    }
};

bool parse_gen(const std::string& line, Req& r) {
    const bool geni = line.rfind("GENI ", 0) == 0;
    std::istringstream is(line.substr(geni ? 5 : 4));
    if (!(is >> r.max_new)) return false;
    for (std::string tok; is >> tok;) {
        const size_t eq = tok.find('=');
        if (eq == std::string::npos) {
            if (geni && r.file.empty()) {
                r.file = tok;
                continue;
            }
            r.ids = parse_ids(tok);
            break;
        }
        const std::string k = tok.substr(0, eq), v = tok.substr(eq + 1);
        if (k == "temperature") r.temperature = std::strtof(v.c_str(), nullptr);
        else if (k == "top_p") r.top_p = std::strtof(v.c_str(), nullptr);
        else if (k == "top_k") r.top_k = std::atoi(v.c_str());
        else if (k == "min_p") r.min_p = std::strtof(v.c_str(), nullptr);
        else if (k == "seed") r.seed = std::strtoull(v.c_str(), nullptr, 10);
        else if (k == "penalty_last_n") r.pen_n = std::atoi(v.c_str());
        else if (k == "penalty_repeat") r.pen_repeat = std::strtof(v.c_str(), nullptr);
        else if (k == "penalty_freq") r.pen_freq = std::strtof(v.c_str(), nullptr);
        else if (k == "penalty_present") r.pen_present = std::strtof(v.c_str(), nullptr);
        else if (k == "think_budget") r.think_budget = std::atoll(v.c_str());
        else if (k == "think_end") r.think_end = std::atoi(v.c_str());
        else if (k == "spec") r.spec = std::atoi(v.c_str()) != 0;
        else if (k == "ablate") r.ablate = std::atoi(v.c_str()) != 0;
        else if (k == "rid") r.rid = std::atoi(v.c_str());   // (PR2) --parallel: every request's line carries its id
        else if (k == "dspark_conf" || k == "spec_min_p") r.conf = std::strtof(v.c_str(), nullptr);
        // (keys this engine does not use are taken and ignored)
    }
    return !r.ids.empty();
}

// GENI's file (serve/hy4_vision.py, maya-mm3's format): int32 'MMI1', int32 count, then per picture int64 start (the
// position of its first image token), int32 width, int32 height, height x width x 3 RGB bytes
struct Pic {
    long long start = 0;
    int width = 0, height = 0;
    std::vector<uint8_t> rgb;
    uint64_t hash = 0;   // (FNV-1a over its size and pixels: the state's pictures told apart)
};

bool read_pics(const std::string& path, std::vector<Pic>& v, std::string& err) {
    v.clear();
    std::ifstream f(path, std::ios::binary);
    char magic[4];
    int32_t n = 0;
    if (!f.read(magic, 4) || std::memcmp(magic, "MMI1", 4) != 0 || !f.read((char*) &n, 4) || n < 0 || n > 4096) {
        err = path + ": not a pictures file (MMI1)";
        return false;
    }
    for (int i = 0; i < n; ++i) {
        Pic q;
        int64_t st = 0;
        int32_t wh[2] = {0, 0};
        if (!f.read((char*) &st, 8) || !f.read((char*) wh, 8) || wh[0] <= 0 || wh[1] <= 0 ||
            (long long) wh[0] * wh[1] > (1LL << 26)) {
            err = path + ": picture " + std::to_string(i) + " is cut short";
            return false;
        }
        q.start = st;
        q.width = wh[0];
        q.height = wh[1];
        q.rgb.resize((size_t) wh[0] * wh[1] * 3);
        if (!f.read((char*) q.rgb.data(), (std::streamsize) q.rgb.size())) {
            err = path + ": picture " + std::to_string(i) + " is cut short";
            return false;
        }
        uint64_t h = 1469598103934665603ull;
        auto mix = [&](const uint8_t* b, size_t k) {
            for (size_t j = 0; j < k; ++j) h = (h ^ b[j]) * 1099511628211ull;
        };
        mix((const uint8_t*) wh, 8);
        mix(q.rgb.data(), q.rgb.size());
        q.hash = h;
        v.push_back(std::move(q));
    }
    return true;
}

// the pictures' spans in ids: the start of image token, its image tokens ((height / 32) * (width / 32 + 1) of them),
// the end of image token - and no image token outside one; their rows for those that end at or after position `from`
// (the others' positions are the state's already)
bool picture_rows(hy4::Model& m, const std::vector<Pic>& pics, const std::vector<int>& ids, size_t from,
                  std::vector<hy4::Model::Image>& out, std::string& err) {
    out.clear();
    const hy4::VisionGeo* vg = m.vision();
    if (!vg) {
        err = "this engine has no vision tower (a pack with the mmproj file, --vision on), so it cannot read pictures";
        return false;
    }
    std::vector<char> covered(ids.size(), 0);
    for (size_t i = 0; i < pics.size(); ++i) {
        const Pic& q = pics[i];
        const long long n = vg->tokens(q.width, q.height);
        if (n == 0) {
            err = "picture " + std::to_string(i) + ": " + std::to_string(q.width) + " x " + std::to_string(q.height) +
                  " pixels (sides multiples of " + std::to_string(vg->factor()) + ", at most " +
                  std::to_string(vg->max_pixels) + " pixels)";
            return false;
        }
        if (q.start < 1 || q.start + n >= (long long) ids.size() || ids[(size_t) q.start - 1] != vg->image_start ||
            ids[(size_t) (q.start + n)] != vg->image_end) {
            err = "picture " + std::to_string(i) + "'s span (" + std::to_string(n) + " image tokens at " +
                  std::to_string(q.start) + ") is not between the prompt's start and end of image tokens";
            return false;
        }
        for (long long k = q.start; k < q.start + n; ++k) {
            if (ids[(size_t) k] != vg->image_token || covered[(size_t) k]) {
                err = "picture " + std::to_string(i) + "'s span is not a run of image tokens of its own";
                return false;
            }
            covered[(size_t) k] = 1;
        }
        if (q.start + n > (long long) from) {
            hy4::Model::Image im;
            im.start = q.start;
            if (!m.encode_image(q.rgb.data(), q.width, q.height, im.rows, err)) return false;
            out.push_back(std::move(im));
        }
    }
    for (size_t k = 0; k < ids.size(); ++k)
        if (ids[k] == vg->image_token && !covered[k]) {
            err = "an image token at " + std::to_string(k) + " without its picture";
            return false;
        }
    return true;
}

// A row's next-token distribution, as mm3::sample::dist gives it, without a copy of the whole row where it is not
// needed: greedy without penalties is the row's argmax (ties: the lower id); sampling without penalties takes the
// tokens within 40 nats of the top (temperature-scaled) - the rest hold under 1e-12 of the mass - to mm3's candidate
// form.  Penalties: the whole row, as before.
// (top: the row's largest value's index when the engine has it - Model::row_top - else -1, the walk)
std::vector<std::pair<int, double>> row_dist(const float* row, int V, const mm3::sample::Req& r,
                                             const std::vector<int>& hist, int top = -1) {
    if (mm3::sample::penalised(r)) return mm3::sample::dist(row, V, r, hist);
    int b = top;
    if (b < 0) {
        b = 0;
        for (int i = 1; i < V; ++i)
            if (row[i] > row[b]) b = i;
    }
    if (!(r.temperature > 0.0f)) return {{b, 1.0}};
    if (r.top_k > 0 && r.top_k < V) {
        // top_k: the k largest (ties: the lower id, as dist_c's sort) without sorting the row - every block of 1024's
        // largest value (a pass), the k-th largest of those a floor the k largest are all at or above (k distinct
        // values reach it), the values at or above it (a second pass: a few hundred) to dist_c
        const int bs = 1024, nb = (V + bs - 1) / bs;
        const size_t k = (size_t) r.top_k;
        if ((size_t) nb >= k) {
            std::vector<float> bm((size_t) nb);
            for (int q = 0; q < nb; ++q) {
                const int a0 = q * bs, a1 = std::min(V, a0 + bs);
                float mx = row[a0];
                for (int i = a0 + 1; i < a1; ++i) mx = row[i] > mx ? row[i] : mx;
                bm[(size_t) q] = mx;
            }
            std::nth_element(bm.begin(), bm.begin() + (long) (k - 1), bm.end(), std::greater<float>());
            const float floor_v = bm[k - 1];
            std::vector<std::pair<int, float>> c;
            for (int i = 0; i < V; ++i)
                if (row[i] >= floor_v) c.push_back({i, row[i]});
            return mm3::sample::dist_c(std::move(c), {}, {}, r, hist);
        }
    }
    const float cut = row[b] - 40.0f * r.temperature;
    if (!(r.top_k > 0) && !(r.top_p < 1.0f) && !(r.min_p > 0.0f)) {
        // plain sampling: the softmax itself, nothing to cut or sort - the top first, the others by id (a draw from
        // them is a draw from the distribution, whatever their order)
        std::vector<std::pair<int, double>> d;
        d.push_back({b, 1.0});
        double z = 1.0;
        const double inv_t = 1.0 / r.temperature;
        for (int i = 0; i < V; ++i)
            if (i != b && row[i] >= cut) {
                const double q = std::exp((double) (row[i] - row[b]) * inv_t);
                d.push_back({i, q});
                z += q;
            }
        for (auto& e : d) e.second /= z;
        return d;
    }
    std::vector<std::pair<int, float>> c;
    for (int i = 0; i < V; ++i)
        if (row[i] >= cut) c.push_back({i, row[i]});
    return mm3::sample::dist_c(std::move(c), {}, {}, r, hist);
}

// Plain sampling (a temperature, no penalties, no top_k / top_p / min_p): a row's weights e[i] = exp((x_i - max) / T)
// in float (a polynomial on [-0.5, 0.5] after the power of two, ~1e-7 relative - a loop the compiler vectorizes), their
// sum, and a walk over them only for a draw: a round's few rows cost a pass each, not a sorted copy of the vocabulary
inline float exp_neg(float x) {   // x <= 0
    x = x < -87.0f ? -87.0f : x;
    const float t = x * 1.44269504f;
    const float n = (t + 12582912.0f) - 12582912.0f;   // (round to nearest)
    const float f = t - n;
    const float p =
        1.0f + f * (0.693147182f + f * (0.240226507f + f * (0.0555041087f + f * (0.00961812911f +
                                                                                   f * (0.00133335581f + f * 0.000154035304f)))));
    int32_t bits;
    std::memcpy(&bits, &p, 4);
    bits += (int32_t) n << 23;
    float r;
    std::memcpy(&r, &bits, 4);
    return r;
}
struct Weights {
    int top = 0;
    double z = 0;
    float m = 0, inv_t = 1.0f, cut = 0;
    const float* rptr = nullptr;
    std::vector<int> idx;
    std::vector<float> wt;
    void of(const float* row, int V, float temperature, int top_known = -1) {
        top = top_known >= 0 ? top_known : argmax(row, V);
        rptr = row;
        m = row[top];
        inv_t = 1.0f / temperature;
        // exp(-28) = 6.9e-13 (below F32 precision): skip the ~99.5% of vocab with negligible probability mass
        cut = m - 28.0f * temperature;
        idx.clear();
        wt.clear();
        double sz = 0;
        int i = 0;
#if defined(__AVX2__)
        const __m256 vcut = _mm256_set1_ps(cut);
        for (; i + 32 <= V; i += 32) {
            const int m0 = _mm256_movemask_ps(_mm256_cmp_ps(_mm256_loadu_ps(row + i), vcut, _CMP_GE_OQ));
            const int m1 = _mm256_movemask_ps(_mm256_cmp_ps(_mm256_loadu_ps(row + i + 8), vcut, _CMP_GE_OQ));
            const int m2 = _mm256_movemask_ps(_mm256_cmp_ps(_mm256_loadu_ps(row + i + 16), vcut, _CMP_GE_OQ));
            const int m3 = _mm256_movemask_ps(_mm256_cmp_ps(_mm256_loadu_ps(row + i + 24), vcut, _CMP_GE_OQ));
            unsigned mask = (unsigned) m0 | ((unsigned) m1 << 8) | ((unsigned) m2 << 16) | ((unsigned) m3 << 24);
            while (mask) {
#if defined(_MSC_VER)
                unsigned long b_ul = 0;
                _BitScanForward(&b_ul, mask);
                const int b = (int) b_ul;
#else
                const int b = __builtin_ctz(mask);
#endif
                mask &= mask - 1u;
                const int id = i + b;
                const float e = exp_neg((row[id] - m) * inv_t);
                idx.push_back(id);
                wt.push_back(e);
                sz += (double) e;
            }
        }
#else
        for (; i + 16 <= V; i += 16) {
            int any = 0;
            for (int j = 0; j < 16; ++j) any |= (row[i + j] >= cut);
            if (!any) continue;
            for (int j = 0; j < 16; ++j) {
                const float v = row[i + j];
                if (v >= cut) {
                    const float e = exp_neg((v - m) * inv_t);
                    idx.push_back(i + j);
                    wt.push_back(e);
                    sz += (double) e;
                }
            }
        }
#endif
        for (; i < V; ++i) {
            const float v = row[i];
            if (v >= cut) {
                const float e = exp_neg((v - m) * inv_t);
                idx.push_back(i);
                wt.push_back(e);
                sz += (double) e;
            }
        }
        z = sz;
    }
    double p(int t) const {
        const float v = rptr[t];
        if (v < cut) return 0.0;
        return (double) exp_neg((v - m) * inv_t) / z;
    }
    // a draw (u in [0, 1)), without `skip` (renormalised; -1: none)
    int draw(double u, int skip = -1) const {
        double skip_w = 0.0;
        if (skip >= 0 && rptr[skip] >= cut) skip_w = (double) exp_neg((rptr[skip] - m) * inv_t);
        double tot = z - skip_w;
        if (!(tot > 0)) return top;
        double target = u * tot, acc = 0;
        int last = top;
        const size_t n = idx.size();
        for (size_t k = 0; k < n; ++k) {
            const int id = idx[k];
            if (id == skip) continue;
            acc += (double) wt[k];
            last = id;
            if (acc > target) return id;
        }
        return last;
    }
};
inline bool plain_sampling(const mm3::sample::Req& r) {
    return r.temperature > 0.0f && !mm3::sample::penalised(r) && !(r.top_k > 0) && !(r.top_p < 1.0f) &&
           !(r.min_p > 0.0f);
}
inline bool greedy_top(const mm3::sample::Req& r) {
    return !(r.temperature > 0.0f) && !mm3::sample::penalised(r);
}

// The copy drafts (--lookup on|off, on; HY4_LOOKUP=0 off): where an answer repeats text it has seen - its prompt or
// itself: an edit, a quote, a refactor - the tokens that followed the longest earlier occurrence of its last tokens
// (maya::spec's suffix drafter: no weights, no GPU, microseconds) are drafts the model keeps many of at once, a window
// of up to 8 tokens for one pass and no draft step before it.  Every step the run is set against what the step then
// made (the drafts kept and the token after them) at no cost: a run is taken without asking the drafter once the runs
// before it foretold `hot_need` tokens in a row and its match is `match_need` long - and, before that, where the
// drafter's own drafts agree with its start as far as they go and it is longer than they are.  With no drafter loaded:
// where the match is `need` tokens long.  Verified token by token like the drafter's, so the tokens are the model's
// either way.
struct Lookup {
    static constexpr int kMaxMatch = 64;
    maya::spec::SuffixDrafter sd{3, kMaxMatch, (size_t) 1 << 19};
    bool on = false;
    // (a run of 7 drafts - a window of 8 tokens: 18 ms on eight RTX 5060 Ti, where the drafter's 5 are 13.6 - and, once
    //  such a window was kept whole, of up to cap_max: 16 tokens are 31 ms, every token past the 8th 1.5 to 1.7 ms;
    //  back to 7 after a window that was not kept whole)
    int cap_max = hy4::k::kMaxWin - 1, cap0 = 7, cap = 7, need = 12, hot_need = 4, match_need = 6;
    int hot = 0;      // (the tokens in a row the runs foretold, up to now)
    int prev_n = 0, prev_match = 0, since = 0;   // (the run before: its length and match, the tokens made since)
    long long off = 0, acc = 0, rounds = 0;
    int32_t buf[hy4::k::kMaxWin];
    void start(const int* ids, size_t n) {
        if (!on) return;
        sd.reset();
        sd.append(ids, n);
        hot = 0;
        cap = std::min(cap0, cap_max);
        prev_n = prev_match = since = 0;
    }
    void add(int t) {
        if (!on) return;
        sd.append(t);
        ++since;
    }
    // the run after the text's last tokens -> buf (0: none)
    // (a run that goes on where the one before it stood has its match longer by the tokens made since: one whose match
    //  is shorter is another place in the text - what the runs before it foretold says nothing of it - and a run past
    //  7 drafts is taken from a match of 16 and more)
    int propose(long long room) {
        if (!on || room <= 0 || cap_max <= 0) return 0;
        int n = sd.propose((int) std::min<long long>(room, cap), buf);
        const int m = n > 0 ? sd.last_match() : 0;
        if (n <= 0 || prev_n <= 0 || m < std::min(kMaxMatch, prev_match + since)) hot = 0;
        if (n > cap0 && m < 16) n = cap0;
        prev_n = n;
        prev_match = m;
        since = 0;
        return n;
    }
    int match() const { return sd.last_match(); }
    bool sure() const { return hot >= hot_need && match() >= match_need; }
    void seen(int k, int kept) {   // (a window of the run's drafts: counted, the next run's length by it)
        ++rounds;
        off += k;
        acc += kept;
        cap = kept == k && k >= std::min(cap0, cap_max) ? cap_max : std::min(cap0, cap_max);
    }
    // the step's run (nl tokens in buf) against what the step made: the drafts kept, then the token after them
    // (next < 0: none - the answer ended)
    void judge(int nl, const int* kept_tok, int kept, int next) {
        if (!on) return;
        int n = 0;
        bool right = nl > 0;
        for (int i = 0; right && i < kept && i < nl; ++i, ++n) right = buf[i] == kept_tok[i];
        if (right && kept < nl && next >= 0) {
            right = buf[kept] == next;
            ++n;
        }
        hot = right && n > 0 ? std::min(hot + n, 1 << 20) : 0;
    }
    // This step's drafts from a run of nl tokens (propose's) and the drafter's own (drafts, k of them above the floor;
    // none where it was not asked): true where the run is taken - drafts and k are then the run's
    bool take(int nl, bool asked, bool drafter, std::vector<int>& drafts, int& k) {
        if (nl <= 0) return false;
        if (asked) {
            if (drafts.empty()) return false;
            const size_t lim = std::min(drafts.size(), (size_t) nl);
            for (size_t i = 0; i < lim; ++i)
                if (drafts[i] != buf[i]) return false;
            if (nl <= k) return false;   // (no longer than the drafter's own)
        } else if (!sure() && (drafter || match() < need)) {
            return false;
        }
        drafts.assign(buf, buf + nl);
        k = nl;
        return true;
    }
};
struct LookupArgs {
    bool on = true;
    int cap_max = hy4::k::kMaxWin - 1, need = 12, hot_need = 4;
};

// The drafts a step may add to its usual ones: one more for every `need` steps in a row whose drafts were all kept, up
// to n_more (need 0: n_more always) - and none for a while once the added drafts are not being kept: an added draft
// costs a draft step and a token more in the window, about half of what a kept token is worth, so while fewer than
// half of the recent ones held (the first one counts: nothing is assumed of a text) they are left out for a number of
// steps that doubles each time, until one is kept again.
struct Extra {
    int n_more = 0, need = 1;
    int streak = 0, pause = 0, wait = 16;
    double rate = 0.55;   // (the added drafts kept, lately)
    int now() {
        if (pause > 0) {
            --pause;
            return 0;
        }
        return need > 0 ? std::min(n_more, streak / need) : n_more;
    }
    // a step's k drafts in the window, `kept` of them kept; base: its usual drafts
    void seen(int k, int kept, int base) {
        streak = k > 0 && kept == k ? streak + 1 : 0;
        if (k <= base) return;
        const bool held = kept > base;
        rate = 0.875 * rate + (held ? 0.125 : 0.0);
        if (held) wait = 16;
        if (rate < 0.5) {
            pause = wait;
            wait = std::min(wait * 2, 512);
            rate = 0.55;
        }
    }
};

// a picture in the caches: its first image token's position and its pixels' hash
struct Held {
    long long start;
    uint64_t hash;
};

// Conversations kept aside (DeepSeek's #356, ported - maya-ds4's slot keep): when a request does not continue the
// conversation in the caches, that one is set aside (Model::slot_save) and the kept one this prompt continues the
// furthest is taken back (Model::slot_load), so agents taking turns on one model - an agent's parent and its workers,
// chats - read only their new tokens.  The newest MAYA_HY4_SLOT_CAP (4) in RAM (at most MAYA_HY4_SLOT_RAM_GB of them,
// 0: no byte cap, the count alone), the older ones in MAYA_HY4_SLOT_DIR (<pack>/slots: a .bin and a .meta a conversation, kept
// across runs; MAYA_HY4_SLOT_GB 16 at most, unused MAYA_HY4_SLOT_DAYS 7 removed at a start), conversations of
// MAYA_HY4_SLOT_MIN (1024) tokens on.  A slot keeps its rings' rows of its last MAYA_HY4_SLOT_RING (4096) positions:
// it is taken back whole, or at a position that far back less the window (a history whose last answer was
// rendered again).  MAYA_HY4_SLOT_KEEP=1 turns it on.
struct Slots {
    struct Slot {
        std::vector<int> tokens;
        std::string path;                            // (empty: in RAM)
        uint64_t bytes = 0, used = 0;                // (its size; the clock it was last used at)
        int64_t keep = 0;                            // (its rings' rows: positions [n - keep, n))
        std::shared_ptr<std::vector<uint8_t>> data;  // (RAM; null: the file)
        std::vector<Held> pics;
        bool ablated = false;
    };
    static constexpr uint64_t kMeta = 0x3154454d34594855ull;   // "UHY4MET1"
    hy4::Model& m;
    bool on = false;
    int cap = 4;
    size_t min_tokens = 1024;
    int64_t ring_keep = 4096;
    double ram_gb = 8, dir_gb = 64, days = 7;
    std::string dir;
    std::vector<Slot> list;
    uint64_t clock = 0, seq = 0;
    std::string id_plain, id_abl;   // (the model's slot identities: plain and ablated)

    explicit Slots(hy4::Model& model) : m(model) {}

    static double env_num(const char* name, double dflt) {
        const char* e = std::getenv(name);
        if (!e || !*e) return dflt;
        char* end = nullptr;
        const double v = std::strtod(e, &end);
        if (end == e || !std::isfinite(v) || v < 0) {
            std::fprintf(stderr, "hy4 slots: %s=%s is not a number - %g taken\n", name, e, dflt);
            return dflt;
        }
        return v;
    }
    void note(const std::string& s) const {
        std::fprintf(stderr, "hy4 slots: %s\n", s.c_str());
        std::printf("NOTE sessions: %s\n", s.c_str());
        std::fflush(stdout);
    }
    size_t ram_n() const {
        size_t n = 0;
        for (const Slot& s : list) n += s.path.empty();
        return n;
    }
    uint64_t ram_bytes() const {
        uint64_t b = 0;
        for (const Slot& s : list) b += s.path.empty() ? s.bytes : 0;
        return b;
    }
    uint64_t dir_bytes() const {
        uint64_t b = 0;
        for (const Slot& s : list) b += s.path.empty() ? 0 : s.bytes;
        return b;
    }
    void drop(size_t i) {
        if (!list[i].path.empty()) {
            std::remove(list[i].path.c_str());
            std::remove((list[i].path.substr(0, list[i].path.size() - 4) + ".meta").c_str());
        }
        list.erase(list.begin() + (long) i);
    }

    // the .meta beside a .bin: what choosing a slot needs (its tokens, its rings' rows, its pictures) without its rows
    bool meta_write(const std::string& path, const Slot& s) const {
        const std::string& sid = s.ablated ? id_abl : id_plain;
        std::vector<uint8_t> b;
        auto put = [&](uint64_t v) { b.insert(b.end(), (uint8_t*) &v, (uint8_t*) &v + 8); };
        put(kMeta);
        put(sid.size());
        b.insert(b.end(), sid.begin(), sid.end());
        put(s.bytes);
        put(s.tokens.size());
        b.insert(b.end(), (const uint8_t*) s.tokens.data(), (const uint8_t*) (s.tokens.data() + s.tokens.size()));
        put((uint64_t) s.keep);
        put(s.pics.size());
        for (const Held& h : s.pics) {
            put((uint64_t) h.start);
            put(h.hash);
        }
        put(kMeta);
        const std::string tmp = path + ".tmp";
        std::ofstream f(tmp, std::ios::binary);
        f.write((const char*) b.data(), (std::streamsize) b.size());
        f.close();
        if (!f || std::rename(tmp.c_str(), path.c_str()) != 0) {
            std::remove(tmp.c_str());
            return false;
        }
        return true;
    }
    bool meta_read(const std::string& path, Slot& s) const {
        std::ifstream f(path, std::ios::binary);
        std::vector<uint8_t> b((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
        size_t off = 0;
        auto get = [&](uint64_t& v) {
            if (off + 8 > b.size()) return false;
            std::memcpy(&v, b.data() + off, 8);
            off += 8;
            return true;
        };
        uint64_t magic = 0, idn = 0, nt = 0, kp = 0, np = 0;
        if (!get(magic) || magic != kMeta || !get(idn) || off + idn > b.size()) return false;
        const std::string sid((const char*) b.data() + off, (size_t) idn);
        if (sid == id_plain) s.ablated = false;
        else if (!id_abl.empty() && sid == id_abl) s.ablated = true;
        else return false;
        off += (size_t) idn;
        if (!get(s.bytes) || !get(nt) || nt == 0 || (int64_t) nt > m.max_ctx() || off + 4 * nt > b.size()) return false;
        s.tokens.assign((size_t) nt, 0);
        std::memcpy(s.tokens.data(), b.data() + off, 4 * (size_t) nt);
        off += 4 * (size_t) nt;
        if (!get(kp) || kp == 0 || kp > nt || !get(np) || np > 4096) return false;
        s.keep = (int64_t) kp;
        s.pics.clear();
        for (uint64_t i = 0; i < np; ++i) {
            uint64_t st = 0, h = 0;
            if (!get(st) || !get(h) || st >= nt || (!s.pics.empty() && (long long) st <= s.pics.back().start)) return false;
            s.pics.push_back({(long long) st, h});
        }
        return get(magic) && magic == kMeta && off == b.size();
    }

    // a RAM slot to the folder (.bin, then .meta, each through a .tmp): it is a file slot after
    bool write_file(Slot& s) {
        std::error_code ec;
        const auto sp = std::filesystem::space(dir, ec);
        if (ec || sp.available < s.bytes + (8ull << 30)) {
            note("not written to " + dir + ": less than 8 GB would be free beside it");
            return false;
        }
        const long long ms = (long long) std::chrono::duration_cast<std::chrono::milliseconds>(
                                 std::chrono::system_clock::now().time_since_epoch()).count();
        const std::string base = dir + "/slot-" + std::to_string(ms) + "-" + std::to_string(++seq);
        const std::string bin = base + ".bin", tmp = bin + ".tmp";
        {
            std::ofstream f(tmp, std::ios::binary);
            f.write((const char*) s.data->data(), (std::streamsize) s.data->size());
            f.close();
            if (!f || std::rename(tmp.c_str(), bin.c_str()) != 0) {
                std::remove(tmp.c_str());
                note("a conversation could not be written to " + dir);
                return false;
            }
        }
        if (!meta_write(base + ".meta", s)) {
            std::remove(bin.c_str());
            note("a conversation's .meta could not be written to " + dir);
            return false;
        }
        s.path = bin;
        s.data.reset();
        trim(bin);
        return true;
    }
    // the folder within MAYA_HY4_SLOT_GB: its least recently used file slots dropped (never the one just written)
    void trim(const std::string& keep_path) {
        const uint64_t cap = (uint64_t) (dir_gb * 1e9);
        while (dir_bytes() > cap) {
            size_t v = list.size();
            for (size_t i = 0; i < list.size(); ++i)
                if (!list[i].path.empty() && list[i].path != keep_path && (v == list.size() || list[i].used < list[v].used))
                    v = i;
            if (v == list.size()) break;
            drop(v);
        }
    }

    // at the start: MAYA_HY4_SLOT_*, the folder's slots from earlier runs (what does not check out removed)
    void start(const std::string& pack) {
        on = env_num("MAYA_HY4_SLOT_KEEP", 0) != 0;
        cap = (int) env_num("MAYA_HY4_SLOT_CAP", 4);
        if (!on || cap <= 0) {
            on = false;
            return;
        }
        min_tokens = (size_t) env_num("MAYA_HY4_SLOT_MIN", 1024);
        ring_keep = (int64_t) env_num("MAYA_HY4_SLOT_RING", 4096);
        ram_gb = env_num("MAYA_HY4_SLOT_RAM_GB", 0);
        dir_gb = env_num("MAYA_HY4_SLOT_GB", 16);
        days = env_num("MAYA_HY4_SLOT_DAYS", 7);
        const char* d = std::getenv("MAYA_HY4_SLOT_DIR");
        dir = d && *d ? d : pack + "/slots";
        std::error_code ec;
        std::filesystem::create_directories(dir, ec);
        if (!std::filesystem::is_directory(dir, ec)) {
            on = false;
            note("the folder " + dir + " cannot be made: conversations are not kept");
            return;
        }
        id_plain = m.slot_identity_for(false);
        id_abl = m.ablate_loaded() ? m.slot_identity_for(true) : std::string();
        struct Found {
            std::filesystem::file_time_type t;
            Slot s;
        };
        std::vector<Found> found;
        int removed = 0;
        const auto now_t = std::filesystem::file_time_type::clock::now();
        for (const auto& e : std::filesystem::directory_iterator(dir, ec)) {
            const std::string name = e.path().filename().string(), p = e.path().string();
            if (name.rfind("slot-", 0) != 0) continue;
            const bool is_meta = name.size() > 5 && name.compare(name.size() - 5, 5, ".meta") == 0;
            const bool is_bin = name.size() > 4 && name.compare(name.size() - 4, 4, ".bin") == 0;
            if (!is_meta && !is_bin) {   // (a write cut off: its .tmp)
                std::filesystem::remove(e.path(), ec);
                ++removed;
                continue;
            }
            if (!is_meta) {
                if (!std::filesystem::exists(p.substr(0, p.size() - 4) + ".meta", ec)) {
                    std::filesystem::remove(e.path(), ec);
                    ++removed;
                }
                continue;
            }
            Slot s;
            const std::string bin = p.substr(0, p.size() - 5) + ".bin";
            const auto t = std::filesystem::last_write_time(e.path(), ec);
            const double age = std::chrono::duration<double>(now_t - t).count() / 86400.0;
            const bool good = meta_read(p, s) && std::filesystem::exists(bin, ec) &&
                              std::filesystem::file_size(bin, ec) == s.bytes && s.bytes > 0 && age <= days;
            if (!good) {
                std::filesystem::remove(e.path(), ec);
                std::filesystem::remove(bin, ec);
                ++removed;
                continue;
            }
            s.path = bin;
            found.push_back({t, std::move(s)});
        }
        std::sort(found.begin(), found.end(), [](const Found& a, const Found& b) { return a.t < b.t; });
        for (Found& f : found) {
            f.s.used = ++clock;
            list.push_back(std::move(f.s));
        }
        char b[320], rb[48];
        if (ram_gb > 0) std::snprintf(rb, sizeof rb, "%.1f GB at most", ram_gb);
        else std::snprintf(rb, sizeof rb, "no byte cap");
        std::snprintf(b, sizeof b, "on - %d in RAM (%s), the rest in %s (%.0f GB at most), %lld ring rows a "
                      "conversation; %zu kept from earlier runs%s", cap, rb, dir.c_str(), dir_gb,
                      (long long) ring_keep, list.size(), removed ? (", " + std::to_string(removed) + " removed").c_str() : "");
        note(b);
        trim("");
#if defined(SIGTERM)
        std::signal(SIGTERM, SIG_IGN);   // (a write is never cut off: the server ends the engine with QUIT)
#endif
#if defined(SIGINT)
        std::signal(SIGINT, SIG_IGN);
#endif
    }

    // the conversation in the caches set aside (it is a new state: changed since it was taken or saved)
    void put(const std::vector<int>& state, const std::vector<Held>& held, bool& dirty, const char* why = "") {
        if (!on || !dirty || state.size() < min_tokens) return;
        const double t0 = now();
        auto buf = std::make_shared<std::vector<uint8_t>>();
        std::string e;
        const uint64_t b = m.slot_save(state, ring_keep, *buf, e);
        if (!b) {
            note("not saved (" + e + ")");
            return;
        }
        uint64_t idn = 0, kp = 0;
        std::memcpy(&idn, buf->data() + 8, 8);
        std::memcpy(&kp, buf->data() + 16 + idn + 8, 8);
        const bool cur_abl = m.ablating();
        for (size_t i = list.size(); i-- > 0;)   // (the older states this one continues: superseded)
            if (list[i].ablated == cur_abl && list[i].tokens.size() <= state.size() &&
                std::equal(list[i].tokens.begin(), list[i].tokens.end(), state.begin()))
                drop(i);
        Slot s;
        s.tokens = state;
        s.bytes = b;
        s.used = ++clock;
        s.keep = (int64_t) kp;
        s.data = buf;
        s.ablated = cur_abl;
        for (const Held& h : held)
            if (h.start < (long long) state.size()) s.pics.push_back(h);
        list.push_back(std::move(s));
        dirty = false;
        const uint64_t budget = (uint64_t) (ram_gb * 1e9);
        while (ram_n() > (size_t) cap || (budget > 0 && ram_n() > 1 && ram_bytes() > budget)) {
            size_t v = list.size();
            for (size_t i = 0; i < list.size(); ++i)
                if (list[i].path.empty() && (v == list.size() || list[i].used < list[v].used)) v = i;
            if (v == list.size() || !write_file(list[v])) {
                if (v < list.size()) drop(v);
            }
        }
        char nb[240];
        std::snprintf(nb, sizeof nb, "saved a %zu-token conversation%s (%.2f GB, %.2f s); %zu in RAM, %zu in %s",
                      state.size(), why, b / 1e9, now() - t0, ram_n(), list.size() - ram_n(), dir.c_str());
        note(nb);
    }

    // the kept conversation this prompt continues the furthest - past `floor` (what the caches' own conversation gives
    // it) - into the caches: its usable length (state and held then its own; 0: none taken, the caches as they were;
    // lost: a load that failed and left the caches empty)
    size_t take(const std::vector<int>& ids, const std::vector<Held>& want, bool want_abl, size_t floor,
                std::vector<int>& state, std::vector<Held>& held, bool& dirty, bool& lost) {
        lost = false;
        if (!on || ids.size() < 2) return 0;
        const int64_t back = 511;   // (the window a forward reads before it: Model::resumable's)
        size_t best = list.size(), len = floor;
        for (size_t i = 0; i < list.size(); ++i) {
            const Slot& s = list[i];
            if (s.ablated != want_abl) continue;
            const size_t n = s.tokens.size(), lim = std::min(n, ids.size() - 1);
            size_t c = 0;
            while (c < lim && s.tokens[c] == ids[c]) ++c;
            // (a picture before c in either must be in both, at the same place)
            for (const Held& q : s.pics)
                if (q.start < (long long) c && std::none_of(want.begin(), want.end(), [&](const Held& x) {
                        return x.start == q.start && x.hash == q.hash; }))
                    c = (size_t) q.start;
            for (const Held& x : want)
                if (x.start < (long long) c && std::none_of(s.pics.begin(), s.pics.end(), [&](const Held& q) {
                        return x.start == q.start && x.hash == q.hash; }))
                    c = (size_t) x.start;
            const bool whole = c == n;
            if (!whole && std::max<int64_t>(0, (int64_t) c - back) < (int64_t) n - s.keep) continue;   // (its rings)
            if (c == 0 || c <= len) continue;
            best = i;
            len = c;
        }
        if (best == list.size()) return 0;
        Slot& s = list[best];
        const double t0 = now();
        std::vector<uint8_t> file;
        const uint8_t* p = nullptr;
        size_t bytes = 0;
        if (s.path.empty()) {
            p = s.data->data();
            bytes = s.data->size();
        } else {
            std::ifstream f(s.path, std::ios::binary);
            file.assign((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
            p = file.data();
            bytes = file.size();
        }
        std::vector<int> toks;
        int64_t keep = 0;
        std::string e;
        const bool from_ram = s.path.empty();
        if (bytes != s.bytes || !m.slot_load(p, bytes, toks, keep, e) || toks != s.tokens) {
            note("a kept conversation did not load (" + (e.empty() ? std::string("its file") : e) + "): dropped");
            drop(best);
            if (m.end() == 0) {   // (the caches' conversation is gone too)
                state.clear();
                held.clear();
                lost = true;
            }
            return 0;
        }
        state = toks;
        held = s.pics;
        dirty = false;
        if (!m.resumable((int64_t) len)) {   // (never: take() checked its rings - but the caches hold the slot now)
            note("a kept conversation's rings did not reach its shared start: read again from the start");
            state.clear();
            held.clear();
            lost = true;
            return 0;
        }
        s.used = ++clock;
        if (!s.path.empty()) {
            std::error_code ec;
            std::filesystem::last_write_time(s.path.substr(0, s.path.size() - 4) + ".meta",
                                             std::filesystem::file_time_type::clock::now(), ec);
        }
        char nb[240];
        std::snprintf(nb, sizeof nb, "took back a %zu-token conversation%s from %s (%.2f s); %zu new tokens to read",
                      s.tokens.size(), len < s.tokens.size() ? (" at token " + std::to_string(len)).c_str() : "",
                      from_ram ? "RAM" : "the folder", now() - t0, ids.size() - len);
        note(nb);
        return len;
    }

    // the engine's end: the conversation in the caches, then every RAM slot, to the folder
    void finish(const std::vector<int>& state, const std::vector<Held>& held, bool& dirty) {
        if (!on) return;
        put(state, held, dirty, " as the engine ended");
        int n = 0;
        for (size_t i = list.size(); i-- > 0;)
            if (list[i].path.empty()) {
                if (write_file(list[i])) ++n;
                else drop(i);
            }
        note("wrote " + std::to_string(n) + " conversation(s) to " + dir);
    }
};

// (PR2) a pinned buffer unpinned before its vector frees it (shared by serve() and decode_round)
struct Unpin {
    void* p;
    bool on;
    ~Unpin() {
        if (on) hy4::Model::unpin(p);
    }
};

// (PR2) --parallel line tagging: t_rid < 0 is the original single conversation (exact original bytes).
static thread_local int t_rid = -1;
// (PR2) cancel DONE, used by serve()'s request validation and prefill_step()
static void done_cancel(size_t n_ids) {
    if (t_rid < 0) std::printf("DONE 0 %zu 0.0 0.0 cancel 0 0 0 0 0\n", n_ids);
    else std::printf("DONE %d 0 %zu 0.0 0.0 cancel 0 0 0 0 0\n", t_rid, n_ids);
    std::fflush(stdout);
}

// (PR2) --parallel line tagging. t_rid < 0 is the original single-conversation engine: every helper
// below prints the exact original format (byte-identical). The N-slot scheduler sets t_rid = rid
// around each slot's step so the server can route T/PP/DONE/ERR; STAT stays engine-level (no rid).
static bool stopped(Lines& in) { return t_rid < 0 ? in.stop.load() : in.asked_stop(t_rid); }
static void emit_T(int t) {
    if (t_rid < 0) std::printf("T %d\n", t);
    else std::printf("T %d %d\n", t_rid, t);
}
static void emit_ERR(const char* msg) {
    if (t_rid < 0) std::printf("ERR %s\n", msg);
    else std::printf("ERR %d %s\n", t_rid, msg);
}
static void emit_done_cancel(size_t n_ids, double pre_ms, size_t from) {
    if (t_rid < 0) std::printf("DONE 0 %zu %.1f 0.0 cancel 0 0 %zu 0 0\n", n_ids, pre_ms, from);
    else std::printf("DONE %d 0 %zu %.1f 0.0 cancel 0 0 %zu 0 0\n", t_rid, n_ids, pre_ms, from);
}
static void emit_PP(size_t a, size_t total, double ms, double tok_s, size_t from) {
    if (t_rid < 0) std::printf("PP %zu %zu %.1f %.1f %zu\n", a, total, ms, tok_s, from);
    else std::printf("PP %d %zu %zu %.1f %.1f %zu\n", t_rid, a, total, ms, tok_s, from);
}
static void emit_DONE(long long produced, size_t ids, double pre_ms, double dec_ms, const char* finish,
                      long long d_acc, long long d_off, size_t from, long long hits, long long experts) {
    if (t_rid < 0) std::printf("DONE %lld %zu %.1f %.1f %s %lld %lld %zu %lld %lld\n", produced, ids, pre_ms, dec_ms,
                               finish, d_acc, d_off, from, hits, experts);
    else std::printf("DONE %d %lld %zu %.1f %.1f %s %lld %lld %zu %lld %lld\n", t_rid, produced, ids, pre_ms, dec_ms,
                     finish, d_acc, d_off, from, hits, experts);
}

// (PR2) one conversation's state. N=1 keeps a single instance on serve()'s stack; the
// fields below are the ones a request's prefill and decode both touch (or that must survive
// a decode re-entry once N>1 scheduling arrives). decode-only scratch stays local to decode_round().
struct ConvState {
    std::vector<int>   state;                 // :1273 the tokens in the caches, positions 0 ..
    std::vector<Held>  held;                  // :1275 the pictures in the caches
    bool               dirty = false;        // :1274 caches' conversation changed since put/take
    bool               ablated = false;      // whether `state` in the caches was computed with ablation on
    Req                r;                     // :1302 this request
    std::vector<Pic>   pics;                  // :1308 this request's pictures
    std::string        err;                   // :1286 cross-stage scratch error string (per slot at N>1)
    double             t0 = 0, t1 = 0;        // :1320 / :1410 prefill -> DONE/STAT
    size_t             from = 0;             // :1322 shared prefix -> DONE
    bool               ok = true, cancel = false;   // :1372 prefill outcome -> serve()
    // decode state (kept per conversation so an answer can be re-entered at N>1)
    std::mt19937_64    rng;                   // :1426
    long long          produced = 0;         // :1427
    long long          d_off = 0, d_acc = 0; // :1431
    const char*        finish = "length";    // :1428
    bool               in_think = false;     // :1429
    int                tok = -1;             // :1430
    long long          ex0 = 0, cpu0 = 0;    // :1434
    double             eg0 = 0;              // :1435
    Extra              extra;                // :1436
    bool               spec = false;         // :1452
    float              floor = 0;            // :1453
    std::vector<int>   drafts;               // :1454
    Weights            wts;                  // :1455
    std::vector<float> confs;                // :1456
    Lookup             lk;                   // :1458
    // (PR2-2b) decode re-entry state: tail guards (lgw stays local in decode_round for byte identity).
    bool               ended = false;         // the answer ended (observed by the scheduler)
    bool               tail_done = false;     // the decode tail (DONE/STAT/answered) has run once for this request

};

// (PR2-2b) result of one decode_round call: DR_MORE -> scheduler re-enters this slot next round;
// DR_END / DR_ERR -> the answer ended and the tail (DONE/STAT/answered) ran exactly once.
enum DecodeRound { DR_MORE = 0, DR_END = 1, DR_ERR = 2 };

// (PR2-2b) once per request, right after prefill_step returns PF_OK while this slot is bound.
// `lg` is this slot's prompt-last-token logits. N=1's serve() calls it at the old decode_round entry
// position. Holds every "start of answer" value so decode_round can be re-entered without losing
// copy-draft / rng / draft momentum (lk = Lookup{} happens here, ONCE -- never on re-entry).
static void begin_decode(ConvState& cs, hy4::Model& m, std::vector<float>& lg,
                         unsigned long long& counter, int n_draft, float floor0,
                         int n_more, float sure, int need, const LookupArgs& la) {
    Req& r = cs.r; std::vector<int>& state = cs.state; std::mt19937_64& rng = cs.rng;
    long long& produced = cs.produced; const char*& finish = cs.finish; bool& in_think = cs.in_think;
    int& tok = cs.tok; long long& d_off = cs.d_off; long long& d_acc = cs.d_acc;
    long long& ex0 = cs.ex0; long long& cpu0 = cs.cpu0; double& eg0 = cs.eg0;
    Extra& extra = cs.extra; bool& spec = cs.spec; float& floor = cs.floor; Lookup& lk = cs.lk;
    (void) sure;
    ++counter;
    rng = std::mt19937_64(r.seed != 0 ? r.seed : 0x9E3779B97F4A7C15ull * counter);
    produced = 0;  finish = "length";
    in_think = r.think_budget > 0 && r.think_end >= 0;
    tok = mm3::sample::draw(row_dist(lg.data(), m.vocab(), r, state, m.row_top(0)), rng);
    d_off = 0; d_acc = 0;
    ex0 = (long long) m.stats().experts; cpu0 = (long long) m.stats().cpu_experts;
    eg0 = m.stats().engram_ms;
    extra.n_more = n_more; extra.need = need;   // streak/pause/wait/rate reset stays at admit (once per request)
    spec = m.has_draft() && n_draft > 0 && (r.spec < 0 || r.spec != 0);
    floor = r.conf >= 0.0f ? r.conf : floor0;
    lk = Lookup{};   // full per-request reset; start() does not clear off/acc/rounds
    lk.on = la.on && la.cap_max > 0 && (r.spec < 0 || r.spec != 0);
    lk.cap_max = std::min(la.cap_max, hy4::k::kMaxWin - 1);
    lk.need = la.need; lk.hot_need = la.hot_need;
    lk.start(state.data(), state.size());
    // NOTE: lgw stays a local in decode_round (pinned/unpinned once per request, byte-identical to baseline).
    cs.tail_done = false;
    cs.ended = false;
}


// (PR2) prefill_step: the prompt path of one request, verbatim from serve() (:1320-1424).
// Returns true to go on to decode, false when the request was finished early (ERR/cancel).
enum PrefillStep { PF_OK = 1, PF_EARLY = 0 };
static bool prefill_step(ConvState& cs, hy4::Model& m, Slots& slots, Lines& in,
                         std::vector<float>& lg, std::string& err, bool abl_default = false) {
    // aliases: bind every ConvState field to its original local name (body stays verbatim)
    std::vector<int>&  state  = cs.state;
    std::vector<Held>& held   = cs.held;
    bool&              dirty  = cs.dirty;
    Req&               r      = cs.r;
    std::vector<Pic>&  pics   = cs.pics;
    double&            t0     = cs.t0;
    double&            t1     = cs.t1;
    size_t&            from   = cs.from;
    bool&              ok     = cs.ok;
    bool&              cancel = cs.cancel;
        t0 = now() * 1e3;
        const bool want_abl = m.ablate_loaded() && (r.ablate >= 0 ? r.ablate != 0 : abl_default);
        const bool abl_changed = m.ablate_loaded() && !state.empty() && want_abl != cs.ablated;
        // the state's shared start (the prompt's last token is always read again: its logits are the first token's)
        from = 0;
        if (!abl_changed) {
            while (from < state.size() && from + 1 < r.ids.size() && state[from] == r.ids[from]) ++from;
            // (a picture before `from` in either the state or the request must be in both, at the same place)
            for (const Held& q : held)
                if (q.start < (long long) from &&
                    std::none_of(pics.begin(), pics.end(), [&](const Pic& x) { return x.start == q.start && x.hash == q.hash; }))
                    from = (size_t) q.start;
            for (const Pic& x : pics)
                if (x.start < (long long) from &&
                    std::none_of(held.begin(), held.end(), [&](const Held& q) { return x.start == q.start && x.hash == q.hash; }))
                    from = (size_t) x.start;
        }
        // (MAYA_HY4_SLOT_KEEP: a prompt that does not continue the caches' conversation sets it aside - before a restore
        //  point changes the rings -, and the kept one it continues the furthest - further than the caches' own or the
        //  restore point - is taken back: only its new tokens are read)
        const bool slot_switch = slots.on && (abl_changed || !(!state.empty() && from == state.size() && state.size() < r.ids.size()));
        if (slot_switch) slots.put(state, held, dirty);
        m.set_ablate(want_abl);
        if (from > 0 && !m.resumable((int64_t) from)) {   // (the windows before it gone: a restore point, else from 0)
            const size_t shared = from;
            const int64_t at = m.restore(r.ids.data(), (int64_t) from, err);
            from = at > 0 ? (size_t) at : 0;
            if (at > 0)
                std::fprintf(stderr, "maya hy4 serve: restore point %zu of %zu shared tokens\n", from, shared);
            else if (!err.empty()) {
                std::fprintf(stderr, "maya hy4 serve: restore point: %s - read from 0\n", err.c_str());
                err.clear();
            }
        }
        if (slot_switch) {
            std::vector<Held> want;
            for (const Pic& x : pics) want.push_back({x.start, x.hash});
            bool lost = false;
            const size_t back = slots.take(r.ids, want, want_abl, from, state, held, dirty, lost);
            if (back > 0) from = back;
            else if (lost) from = 0;
        }
        cs.ablated = want_abl;
        state.resize(from);
        held.clear();
        {
            std::vector<hy4::Model::Image> rows;
            const int itok = m.vision() ? m.vision()->image_token : -1;
            const bool any = !pics.empty() || (itok >= 0 && std::find(r.ids.begin(), r.ids.end(), itok) != r.ids.end());
            if (any && !picture_rows(m, pics, r.ids, from, rows, err)) {
                emit_ERR(err.c_str());
                done_cancel(r.ids.size());
                state.clear();   // (the caches' pictures are no longer known)
                return PF_EARLY;   // (PR2) picture_rows error
            }
            for (const Pic& x : pics) held.push_back({x.start, x.hash});
            m.set_images(std::move(rows));
        }
        ok = true; cancel = false;
        const int C = std::max(1, m.chunk());
        // (the prompt's last token read alone, on the token path, after the rest: a repeat of this request finds every
        //  token before it in the caches and reads that one alone too - the same row, the same first logits, so the
        //  same answer as the first time.  A chunk's last row is the prompt path's - other kernels and, with tensor
        //  parallel, other sums than a token's - so the two differ in the last bits and a greedy answer can part.
        //  Every layout - one GPU, the layer split, tensor parallel; HY4_LAST_ALONE=0: none)
        static const bool last_alone = [] {
            const char* e = std::getenv("HY4_LAST_ALONE");
            return !(e && *e && std::atoi(e) == 0);
        }();
        const bool alone = r.ids.size() - from > 1 && last_alone;
        const size_t body = alone ? r.ids.size() - 1 : r.ids.size();
        // (HY4_PP: a body of more than a chunk that Model::forward would pipeline reads in one forward, its chunks
        //  overlapped over the two GPUs, then the last token alone as before; cancel looked at before and after it -
        //  a pipelined body is not stopped part way.  Unset, or not pipelined: a chunk a call as before)
        const bool pp_body = body > from && body - from > (size_t) C && m.pipelines((int) (body - from));
        if (pp_body && stopped(in)) cancel = true;
        for (size_t a = from; !cancel && a < r.ids.size();) {
            const int T = pp_body && a == from ? (int) (body - from)
                                               : (int) std::min<size_t>((size_t) C, (a < body ? body : r.ids.size()) - a);
            const bool last = a + (size_t) T == r.ids.size();
            if (!m.forward(r.ids.data() + a, T, (int64_t) a, last ? 1 : 0, last ? lg.data() : nullptr, err)) {
                ok = false;
                break;
            }
            state.insert(state.end(), r.ids.begin() + (long) a, r.ids.begin() + (long) a + T);
            a += (size_t) T;
            const double ms = now() * 1e3 - t0;
            emit_PP(a, r.ids.size(), ms, ms > 0 ? 1000.0 * (double) (a - from) / ms : 0.0, from);
            std::fflush(stdout);
            if (stopped(in) && !last) {
                cancel = true;
                break;
            }
        }
        dirty = true;   // (the caches' conversation is a new one now)
        t1 = now() * 1e3;
        if (!ok) {
            emit_ERR(err.c_str());
            done_cancel(r.ids.size());
            state.clear();
            held.clear();
            m.set_images({});
            return PF_EARLY;   // (PR2) forward error
        }
        if (cancel) {
            emit_done_cancel(r.ids.size(), t1 - t0, from);
            std::fflush(stdout);
            m.set_images({});
            return PF_EARLY;   // (PR2) cancel
        }
    return PF_OK;   // (PR2) prefill done, go to decode
}

// (PR2) decode_round: one answer's decode loop, verbatim from serve() (:1425-1632).
// The single `for(;;)` below is the only decode loop in the engine; N slots reuse this function.
static DecodeRound decode_round(ConvState& cs, hy4::Model& m, Lines& in, std::vector<float>& lg,
                                std::string& err, unsigned long long& counter, const std::vector<int>& eos,
                                int n_draft, float floor0, int n_more, float sure, int need,
                                const LookupArgs& la,
                                int rounds /* <0 = run to end (N=1); >0 = rounds per call (N>1) */) {
    // aliases: bind ConvState fields to original local names
    Req&               r       = cs.r;
    std::vector<int>&  state   = cs.state;
    std::vector<Held>& held    = cs.held;
    double&            t0      = cs.t0;
    double&            t1      = cs.t1;
    size_t&            from    = cs.from;
    std::mt19937_64&   rng     = cs.rng;
    long long&         produced= cs.produced;
    long long&         d_off   = cs.d_off;
    long long&         d_acc   = cs.d_acc;
    const char*&       finish  = cs.finish;
    bool&              in_think= cs.in_think;
    int&               tok     = cs.tok;
    long long&         ex0     = cs.ex0;
    long long&         cpu0    = cs.cpu0;
    double&            eg0     = cs.eg0;
    Extra&             extra   = cs.extra;
    bool&              spec    = cs.spec;
    float&             floor   = cs.floor;
    std::vector<int>&  drafts  = cs.drafts;
    Weights&           wts     = cs.wts;
    std::vector<float>& confs  = cs.confs;
    Lookup&            lk      = cs.lk;
    // (PR2-2b) start-of-answer state is set once by begin_decode(); re-entry must not redo it.
    if (cs.tail_done) return DR_END;   // defense: never run the tail twice
    (void) counter; (void) n_more; (void) sure; (void) need; (void) la;   // consumed by begin_decode
    bool ended = false;   // (PR2-2b) did the answer truly end in this call?
        auto stat_line = [&]() {
            const double ms = now() * 1e3 - t1;
            const long long d_ex = (long long) m.stats().experts - ex0;
            const long long d_cpu = (long long) m.stats().cpu_experts - cpu0;
            const double d_eg = m.stats().engram_ms - eg0;
            std::printf("STAT tok_s=%.2f ms_tok=%.2f vram_hit=%.4f cpu=%.3f", ms > 0 ? 1000.0 * (double) produced / ms : 0.0,
                        produced > 0 ? ms / (double) produced : 0.0,
                        d_ex > 0 ? 1.0 - (double) d_cpu / (double) d_ex : 1.0,
                        produced > 0 ? (double) d_cpu / (double) produced : 0.0);
            if (d_off > 0) std::printf(" drafts=%.3f draft_acc=%lld draft_off=%lld", (double) d_acc / (double) d_off, d_acc,
                                       d_off);
            std::printf(" engram_ms=%.3f\n", produced > 0 ? d_eg / (double) produced : 0.0);
        };
        static const bool lk_log = std::getenv("HY4_LOOKUP_LOG") != nullptr;   // (debugging: a line a step)
        // (PR2-2b) keep lgw local (pin/unpin exactly once per request, as the baseline). Hoisting it changed
        // pin lifetime and perturbed cross-request draft behaviour; restore the byte-identical path.
        static const bool gpu_samp_on = !(std::getenv("HY4_GPU_SAMPLE") && std::atoi(std::getenv("HY4_GPU_SAMPLE")) == 0);
        const bool skip_lg = greedy_top(r) && m.has_row_top();
        const bool gpu_samp = !skip_lg && gpu_samp_on && plain_sampling(r) && m.has_row_sample();
        const bool gpu_topk = !skip_lg && !gpu_samp && gpu_samp_on && r.temperature > 0.0f &&
                              !mm3::sample::penalised(r) && r.top_k > 0 && r.top_k <= 64 && m.has_row_sample();
        const bool no_lg = skip_lg || gpu_samp || gpu_topk;
        const int win_rows = no_lg ? 0 : std::max(spec ? n_draft + n_more + 1 : 0, lk.on ? lk.cap_max + 1 : 0);
        std::vector<float> lgw((size_t) win_rows * m.vocab());
        Unpin lgw_unpin{lgw.data(), win_rows > 0 && hy4::Model::pin(lgw.data(), lgw.size() * sizeof(float))};
        std::vector<std::pair<int, float>> gpu_cands;
        std::string fail;
        // one token out: false when the answer ends with it (an end token, max_new, the context)
        auto emit = [&](int t) -> bool {
            emit_T(t);
            ++produced;
            lk.add(t);
            if (in_think && t == r.think_end) in_think = false;
            if (produced % 8 == 0) stat_line();
            std::fflush(stdout);
            if (std::find(eos.begin(), eos.end(), t) != eos.end()) {
                finish = "stop";
                return false;
            }
            return produced < r.max_new && (int64_t) state.size() + 2 < m.max_ctx();
        };
        for (int step = 0; rounds < 0 || step < rounds; ++step) {
            if (stopped(in)) {
                finish = "cancel";
                ended = true;
                break;
            }
            if (in_think && (produced >= r.think_budget || in.wrap.load()) && tok != r.think_end) tok = r.think_end;
            if (!emit(tok)) { ended = true; break; }
            const int64_t pos = (int64_t) state.size();
            // the drafts that can still be answer tokens (max_new, the context, the thinking budget)
            long long room = std::min<long long>(r.max_new - produced, m.max_ctx() - pos - 2);
            if (in_think) room = std::min<long long>(room, r.think_budget - produced);
            if (in_think && in.wrap.load()) room = 0;
            int k = 0;
            // (a copy's run first where the runs before it held - or there is no drafter to ask)
            const int nl = lk.propose(room);
            drafts.clear();
            bool lk_round = nl > 0 && lk.take(nl, false, spec, drafts, k);
            if (!lk_round && spec && room > 0) {
                if (!m.draft(tok, pos, (int) std::min<long long>(room, n_draft + extra.now()), floor,
                             drafts, confs, err, n_draft, sure)) {
                    fail = err;
                    ended = true;
                    break;
                }
                while (k < (int) drafts.size() && confs[(size_t) k] >= floor) ++k;
                lk_round = lk.take(nl, true, true, drafts, k);
            }
            if (k == 0) {
                extra.seen(0, 0, n_draft);
                hy4::Model::SampleSpec ss;
                if (gpu_samp || gpu_topk) {
                    ss.temperature = r.temperature;
                    ss.seed = rng();
                    ss.n_draft = 0;
                    ss.top_k = gpu_topk ? r.top_k : 0;
                }
                if (!m.forward(&tok, 1, pos, 1, no_lg ? nullptr : lg.data(), err,
                               (gpu_samp || gpu_topk) ? &ss : nullptr)) {
                    fail = err;
                    ended = true;
                    break;
                }
                state.push_back(tok);
                if (skip_lg) {
                    const int t = m.row_top(0);
                    tok = t >= 0 ? t : 0;
                } else if (gpu_samp) {
                    const auto sr = m.row_sample(0);
                    tok = sr.ok && sr.draw_all >= 0 ? sr.draw_all : 0;
                } else if (gpu_topk) {
                    if (m.row_topk(0, gpu_cands))
                        tok = mm3::sample::draw(mm3::sample::dist_c(std::move(gpu_cands), {}, {}, r, state), rng);
                    else
                        tok = 0;
                } else if (plain_sampling(r)) {
                    wts.of(lg.data(), m.vocab(), r.temperature, m.row_top(0));
                    tok = wts.draw(std::uniform_real_distribution<double>(0.0, 1.0)(rng));
                } else {
                    tok = mm3::sample::draw(row_dist(lg.data(), m.vocab(), r, state, m.row_top(0)), rng);
                }
                if (lk_log)
                    std::fprintf(stderr, "LK one pos %lld nl %d match %d hot %d drafted %zu conf %.2f\n", (long long) pos, nl,
                                 nl > 0 ? lk.match() : 0, lk.hot, drafts.size(), confs.empty() ? -1.0f : confs[0]);
                lk.judge(nl, nullptr, 0, tok);
                continue;
            }
            std::vector<int> win(1, tok);
            win.insert(win.end(), drafts.begin(), drafts.begin() + k);
            hy4::Model::SampleSpec ss;
            if (gpu_samp || gpu_topk) {
                ss.temperature = r.temperature;
                ss.seed = rng();
                ss.n_draft = k;
                ss.top_k = gpu_topk ? r.top_k : 0;
                for (int i = 0; i < k; ++i) ss.drafts[i] = drafts[(size_t) i];
            }
            if (!m.forward(win.data(), k + 1, pos, k + 1, no_lg ? nullptr : lgw.data(), err,
                           (gpu_samp || gpu_topk) ? &ss : nullptr)) {
                fail = err;
                ended = true;
                break;
            }
            state.push_back(tok);
            d_off += k;
            const long long acc0 = d_acc;
            bool more = true;
            int next = -1;
            const bool plain = plain_sampling(r);
            for (int i = 0; i <= k && more && skip_lg; ++i) {
                const int best = m.row_top(i);
                if (i == k) {
                    next = best >= 0 ? best : 0;
                    break;
                }
                const int x = drafts[(size_t) i];
                if (best != x) {
                    next = best >= 0 ? best : 0;
                    break;
                }
                ++d_acc;
                if (stopped(in)) {
                    finish = "cancel";
                    more = false;
                    break;
                }
                if (in_think && x == r.think_end) in_think = false;
                more = emit(x);
                state.push_back(x);
            }
            for (int i = 0; i <= k && more && gpu_samp; ++i) {
                const auto sr = m.row_sample(i);
                std::uniform_real_distribution<double> u01(0.0, 1.0);
                if (i == k) {
                    next = sr.ok && sr.draw_all >= 0 ? sr.draw_all : 0;
                    break;
                }
                const int x = drafts[(size_t) i];
                if (!(sr.ok && u01(rng) < sr.p_draft)) {
                    next = sr.ok && sr.draw_skip >= 0 ? sr.draw_skip : 0;
                    break;
                }
                ++d_acc;
                if (stopped(in)) {
                    finish = "cancel";
                    more = false;
                    break;
                }
                if (in_think && x == r.think_end) in_think = false;
                more = emit(x);
                state.push_back(x);
            }
            for (int i = 0; i <= k && more && gpu_topk; ++i) {
                std::vector<std::pair<int, double>> d;
                if (m.row_topk(i, gpu_cands)) d = mm3::sample::dist_c(std::move(gpu_cands), {}, {}, r, state);
                else d = {{0, 1.0}};
                if (i == k) {
                    next = mm3::sample::draw(d, rng);
                    break;
                }
                const int x = drafts[(size_t) i];
                double px = 0;
                for (const auto& [t, q] : d)
                    if (t == x) px = q;
                if (!(std::uniform_real_distribution<double>(0.0, 1.0)(rng) < px)) {
                    next = mm3::sample::draw(d, rng, x);
                    break;
                }
                ++d_acc;
                if (stopped(in)) {
                    finish = "cancel";
                    more = false;
                    break;
                }
                if (in_think && x == r.think_end) in_think = false;
                more = emit(x);
                state.push_back(x);
            }
            for (int i = 0; i <= k && more && !no_lg && plain; ++i) {   // (plain sampling: the rows' weights, no copies)
                wts.of(lgw.data() + (size_t) i * m.vocab(), m.vocab(), r.temperature, m.row_top(i));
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
                if (stopped(in)) {
                    finish = "cancel";
                    more = false;
                    break;
                }
                if (in_think && x == r.think_end) in_think = false;
                more = emit(x);
                state.push_back(x);
            }
            for (int i = 0; i <= k && more && !no_lg && !plain; ++i) {
                const auto d = row_dist(lgw.data() + (size_t) i * m.vocab(), m.vocab(), r, state, m.row_top(i));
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
                if (stopped(in)) {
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
            if (lk_log)
                std::fprintf(stderr, "LK %s pos %lld nl %d match %d hot %d k %d kept %d\n", lk_round ? "copy" : "mtp",
                             (long long) pos, nl, nl > 0 ? lk.match() : 0, lk.hot, k, (int) (d_acc - acc0));
            lk.judge(nl, drafts.data(), (int) (d_acc - acc0), more ? next : -1);
            if (!more) { ended = true; break; }
            tok = next;
        }
        // (PR2-2b) budget exhausted but answer still live: return without the tail. Next round re-enters.
        if (!ended) return DR_MORE;
        cs.ended = true; cs.tail_done = true;   // tail runs exactly once
        const bool failed = !fail.empty();
        m.set_images({});
        if (failed) {   // (the tail still runs, as in the baseline: ERR, then STAT/DONE/answered/save_profile)
            emit_ERR(fail.c_str());
            std::fprintf(stderr, "hy4: %s\n", fail.c_str());
            finish = "cancel";
            state.clear();
            held.clear();
        }
        // (the drafter's own drafts as before; the copy's beside them)
        if (spec && d_off - lk.off > 0)
            std::fprintf(stderr, "maya hy4 serve: %s kept %lld of %lld drafts\n", m.has_dfly2() ? "DFly2" : "MTP",
                         d_acc - lk.acc, d_off - lk.off);
        if (lk.rounds > 0)
            std::fprintf(stderr, "maya hy4 serve: the copy kept %lld of %lld drafts in %lld windows\n", lk.acc, lk.off,
                         lk.rounds);
        stat_line();
        const double t2 = now() * 1e3;
        // (its last two: the routed experts the answer ran in VRAM, of all it ran - the web app's VRAM hit)
        const long long d_ex = (long long) m.stats().experts - ex0, d_cpu = (long long) m.stats().cpu_experts - cpu0;
        emit_DONE(produced, r.ids.size(), t1 - t0, t2 - t1, finish, d_acc, d_off, from,
                   std::max(0LL, d_ex - d_cpu), std::max(0LL, d_ex));
        std::fflush(stdout);
        {
            // (HY4_HOT: the routes of the rows a plain decode reads - the prompt's and the answer's tokens but its
            //  last - drafting on or off the same; then the experts it moves, while the answer is read)
            m.answered(std::max<int64_t>(0, (int64_t) r.ids.size() + produced - 1));
            std::string perr;
            if (!m.save_profile(perr)) std::fprintf(stderr, "hy4: the expert profile: %s\n", perr.c_str());
            m.idle();
        }
        std::fprintf(stderr,
                     "maya hy4 serve: prompt %zu tokens = %zu reused + %zu read in %.0f ms (%.1f tok/s), %lld generated "
                     "in %.0f ms (%.2f tok/s)\n",
                     r.ids.size(), from, r.ids.size() - from, t1 - t0,
                     t1 > t0 ? 1000.0 * (double) (r.ids.size() - from) / (t1 - t0) : 0.0, produced, t2 - t1,
                     t2 > t1 ? 1000.0 * (double) produced / (t2 - t1) : 0.0);
    return failed ? DR_ERR : DR_END;
}

int serve(hy4::Model& m, const std::vector<int>& eos, int n_draft, float floor0, int n_more, float sure, int need,
          const std::string& pack, const LookupArgs& la = LookupArgs{}) {
    for (const auto& l : m.info_lines()) std::printf("NOTE %s\n", l.c_str());
    const auto& st0 = m.stats();
    std::printf("INFO engine=hy4 engine_kind=hy4 model=Hy4-flash ctx=%lld vram_gb=%.2f dspark=0 mtp=%d experts=%d "
                "vram_slots=%d expert_slots=%d\n",
                (long long) m.max_ctx(), st0.vram_gb, m.has_mtp() && n_draft > 0 ? 1 : 0, st0.experts_all,
                st0.experts_vram, st0.experts_vram);
    for (const auto& l : m.vram_lines()) std::printf("%s\n", l.c_str());   // (the web app's map of the GPUs)
    if (m.has_dfly2()) std::printf("INFO dfly2=%d draft=%d\n", n_draft > 0 ? 1 : 0, n_draft);
    if (!m.room_report().empty()) std::printf("INFO %s\n", m.room_report().c_str());   // (--room-report)
    if (const hy4::VisionGeo* vg = m.vision())   // (serve/hy4_vision.py's Geometry.from_info)
        std::printf("INFO vision=hy4 image_token=%d image_start=%d image_end=%d vision_patch=%d vision_merge=%d "
                    "vision_max_pixels=%d vision_min_pixels=%d vision_room=%s vision_room_mib=%zu\n", vg->image_token,
                    vg->image_start, vg->image_end, vg->patch, vg->merge, vg->max_pixels, vg->min_pixels,
                    m.vision_room(), m.vision_room_bytes() >> 20);
    else
        for (const auto& l : m.info_lines())
            if (l.rfind("NOTE vision off", 0) == 0) {   // (a tower that did not load: the dashboard says why)
                std::printf("INFO vision=off\n");
                break;
            }
    // (#1026: a start that came out short of its VRAM reserve - the server starts the engine once more, which keeps
    //  what this one measured free beside it)
    if (const int short_mib = m.late_check(true); short_mib > 0) std::printf("INFO reserve_short=%d\n", short_mib);
    const bool abl_default = m.ablating();
    if (m.ablate_loaded()) std::printf("INFO ablate=1 ablate_default=%d\n", abl_default ? 1 : 0);
    Slots slots(m);
    slots.start(pack);   // (MAYA_HY4_SLOT_KEEP: off unless set - its notes before READY)
    std::printf("READY %lld stop\n", (long long) m.max_ctx());
    std::fflush(stdout);
    std::fprintf(stderr, "maya hy4 serve: GEN <max_new> [keys] <ids>; GENI <max_new> [keys] <file> <ids>; STOP, WRAP, "
                         "QUIT\n");
#if defined(SIGPIPE)
    std::signal(SIGPIPE, SIG_IGN);
#endif
    // (never freed: its reader thread is detached and wakes at stdin's end, which can come after QUIT while the model
    //  is still being torn down - a Lines on this stack would be gone by then and its mutex with it)
    Lines& in = *new Lines;
    in.start();
    ConvState cs;   // (PR2) N=1: one conversation on serve()'s stack
    std::vector<float> lg((size_t) m.vocab());
    Unpin lg_unpin{lg.data(), hy4::Model::pin(lg.data(), lg.size() * sizeof(float))};
    unsigned long long counter = 0;
    std::string line;   // (PR2) err now lives in ConvState
    while (in.next(line)) {
        std::string& err = cs.err;
        if (line == "QUIT") break;
        if (line.rfind("GEN ", 0) != 0 && line.rfind("GENI ", 0) != 0) {
            std::printf("ERR unsupported command '%s' (GEN, GENI, STOP, WRAP and QUIT)\n",
                        line.substr(0, line.find(' ')).c_str());
            std::fflush(stdout);
            continue;
        }
        (void) m.late_check(false);   // (#1026: what the requests before allocated, against the reserve)
        in.stop.store(false);
        in.wrap.store(false);
        Req& r = cs.r; r = Req{};   // (PR2) reset per request
        // (PR2) baseline declared Extra/confs fresh in each request's decode segment. Reset them
        // here (once per admitted request, NOT per decode_round re-entry -- N>1 must keep draft streak).
        cs.extra = Extra{};
        cs.confs.clear();
        if (!parse_gen(line, r) || (line.rfind("GENI ", 0) == 0 && r.file.empty())) {
            std::printf("ERR expected: GEN <max_new> [keys] <id,id,...> (GENI: the pictures' file before the ids)\n");
            done_cancel(r.ids.size());
            continue;
        }
        std::vector<Pic>& pics = cs.pics; pics.clear();   // (PR2) reset per request
        if (!r.file.empty() && !read_pics(r.file, pics, err)) {
            emit_ERR(err.c_str());
            done_cancel(r.ids.size());
            continue;
        }
        if ((long long) r.ids.size() + std::max(0LL, r.max_new) > m.max_ctx()) {
            std::printf("ERR the prompt (%zu tokens) and max_new %lld are more than the context %lld\n", r.ids.size(),
                        r.max_new, (long long) m.max_ctx());
            done_cancel(r.ids.size());
            continue;
        }
        // (PR2) prompt path, then decode -- same single loop as mainline v1.2.30
        if (!prefill_step(cs, m, slots, in, lg, err, abl_default)) continue;
        // (PR2-2b) begin_decode was the old decode_round entry; N=1 calls it once here (same order/values).
        begin_decode(cs, m, lg, counter, n_draft, floor0, n_more, sure, need, la);
        decode_round(cs, m, in, lg, err, counter, eos, n_draft, floor0, n_more, sure, need, la, -1);   // rounds<0 = run to end
    }
    slots.finish(cs.state, cs.held, cs.dirty);
    return 0;
}


// (PR2) --parallel N: thin N-slot scheduler over the SAME prefill_step()/begin_decode()/decode_round()
// as the single-conversation serve() above (all with Lookup). No second decode loop exists: one call
// per busy slot per round, decode_round(rounds=1) running exactly one draft/verify step.
static int hy4_multi_serve(hy4::Model& m, const std::vector<int>& eos, int n_draft, float floor0, int n_more,
                           float sure, int need, const std::string& pack, const LookupArgs& la, int N) {
    for (const auto& l : m.info_lines()) std::printf("NOTE %s\n", l.c_str());
    const auto& st0 = m.stats();
    std::printf("INFO engine=hy4 engine_kind=hy4 model=Hy4-flash ctx=%lld vram_gb=%.2f dspark=0 mtp=%d experts=%d "
                "vram_slots=%d expert_slots=%d\n", (long long) m.max_ctx(), st0.vram_gb,
                m.has_mtp() && n_draft > 0 ? 1 : 0, st0.experts_all, st0.experts_vram, st0.experts_vram);
    for (const auto& l : m.vram_lines()) std::printf("%s\n", l.c_str());
    if (m.has_dfly2()) std::printf("INFO dfly2=%d draft=%d\n", n_draft > 0 ? 1 : 0, n_draft);
    if (!m.room_report().empty()) std::printf("INFO %s\n", m.room_report().c_str());   // (--room-report)
    if (const hy4::VisionGeo* vg = m.vision())   // (serve/hy4_vision.py's Geometry.from_info: the server reads this)
        std::printf("INFO vision=hy4 image_token=%d image_start=%d image_end=%d vision_patch=%d vision_merge=%d "
                    "vision_max_pixels=%d vision_min_pixels=%d vision_room=%s vision_room_mib=%zu\n", vg->image_token,
                    vg->image_start, vg->image_end, vg->patch, vg->merge, vg->max_pixels, vg->min_pixels,
                    m.vision_room(), m.vision_room_bytes() >> 20);
    else
        for (const auto& l : m.info_lines())
            if (l.rfind("NOTE vision off", 0) == 0) {   // (a tower that did not load: the dashboard says why)
                std::printf("INFO vision=off\n");
                break;
            }
    if (const int short_mib = m.late_check(true); short_mib > 0) std::printf("INFO reserve_short=%d\n", short_mib);
    const bool abl_default = m.ablating();
    if (m.ablate_loaded()) std::printf("INFO ablate=1 ablate_default=%d\n", abl_default ? 1 : 0);
    std::printf("INFO parallel=%d\n", N);
    if (std::getenv("MAYA_HY4_SLOT_KEEP"))   // (Slots::start is not run for N>1: the kept conversations are off)
        std::printf("NOTE MAYA_HY4_SLOT_KEEP: off with --parallel N (each conversation holds its own state)\n");
    std::printf("READY %lld stop multi=%d\n", (long long) m.max_ctx(), N);
    std::fflush(stdout);
    std::fprintf(stderr, "maya hy4 serve --parallel %d: GEN <max_new> [keys incl rid=N] <ids>; STOP <rid>; WRAP; QUIT\n", N);
#if defined(SIGPIPE)
    std::signal(SIGPIPE, SIG_IGN);
#endif
    struct Pending { Req r; std::vector<Pic> pics; };
    struct RunSlot {
        ConvState cs;
        bool busy = false, begun = false;   // begun: begin_decode() already called this request
        int rid = 0;
        std::vector<float> lg;
        bool lg_pin = false;
        void init_lg(hy4::Model& m) { lg.assign((size_t) m.vocab(), 0.0f); lg_pin = hy4::Model::pin(lg.data(), lg.size() * sizeof(float)); }
    };
    std::vector<RunSlot> S((size_t) N);
    for (auto& s : S) s.init_lg(m);
    const bool batch_on = !(std::getenv("HY4_BATCH_DECODE") && std::atoi(std::getenv("HY4_BATCH_DECODE")) == 0);
    std::vector<float> lg_batch;
    bool lg_batch_pin = false;
    auto ensure_lg_batch = [&](int B) {
        const size_t need_el = (size_t) B * (size_t) m.vocab();
        if (lg_batch.size() < need_el) {
            if (lg_batch_pin) { hy4::Model::unpin(lg_batch.data()); lg_batch_pin = false; }
            lg_batch.assign(need_el, 0.0f);
            lg_batch_pin = hy4::Model::pin(lg_batch.data(), lg_batch.size() * sizeof(float));
        }
    };
    auto finish_slot_tail = [&](RunSlot& s, const std::string& fail) {
        ConvState& cs = s.cs;
        if (cs.tail_done) return;
        cs.ended = true;
        cs.tail_done = true;
        const bool failed = !fail.empty();
        m.set_images({});
        if (failed) {
            emit_ERR(fail.c_str());
            std::fprintf(stderr, "hy4: %s\n", fail.c_str());
            cs.finish = "cancel";
            cs.state.clear();
            cs.held.clear();
        }
        const double ms = now() * 1e3 - cs.t1;
        const long long d_ex = (long long) m.stats().experts - cs.ex0;
        const long long d_cpu = (long long) m.stats().cpu_experts - cs.cpu0;
        const double d_eg = m.stats().engram_ms - cs.eg0;
        std::printf("STAT tok_s=%.2f ms_tok=%.2f vram_hit=%.4f cpu=%.3f",
                    ms > 0 ? 1000.0 * (double) cs.produced / ms : 0.0,
                    cs.produced > 0 ? ms / (double) cs.produced : 0.0,
                    d_ex > 0 ? 1.0 - (double) d_cpu / (double) d_ex : 1.0,
                    cs.produced > 0 ? (double) d_cpu / (double) cs.produced : 0.0);
        if (cs.d_off > 0) std::printf(" drafts=%.3f draft_acc=%lld draft_off=%lld",
                                      (double) cs.d_acc / (double) cs.d_off, cs.d_acc, cs.d_off);
        std::printf(" engram_ms=%.3f\n", cs.produced > 0 ? d_eg / (double) cs.produced : 0.0);
        const double t2 = now() * 1e3;
        emit_DONE(cs.produced, cs.r.ids.size(), cs.t1 - cs.t0, t2 - cs.t1, cs.finish, cs.d_acc, cs.d_off, cs.from,
                  std::max(0LL, d_ex - d_cpu), std::max(0LL, d_ex));
        std::fflush(stdout);
        m.answered(std::max<int64_t>(0, (int64_t) cs.r.ids.size() + cs.produced - 1));
        std::string perr;
        if (!m.save_profile(perr)) std::fprintf(stderr, "hy4: the expert profile: %s\n", perr.c_str());
        m.idle();
    };
    Slots slots(m);   // (N>1) prefix KEEP off: never start()ed, so slots.on == false (no cross-slot put/take)
    std::deque<Pending> waiting;
    Lines& in = *new Lines;
    in.start();
    unsigned long long counter = 0;
    std::string line;
    bool quit = false;
    // (PR2) invalid / oversized GEN lines answer like serve() does: ERR <rid>, DONE <rid> 0 ... cancel (never silent: the
    // server waits for a request's own DONE)
    auto rid_of_line = [](const std::string& l) {
        std::istringstream is(l);
        for (std::string t; is >> t;)
            if (t.rfind("rid=", 0) == 0) {
                const int v = std::atoi(t.c_str() + 4);
                return v > 0 ? v : 0;
            }
        return 0;
    };
    auto fail_line = [](int rid, size_t n_ids, const std::string& msg) {
        t_rid = rid;
        emit_ERR(msg.c_str());
        done_cancel(n_ids);
        t_rid = -1;
    };
    // Slots prefix KEEP is off for N>1 (decision): each slot keeps its own conversation in its ConvState.
    (void) pack;
    while (!quit) {
        // drain input (non-blocking): QUIT / GEN / GENI -> waiting ; STOP <rid> handled by Lines.
        for (;;) {
            std::string l;
            {
                std::unique_lock<std::mutex> lk(in.mu);
                if (in.q.empty()) break;
                l = std::move(in.q.front()); in.q.pop_front();
            }
            if (l == "QUIT") { quit = true; break; }
            if (l.rfind("GEN ", 0) != 0 && l.rfind("GENI ", 0) != 0) continue;
            Pending p;
            p.r = Req{};
            if (!parse_gen(l, p.r) || (l.rfind("GENI ", 0) == 0 && p.r.file.empty())) {
                fail_line(rid_of_line(l), p.r.ids.size(),
                          "expected: GEN <max_new> [keys] <id,id,...> (GENI: the pictures' file before the ids)");
                continue;
            }
            const int rid = p.r.rid > 0 ? p.r.rid : 0;
            std::string e;
            if (!p.r.file.empty() && !read_pics(p.r.file, p.pics, e)) {
                fail_line(rid, p.r.ids.size(), e);
                continue;
            }
            if ((long long) p.r.ids.size() + std::max(0LL, p.r.max_new) > m.max_ctx()) {
                fail_line(rid, p.r.ids.size(),
                          "the prompt (" + std::to_string(p.r.ids.size()) + " tokens) and max_new " +
                          std::to_string(p.r.max_new) + " are more than the context " + std::to_string(m.max_ctx()));
                continue;
            }
            p.r.rid = rid;
            waiting.push_back(std::move(p));
        }
        if (quit) break;
        // (PR2) a request admitted when no conversation is in flight starts clean: serve()'s per-request resets
        if (!waiting.empty() && std::none_of(S.begin(), S.end(), [](const RunSlot& s) { return s.busy; })) {
            in.stop.store(false);
            in.stop_all.store(false);
            in.wrap.store(false);
        }
        // admit as many waiting requests as there are free slots
        while (!waiting.empty()) {
            size_t pick = S.size();
            for (size_t i = 0; i < S.size(); ++i) if (!S[i].busy) { pick = i; break; }
            if (pick == S.size()) break;
            RunSlot& s = S[pick];
            Pending& p = waiting.front();
            s.cs.r = p.r; s.cs.pics = std::move(p.pics); s.cs.err.clear();
            s.cs.extra = Extra{}; s.cs.confs.clear();    // once per admitted request (same as N=1 serve)
            s.rid = p.r.rid; s.begun = false; s.busy = true;
            s.cs.state.clear(); s.cs.held.clear(); s.cs.dirty = false;
            waiting.pop_front();
            (void) m.late_check(false);   // (#1026) what this request's start allocates, against the reserve (as serve())
        }
        // round over busy slots
        bool any = false;
        // Pass 1: prefill any admitted slots that have not begun decoding yet (and honor early STOP).
        for (size_t i = 0; i < S.size(); ++i) {
            RunSlot& s = S[i];
            if (!s.busy || s.begun) continue;
            any = true;
            m.sync_all();
            m.seq_bind((int) i);
            t_rid = s.rid;
            s.cs.err.clear();
            bool done = false;
            if (in.asked_stop(s.rid)) {
                s.cs.finish = "cancel";
                s.cs.ended = true;
                emit_done_cancel(s.cs.r.ids.size(), 0.0, 0);
                std::fflush(stdout);
                done = true;
            }
            if (!done) {
                if (!prefill_step(s.cs, m, slots, in, s.lg, s.cs.err, abl_default)) done = true;
                else {
                    begin_decode(s.cs, m, s.lg, counter, n_draft, floor0, n_more, sure, need, la);
                    s.begun = true;
                }
            }
            if (done) {
                m.sync_all();
                s.busy = false;
                in.forget(s.rid);
            }
        }
        // Pass 2: collect active decoding slots; batch compatible plain-decode slots (no draft/lookup window)
        // in one Model::forward_batch call sharing dense/attention/expert weight reads and TP all-reduces.
        struct ReadySlot {
            int idx = 0;
            int nl = 0;
            int64_t pos = 0;
            bool ablated = false;
        };
        std::vector<ReadySlot> batch_cand;
        std::vector<int> single_cand;
        int n_busy_begun = 0;
        for (size_t i = 0; i < S.size(); ++i)
            if (S[i].busy && S[i].begun) ++n_busy_begun;
        if (n_busy_begun > 0) any = true;
        if (batch_on && n_busy_begun >= 2) {
            for (size_t i = 0; i < S.size(); ++i) {
                RunSlot& s = S[i];
                if (!s.busy || !s.begun) continue;
                ConvState& cs = s.cs;
                t_rid = s.rid;
                cs.err.clear();
                if (in.asked_stop(s.rid)) {
                    m.sync_all();
                    m.seq_bind((int) i);
                    cs.finish = "cancel";
                    finish_slot_tail(s, "");
                    m.sync_all();
                    s.busy = false;
                    in.forget(s.rid);
                    continue;
                }
                if (cs.in_think && (cs.produced >= cs.r.think_budget || in.wrap.load()) && cs.tok != cs.r.think_end)
                    cs.tok = cs.r.think_end;
                // Check whether this slot wants a draft/lookup verify window; if so, let decode_round handle it.
                const int64_t pos = (int64_t) cs.state.size();
                long long room = std::min<long long>(cs.r.max_new - (cs.produced + 1), m.max_ctx() - pos - 2);
                if (cs.in_think && cs.tok != cs.r.think_end)
                    room = std::min<long long>(room, cs.r.think_budget - (cs.produced + 1));
                if (cs.in_think && in.wrap.load()) room = 0;
                if (cs.spec && room > 0) {
                    single_cand.push_back((int) i);
                    continue;
                }
                // Emit current token now (same order/semantics as decode_round).
                emit_T(cs.tok);
                ++cs.produced;
                cs.lk.add(cs.tok);
                if (cs.in_think && cs.tok == cs.r.think_end) cs.in_think = false;
                if (cs.produced % 8 == 0) {
                    const double ms = now() * 1e3 - cs.t1;
                    const long long d_ex = (long long) m.stats().experts - cs.ex0;
                    const long long d_cpu = (long long) m.stats().cpu_experts - cs.cpu0;
                    const double d_eg = m.stats().engram_ms - cs.eg0;
                    std::printf("STAT tok_s=%.2f ms_tok=%.2f vram_hit=%.4f cpu=%.3f engram_ms=%.3f\n",
                                ms > 0 ? 1000.0 * (double) cs.produced / ms : 0.0,
                                cs.produced > 0 ? ms / (double) cs.produced : 0.0,
                                d_ex > 0 ? 1.0 - (double) d_cpu / (double) d_ex : 1.0,
                                cs.produced > 0 ? (double) d_cpu / (double) cs.produced : 0.0,
                                cs.produced > 0 ? d_eg / (double) cs.produced : 0.0);
                }
                std::fflush(stdout);
                const bool is_eos = std::find(eos.begin(), eos.end(), cs.tok) != eos.end();
                const bool more = !is_eos && cs.produced < cs.r.max_new && (int64_t) cs.state.size() + 2 < m.max_ctx();
                if (!more) {
                    if (is_eos) cs.finish = "stop";
                    m.sync_all();
                    m.seq_bind((int) i);
                    finish_slot_tail(s, "");
                    m.sync_all();
                    s.busy = false;
                    in.forget(s.rid);
                    continue;
                }
                long long room2 = std::min<long long>(cs.r.max_new - cs.produced, m.max_ctx() - pos - 2);
                if (cs.in_think) room2 = std::min<long long>(room2, cs.r.think_budget - cs.produced);
                if (cs.in_think && in.wrap.load()) room2 = 0;
                const int nl = cs.lk.propose(room2);
                batch_cand.push_back({(int) i, nl, pos, m.ablate_loaded() && cs.ablated});
            }
            // Group batch_cand by ablated flag so per-slot --ablate stays 100% isolated.
            for (int abl_v = 0; abl_v < 2; ++abl_v) {
                std::vector<ReadySlot> grp;
                for (const auto& rc : batch_cand)
                    if ((rc.ablated ? 1 : 0) == abl_v) grp.push_back(rc);
                if (grp.empty()) continue;
                const int V = m.vocab();
                for (size_t off = 0; off < grp.size(); ) {
                    const int B = (int) std::min<size_t>(grp.size() - off, 16);
                    hy4::Model::BatchSlot bslots[16];
                    bool all_greedy = m.has_row_top();
                    for (int b = 0; b < B; ++b) {
                        const ReadySlot& rc = grp[off + (size_t) b];
                        ConvState& cs = S[(size_t) rc.idx].cs;
                        bslots[b] = {rc.idx, cs.tok, rc.pos};
                        if (!greedy_top(cs.r)) all_greedy = false;
                    }
                    float* lg_ptr = nullptr;
                    if (!all_greedy) {
                        ensure_lg_batch(B);
                        lg_ptr = lg_batch.data();
                    }
                    std::string berr;
                    const bool ok = m.forward_batch(bslots, B, lg_ptr, berr);
                    for (int b = 0; b < B; ++b) {
                        const ReadySlot& rc = grp[off + (size_t) b];
                        RunSlot& s = S[(size_t) rc.idx];
                        ConvState& cs = s.cs;
                        t_rid = s.rid;
                        if (!ok) {
                            m.sync_all();
                            m.seq_bind(rc.idx);
                            finish_slot_tail(s, berr);
                            m.sync_all();
                            s.busy = false;
                            in.forget(s.rid);
                            continue;
                        }
                        cs.extra.seen(0, 0, n_draft);
                        cs.state.push_back(cs.tok);
                        if (all_greedy) {
                            const int t = m.row_top(b);
                            cs.tok = t >= 0 ? t : 0;
                        } else {
                            const float* row = lg_ptr + (size_t) b * (size_t) V;
                            if (greedy_top(cs.r)) {
                                const int t = m.row_top(b);
                                cs.tok = t >= 0 ? t : (int) (std::max_element(row, row + V) - row);
                            } else if (plain_sampling(cs.r)) {
                                cs.wts.of(row, V, cs.r.temperature, m.row_top(b));
                                cs.tok = cs.wts.draw(std::uniform_real_distribution<double>(0.0, 1.0)(cs.rng));
                            } else {
                                cs.tok = mm3::sample::draw(row_dist(row, V, cs.r, cs.state, m.row_top(b)), cs.rng);
                            }
                        }
                        cs.lk.judge(rc.nl, nullptr, 0, cs.tok);
                    }
                    off += (size_t) B;
                }
            }
        } else {
            for (size_t i = 0; i < S.size(); ++i)
                if (S[i].busy && S[i].begun) single_cand.push_back((int) i);
        }
        // Any remaining single or drafting slot runs the standard 1-round decode_round path.
        for (int idx : single_cand) {
            RunSlot& s = S[(size_t) idx];
            if (!s.busy) continue;
            m.sync_all();
            m.seq_bind(idx);
            if (m.ablate_loaded()) m.set_ablate(s.cs.ablated);
            t_rid = s.rid;
            s.cs.err.clear();
            const DecodeRound dr = decode_round(s.cs, m, in, s.lg, s.cs.err, counter, eos,
                                                n_draft, floor0, n_more, sure, need, la, 1);
            if (dr != DR_MORE) {
                m.sync_all();
                s.busy = false;
                in.forget(s.rid);
            }
        }
        if (!any) {
            // no busy slot: block for the next input line, then re-loop to drain it
            if (!in.next(line)) { quit = true; break; }
            {
                std::unique_lock<std::mutex> lk(in.mu);
                in.q.push_front(std::move(line));
            }
        }
    }
    t_rid = -1;
    if (lg_batch_pin) hy4::Model::unpin(lg_batch.data());
    for (auto& s : S) if (s.lg_pin) hy4::Model::unpin(s.lg.data());
    return 0;
}



// --bench-lane (no GPU): the CPU lane's routed experts of one layer, n experts a call for one token, at several thread
// counts - each call's experts picked at random, every expert read once first (the page cache)
int bench_lane(const std::string& pack_dir, int il, int n_exp_call, int n_tok) {
    hy4::Pack pk;
    std::string err;
    if (!pk.load(pack_dir, err)) {
        std::fprintf(stderr, "%s\n", err.c_str());
        return 1;
    }
    const std::string p = "blk." + std::to_string(il) + ".";
    const hy4::Tensor *tg = pk.get(p + "ffn_gate_exps.weight"), *tu = pk.get(p + "ffn_up_exps.weight"),
                      *td = pk.get(p + "ffn_down_exps.weight");
    if (!tg || !tu || !td) {
        std::fprintf(stderr, "layer %d has no routed experts\n", il);
        return 1;
    }
    auto tid = [](const std::string& t) {   // (ggml's type numbers: every block type the lane's rows take)
        static const std::pair<const char*, int> names[] = {
            {"Q8_0", 8},    {"Q2_K", 10},   {"Q3_K", 11},  {"Q4_K", 12},   {"Q5_K", 13},  {"Q6_K", 14},  {"IQ2_XXS", 16},
            {"IQ2_XS", 17}, {"IQ3_XXS", 18}, {"IQ1_S", 19}, {"IQ4_NL", 20}, {"IQ3_S", 21}, {"IQ2_S", 22}, {"IQ4_XS", 23},
            {"IQ1_M", 29}};
        for (const auto& [n, i] : names)
            if (t == n) return i;
        return -1;
    };
    hy4::CpuExperts ex;
    if (!ex.init(tid(tg->type), tid(td->type), pk.g.n_lat, pk.g.n_ff_exp, err)) {
        std::fprintf(stderr, "%s\n", err.c_str());
        return 1;
    }
    ex.gate = pk.data(*tg);
    ex.up = pk.data(*tu);
    ex.down = pk.data(*td);
    ex.limit = 10.0f;
    const int E = pk.g.n_lat, NE = pk.g.n_expert;
    std::vector<float> x((size_t) E * n_tok), out((size_t) E * n_tok);
    std::mt19937 rng(1);
    for (float& v : x) v = std::normal_distribution<float>(0.0f, 1.0f)(rng);
    volatile uint8_t sink = 0;   // (every expert's bytes touched once: the page cache)
    for (int e = 0; e < NE; ++e) {
        for (size_t b = 0; b < ex.g_stride; b += 4096) sink ^= ex.gate[(size_t) e * ex.g_stride + b] ^ ex.up[(size_t) e * ex.g_stride + b];
        for (size_t b = 0; b < ex.d_stride; b += 4096) sink ^= ex.down[(size_t) e * ex.d_stride + b];
    }
    {
        hy4::Lane probe(0);
        int hist[4] = {0, 0, 0, 0};
        for (int e = 0; e < NE; ++e) {
            const int q = hy4::Lane::node_of_page(ex.gate + (size_t) e * ex.g_stride);
            ++hist[q < 0 ? 3 : std::min(q, 2)];
        }
        std::printf("lane nodes %d; experts' gate pages: node0 %d, node1 %d, other %d, unknown %d\n", probe.nodes(),
                    hist[0], hist[1], hist[2], hist[3]);
    }
    if (const char* q4 = std::getenv("HY4_BENCH_Q4X"); q4 && std::atoi(q4) != 0) {   // (every expert's 4-bit copy)
        if (!ex.q4x_can()) {
            std::fprintf(stderr, "HY4_BENCH_Q4X: this layer's experts have no 4-bit form here\n");
            return 1;
        }
        ex.q4x = std::make_shared<hy4::Q4xSet>(NE);
        const auto t0 = std::chrono::steady_clock::now();
        for (int e = 0; e < NE; ++e) ex.q4x_make(e);
        std::printf("4-bit copies of the %d experts: %.2f GB, %.2f s\n", NE,
                    (double) NE * (2.0 * ex.q4x_gu + ex.q4x_d) / 1e9,
                    std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
    }
    const double mb = (2.0 * ex.g_stride + ex.d_stride) / 1e6;
    std::printf("layer %d: %s / %s experts, %.2f MB each; %d a token, %d tokens a call\n", il, tg->type.c_str(),
                td->type.c_str(), mb, n_exp_call, n_tok);
    // the thread counts: this host's (1, 2, 4 ... its physical cores, its logical CPUs).  Two rates each: the experts
    // picked at random (the weights from memory), and one small set every call (the weights in the CPU's caches) -
    // the gap is what the memory costs.  The sum printed is the first call's output bits (two builds compared by it)
    const int logical = std::max(1u, std::thread::hardware_concurrency());
    const int gap_us = std::getenv("HY4_BENCH_GAP_US") ? std::atoi(std::getenv("HY4_BENCH_GAP_US")) : 0;   // (a pause before each call)
    const int phys = (int) hy4::Lane(-1).threads() + 1;
    std::vector<int> counts;
    for (int c = 1; c < phys; c *= 2) counts.push_back(c);
    for (int c : {phys - 2, phys, phys + phys / 2, logical}) counts.push_back(c);
    if (const char* hc = std::getenv("HY4_BENCH_THREADS")) {   // (these thread counts only: "1,6")
        counts.clear();
        std::stringstream ss(hc);
        for (std::string v; std::getline(ss, v, ',');) counts.push_back(std::atoi(v.c_str()));
    }
    std::sort(counts.begin(), counts.end());
    counts.erase(std::unique(counts.begin(), counts.end()), counts.end());
    // (the fastest call besides the mean: a busy host's other work only ever adds time, so two builds compare by it)
    for (int c : counts) {
        if (c < 1 || c > logical) continue;
        hy4::Lane lane(c - 1);
        std::vector<hy4::CpuEntry> ent;
        const int reps = n_tok > 1 ? 4 : 60;
        double ms2[2] = {0, 0}, best = 1e30;
        uint64_t bits = 1469598103934665603ull;
        for (int same = 0; same < 2; ++same) {
            std::mt19937 r2(7);
            double tsum = 0;
            for (int r = 0; r < reps + 3; ++r) {
                if (r == 0 || !same) {
                    ent.clear();
                    std::vector<int> pick(NE);
                    for (int e = 0; e < NE; ++e) pick[(size_t) e] = e;
                    for (int t = 0; t < n_tok; ++t) {
                        std::shuffle(pick.begin(), pick.end(), r2);
                        for (int j = 0; j < n_exp_call; ++j) ent.push_back({t, pick[(size_t) j], 0.25f});
                    }
                }
                if (gap_us > 0) std::this_thread::sleep_for(std::chrono::microseconds(gap_us));
                const double t0 = now();
                hy4::cpu_experts(lane, ex, ent, x.data(), n_tok, out.data());
                if (r >= 3) {
                    tsum += now() - t0;
                    if (!same) best = std::min(best, now() - t0);
                }
                if (r == 0 && !same)
                    for (float v : out) {
                        uint32_t u;
                        std::memcpy(&u, &v, 4);
                        bits = (bits ^ u) * 1099511628211ull;
                    }
            }
            ms2[same] = 1e3 * tsum / reps;
        }
        std::printf("  %2d threads: %.3f ms a call (fastest %.3f), %.3f ms an expert-token, %.1f tokens/s; the same experts "
                    "every call %.3f ms; sum %016llx\n", c, ms2[0], 1e3 * best, ms2[0] / ((double) n_exp_call * n_tok),
                    1000.0 * n_tok / ms2[0], ms2[1], (unsigned long long) bits);
    }
    return 0;
}

}  // namespace

// --encode-image: the vision tower alone - the pack's mmproj tensors on one GPU (--gpus' first, else 0), a picture's raw
// RGB bytes (width x height x 3) -> its rows (F32 [tokens][3072]) into --dump-image, twice (the second time warm)
int encode_alone(const hy4::Options& o, const std::string& rgb_path, const std::string& size, const std::string& out) {
    int w = 0, h = 0;
    if (std::sscanf(size.c_str(), "%dx%d", &w, &h) != 2 || w <= 0 || h <= 0 || out.empty()) {
        std::fprintf(stderr, "--encode-image needs --size WxH and --dump-image OUT\n");
        return 2;
    }
    std::ifstream f(rgb_path, std::ios::binary);
    std::vector<uint8_t> px((size_t) w * h * 3);
    if (!f.read((char*) px.data(), (std::streamsize) px.size())) {
        std::fprintf(stderr, "%s: not %d x %d x 3 bytes\n", rgb_path.c_str(), w, h);
        return 1;
    }
    hy4::Pack pk;
    std::string err;
    if (!pk.load(o.pack, err)) {
        std::fprintf(stderr, "%s\n", err.c_str());
        return 1;
    }
    if (!hy4::Vision::in_pack(pk)) {
        std::fprintf(stderr, "maya-hy4: the pack has no vision tower (pack the model again with its mmproj file)\n");
        return 1;
    }
    const int dev = o.gpus.empty() ? 0 : o.gpus[0];
    hy4::Vision v;
    if (!v.load(pk, dev, err)) {
        std::fprintf(stderr, "maya-hy4: %s\n", err.c_str());
        return 1;
    }
    std::vector<float> rows;
    for (int pass = 0; pass < 2; ++pass) {
        const double t0 = now();
        if (!v.encode(px.data(), w, h, rows, err)) {
            std::fprintf(stderr, "maya-hy4: %s\n", err.c_str());
            return 1;
        }
        std::fprintf(stderr, "vision: %d x %d pixels -> %zu rows in %.0f ms (%zu MB of CUDA%d during it; the largest "
                     "picture's room %zu MB)\n", w, h, rows.size() / (size_t) v.geo().out_dim, 1e3 * (now() - t0),
                     v.last_bytes() >> 20, dev, v.room_bytes() >> 20);
    }
    std::ofstream of(out, std::ios::binary);
    if (!of.write((const char*) rows.data(), (std::streamsize) (rows.size() * 4))) {
        std::fprintf(stderr, "%s: not written\n", out.c_str());
        return 1;
    }
    return 0;
}

// ---- --drafting auto / on: the drafting this PC runs fastest, measured once and remembered -------------------------
// Each choice - no drafting (auto only), the MTP block, the DFly2 drafter (one GPU; on more only by hand, --dfly2) -
// is loaded on its own with its own plan (only the drafter it runs has room: without one the routed experts get all
// of it) and times a greedy decode: HY4_DRAFT_ROUNDS (3) prompts of HY4_DRAFT_PROMPT (512) tokens from the measured
// text (HY4_MEASURE_IDS - the server's: this install's docs in the model's tokens), each answered for HY4_DRAFT_TOKENS
// (192) / rounds tokens as a request is answered (its drafts as served).  The first load reads the text untimed once
// before (the Engram rows it looks up come from the disk the first time - a cost no later load pays); the others warm
// up on a short answer.  Each choice in a process of its own (this program again, --draft-trial): a load leaves
// per-stream scratch behind in the kernels' caches, so loads in one process would plan on VRAM the next one does not
// have - the start's own load is then the one a later start makes from the remembered choice.  The fastest is kept -
// within HY4_DRAFT_TIE (2%) of it the one with the least VRAM of its own (none, the DFly2 drafter, the MTP block).
// Remembered per PC, GPUs, model and start options (hy4::draft_key) in hy4::draft_file (the server's data folder);
// HY4_DRAFT_MEASURE=1 (maya --speed-calibration) measures again.  No text or no file: not measured - the pack's
// drafter, the MTP block first.  --drafting on: the faster drafter of the same measurement (none only where neither
// loads); --mtp / --dfly2 / --drafting off by hand: that one, nothing measured.
struct DraftArgs {
    int n_draft;
    float floor;
    int n_more;
    float sure;
    int need;
};

void draft_params(const hy4::Model& m, const DraftArgs& a, int& n_draft, float& floor, int& n_more) {
    n_draft = a.n_draft < 0 ? m.draft_default() : a.n_draft;
    if (m.has_dfly2()) n_draft = std::min(n_draft, m.draft_max());
    floor = a.floor < 0 ? m.draft_floor_default() : a.floor;
    n_more = m.has_dfly2() ? 0 : std::min(a.n_more, std::max(0, hy4::k::kMaxWin - 1 - n_draft));
}

// one answer: the prompt read from position 0, then `gen` greedy tokens - drafted as a request is where a drafter is
// loaded; the decode's tokens and seconds
bool trial_answer(hy4::Model& m, const std::vector<int>& p, int gen, const DraftArgs& a, std::vector<float>& lg,
                  int& made, double& secs, std::string& err) {
    if (!m.forward(p.data(), (int) p.size(), 0, 1, lg.data(), err)) return false;
    int n_draft = 0, n_more = 0;
    float floor = 0.0f;
    draft_params(m, a, n_draft, floor, n_more);
    auto top_of = [&](const float* row, int r) {
        const int t = m.row_top(r);
        return t >= 0 ? t : argmax(row, m.vocab());
    };
    const double t0 = now();
    int64_t pos = (int64_t) p.size();
    std::vector<int> out;
    if (m.has_draft() && n_draft > 0) {
        std::vector<int> drafts;
        std::vector<float> confs;
        Extra extra;
        extra.n_more = n_more;
        extra.need = a.need;
        int tok = top_of(lg.data(), 0);
        while ((int) out.size() < gen) {
            out.push_back(tok);
            if (tok == m.eos() || (int) out.size() >= gen) break;
            if (!m.draft(tok, pos, std::min(n_draft + extra.now(), gen - (int) out.size()), floor, drafts, confs, err,
                         n_draft, a.sure))
                return false;
            int k = 0;
            while (k < (int) drafts.size() && confs[(size_t) k] >= floor) ++k;
            std::vector<int> win(1, tok);
            win.insert(win.end(), drafts.begin(), drafts.begin() + k);
            if (!m.forward(win.data(), k + 1, pos, k + 1, m.has_row_top() ? nullptr : lg.data(), err)) return false;
            pos += 1;
            int i = 0;
            for (; i < k; ++i) {
                if (top_of(lg.data() + (size_t) i * m.vocab(), i) != drafts[(size_t) i]) break;
                out.push_back(drafts[(size_t) i]);
                ++pos;
                if (drafts[(size_t) i] == m.eos() || (int) out.size() >= gen) break;
            }
            extra.seen(k, i, n_draft);
            if (out.back() == m.eos() || (int) out.size() >= gen) break;
            tok = top_of(lg.data() + (size_t) i * m.vocab(), i);
        }
    } else {
        for (int i = 0; i < gen; ++i) {
            const int next = top_of(lg.data(), 0);
            out.push_back(next);
            if (next == m.eos() || i + 1 >= gen) break;
            if (!m.forward(&next, 1, pos, 1, lg.data(), err)) return false;
            ++pos;
        }
    }
    secs = now() - t0;
    made = (int) out.size();
    return true;
}

std::string line_get(const std::string& file, const std::string& key) {
    std::ifstream f(file);
    std::string out;
    for (std::string line; f && std::getline(f, line);) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        const size_t tab = line.rfind('\t');
        if (tab != std::string::npos && line.compare(0, tab, key) == 0 && tab == key.size()) out = line.substr(tab + 1);
    }
    return out;
}

bool line_put(const std::string& file, const std::string& key, const std::string& vals) {
    std::string keep;
    {
        std::ifstream f(file);
        for (std::string line; f && std::getline(f, line);) {
            if (!line.empty() && line.back() == '\r') line.pop_back();
            const size_t tab = line.rfind('\t');
            if (line.empty() || (tab == key.size() && line.compare(0, tab, key) == 0)) continue;
            keep += line + "\n";
        }
    }
    keep += key + "\t" + vals + "\n";
    const std::string tmp = file + ".new";
    {
        std::ofstream f(tmp, std::ios::binary);
        if (!(f << keep)) return false;
    }
    std::remove(file.c_str());   // (Windows: rename does not replace)
    return std::rename(tmp.c_str(), file.c_str()) == 0;
}

// the drafters a pack names in its hy4.txt (1 the MTP block, 2 the DFly2 drafter) - before any load
int pack_has_drafters(const std::string& pack) {
    std::ifstream f(pack + "/hy4.txt");
    int bits = 0;
    for (std::string line; f && std::getline(f, line);) {
        if (line.rfind("n_mtp ", 0) == 0 && std::atoi(line.c_str() + 6) > 0) bits |= 1;
        if (line.rfind("dfly_layers ", 0) == 0 && std::atoi(line.c_str() + 12) > 0) bits |= 2;
    }
    return bits;
}

// the measuring text's prompts: HY4_DRAFT_ROUNDS (3) of HY4_DRAFT_PROMPT (512) tokens from its thirds' middles, each
// answered for HY4_DRAFT_TOKENS (192) / rounds tokens.  false: no text (HY4_MEASURE_IDS) or the context is too short
struct TrialText {
    std::vector<std::vector<int>> prompts;
    int gen = 0;
    size_t n = 0;
};
bool trial_text(const hy4::Options& o, TrialText& tx) {
    auto envi = [](const char* k, int d) {
        const char* v = std::getenv(k);
        return v && *v ? std::max(1, std::atoi(v)) : d;
    };
    std::vector<int> text;
    if (const char* path = std::getenv("HY4_MEASURE_IDS")) {   // (its '#' lines: a comment)
        std::ifstream f(path);
        for (std::string line; f && std::getline(f, line);)
            if (!line.empty() && line[0] != '#')
                for (int v : parse_ids(line))
                    if (v >= 0) text.push_back(v);
    }
    tx.n = text.size();
    // (HY4_DRAFT_IDS - the server's: requests in the model's chat template, a line each - answered in place of the
    //  text's slices: the drafts hold as in real use, not as in a document's continuation)
    if (const char* dp = std::getenv("HY4_DRAFT_IDS")) {
        std::ifstream f(dp);
        for (std::string line; f && std::getline(f, line);)
            if (!line.empty() && line[0] != '#') {
                std::vector<int> p = parse_ids(line);
                if (p.size() >= 8) tx.prompts.push_back(std::move(p));
            }
        if (!tx.prompts.empty()) {   // (192 tokens in all, as the text's: the same choice as 384 on every PC tried)
            tx.gen = std::max(8, envi("HY4_DRAFT_TOKENS", 192) / (int) tx.prompts.size());
            for (const auto& p : tx.prompts)
                if (o.max_ctx < (int64_t) p.size() + tx.gen + 64) tx.prompts.clear();
            if (!tx.prompts.empty()) return true;
        }
    }
    const int rounds = envi("HY4_DRAFT_ROUNDS", 3), P = envi("HY4_DRAFT_PROMPT", 512);
    tx.gen = std::max(8, envi("HY4_DRAFT_TOKENS", 192) / rounds);
    if ((int64_t) text.size() < 4LL * P || o.max_ctx < P + tx.gen + 64) return false;
    for (int r = 0; r < rounds; ++r) {
        const size_t at = (size_t) ((double) text.size() * (2 * r + 1) / (2.0 * rounds)) - (size_t) P / 2;
        tx.prompts.emplace_back(text.begin() + (long) at, text.begin() + (long) at + P);
    }
    return true;
}

// --draft-trial none|mtp|dfly2[:full|:short] (pick_drafting's child): that choice loaded as a start with it plans,
// the text answered (full: read once untimed first - the first child; short: a 16-token warm-up), and one line
// "TRIAL <tok/s> <tokens> <experts in VRAM> <experts> <chunk> <load s>" on stdout - 0 tok/s: it does not load beside
// this start (its room would change it).  A loaded child ends at once once it has said it (trial_exit): the system
// frees its memory as with any process; nothing of it is written anywhere
[[noreturn]] void trial_exit() {
    std::fflush(stdout);
    std::fflush(stderr);
    std::_Exit(0);
}
int run_draft_trial(hy4::Options o, const std::string& spec, const DraftArgs& a) {
    static const char* said[3] = {"no drafting", "the MTP block", "the DFly2 drafter"};
    const std::string what = spec.substr(0, spec.find(':'));
    const int c = what == "mtp" ? 1 : what == "dfly2" ? 2 : 0;
    const bool full = spec.find(":full") != std::string::npos;
    o.mtp = c == 1;
    o.dfly2 = c == 2;
    o.trial = true;
    TrialText tx;
    if (!trial_text(o, tx)) {
        std::printf("TRIAL 0\n");
        return 0;
    }
    const double tl = now();
    std::string err;
    hy4::Model t;
    if (!t.load(o, err)) {
        std::fprintf(stderr, "maya-hy4: drafting trial: %s does not load beside this start (%s)\n", said[c], err.c_str());
        std::printf("TRIAL 0\n");
        return 0;
    }
    if (c > 0 && !t.has_draft()) {   // (its room would change the start: the plan leaves it out, said)
        for (const auto& l : t.info_lines())
            if (l.find("is not loaded") != std::string::npos)
                std::fprintf(stderr, "maya-hy4: drafting trial: %s\n", l.c_str() + 5);
        std::printf("TRIAL 0\n");
        trial_exit();
    }
    const double ls = now() - tl;
    std::vector<float> lg((size_t) hy4::k::kMaxWin * t.vocab());
    const bool pinned = hy4::Model::pin(lg.data(), lg.size() * sizeof(float));
    int made = 0, n = 0;
    double secs = 0.0, s = 0.0;
    bool ok = true;
    if (full)   // (the text's Engram rows read once, untimed: the disk's first reads are no choice's cost)
        for (size_t r = 0; ok && r < tx.prompts.size(); ++r) ok = trial_answer(t, tx.prompts[r], tx.gen, a, lg, made, s, err);
    else
        ok = trial_answer(t, tx.prompts[0], 16, a, lg, made, s, err);
    for (size_t r = 0; ok && r < tx.prompts.size(); ++r) {
        ok = trial_answer(t, tx.prompts[r], tx.gen, a, lg, made, s, err);
        n += made;
        secs += s;
    }
    if (pinned) hy4::Model::unpin(lg.data());
    if (!ok) {
        std::fprintf(stderr, "maya-hy4: drafting trial: %s - %s\n", said[c], err.c_str());
        std::printf("TRIAL 0\n");
        trial_exit();
    }
    const double tps = secs > 0 ? n / secs : 0.0;
    const auto& st = t.stats();
    std::fprintf(stderr, "maya-hy4: drafting trial: %s %.2f tokens/s (%d tokens; load %.0f s; %d of %d routed experts in "
                 "VRAM, prompt chunk %d)\n", said[c], tps, n, ls, st.experts_vram, st.experts_all, t.chunk());
    std::printf("TRIAL %.3f %d %d %d %d %.1f\n", tps, n, st.experts_vram, st.experts_all, t.chunk(), ls);
    trial_exit();
}

// this program's own path (its trials run it again)
std::string self_exe(const std::string& argv0) {
#if defined(_WIN32)
    char* p = nullptr;
    if (_get_pgmptr(&p) == 0 && p && *p) return p;
#else
    char buf[4096];
    const ssize_t n = readlink("/proc/self/exe", buf, sizeof buf - 1);
    if (n > 0) return std::string(buf, (size_t) n);
#endif
    return argv0;
}
std::string quote(const std::string& s) {
    std::string q = "\"";
    for (char ch : s) {
        if (ch == '"') q += '\\';
        q += ch;
    }
    return q + "\"";
}
FILE* open_pipe(const std::string& cmd) {
#if defined(_WIN32)
    return _popen(("\"" + cmd + "\"").c_str(), "r");   // (cmd /c drops the outer quotes)
#else
    return popen(cmd.c_str(), "r");
#endif
}
void close_pipe(FILE* p) {
#if defined(_WIN32)
    _pclose(p);
#else
    pclose(p);
#endif
}

// how: "auto" or "on".  o.mtp / o.dfly2 set to the choice; child_args: this start's arguments without its drafting
// and its mode (a trial's)
bool pick_drafting(hy4::Options& o, const std::string& how, const std::string& argv0,
                   const std::vector<std::string>& child_args, std::string& err) {
    (void) err;
    static const char* id[3] = {"none", "mtp", "dfly2"};
    static const char* said[3] = {"no drafting", "the MTP block", "the DFly2 drafter"};
    const double tie = [] {
        const char* v = std::getenv("HY4_DRAFT_TIE");
        return v && *v ? std::max(0.0, std::atof(v)) : 0.02;
    }();
    const bool on = how == "on";
    auto choose = [&](const double* tps) {   // (the order of the least VRAM of its own: none, DFly2, the block)
        static const int order[3] = {0, 2, 1};
        double best = 0.0;
        for (int c = on ? 1 : 0; c < 3; ++c) best = std::max(best, tps[c]);
        if (best <= 0.0) return 0;
        for (int c : order)
            if (!(on && c == 0) && tps[c] > 0.0 && tps[c] >= best * (1.0 - tie)) return c;
        return 0;
    };
    auto apply = [&](int c) {
        o.mtp = c == 1;
        o.dfly2 = c == 2;
    };
    // (the choices: no drafting - not with --drafting on -, the MTP block, the DFly2 drafter on one GPU)
    const int bits0 = pack_has_drafters(o.pack), ngpu0 = hy4::gpus_of(o);
    bool cand[3] = {!on, (bits0 & 1) != 0, (bits0 & 2) != 0 && ngpu0 <= 1};
    const int n_cand = (int) cand[0] + (int) cand[1] + (int) cand[2];
    if (n_cand <= 1) {   // (nothing to choose between: the one there is)
        const int c = cand[1] ? 1 : cand[2] ? 2 : 0;
        apply(c);
        std::fprintf(stderr, "INFO drafting: %s - the only choice here (--drafting %s)\n", said[c], how.c_str());
        return true;
    }
    const std::string file = hy4::draft_file(o), key = hy4::draft_key(o);
    const char* again = std::getenv("HY4_DRAFT_MEASURE");
    if (!file.empty() && !(again && std::atoi(again) != 0)) {
        const std::string v = line_get(file, key);   // "<none> <mtp> <dfly2> tok/s <date>" (0: not loadable, -1: not
        double tps[3] = {0, 0, 0};                   //  measured)
        char date[64] = "";
        if (!v.empty() && std::sscanf(v.c_str(), "%lf %lf %lf %63s", &tps[0], &tps[1], &tps[2], date) == 4 &&
            !(cand[0] && tps[0] < 0) && !(cand[1] && tps[1] < 0) && !(cand[2] && tps[2] < 0)) {
            const int c = choose(tps);
            apply(c);
            std::fprintf(stderr, "INFO drafting: %s - the fastest on this PC (measured %s: no drafting %.2f, the MTP "
                         "block %.2f, the DFly2 drafter %.2f tokens/s - 0: not loadable here; %s)\n", said[c], date,
                         tps[0], tps[1], tps[2], file.c_str());
            return true;
        }
    }
    // the text (the server's measuring text): none, or no file to remember the choice in - the pack's drafter
    TrialText tx;
    if (file.empty() || !trial_text(o, tx)) {
        const int c = cand[1] ? 1 : cand[2] ? 2 : 0;
        apply(c);
        std::fprintf(stderr, "INFO drafting: %s - not measured (%s); --drafting off|mtp|dfly2 picks by hand\n", said[c],
                     file.empty() ? "no file to remember it in: HY4_DRAFT_FILE" : "no text to measure it on: HY4_MEASURE_IDS");
        return true;
    }
    const double t0 = now();
    std::string which;
    for (int c = 0; c < 3; ++c)
        if (cand[c]) which += std::string(which.empty() ? "" : ", ") + said[c];
    std::fprintf(stderr, "maya-hy4: measuring this PC once, before the first answer: drafting (%s: a load and %zu short "
                 "answers each) - on %zu tokens of text; remembered, the next starts skip it\n", which.c_str(),
                 tx.prompts.size(), tx.n);
    std::fflush(stderr);
    const std::string self = self_exe(argv0);
    double tps[3] = {-1, -1, -1};
    bool first = true;
    int done = 0, timed = 0;
    double timed_s = 0.0;   // (the timed choices' seconds: this PC's own pace for the "about ... more" line)
    for (int c : {1, 2, 0}) {   // (the drafters first: one its room leaves out stops after the plan)
        if (!cand[c]) continue;
        tps[c] = 0.0;
        if (c == 0 && tps[1] <= 0.0 && tps[2] <= 0.0) break;   // (no drafter loads here: nothing to time it against)
        if (done > 0 && timed > 0) {   // (what is left, at the pace of the choices timed so far here)
            std::fprintf(stderr, "maya-hy4: measuring this PC: %d of %d choices done in %.0f s - about %.0f s more\n",
                         done, n_cand, now() - t0, timed_s / timed * (n_cand - done));
            std::fflush(stderr);
        }
        const double tc = now();
        const bool full = first;
        std::string cmd = quote(self);
        for (const std::string& x : child_args) cmd += " " + quote(x);
        cmd += std::string(" --draft-trial ") + id[c] + (full ? ":full" : ":short");
        if (FILE* p = open_pipe(cmd)) {   // (its stderr is this one's: its lines in the start's log)
            char line[512];
            int toks = 0;
            while (std::fgets(line, sizeof line, p))
                if (std::strncmp(line, "TRIAL ", 6) == 0) {
                    double v = 0.0;
                    if (std::sscanf(line + 6, "%lf %d", &v, &toks) < 1) v = 0.0;
                    tps[c] = std::max(0.0, v);
                }
            close_pipe(p);
            if (tps[c] > 0.0) {   // (the text read once: by the first trial that timed)
                first = false;
                ++timed;
                // (the first one read the text once more, untimed: a later one is about that much shorter)
                timed_s += std::max(1.0, now() - tc - (full && toks > 0 ? toks / tps[c] : 0.0));
            }
            ++done;
        } else {
            std::fprintf(stderr, "maya-hy4: drafting trial: %s - this program could not be started again (%s)\n",
                         said[c], self.c_str());
        }
    }
    const int c = choose(tps);
    apply(c);
    char day[32];
    const std::time_t tt = std::time(nullptr);
    std::strftime(day, sizeof day, "%Y-%m-%d", std::localtime(&tt));
    char vals[160];
    std::snprintf(vals, sizeof vals, "%.3f %.3f %.3f %s", tps[0], tps[1], tps[2], day);
    const bool kept = line_put(file, key, vals);
    std::fprintf(stderr, "maya-hy4: measured this PC once in %.0f s, before the first answer: drafting - %s (no "
                 "drafting %.2f, the MTP block %.2f, the DFly2 drafter %.2f tokens/s)%s\n", now() - t0, said[c], tps[0],
                 tps[1], tps[2], kept ? "" : " - not remembered (the file does not open for writing)");
    std::fprintf(stderr, "INFO drafting: %s - the fastest on this PC (measured now; %s)\n", said[c], file.c_str());
    (void) id;
    return true;
}

void hy4_terminate_handler() {
    try {
        if (const std::exception_ptr e = std::current_exception()) std::rethrow_exception(e);
        std::fprintf(stderr, "maya-hy4: terminate called without an active exception\n");
    } catch (const std::exception& e) {
        std::fprintf(stderr, "maya-hy4: terminate: %s\n", e.what());
    } catch (...) {
        std::fprintf(stderr, "maya-hy4: terminate: unknown exception\n");
    }
    std::fflush(nullptr);
    std::_Exit(3);
}

#if defined(_WIN32)
void hy4_append_str(char* buf, size_t cap, size_t& pos, const char* s) {
    while (*s && pos < cap) buf[pos++] = *s++;
}
void hy4_append_hex(char* buf, size_t cap, size_t& pos, uint64_t val, int digits) {
    static const char hex[] = "0123456789ABCDEF";
    for (int i = digits - 1; i >= 0 && pos < cap; --i) {
        buf[pos++] = hex[(val >> (i * 4)) & 0xFu];
    }
}
LONG WINAPI hy4_unhandled_exception(EXCEPTION_POINTERS* ep) {
    char buf[160];
    size_t pos = 0;
    const DWORD code = (ep && ep->ExceptionRecord) ? ep->ExceptionRecord->ExceptionCode : 0u;
    const uint64_t addr = (ep && ep->ExceptionRecord) ? (uint64_t) (uintptr_t) ep->ExceptionRecord->ExceptionAddress : 0u;
    hy4_append_str(buf, sizeof(buf), pos, "maya-hy4: fatal unhandled exception 0x");
    hy4_append_hex(buf, sizeof(buf), pos, (uint64_t) code, 8);
    hy4_append_str(buf, sizeof(buf), pos, " at 0x");
    hy4_append_hex(buf, sizeof(buf), pos, addr, (int) (sizeof(void*) * 2));
    hy4_append_str(buf, sizeof(buf), pos, "\n");
    HANDLE h = GetStdHandle(STD_ERROR_HANDLE);
    if (h != nullptr && h != INVALID_HANDLE_VALUE) {
        DWORD written = 0;
        WriteFile(h, buf, (DWORD) pos, &written, nullptr);
    }
    return EXCEPTION_CONTINUE_SEARCH;
}
#else
void hy4_write_stderr_raw(const char* s) {
    size_t n = 0;
    while (s[n] != '\0') ++n;
    while (n > 0) {
        const ssize_t w = ::write(2, s, n);
        if (w <= 0) break;
        s += w;
        n -= (size_t) w;
    }
}
void hy4_crash_signal(int sig) {
    switch (sig) {
        case SIGSEGV: hy4_write_stderr_raw("maya-hy4: fatal signal SIGSEGV (11)\n"); break;
        case SIGABRT: hy4_write_stderr_raw("maya-hy4: fatal signal SIGABRT (6)\n"); break;
        case SIGFPE:  hy4_write_stderr_raw("maya-hy4: fatal signal SIGFPE (8)\n"); break;
#ifdef SIGBUS
        case SIGBUS:  hy4_write_stderr_raw("maya-hy4: fatal signal SIGBUS (7)\n"); break;
#endif
        default:      hy4_write_stderr_raw("maya-hy4: fatal signal\n"); break;
    }
    std::signal(sig, SIG_DFL);
    std::raise(sig);
}
#endif

void install_crash_handlers() {
    std::setvbuf(stderr, nullptr, _IONBF, 0);
    std::set_terminate(hy4_terminate_handler);
#if defined(_WIN32)
    SetUnhandledExceptionFilter(hy4_unhandled_exception);
#else
    struct sigaction sa{};
    sa.sa_handler = hy4_crash_signal;
    sigemptyset(&sa.sa_mask);
    sa.sa_flags = SA_RESETHAND;
    sigaction(SIGSEGV, &sa, nullptr);
    sigaction(SIGABRT, &sa, nullptr);
    sigaction(SIGFPE, &sa, nullptr);
#ifdef SIGBUS
    sigaction(SIGBUS, &sa, nullptr);
#endif
#endif
}

int hy4_main_impl(int argc, char** argv) {
    hy4::Options o;
    std::string ids_arg, kld;
    int gen = 0, chunks = 0;
    bool top = false, serving = false;
    int trace = 0;
    int bench_layer = -1, bench_n = 16, bench_t = 1;
    std::vector<int> eos;
    std::string drafting, draft_trial;   // (--drafting; --mtp / --dfly2 by name; --draft-trial: a trial's child)
    int n_draft = -1;   // (the loaded drafter's own: 3 with the MTP block, the DFly2 drafter's count)
    float floor = -1.0f;   // (the loaded drafter's own: 0.55 with the MTP block, 0.8 with the DFly2 drafter)
    int n_more = 1, need = 1;   // (--draft-more / --draft-streak: the MTP block's drafts)
    LookupArgs la;              // (--lookup on|off / --lookup-max N / --lookup-match N: the copy drafts)
    if (const char* e = std::getenv("HY4_LOOKUP")) la.on = std::atoi(e) != 0;
    float sure = 0.8f;
    std::string images, enc_rgb, enc_size, enc_out, kld_save;
    int kv_stream = -1;  // --kv-streaming on: the indexed layers' rows beyond --kv-resident positions in host memory
                         // (auto, the default: where the context or more experts need it - see Options::kv_streaming)
    long long kv_res_arg = 0;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&]() -> std::string {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "%s needs a value\n", a.c_str());
                std::exit(2);
            }
            return argv[++i];
        };
        // (ds4's rule: a value that is not a number - "abc", "128k", the empty string - is not its 0)
        auto num = [&](const char* what, double lo, double hi, bool whole) -> double {
            const std::string v = next();
            const char* s = v.c_str();
            char* end = nullptr;
            const double d = std::strtod(s, &end);
            if (v.empty() || end == s || *end != '\0' || !(d >= lo && d <= hi) || (whole && std::trunc(d) != d)) {
                std::fprintf(stderr, "%s needs a %s from %g to %g, not \"%s\"\n", what,
                             whole ? "whole number" : "number", lo, hi, s);
                std::exit(2);
            }
            return d;
        };
        auto num_i = [&](const char* what, double lo, double hi) -> int {   // (an int option: in int range before the cast)
            const double d = num(what, lo, hi, true);
            if (d < INT_MIN || d > INT_MAX) {
                std::fprintf(stderr, "%s needs a whole number in int range, not %g\n", what, d);
                std::exit(2);
            }
            return (int) d;
        };
        if (a == "--pack") o.pack = next();
        else if (a == "--ids") ids_arg = next();
        else if (a == "--gen") gen = num_i("--gen", -1e12, 1e12);
        else if (a == "--parallel") {   // (PR2) N conversations at once (1-8, as the server's --parallel N)
            const int v = num_i("--parallel", 1, 8);
            if (v < 1 || v > 8) {
                std::fprintf(stderr, "--parallel N: 1 to 8 conversations\n");
                return 2;
            }
            o.parallel = v;
        }
        else if (a == "--gpus") o.gpus = parse_list(next());
        else if (a == "--max-context") {   // "128k" truncates to 128: every kept slot longer than that
            const std::string v = next();   // is deleted at the start-up scan, so parse it whole
            char* end = nullptr;
            const long long n = std::strtoll(v.c_str(), &end, 10);
            if (v.empty() || end == v.c_str() || *end != '\0' || n < 1 || n > 1'000'000'000'000ll) {
                std::fprintf(stderr, "--max-context needs a whole number from 1 to 1e12, not \"%s\"\n", v.c_str());
                std::exit(2);
            }
            o.max_ctx = n;
        }
        else if (a == "--snap-every") o.snap_every = std::max(0, num_i("--snap-every", -1e12, 1e12));   // (restore points)
        else if (a == "--layer-split") {   // (the server's "auto": each GPU filled in turn)
            const std::string v = next();
            o.layer_split = v == "auto" ? std::vector<int>{} : parse_list(v);
        }
        else if (a == "--reserve-gb") {
            const std::string v = next();
            std::vector<double> vals;
            size_t              at = 0;
            while (true) {
                const size_t      comma = v.find(',', at);
                const std::string one   = v.substr(at, comma == std::string::npos ? std::string::npos : comma - at);
                char*             end   = nullptr;
                const double      g     = one.empty() ? -1.0 : std::strtod(one.c_str(), &end);
                if (one.empty() || end != one.c_str() + one.size() || !(g >= 0.0) || g > 1024.0) {
                    std::fprintf(stderr, "--reserve-gb needs a number of GB, 0 or more, or one value per GPU (e.g. 8,0)\n");
                    return 2;
                }
                vals.push_back(g);
                if (comma == std::string::npos) {
                    break;
                }
                at = comma + 1;
            }
            o.reserve_gb      = vals.size() == 1 ? vals[0] : 0.0;
            o.reserve_gb_each = vals.size() > 1 ? vals : std::vector<double>();
            o.reserve_given   = true;
        }
        else if (a == "--room-report") o.room_report = true;
        else if (a == "--chunk") {   // (auto, the default: the engine's plan picks it)
            const std::string v = next();
            o.prefill_chunk = v == "auto" ? 0 : (int64_t) num("--chunk", -1e12, 1e12, true);
        }
        else if (a == "--vram-experts") o.vram_experts = num("--vram-experts", -1e12, 1e12, false);
        else if (a == "--cpu-threads") o.cpu_threads = num_i("--cpu-threads", -1e12, 1e12);
        else if (a == "--pin-experts") o.pin_experts = true;   // (the CPU lane's expert pages locked in RAM)
        else if (a == "--pin-engram") o.pin_engram = true;     // (the Engram table's pages locked in RAM)
        else if (a == "--gpu-fetch") o.gpu_fetch = next();
        else if (a == "--profile") o.profile = next();
        else if (a == "--tp") {
            const std::string v = next();
            o.tp = v == "auto" ? -1 : num_i("--tp", 0, 64);   // (0 / 1: the layer split; auto only by name)
        }
        else if (a == "--main-gpu") o.main_gpu = num_i("--main-gpu", -1e12, 1e12);
        else if (a == "--profile-out") o.profile_out = next();
        else if (a == "--kld") kld = next();
        else if (a == "--kld-topk") kld = "topk:" + next();
        else if (a == "--chunks") chunks = num_i("--chunks", -1e12, 1e12);
        else if (a == "--top") top = true;
        else if (a == "--trace") trace = num_i("--trace", -1e12, 1e12);
        else if (a == "--serve") serving = true;
        else if (a == "--bench-lane") bench_layer = num_i("--bench-lane", -1e12, 1e12);
        else if (a == "--bench-experts") bench_n = num_i("--bench-experts", -1e12, 1e12);
        else if (a == "--bench-tokens") bench_t = num_i("--bench-tokens", -1e12, 1e12);
        else if (a == "--mtp") o.mtp = true, drafting = "mtp";
        else if (a == "--dfly2") o.dfly2 = true, drafting = "dfly2";
        else if (a == "--draft-trial") draft_trial = next();   // (pick_drafting's child: run_draft_trial)
        else if (a == "--drafting") {   // (auto / on: measured once on this PC - pick_drafting; the rest by hand)
            drafting = next();
            if (drafting != "auto" && drafting != "on" && drafting != "off" && drafting != "mtp" && drafting != "dfly2") {
                std::fprintf(stderr, "--drafting: auto, on, off, mtp or dfly2\n");
                return 2;
            }
            o.mtp = drafting == "mtp";
            o.dfly2 = drafting == "dfly2";
        }
        else if (a == "--draft") n_draft = num_i("--draft", -1e12, 1e12);
        else if (a == "--draft-floor") floor = (float) num("--draft-floor", -1e12, 1e12, false);
        else if (a == "--draft-more") n_more = std::max(0, num_i("--draft-more", -1e12, 1e12));
        else if (a == "--draft-sure") sure = (float) num("--draft-sure", -1e12, 1e12, false);
        else if (a == "--draft-streak") need = std::max(0, num_i("--draft-streak", -1e12, 1e12));
        else if (a == "--lookup") la.on = next() != "off";   // (the copy drafts: on | off)
        else if (a == "--lookup-max") la.cap_max = std::max(0, std::min(hy4::k::kMaxWin - 1, num_i("--lookup-max", -1e12, 1e12)));
        else if (a == "--lookup-match") la.need = std::max(3, num_i("--lookup-match", -1e12, 1e12));
        else if (a == "--lookup-hot") la.hot_need = std::max(1, num_i("--lookup-hot", -1e12, 1e12));
        else if (a == "--eos") eos = parse_list(next());
        else if (a == "--vision") {   // (on by default when the pack has the tower; --vision on: it must)
            const std::string v = next();
            o.vision = v != "off";
            o.vision_auto = false;
        }
        else if (a == "--images") images = next();
        else if (a == "--kld-save") kld_save = next();
        else if (a == "--kv-streaming") {
            const std::string v = next();
            if (v != "on" && v != "off" && v != "auto") {
                std::fprintf(stderr, "--kv-streaming: on, off or auto\n");
                return 2;
            }
            kv_stream = v == "on" ? 1 : v == "auto" ? -1 : 0;
        }
        else if (a == "--kv-resident") kv_res_arg = (int64_t) num("--kv-resident", -1e12, 1e12, true);
        else if (a == "--kv-spill") {
            const std::string v = next();
            if (v != "on" && v != "off" && v != "auto") {
                std::fprintf(stderr, "--kv-spill: on, off or auto\n");
                return 2;
            }
            o.kv_spill = v == "on" ? 1 : v == "auto" ? -1 : 0;
        }
        else if (a == "--kv-spill-dir") o.kv_spill_dir = next();
        else if (a == "--kv") {
            const std::string v = next();
            if (v != "auto" && v != "f16" && v != "q8" && v != "nvfp4" && v != "rq4") {
                std::fprintf(stderr, "--kv: auto, f16, q8, nvfp4 or rq4\n");
                return 2;
            }
            o.kv = v == "auto" ? -1 : v == "q8" ? 1 : v == "nvfp4" ? 2 : v == "rq4" ? 3 : 0;
        }
        else if (a == "--ablate") {
            o.ablate = next();
            if (o.ablate.empty()) {
                std::fprintf(stderr, "--ablate needs a file (a control vector GGUF)\n");
                return 2;
            }
        }
        else if (a == "--ablate-layer") {
            const std::string v = next();
            char* end = nullptr;
            const long long x = std::strtoll(v.c_str(), &end, 10);
            if (v.empty() || end != v.c_str() + v.size() || x < 1 || x > 4096) {
                std::fprintf(stderr, "--ablate-layer: an integer from 1 to 4096\n");
                return 2;
            }
            o.ablate_layer = (int) x;
        }
        else if (a == "--ablate-scale") {
            const std::string v = next();
            char* end = nullptr;
            const double x = std::strtod(v.c_str(), &end);
            if (v.empty() || end != v.c_str() + v.size() || !std::isfinite(x) || !(x >= 1e-6) || x > 1e6) {
                std::fprintf(stderr, "--ablate-scale: a positive finite number\n");
                return 2;
            }
            o.ablate_scale = (float) x;
        }
        else if (a == "--ablate-default") {
            const std::string v = next();
            if (v != "on" && v != "off" && v != "1" && v != "0") {
                std::fprintf(stderr, "--ablate-default: on or off\n");
                return 2;
            }
            o.ablate_default = v == "on" || v == "1";
        }
        else if (a == "--encode-image") enc_rgb = next();
        else if (a == "--size") enc_size = next();
        else if (a == "--dump-image") enc_out = next();
        else if (a == "-v" || a == "--verbose") o.verbose = true;
        else {
            std::fprintf(stderr, "unknown argument %s\n", a.c_str());
            return 2;
        }
    }
    if (o.ablate.empty() && (o.ablate_layer != 0 || o.ablate_scale != 0.0f)) {
        std::fprintf(stderr, "%s without --ablate FILE: nothing to project out\n",
                     o.ablate_layer != 0 ? "--ablate-layer" : "--ablate-scale");
        return 2;
    }
    if (o.pack.empty()) {
        std::fprintf(stderr, "usage: maya-hy4 --pack <model>/maya-hy4 (--ids @file [--gen N] | --kld ref.kld)\n");
        return 2;
    }
    if (bench_layer >= 0) return bench_lane(o.pack, bench_layer, bench_n, bench_t);
    if (!enc_rgb.empty()) return encode_alone(o, enc_rgb, enc_size, enc_out);
    if (!images.empty()) {
        o.vision = true;
        o.vision_auto = false;
    }
#if defined(_WIN32) && defined(MAYA_USE_HIP)
    // (first, so a log of a start that fails has it too)
    std::fprintf(stderr, "INFO experimental platform: an AMD GPU under Windows (HIP) - Hy4-Flash has not been tested "
                         "there by Maya's team; please include this log when reporting a problem\n");
#endif
    hy4::Model m;
    std::string err;
    o.kv_streaming = kv_stream;
    o.kv_resident = kv_stream != 0 ? (kv_res_arg > 0 ? kv_res_arg : 32768) : 0;
    if (!draft_trial.empty()) return run_draft_trial(o, draft_trial, DraftArgs{n_draft, floor, n_more, sure, need});
    std::vector<std::string> child_args;   // (a drafting trial's: this start's arguments but its drafting and its mode)
    {
        static const char* drop1[] = {"--mtp", "--dfly2", "--serve", "--room-report", "--top", "-v", "--verbose"};
        static const char* drop2[] = {"--drafting", "--draft-trial", "--ids", "--gen", "--kld", "--kld-topk", "--chunks",
                                      "--trace", "--images", "--kld-save", "--profile-out",
                                      "--ablate", "--ablate-layer", "--ablate-scale", "--ablate-default"};
        for (int i = 1; i < argc; ++i) {
            const std::string x = argv[i];
            if (std::find(std::begin(drop2), std::end(drop2), x) != std::end(drop2)) {
                ++i;
                continue;
            }
            if (std::find(std::begin(drop1), std::end(drop1), x) == std::end(drop1)) child_args.push_back(x);
        }
    }
    if ((drafting == "auto" || drafting == "on") && kld.empty() &&
        !pick_drafting(o, drafting, argv[0], child_args, err)) {
        std::fprintf(stderr, "maya-hy4: %s\n", err.c_str());
        return 1;
    }
    if (!m.load(o, err)) {
        std::fprintf(stderr, "maya-hy4: %s\n", err.c_str());
        return 1;
    }
    for (const auto& l : m.info_lines()) std::fprintf(stderr, "%s\n", l.c_str());
    if (eos.empty()) eos.push_back(m.eos());
    if (n_draft < 0) n_draft = m.draft_default();
    if (m.has_dfly2()) n_draft = std::min(n_draft, m.draft_max());
    // (DFly2: 0.8 - its later drafts are kept less often than the block's and each costs a verified row; measured on a V100
    //  from 0 to all routed experts in VRAM: as fast as 0.55 with most experts in VRAM, 4-30% faster with few)
    if (floor < 0) floor = m.draft_floor_default();
    // (--draft-more: the MTP block's drafts - the DFly2 drafter's round is one pass of its own count; a step's window,
    //  the token and its drafts, is kMaxWin positions at most: the added drafts within it)
    n_more = m.has_dfly2() ? 0 : std::min(n_more, std::max(0, hy4::k::kMaxWin - 1 - n_draft));
    if (serving) return o.parallel > 1
        ? hy4_multi_serve(m, eos, n_draft, floor, n_more, sure, need, o.pack, la, o.parallel)
        : serve(m, eos, n_draft, floor, n_more, sure, need, o.pack, la);
    if (kld.rfind("topk:", 0) == 0) return run_kld_topk(m, kld.substr(5), chunks, kld_save);
    if (!kld.empty()) return run_kld(m, kld, chunks, kld_save);
    std::vector<int> ids = parse_ids(ids_arg);
    if (ids.empty()) {
        std::fprintf(stderr, "maya-hy4: no prompt (--ids)\n");
        return 2;
    }
    if (!images.empty()) {   // --images: a GENI file's pictures, for the prompt's spans
        std::vector<Pic> pics;
        std::vector<hy4::Model::Image> rows;
        const double ti = now();
        if (!read_pics(images, pics, err) || !picture_rows(m, pics, ids, 0, rows, err)) {
            std::fprintf(stderr, "maya-hy4: %s\n", err.c_str());
            return 1;
        }
        long long lent = 0, own = 0;
        m.vision_reads(lent, own);   // (the warm-up's picture is one of them)
        std::fprintf(stderr, "pictures: %zu encoded in %.0f ms (so far %lld in the prompt buffers, %lld in room of "
                     "their own)\n", pics.size(), 1e3 * (now() - ti), lent, own);
        m.set_images(std::move(rows));
    }
    if (trace > 0) return run_trace(m, ids, trace);
    std::vector<float> logits((size_t) m.vocab());
    // (page-locked: with the output head over several GPUs each one copies its rows' logits straight into it)
    const bool lg_pinned = hy4::Model::pin(logits.data(), logits.size() * sizeof(float));
    (void) lg_pinned;
    const double t0 = now();
    if (!m.forward(ids.data(), (int) ids.size(), 0, 1, logits.data(), err)) {
        std::fprintf(stderr, "maya-hy4: %s\n", err.c_str());
        return 1;
    }
    const double t1 = now();
    std::fprintf(stderr, "prompt: %zu tokens in %.2f s (%.1f tok/s)", ids.size(), t1 - t0, ids.size() / (t1 - t0));
    if (m.stats().streamed > 0)
        std::fprintf(stderr, "; %lld experts streamed, %.0f ms of copies into the bounce", (long long) m.stats().streamed,
                     m.stats().stream_ms);
    std::fprintf(stderr, "\n");
    std::vector<int> out;
    int64_t pos = (int64_t) ids.size();
    if (m.has_draft() && n_draft > 0 && gen > 0) {   // greedy with the drafts (the MTP block's, or the DFly2 drafter's)
        Lookup lk;   // (the copy drafts, as a request's)
        lk.on = la.on && la.cap_max > 0;
        lk.cap_max = std::min(la.cap_max, hy4::k::kMaxWin - 1);
        lk.need = la.need;
        lk.hot_need = la.hot_need;
        lk.start(ids.data(), ids.size());
        std::vector<float> lw((size_t) std::max(n_draft + n_more + 1, lk.on ? lk.cap_max + 1 : 0) * m.vocab());
        const bool lw_pinned = hy4::Model::pin(lw.data(), lw.size() * sizeof(float));
        (void) lw_pinned;
        std::vector<int> drafts;
        std::vector<float> confs;
        long long off = 0, acc = 0, rounds = 0;
        Extra extra;
        extra.n_more = n_more;
        extra.need = need;
        double t_draft = 0, t_verify = 0;
        const double eg0 = m.stats().engram_ms;
        // (a row's top: the GPUs' where they found it - Model::row_top - else the walk over its logits)
        auto top_of = [&](const float* row, int r) {
            const int t = m.row_top(r);
            return t >= 0 ? t : argmax(row, m.vocab());
        };
        int tok = top_of(logits.data(), 0);
        while ((int) out.size() < gen) {
            out.push_back(tok);
            lk.add(tok);
            if (tok == m.eos() || (int) out.size() >= gen) break;
            const double ta = now();
            int k = 0;
            const int nl = lk.propose(gen - (int) out.size());
            drafts.clear();
            bool lk_round = nl > 0 && lk.take(nl, false, true, drafts, k);
            if (!lk_round) {
                if (!m.draft(tok, pos, std::min(n_draft + extra.now(), gen - (int) out.size()), floor,
                             drafts, confs, err, n_draft, sure)) {
                    std::fprintf(stderr, "maya-hy4: %s\n", err.c_str());
                    return 1;
                }
                while (k < (int) drafts.size() && confs[(size_t) k] >= floor) ++k;
                lk_round = lk.take(nl, true, true, drafts, k);
            }
            t_draft += now() - ta;
            std::vector<int> win(1, tok);
            win.insert(win.end(), drafts.begin(), drafts.begin() + k);
            const double tb = now();
            if (!m.forward(win.data(), k + 1, pos, k + 1, m.has_row_top() ? nullptr : lw.data(), err)) {
                std::fprintf(stderr, "maya-hy4: %s\n", err.c_str());
                return 1;
            }
            t_verify += now() - tb;
            ++rounds;
            off += k;
            pos += 1;
            int i = 0;
            for (; i < k; ++i) {
                if (top_of(lw.data() + (size_t) i * m.vocab(), i) != drafts[(size_t) i]) break;
                out.push_back(drafts[(size_t) i]);
                lk.add(drafts[(size_t) i]);
                ++acc;
                ++pos;
                if (drafts[(size_t) i] == m.eos() || (int) out.size() >= gen) {
                    ++i;   // (kept)
                    break;
                }
            }
            if (lk_round) lk.seen(k, std::min(i, k));
            else extra.seen(k, std::min(i, k), n_draft);
            if (out.back() == m.eos() || (int) out.size() >= gen) break;
            tok = top_of(lw.data() + (size_t) i * m.vocab(), i);
            lk.judge(nl, drafts.data(), i, tok);
        }
        const double t2 = now();
        for (size_t i = 0; i < out.size(); ++i) std::printf("%s%d", i ? "," : "", out[i]);
        std::printf("\n");
        {   // (HY4_HOT: the rows a plain decode reads counted, as there - its learning start's file the same)
            m.answered((int64_t) (ids.size() + out.size()) - 1);
            std::string perr;
            if (!m.save_profile(perr)) std::fprintf(stderr, "maya-hy4: the expert profile: %s\n", perr.c_str());
        }
        std::fprintf(stderr, "decode: %zu tokens in %.2f s (%.2f tok/s); %lld rounds, %s kept %lld of %lld drafts "
                     "(%.1f tokens a round); a round: drafts %.1f ms, verify %.1f ms (Engram lookups %.2f ms)\n",
                     out.size(), t2 - t1, out.size() / (t2 - t1), rounds, m.has_dfly2() ? "DFly2" : "MTP", acc, off,
                     rounds ? (double) out.size() / rounds : 0.0, rounds ? 1e3 * t_draft / rounds : 0.0,
                     rounds ? 1e3 * t_verify / rounds : 0.0, rounds ? (m.stats().engram_ms - eg0) / rounds : 0.0);
        if (lk.rounds > 0)
            std::fprintf(stderr, "decode: the copy's drafts: %lld of %lld kept in %lld windows\n", lk.acc, lk.off, lk.rounds);
        return 0;
    }
    for (int i = 0; i < gen; ++i) {
        const int next = argmax(logits.data(), m.vocab());
        if (top) {
            std::vector<int> ix((size_t) m.vocab());
            for (int j = 0; j < m.vocab(); ++j) ix[(size_t) j] = j;
            std::partial_sort(ix.begin(), ix.begin() + 5, ix.end(),
                              [&](int a, int b) { return logits[(size_t) a] > logits[(size_t) b]; });
            std::fprintf(stderr, "step %d:", i);
            for (int j = 0; j < 5; ++j) std::fprintf(stderr, " %d(%.3f)", ix[(size_t) j], logits[(size_t) ix[(size_t) j]]);
            std::fprintf(stderr, "\n");
        }
        out.push_back(next);
        if (next == m.eos()) break;
        if (!m.forward(&next, 1, pos, 1, logits.data(), err)) {
            std::fprintf(stderr, "maya-hy4: %s\n", err.c_str());
            return 1;
        }
        ++pos;
    }
    const double t2 = now();
    for (size_t i = 0; i < out.size(); ++i) std::printf("%s%d", i ? "," : "", out[i]);
    std::printf("\n");
    {
        m.answered((int64_t) (ids.size() + out.size()) - 1);   // (HY4_HOT: the last token's row, if read, not counted)
        std::string perr;
        if (!m.save_profile(perr)) std::fprintf(stderr, "maya-hy4: the expert profile: %s\n", perr.c_str());
    }
    if (!out.empty()) {
        const auto& st = m.stats();
        std::fprintf(stderr, "decode: %zu tokens in %.2f s (%.2f tok/s)", out.size(), t2 - t1, out.size() / (t2 - t1));
        if (st.cpu_experts > 0)
            std::fprintf(stderr, "; CPU lane %.1f%% of the experts, %.1f ms of the run", 100.0 * st.cpu_experts / st.experts,
                         st.cpu_ms);
        std::fprintf(stderr, "\n");
    }
    return 0;
}

int main(int argc, char** argv) {
    install_crash_handlers();
    try {
        return hy4_main_impl(argc, argv);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "maya-hy4: fatal exception: %s\n", e.what());
        std::fflush(stderr);
        return 1;
    } catch (...) {
        std::fprintf(stderr, "maya-hy4: fatal unknown exception\n");
        std::fflush(stderr);
        return 1;
    }
}
