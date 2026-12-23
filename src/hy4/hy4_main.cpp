// src/hy4/hy4_main.cpp - maya-hy4: Tencent's Hy4-flash (a GGUF set) on NVIDIA GPUs (CUDA) and AMD GPUs (HIP, Linux).
//
//   maya-hy4 --pack <model>/maya-hy4 --serve [--gpus 0,1,...] [--max-context N] [--chunk N] [--eos id,id,...]
//            [--drafting auto|on|off|mtp|dfly2 | --mtp | --dfly2 [--draft N] [--draft-floor P]] [--vram-experts F]
//            [--cpu-threads N] [--profile F] [--profile-out F]
//            [--tp N|auto] [--main-gpu I] [--vision on|off] [--kv auto|f16|q8|nvfp4|rq4]
//            [--kv-streaming on|off|auto] [--kv-resident N] [--kv-spill on|off|auto] [--kv-spill-dir D]
//            [--room-report] [--gpu-fetch off|auto|gpu|lane|K]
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
// own cache type) - about 58% of the VRAM a position; auto (the default) takes F16 wherever the context fits in VRAM
// with it and the 8-bit rows where it fits only with them - on one GPU, the layer split and tensor parallel (every
// member holding the whole cache) alike; an INFO line says so.  (D2a) nvfp4 / rq4 carry the 4-bit row format's codes
// (400B a row at 512 + 64) but their read / write kernels are not wired yet: an explicit one is refused at load with
// "nvfp4/rq4 kernel support pending (D2b)"; auto queues them after q8 but skips them until then.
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
// experts sit (the cache's rows, the dense prompt span, KV streaming, the GPUs' layout) is not loaded (said); an auto
// prompt chunk is the one beside its room.  --drafting auto (the server's): no drafting, the MTP block or the DFly2
// drafter - whichever this PC decodes fastest, each loaded once with its own plan and timed at the first start (before
// READY), remembered per PC, GPUs, model and options (HY4_DRAFT_FILE; pick_drafting); on: the faster drafter of the
// two; off / mtp / dfly2 (--mtp, --dfly2): by hand, not measured.
//
// --serve speaks what serve/server.py's StrataEngine expects (maya-mm3's protocol, one conversation): INFO lines, then
// `READY <context> stop`; per request `GEN <max_new> [key=value ...] <id,id,...>` answered by `PP <read> <total> <ms>
// <tok/s> <reused>` while the prompt is read, `T <id>` lines, `STAT ...` every 8 tokens and `DONE <generated> <prompt>
// <prompt ms> <decode ms> <stop|length|cancel> 0 0 <reused> 0 0`; `STOP` ends a request early, `WRAP` closes a
// thinking block still open, `QUIT` the engine.  A prompt that shares a start with the state (the last conversation)
// reads only the rest, when the sliding-window caches still hold the window before it (else all of it).  Keys:
// temperature, top_p, top_k, min_p, seed, penalty_last_n / _repeat / _freq / _present, think_budget + think_end.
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
#include <limits>
#include <mutex>
#include <random>
#include <thread>

#include "hy4_kernels.cuh"
#include "hy4_kv_codec.hpp"
#include "hy4_kv_store.hpp"
#include "hy4_kv_lock.hpp"

#include "hy4_lane.hpp"
#include "hy4_model.hpp"
#include "hy4_pack.hpp"
#include "mm3_os.hpp"
#include "mm3_sample.hpp"

namespace {

struct Req : mm3::sample::Req {
    int cvec = -1;   // -1 default (on when loaded), 0 off, 1 on; invalid values are rejected by parse_gen
    int lora = -1;   // -1 default (off unless --lora-default 1), 0 off, 1 on
};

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
    // (--parallel: STOP <rid> / PAUSE <rid> are per conversation; the two atomics above stay the single-conversation
    //  path and are untouched by a tagged line's bookkeeping)
    std::mutex rid_mu;
    std::vector<int> stop_rids, pause_rids;
    void note_stop(int rid) {
        if (rid <= 0) return;
        std::lock_guard<std::mutex> lk(rid_mu);
        stop_rids.push_back(rid);
    }
    void note_pause(int rid) {
        if (rid <= 0) return;
        std::lock_guard<std::mutex> lk(rid_mu);
        pause_rids.push_back(rid);
    }
    bool asked_stop(int rid) {
        std::lock_guard<std::mutex> lk(rid_mu);
        return std::find(stop_rids.begin(), stop_rids.end(), rid) != stop_rids.end();
    }
    bool take_pause(int rid) {   // (a PAUSE is one-shot: the server sends it once per slice)
        std::lock_guard<std::mutex> lk(rid_mu);
        const auto it = std::find(pause_rids.begin(), pause_rids.end(), rid);
        if (it == pause_rids.end()) return false;
        pause_rids.erase(it);
        return true;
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
                        stop.store(true);   // (as before: the single conversation)
                        if (l.size() > 5) note_stop(std::atoi(l.c_str() + 5));
                        continue;
                    }
                    if (l.rfind("PAUSE ", 0) == 0) {   // (multi's PAUSE <rid>; a bare PAUSE / PAUSE keep stay as before)
                        const int prid = std::atoi(l.c_str() + 6);
                        if (prid > 0) {
                            note_pause(prid);
                            continue;
                        }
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
    bool try_next(std::string& out) {   // (multi: drain the input without blocking)
        std::lock_guard<std::mutex> lk(mu);
        if (q.empty()) return false;
        out = std::move(q.front());
        q.pop_front();
        return true;
    }
};

bool parse_gen(const std::string& line, Req& r, std::string* why = nullptr) {
    const bool geni = line.rfind("GENI ", 0) == 0;
    std::istringstream is(line.substr(geni ? 5 : 4));
    r.cvec = -1;
    r.lora = -1;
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
        else if (k == "dspark_conf" || k == "spec_min_p") r.conf = std::strtof(v.c_str(), nullptr);
        else if (k == "rid") r.rid = std::atoi(v.c_str());   // (--parallel: the server tags GEN with rid=<id>)
        else if (k == "cvec" || k == "ablate") {
            if (v == "0") r.cvec = 0;
            else if (v == "1") r.cvec = 1;
            else {
                if (why) *why = "cvec/ablate must be 0 or 1";
                return false;
            }
        }
        else if (k == "lora") {
            if (v == "0") r.lora = 0;
            else if (v == "1") r.lora = 1;
            else {
                if (why) *why = "lora must be 0 or 1";
                return false;
            }
        }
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
    std::vector<float> e;
    void of(const float* row, int V, float temperature, int top_known = -1) {
        top = top_known >= 0 ? top_known : argmax(row, V);
        e.resize((size_t) V);
        const float m = row[top], it = 1.0f / temperature;
        float* w = e.data();
        for (int i = 0; i < V; ++i) w[i] = exp_neg((row[i] - m) * it);
        float part[16] = {0};
        int i = 0;
        for (; i + 16 <= V; i += 16)
            for (int j = 0; j < 16; ++j) part[j] += w[i + j];
        double sz = 0;
        for (int j = 0; j < 16; ++j) sz += part[j];
        for (; i < V; ++i) sz += w[i];
        z = sz;
    }
    double p(int t) const { return e[(size_t) t] / z; }
    // a draw (u in [0, 1)), without `skip` (renormalised; -1: none)
    int draw(double u, int skip = -1) const {
        double tot = z - (skip >= 0 ? e[(size_t) skip] : 0.0);
        if (!(tot > 0)) return top;
        double target = u * tot, acc = 0;
        int last = top;
        for (int i = 0; i < (int) e.size(); ++i) {
            if (i == skip) continue;
            acc += e[(size_t) i];
            last = i;
            if (acc > target) return i;
        }
        return last;
    }
};
inline bool plain_sampling(const mm3::sample::Req& r) {
    return r.temperature > 0.0f && !mm3::sample::penalised(r) && !(r.top_k > 0) && !(r.top_p < 1.0f) &&
           !(r.min_p > 0.0f);
}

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
// ---- B3b: the single admit arbiter + the store's save trigger --------------------
// Everything here is inert unless MAYA_HY4_KV_STORE=1: with the env off admit_prefix
// is exactly the old "from" scan / "from = 0" and every save/capture helper returns
// at once, so the single- and multi-slot paths stay byte-identical.

// The store's root: beside the pack by default, MAYA_HY4_KV_STORE_DIR overrides.
static std::string kv_store_root(const std::string& pack) {
    const char* d = std::getenv("MAYA_HY4_KV_STORE_DIR");
    return d && *d ? std::string(d) : (std::filesystem::path(pack) / "kv-store").string();
}

static std::vector<hy4::admit::PicRef> held_refs(const std::vector<Held>& v) {
    std::vector<hy4::admit::PicRef> r;
    r.reserve(v.size());
    for (const Held& h : v) r.push_back({h.start, h.hash});
    return r;
}
static std::vector<hy4::admit::PicRef> pic_refs(const std::vector<Pic>& v) {
    std::vector<hy4::admit::PicRef> r;
    r.reserve(v.size());
    for (const Pic& p : v) r.push_back({p.start, p.hash});
    return r;
}

// (B3b opt-in) true when MAYA_HY4_KV_SWA_TAIL=2: disk checkpoints carry no SWA
// tails, so a restore must re-prefill [N-REPLAY, N) with indexed layers keeping
// their disk originals.  Mirrors Model::Impl::swa_tail_mode().
static bool kv_swa_tail_none() {
    static const bool on = [] {
        const char* v = std::getenv("MAYA_HY4_KV_SWA_TAIL");
        return v && *v == '2' && v[1] == '\0';
    }();
    return on;
}

// (B3b) picture (start, hash) pairs for the SWA snapshot vision guard.
static std::vector<std::pair<int64_t, uint64_t>> pic_pairs(const std::vector<Pic>& pics) {
    std::vector<std::pair<int64_t, uint64_t>> r;
    r.reserve(pics.size());
    for (const Pic& p : pics) r.push_back({p.start, p.hash});
    return r;
}


// The one place that decides a request's shared start, used by serve() and by the
// multi loop.  Priority: live current session (including that session's latent-only
// RAM checkpoints) -> disk store catalog -> hy4_snap restore point.  Picture
// (start, hash) clamping applies to every candidate and is done first; equal length
// is never a prefix; the SQLite kv_ckpt.parent is a disk eviction/GC ledger and is
// NEVER a hit criterion.  A disk hit is materialized through kv_store_restore (which
// goes through slot_load / stream_rows, never a bare VRAM write) and sets `from` to
// the checkpoint's own length.
static size_t admit_prefix(hy4::Model& m, const std::vector<int>& ids,
                           const std::vector<Pic>& pics,
                           const std::vector<int>& state, const std::vector<Held>& held,
                           const std::string& pack, std::string& err,
                           std::string* rid_out = nullptr,
                           size_t* restored_from = nullptr) {
    if (rid_out) rid_out->clear();
    if (restored_from) *restored_from = 0;
    const std::vector<hy4::admit::PicRef> want = pic_refs(pics);
    // 1. the live conversation (the original from scan, picture clamp included)
    size_t from = hy4::admit::prefix_with_pics(ids.data(), ids.size(), state.data(), state.size(),
                                               want, held_refs(held));
    bool restored = false;
    if (hy4::Model::kv_store_enabled()) {
        std::vector<std::pair<int64_t, uint64_t>> store_pics;
        for (const auto& p : want) store_pics.push_back({p.start, p.hash});
        const size_t weak = m.weak_admit(ids.data(), ids.size(), store_pics);
        if (weak > from) from = weak;

        // 2. the disk catalog.  pick_catalog enforces strict prefix, picture clamp
        //    and ring_holds (match == checkpoint length); parent is not an input.
        const std::string root = kv_store_root(pack);
        const hy4::kv_codec::Hy4Expect ex = m.kv_store_expect();
        std::vector<hy4::kv_store::CatalogEntry> cat;
        std::vector<std::string> logs;
        if (hy4::kv_store::load_catalog(root, cat, &logs)) {
            std::vector<hy4::admit::CatalogCandidate> cands;
            cands.reserve(cat.size());
            for (const auto& c : cat) {
                // A store may outlive a model/config change; never let a stale
                // identity shadow a shorter usable checkpoint.
                if (c.identity != ex.identity || c.format_version != ex.format_version) continue;
                hy4::admit::CatalogCandidate x;
                x.rid = c.rid;
                x.tokens = c.tokens;
                for (const auto& p : c.pics) x.pics.push_back({p.first, p.second});
                cands.push_back(std::move(x));
            }
            const auto ranked = hy4::admit::pick_catalog_ranked(ids.data(), ids.size(), want, cands);
            for (const size_t ci : ranked) {
                const auto& cand = cands[ci];
                const size_t len = cand.tokens.size();
                if (len == from) {
                    // A weak/live hit already has the rows; the same-length
                    // content-addressed ckpt still gives the append parent.
                    if (rid_out) *rid_out = cand.rid;
                    std::vector<std::string> tlogs;
                    if (!hy4::kv_store::touch_catalog(root, ids.data(), ids.size(), &tlogs))
                        for (const auto& tl : tlogs) std::fprintf(stderr, "maya hy4 kv store: %s\n", tl.c_str());
                    break;
                }
                if (len <= from) continue;
                std::string serr;
                if (m.kv_store_restore(root, cand.rid, ex, serr, &cat)) {
                    from = len;
                    restored = true;
                    if (rid_out) *rid_out = cand.rid;
                    if (restored_from) *restored_from = len;   // (B3b mode B) checkpoint length N
                    // refresh LRU so a widely-shared prefix is not evicted by creation time (MAYA_HY4_KV_TOUCH=0 off)
                    std::vector<std::string> tlogs;
                    if (!hy4::kv_store::touch_catalog(root, ids.data(), ids.size(), &tlogs))
                        for (const auto& tl : tlogs) std::fprintf(stderr, "maya hy4 kv store: %s\n", tl.c_str());
                    break;
                }
                std::fprintf(stderr, "maya hy4 kv store: restore %s: %s - trying next candidate\n",
                             cand.rid.c_str(), serr.c_str());
            }
        }
    }
    // 3. the original hy4_snap restore point; skipped when a store hit already put a
    //    longer prefix in the rings.
    if (!restored && from > 0 && !m.resumable((int64_t) from)) {
        const size_t shared = from;
        const int64_t at = m.restore(ids.data(), (int64_t) shared, err);
        from = at > 0 ? (size_t) at : 0;
        if (at > 0)
            std::fprintf(stderr, "maya hy4 serve: restore point %zu of %zu shared tokens\n", from, shared);
        else if (!err.empty()) {
            std::fprintf(stderr, "maya hy4 serve: restore point: %s - read from 0\n", err.c_str());
            err.clear();
        }
    }
    return from;
}

// Boundary checkpoints are packed on the prefill thread (it has the live rows)
// but written to disk on a per-slot worker.  The parent checkpoint's rid is
// returned by wait(), so a slot's blocks form a chain without blocking prefill
// on the file/index write of the previous block.
class BoundaryWriter {
public:
    struct Job {
        std::string root;
        hy4::kv_codec::Hy4Expect ex;
        std::vector<int32_t> tokens;
        std::vector<std::pair<int64_t, uint64_t>> pics;
        hy4::kv_store::Blobs blobs;
        std::string parent_rid;
        size_t block = 0;
    };

    BoundaryWriter() : th_([this] { run(); }) {}
    ~BoundaryWriter() { stop(); }
    BoundaryWriter(const BoundaryWriter&) = delete;
    BoundaryWriter& operator=(const BoundaryWriter&) = delete;

    bool busy() {
        std::lock_guard<std::mutex> lk(mu_);
        return busy_;
    }

    bool submit(Job job) {
        std::lock_guard<std::mutex> lk(mu_);
        if (busy_ || stop_) return false;
        job_ = std::move(job);
        busy_ = true;
        have_ = false;
        ok_ = false;
        rid_.clear();
        err_.clear();
        cv_.notify_all();
        return true;
    }

    bool wait(std::string& rid, std::string& err, bool& had) {
        std::unique_lock<std::mutex> lk(mu_);
        cv_.wait(lk, [this] { return !busy_; });
        rid = rid_;
        err = err_;
        had = have_;
        if (!have_) return true;   // no job yet: nothing to wait for
        have_ = false;             // consume: the next wait sees the next job
        return ok_;
    }

    size_t last_len() {
        std::lock_guard<std::mutex> lk(mu_);
        return len_;
    }

private:
    void stop() {
        {
            std::lock_guard<std::mutex> lk(mu_);
            stop_ = true;
        }
        cv_.notify_all();
        if (th_.joinable()) th_.join();
    }

    void run() {
        for (;;) {
            Job job;
            {
                std::unique_lock<std::mutex> lk(mu_);
                cv_.wait(lk, [this] { return stop_ || busy_; });
                if (stop_ && !busy_) return;
                job = std::move(job_);
            }
            bool ok = false;
            bool stop_now = false;
            std::string rid, err;
            try {
                // Reopen when the root changes or index.db was unlinked/recreated
                // under us (identity is (dev,ino)); otherwise the long-lived handle
                // would keep writing into the orphaned inode after an external clear.
                const std::uint64_t want_id = hy4::kv_store::index_db_identity(job.root);
                if (!db_ || db_root_ != job.root || !want_id || db_identity_ != want_id) {
                    auto nd = std::make_unique<hy4::kv_index::Db>();
                    std::string ierr;
                    if (!nd->open(job.root, ierr)) {
                        err = "kv store index: " + ierr;
                    } else {
                        db_ = std::move(nd);
                        db_root_ = job.root;
                        db_identity_ = hy4::kv_store::index_db_identity(job.root);
                    }
                }
                if (err.empty()) {
                    hy4::kv_index::Db& index = *db_;
                    const size_t seg = hy4::kv_store::segment_tokens_from_env();
                    if (job.parent_rid.empty()) {
                        if (job.block != 0) {
                            err = "incremental save has no parent";
                        } else {
                            ok = hy4::kv_store::save(job.root, job.ex, job.tokens, job.pics, job.blobs,
                                                     index, "segments", "aux",
                                                     hy4::kv_store::write_threads_from_env(), err, &rid,
                                                     seg, hy4::kv_store::cap_bytes_from_env(), nullptr);
                        }
                    } else {
                        ok = hy4::kv_store::save_append(job.root, job.ex, job.tokens, job.pics,
                                                        job.blobs, job.parent_rid, index, "segments",
                                                        "aux", hy4::kv_store::write_threads_from_env(),
                                                        err, &rid, seg,
                                                        hy4::kv_store::cap_bytes_from_env(), nullptr);
                    }
                }
            } catch (const std::exception& e) {
                err = e.what();
            } catch (...) {
                err = "unknown failure";
            }
            {
                std::lock_guard<std::mutex> lk(mu_);
                busy_ = false;
                have_ = true;
                ok_ = ok;
                len_ = job.tokens.size();
                rid_ = std::move(rid);
                err_ = std::move(err);
                stop_now = stop_;
            }
            cv_.notify_all();
            if (stop_now) return;
        }
    }

    std::mutex mu_;
    std::condition_variable cv_;
    bool busy_ = false, stop_ = false, ok_ = false, have_ = false;
    std::string rid_, err_;
    size_t len_ = 0;
    Job job_;
    std::unique_ptr<hy4::kv_index::Db> db_;   // one connection per slot writer
    std::string db_root_;
    std::uint64_t db_identity_ = 0;           // index.db (dev,ino) at open; 0 = not open
    std::thread th_;   // declared last: run() must see constructed mutex/cv
};

// Wait for this slot's previous boundary write; on success hand its rid back as
// the next parent.  A failed write clears the parent so the caller falls back
// to a full save instead of chaining onto a checkpoint that is not there.
static bool kv_store_writer_wait(BoundaryWriter* w, std::string& parent_rid, size_t expect = 0) {
    if (!w) return true;
    std::string rid, err;
    bool had = false;
    if (w->wait(rid, err, had)) {
        if (!had) return true;   // nothing pending: keep the caller's parent
        if (expect && w->last_len() != expect) {
            std::fprintf(stderr, "maya hy4 kv store: stale boundary result %zu (wanted %zu); full save\n",
                         w->last_len(), expect);
            parent_rid.clear();
            return false;
        }
        if (!rid.empty()) parent_rid = std::move(rid);
        return true;
    }
    std::fprintf(stderr, "maya hy4 kv store: background boundary save failed: %s\n", err.c_str());
    parent_rid.clear();
    return false;
}


// A RAM weak point at the prompt boundary (latent-only: no row copy).
static bool kv_store_boundary_save(hy4::Model& m, const std::string& pack,
                                   const std::vector<int>& state,
                                   const std::vector<Held>& held, size_t n, size_t parent_len,
                                   BoundaryWriter* writer, std::string& parent_rid,
                                   std::string* rid_out) {
    if (rid_out) rid_out->clear();
    if (!hy4::Model::kv_store_enabled() || n == 0 || n > state.size()) return false;
    const size_t seg = hy4::kv_store::segment_tokens_from_env();
    if (seg == 0 || n % seg != 0) return false;
    try {
        std::vector<int32_t> aligned(state.begin(), state.begin() + (long) n);
        std::vector<std::pair<int64_t, uint64_t>> pics;
        for (const Held& h : held)
            if (h.start >= 0 && (size_t) h.start < n) pics.push_back({h.start, h.hash});
        const hy4::kv_codec::Hy4Expect ex = m.kv_store_expect();
        const size_t block = n / seg - 1;
        const size_t expected_parent = block * seg;
        std::string serr, rid;

        if (writer) {
            // Pack the one new block on this thread, then let the slot's worker
            // write it while the next prefill chunk runs.
            hy4::kv_store::Blobs blobs;
            if (!m.kv_store_prepare_block(aligned, pics, ex, block, blobs, serr)) {
                std::fprintf(stderr, "maya hy4 kv store: boundary pack at %zu failed: %s\n",
                             n, serr.c_str());
                return false;
            }
            kv_store_writer_wait(writer, parent_rid, parent_len);
            if (block == 0) parent_rid.clear();
            if (parent_len != expected_parent || (block > 0 && parent_rid.empty())) {
                // A gap in the chain (decode crossed a boundary, a restored
                // prefix, or the previous write failed): a full gather is safe.
                bool ok = m.kv_store_save(kv_store_root(pack), aligned, pics, ex, serr, &rid);
                if (!ok) {
                    std::fprintf(stderr, "maya hy4 kv store: boundary save at %zu not written: %s\n",
                                 n, serr.c_str());
                    return false;
                }
                parent_rid = rid;
                if (rid_out) *rid_out = rid;
                return true;
            }
            BoundaryWriter::Job job;
            job.root = kv_store_root(pack);
            job.ex = ex;
            job.tokens = aligned;
            job.pics = pics;
            job.blobs = std::move(blobs);
            job.parent_rid = parent_rid;
            job.block = block;
            if (!writer->submit(std::move(job))) {
                std::fprintf(stderr, "maya hy4 kv store: boundary writer busy at %zu\n", n);
                return false;
            }
            // The new rid is known only when the worker finishes; the caller
            // keeps the parent until the next boundary's wait().
            if (rid_out) *rid_out = parent_rid;
            return true;
        }

        bool ok = false;
        if (parent_len != expected_parent) {
            ok = m.kv_store_save(kv_store_root(pack), aligned, pics, ex, serr, &rid);
        } else if (block == 0) {
            // The first block is a normal one-block checkpoint.
            ok = m.kv_store_save_block(kv_store_root(pack), aligned, pics, ex, "", block, serr, &rid);
        } else if (!parent_rid.empty()) {
            // Reuse the parent's old-block shards; gather only this 16K block.
            ok = m.kv_store_save_block(kv_store_root(pack), aligned, pics, ex, parent_rid, block,
                                       serr, &rid);
            if (!ok) {
                std::fprintf(stderr, "maya hy4 kv store: incremental save at %zu failed (%s); full save\n",
                             n, serr.c_str());
                ok = m.kv_store_save(kv_store_root(pack), aligned, pics, ex, serr, &rid);
            }
        } else {
            // A restored prefix has no rid in hand; fall back to the full gather.
            ok = m.kv_store_save(kv_store_root(pack), aligned, pics, ex, serr, &rid);
        }
        if (ok) {
            parent_rid = rid;
            if (rid_out) *rid_out = rid;
            return true;
        }
        std::fprintf(stderr, "maya hy4 kv store: boundary save at %zu not written: %s\n", n, serr.c_str());
    } catch (const std::exception& e) {
        std::fprintf(stderr, "maya hy4 kv store: boundary save at %zu: %s\n", n, e.what());
    } catch (...) {
        std::fprintf(stderr, "maya hy4 kv store: boundary save at %zu: unknown failure\n", n);
    }
    return false;
}

static void kv_store_prompt_boundary(hy4::Model& m, const std::string& pack,
                                     const std::vector<int>& state,
                                     const std::vector<Held>& held, size_t& already,
                                     BoundaryWriter* writer, std::string& parent_rid) {
    if (!hy4::Model::kv_store_enabled() || state.empty()) return;
    std::vector<int32_t> t(state.begin(), state.end());
    std::vector<std::pair<int64_t, uint64_t>> p;
    for (const Held& h : held)
        if (h.start >= 0 && (size_t) h.start < t.size()) p.push_back({h.start, h.hash});
    m.weak_capture(t, p, false);
    // The design's "prompt boundary" full checkpoint: the largest 16K-aligned prefix of the prompt.  Without
    // this, the store only has the finish tail (prompt+answer), which is longer than a repeat of the same
    // prompt and can never be picked (pick_catalog requires a strict, shorter prefix).  A repeat then hits
    // this boundary instead of re-prefilling the whole prompt.
    const size_t seg = hy4::kv_store::segment_tokens_from_env();
    size_t n = t.size() - t.size() % seg;
    // pick_catalog/weak_admit require a strictly shorter prefix.  For a prompt that is itself 16K-aligned,
    // step back one segment so a repeat can still hit (re-reads 16K, far better than 0).
    if (n == t.size() && n >= seg) n -= seg;
    if (n < seg) return;
    std::vector<int32_t> aligned(t.begin(), t.begin() + (long) n);
    std::vector<std::pair<int64_t, uint64_t>> aligned_pics;
    for (const auto& x : p)
        if ((size_t) x.first < n) aligned_pics.push_back(x);
    // The caller may already have saved this boundary during prefill; the ckpt is content-addressed, so only
    // skip the redundant write, not the weak point.
    if (n > already) {
        std::string rid;
        if (kv_store_boundary_save(m, pack, state, held, n, already, writer, parent_rid, &rid))
            already = n;
    }
    m.weak_capture(aligned, aligned_pics, false);
}

// At the request's end: a finish-tail weak point and the largest 16K-aligned prefix
// written to the store (store::save rejects a non-aligned tail, and a conversation
// shorter than one segment never reaches this call).  `failed` skips a broken answer.
static void kv_store_finish(hy4::Model& m, const std::string& pack,
                            const std::vector<int>& state, const std::vector<Held>& held,
                            bool failed, size_t last_saved, BoundaryWriter* writer,
                            std::string& parent_rid) {
    if (!hy4::Model::kv_store_enabled() || state.empty()) return;
    // Flush the last prefill boundary first: its rid is this finish save's parent.
    const bool boundary_ok = kv_store_writer_wait(writer, parent_rid, last_saved);
    std::vector<int32_t> all(state.begin(), state.end());
    std::vector<std::pair<int64_t, uint64_t>> pics;
    for (const Held& h : held)
        if (h.start >= 0 && (size_t) h.start < all.size()) pics.push_back({h.start, h.hash});
    if (!failed) m.weak_capture(all, pics, true);
    const size_t seg = hy4::kv_store::segment_tokens_from_env();
    const size_t n = all.size() - all.size() % seg;
    if (failed || n == 0 || n < seg) return;
    std::vector<int32_t> aligned(all.begin(), all.begin() + (long) n);
    std::vector<std::pair<int64_t, uint64_t>> aligned_pics;
    for (const auto& p : pics)
        if ((size_t) p.first < n) aligned_pics.push_back(p);
    auto full_save = [&]() -> bool {
        std::string serr, rid;
        const hy4::kv_codec::Hy4Expect ex = m.kv_store_expect();
        bool ok = m.kv_store_save(kv_store_root(pack), aligned, aligned_pics, ex, serr, &rid);
        if (ok) parent_rid = rid;
        else std::fprintf(stderr, "maya hy4 kv store: finish save not written: %s\n", serr.c_str());
        return ok;
    };
    if (!boundary_ok) {
        // The last submitted boundary failed after last_saved had been advanced;
        // write this aligned prefix fully instead of trusting the optimistic value.
        if (full_save()) m.weak_capture(aligned, aligned_pics, false);
        return;
    }
    // The prefill boundary already wrote this exact prefix; only the weak finish
    // tail remains.  This is the common case for a prompt that ended on a block.
    if (n <= last_saved) return;
    bool saved = false;
    // A long answer can cross several 16K boundaries.  Write each missing
    // boundary as an append instead of re-gathering the whole conversation at
    // finish; the parent chain is continuous when last_saved is block aligned.
    if (last_saved % seg == 0) {
        size_t last_ok = last_saved;
        for (size_t b = last_saved + seg; b <= n; b += seg) {
            std::string rid;
            if (kv_store_boundary_save(m, pack, state, held, b, b - seg, writer, parent_rid, &rid)) {
                last_ok = b;
                continue;
            }
            // A missing/ failed boundary must not abandon the later ones.  The
            // next boundary_save sees an empty parent_rid and self-heals with a
            // full save at that boundary (helper's gap path), so only the final
            // boundary decides whether a full gather is still needed.
            std::fprintf(stderr, "maya hy4 kv store: finish boundary %zu not written - continuing\n", b);
            // Discard any pending job without adopting its rid: adopting the
            // previous boundary's rid here would pair a b-seg parent with the
            // next append's expected parent length b.
            if (writer) {
                std::string dropped, derr;
                bool had = false;
                (void) writer->wait(dropped, derr, had);
            }
            parent_rid.clear();
        }
        if (writer && last_ok == n) {
            std::string r, e;
            bool had = false;
            if (writer->wait(r, e, had)) {
                if (had) parent_rid = r;
            } else {
                std::fprintf(stderr, "maya hy4 kv store: finish save failed: %s\n", e.c_str());
                parent_rid.clear();
            }
        }
        saved = (last_ok == n) && !parent_rid.empty();
    }
    if (!saved) {
        // A restored non-aligned prefix, a failed block write, or a gap: the
        // full gather is the safe fallback (still before DONE).
        kv_store_writer_wait(writer, parent_rid, 0);
        saved = full_save();
    }
    if (saved) m.weak_capture(aligned, aligned_pics, false);   // segment boundary
}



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
        std::string cvec_tag;                          // "" for stock/off; control-vector tag for on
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
    std::string id;   // (the model's slot identity, once)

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
        std::vector<uint8_t> b;
        auto put = [&](uint64_t v) { b.insert(b.end(), (uint8_t*) &v, (uint8_t*) &v + 8); };
        put(kMeta);
        put(id.size());
        b.insert(b.end(), id.begin(), id.end());
        put(s.bytes);
        put(s.tokens.size());
        b.insert(b.end(), (const uint8_t*) s.tokens.data(), (const uint8_t*) (s.tokens.data() + s.tokens.size()));
        put((uint64_t) s.keep);
        put(s.pics.size());
        for (const Held& h : s.pics) {
            put((uint64_t) h.start);
            put(h.hash);
        }
        // versioned optional tail: tag length + tag bytes, then the magic.  Readers accept old files (magic directly).
        // Keep the old layout when the tag is empty so a binary rollback still accepts stock/off slot files.
        if (!s.cvec_tag.empty()) {
            put(s.cvec_tag.size());
            b.insert(b.end(), s.cvec_tag.begin(), s.cvec_tag.end());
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
        if (!get(magic) || magic != kMeta || !get(idn) || off + idn > b.size() ||
            std::string((const char*) b.data() + off, (size_t) idn) != id)
            return false;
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
        s.cvec_tag.clear();
        if (off + 8 <= b.size()) {
            uint64_t maybe = 0;
            std::memcpy(&maybe, b.data() + off, 8);
            if (maybe == kMeta && off + 8 == b.size()) return true;   // old meta (no tag)
            uint64_t tn = 0;
            if (!get(tn) || tn > 4096 || off + tn + 8 > b.size()) return false;
            s.cvec_tag.assign((const char*) b.data() + off, (size_t) tn);
            off += (size_t) tn;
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
        id = m.slot_identity();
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
    void put(const std::vector<int>& state, const std::vector<Held>& held, bool& dirty, const char* why = "",
             const std::string& cvec_tag = "") {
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
        for (size_t i = list.size(); i-- > 0;)   // (the older states this one continues: superseded within the same tag)
            if (list[i].cvec_tag == cvec_tag && list[i].tokens.size() <= state.size() &&
                std::equal(list[i].tokens.begin(), list[i].tokens.end(), state.begin()))
                drop(i);
        Slot s;
        s.tokens = state;
        s.bytes = b;
        s.used = ++clock;
        s.keep = (int64_t) kp;
        s.cvec_tag = cvec_tag;
        s.data = buf;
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
    size_t take(const std::vector<int>& ids, const std::vector<Held>& want, size_t floor, std::vector<int>& state,
                std::vector<Held>& held, bool& dirty, bool& lost, const std::string& cvec_tag = "") {
        lost = false;
        if (!on || ids.size() < 2) return 0;
        const int64_t back = 511;   // (the window a forward reads before it: Model::resumable's)
        size_t best = list.size(), len = floor;
        for (size_t i = 0; i < list.size(); ++i) {
            const Slot& s = list[i];
            if (s.cvec_tag != cvec_tag) continue;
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
    void finish(const std::vector<int>& state, const std::vector<Held>& held, bool& dirty,
                const std::string& cvec_tag = "") {
        if (!on) return;
        put(state, held, dirty, " as the engine ended", cvec_tag);
        int n = 0;
        for (size_t i = list.size(); i-- > 0;)
            if (list[i].path.empty()) {
                if (write_file(list[i])) ++n;
                else drop(i);
            }
        note("wrote " + std::to_string(n) + " conversation(s) to " + dir);
    }
};

int serve(hy4::Model& m, const std::vector<int>& eos, int n_draft, float floor0, int n_more, float sure, int need,
          const std::string& pack) {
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
    if (m.cvec_loaded()) {
        std::printf("INFO cvec=1\n");
        std::printf("INFO cvec_default=%d\n", m.cvec_default() ? 1 : 0);
        std::printf("INFO ablate=1\n");
        std::printf("INFO ablate_default=%d\n", m.cvec_default() ? 1 : 0);
    }
    if (m.lora_loaded()) {
        std::printf("INFO lora=1\n");
        std::printf("INFO lora_default=%d\n", m.lora_default() ? 1 : 0);
    }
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
    std::vector<int> state;   // the tokens in the caches, positions 0 ..
    bool dirty = false;       // (the caches' conversation changed since it was taken back or set aside: Slots::put)
    std::vector<Held> held;   // the pictures in the caches (their first image token's position, their pixels' hash)
    struct Unpin {   // (a pinned buffer unpinned before its vector frees it)
        void* p;
        bool on;
        ~Unpin() {
            if (on) hy4::Model::unpin(p);
        }
    };
    std::vector<float> lg((size_t) m.vocab());
    Unpin lg_unpin{lg.data(), hy4::Model::pin(lg.data(), lg.size() * sizeof(float))};
    unsigned long long counter = 0;
    std::string line, err;
    auto done_cancel = [&](size_t n_ids) {
        std::printf("DONE 0 %zu 0.0 0.0 cancel 0 0 0 0 0\n", n_ids);
        std::fflush(stdout);
    };
    while (in.next(line)) {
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
        Req r;
        std::string perr;
        if (!parse_gen(line, r, &perr) || (line.rfind("GENI ", 0) == 0 && r.file.empty())) {
            if (!perr.empty()) std::printf("ERR %s\n", perr.c_str());
            else std::printf("ERR expected: GEN <max_new> [keys] <id,id,...> (GENI: the pictures' file before the ids)\n");
            done_cancel(r.ids.size());
            continue;
        }
        std::vector<Pic> pics;
        if (!r.file.empty() && !read_pics(r.file, pics, err)) {
            std::printf("ERR %s\n", err.c_str());
            done_cancel(r.ids.size());
            continue;
        }
        if ((long long) r.ids.size() + std::max(0LL, r.max_new) > m.max_ctx()) {
            std::printf("ERR the prompt (%zu tokens) and max_new %lld are more than the context %lld\n", r.ids.size(),
                        r.max_new, (long long) m.max_ctx());
            done_cancel(r.ids.size());
            continue;
        }
        const double t0 = now() * 1e3;
        const char* ce1 = std::getenv("HY4_INJECT");
        const char* ce2 = std::getenv("HY4_DUMP");
        const bool cvec_ref_mode = (ce1 && *ce1) || (ce2 && *ce2);
        const bool cvec_on = m.cvec_loaded() && !cvec_ref_mode &&
                             (r.cvec < 0 ? m.cvec_default() != 0 : r.cvec != 0);
        const bool lora_on = m.lora_loaded() && !cvec_ref_mode &&
                             (r.lora < 0 ? m.lora_default() != 0 : r.lora != 0);
        const std::string want_cvec_tag = m.ctrl_tag(cvec_on, lora_on);
        const std::string old_cvec_tag = m.slot_cvec_tag(0);
        if (old_cvec_tag != want_cvec_tag) {   // (hard P1: detect/clear BEFORE any cache query)
            if (!state.empty() && slots.on) {
                try { slots.put(state, held, dirty, " before a control-vector switch", old_cvec_tag); }
                catch (const std::exception& e) { std::fprintf(stderr, "hy4: slots.put: %s\n", e.what()); }
                catch (...) { std::fprintf(stderr, "hy4: slots.put: unknown failure\n"); }
            }
            state.clear(); held.clear(); dirty = false;
        }
        m.ctrl_begin_request(0, cvec_on, lora_on);
        // The state's shared start (the prompt's last token is always read again: its logits are
        // the first token's).  The raw live scan is needed for the SLOTS decision below;
        // admit_prefix then makes the single, unified choice (live -> store -> snap).
        const size_t live_from = hy4::admit::prefix_with_pics(
            r.ids.data(), r.ids.size(), state.data(), state.size(), pic_refs(pics), held_refs(held));
        // (MAYA_HY4_SLOT_KEEP: a prompt that does not continue the caches' conversation sets it aside - before a restore
        //  point changes the rings -, and the kept one it continues the furthest - further than the caches' own or the
        //  restore point - is taken back: only its new tokens are read)
        const bool slot_switch =
            slots.on && !(!state.empty() && live_from == state.size() && state.size() < r.ids.size());
        if (slot_switch && !state.empty()) {
            try {
                slots.put(state, held, dirty, "", want_cvec_tag);
            } catch (const std::exception& e) {
                std::fprintf(stderr, "hy4: slots.put: %s - keeping current state\n", e.what());
            } catch (...) {
                std::fprintf(stderr, "hy4: slots.put: unknown failure - keeping current state\n");
            }
        }
        std::string admitted_rid;
        size_t from = 0, restored_from = 0;
        m.set_swa_replay(-1, -1);   // (B3b) drop any previous request's replay window
        try {
            from = admit_prefix(m, r.ids, pics, state, held, pack, err, &admitted_rid, &restored_from);
        } catch (const std::exception& e) {
            std::fprintf(stderr, "hy4: admit_prefix: %s - read from 0\n", e.what());
            admitted_rid.clear();
            restored_from = 0;
            from = 0;
        } catch (...) {
            std::fprintf(stderr, "hy4: admit_prefix: unknown failure - read from 0\n");
            admitted_rid.clear();
            restored_from = 0;
            from = 0;
        }
        const size_t admitted_from = from;
        if (slot_switch) {
            try {
                std::vector<Held> want;
                for (const Pic& x : pics) want.push_back({x.start, x.hash});
                bool lost = false;
                const size_t back = slots.take(r.ids, want, from, state, held, dirty, lost, want_cvec_tag);
                if (back > 0) from = back;
                else if (lost) from = 0;
            } catch (const std::exception& e) {
                std::fprintf(stderr, "hy4: slots.take: %s - keeping admitted prefix\n", e.what());
                from = admitted_from;
            } catch (...) {
                std::fprintf(stderr, "hy4: slots.take: unknown failure - keeping admitted prefix\n");
                from = admitted_from;
            }
            if (from != admitted_from) { admitted_rid.clear(); restored_from = 0; }
        }
        // (B3b mode B) A tail-less disk restore leaves the SWA rings empty.  Re-prefill
        // the last REPLAY tokens: indexed layers keep the disk originals (replay gate),
        // SWA layers write fresh windows.  `swa_hi` (= N) is the save floor so prefill
        // does not rewrite the just-restored last block into orphan shards.
        size_t swa_hi = 0;
        if (kv_swa_tail_none() && restored_from > 0) {
            swa_hi = restored_from;   // save floor: never rewrite the restored last block
            // (B3b opt-in) an in-RAM SWA snapshot for this exact (prefix hash, N)
            // supplies the SWA window directly -> skip the bounded re-prefill.
            if (m.swa_snap_hit(r.ids.data(), r.ids.size(), (int64_t) restored_from, pic_pairs(pics))) {
                from = restored_from;   // no replay: SWA rows are real, indexed KV from disk
                std::fprintf(stderr, "hy4: swa snap hit at %zu (skip re-prefill)\n", restored_from);
            } else {
                const size_t replay = (size_t) std::min<int64_t>(hy4::Model::swa_replay_tokens(), (int64_t) restored_from);
                from = restored_from - replay;
                m.set_swa_replay((int64_t) from, (int64_t) swa_hi);
                std::fprintf(stderr, "hy4: swa re-prefill %zu..%zu (checkpoint %zu)\n", from, swa_hi, restored_from);
            }
        }
        // (B3b) With a live/snap prefix `state` already holds ids[0..from); with a
        // store or weak hit it does not (an empty conversation, or another slot's),
        // so fill it from the request instead of resizing to zeros.  Both forms give
        // the same bytes as the original resize on the default path.
        state.assign(r.ids.begin(), r.ids.begin() + (long) from);
        held.clear();
        {
            std::vector<hy4::Model::Image> rows;
            const int itok = m.vision() ? m.vision()->image_token : -1;
            const bool any = !pics.empty() || (itok >= 0 && std::find(r.ids.begin(), r.ids.end(), itok) != r.ids.end());
            if (any && !picture_rows(m, pics, r.ids, from, rows, err)) {
                std::printf("ERR %s\n", err.c_str());
                done_cancel(r.ids.size());
                state.clear();   // (the caches' pictures are no longer known)
                continue;
            }
            for (const Pic& x : pics) held.push_back({x.start, x.hash});
            m.set_images(std::move(rows));
        }
        bool ok = true, cancel = false;
        size_t last_saved = swa_hi ? swa_hi : from;   // (B3b) a re-prefill's restored boundary is already on disk

        std::string last_rid = std::move(admitted_rid);   // restored ckpt is the first append parent
        std::unique_ptr<BoundaryWriter> kv_writer;   // writes each 16K block after prefill packs it
        if (hy4::Model::kv_store_enabled()) kv_writer = std::make_unique<BoundaryWriter>();
        const int C = std::max(1, m.chunk());
        const size_t kv_seg = hy4::kv_store::segment_tokens_from_env();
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
        if (pp_body && in.stop.load()) cancel = true;
        for (size_t a = from; !cancel && a < r.ids.size();) {
            size_t lim = (a < body ? body : r.ids.size()) - a;
            // (B3b) keep the re-prefill chunk inside [N-REPLAY, N); also disable
            // pipelining there so pp_body cannot swallow across replay_hi.
            if (swa_hi && a < swa_hi) lim = std::min(lim, swa_hi - a);
            const int T = (pp_body && a == from && !swa_hi) ? (int) (body - from)
                                                           : (int) std::min<size_t>((size_t) C, lim);
            const bool last = a + (size_t) T == r.ids.size();
            if (!m.forward(r.ids.data() + a, T, (int64_t) a, last ? 1 : 0, last ? lg.data() : nullptr, err)) {
                ok = false;
                break;
            }
            state.insert(state.end(), r.ids.begin() + (long) a, r.ids.begin() + (long) a + T);
            a += (size_t) T;
            if (hy4::Model::kv_store_enabled() && kv_seg && a >= kv_seg) {
                const size_t bmax = (a / kv_seg) * kv_seg;
                if (bmax > last_saved) {
                    for (size_t b = (last_saved / kv_seg + 1) * kv_seg; b <= bmax; b += kv_seg) {
                        std::string rid;
                        if (!kv_store_boundary_save(m, pack, state, held, b, last_saved, kv_writer.get(), last_rid, &rid)) break;
                        last_saved = b;
                        last_rid = std::move(rid);
                    }
                }
            }
            const double ms = now() * 1e3 - t0;
            std::printf("PP %zu %zu %.1f %.1f %zu\n", a, r.ids.size(), ms, ms > 0 ? 1000.0 * (double) (a - from) / ms : 0.0,
                        from);
            std::fflush(stdout);
            if (in.stop.load() && !last) {
                cancel = true;
                break;
            }
        }
        dirty = true;   // (the caches' conversation is a new one now)
        if (ok && !cancel) {
            try { kv_store_prompt_boundary(m, pack, state, held, last_saved, kv_writer.get(), last_rid); }   // (B3b: RAM weak + prompt-boundary disk ckpt)
            catch (const std::exception& e) { std::fprintf(stderr, "hy4: kv_store_prompt_boundary: %s\n", e.what()); }
            catch (...) { std::fprintf(stderr, "hy4: kv_store_prompt_boundary: unknown failure\n"); }
        }
        const double t1 = now() * 1e3;
        if (!ok) {
            std::printf("ERR %s\n", err.c_str());
            done_cancel(r.ids.size());
            state.clear();
            held.clear();
            m.set_images({});
            continue;
        }
        if (cancel) {
            std::printf("DONE 0 %zu %.1f 0.0 cancel 0 0 %zu 0 0\n", r.ids.size(), t1 - t0, from);
            std::fflush(stdout);
            m.set_images({});
            continue;
        }
        ++counter;
        std::mt19937_64 rng(r.seed != 0 ? r.seed : 0x9E3779B97F4A7C15ull * counter);
        long long produced = 0;
        const char* finish = "length";
        bool in_think = r.think_budget > 0 && r.think_end >= 0;
        int tok = mm3::sample::draw(row_dist(lg.data(), m.vocab(), r, state, m.row_top(0)), rng);
        long long d_off = 0, d_acc = 0;
        // the decode's own counts (the model's totals less what they were once the prompt was read): the routed
        // experts run, those of them on the CPU lane, the host's n-gram gathers
        const long long ex0 = (long long) m.stats().experts, cpu0 = (long long) m.stats().cpu_experts;
        const double eg0 = m.stats().engram_ms;
        Extra extra;      // (when a step tries a draft more than the usual ones)
        extra.n_more = n_more;
        extra.need = need;
        auto stat_line = [&]() {
            const double ms = now() * 1e3 - t1;
            const long long d_ex = (long long) m.stats().experts - ex0;
            // (monitor) a global stats counter can be rewound between requests
            // (SplitPipe fence merge / warmup `x.st = keep` rollback), making the
            // current value < the request's baseline.  A negative delta is never a
            // real count - clamp to 0 so the web page never shows negative cpu/engram.
            const long long d_cpu = std::max<long long>(0, (long long) m.stats().cpu_experts - cpu0);
            const double d_eg = std::max<double>(0.0, m.stats().engram_ms - eg0);
            std::printf("STAT tok_s=%.2f ms_tok=%.2f vram_hit=%.4f cpu=%.3f", ms > 0 ? 1000.0 * (double) produced / ms : 0.0,
                        produced > 0 ? ms / (double) produced : 0.0,
                        d_ex > 0 ? 1.0 - (double) d_cpu / (double) d_ex : 1.0,
                        produced > 0 ? (double) d_cpu / (double) produced : 0.0);
            if (d_off > 0) std::printf(" drafts=%.3f draft_acc=%lld draft_off=%lld", (double) d_acc / (double) d_off, d_acc,
                                       d_off);
            // (HY4_HIT_BREAKDOWN opt-in) four fetch hit classes as shares of all routed picks.  Empty when off ->
            // the STAT line stays byte-identical.  Cumulative since load (a stable distribution, no per-request diff).
            const std::vector<unsigned long long> hb = m.fetch_hits();
            if (!hb.empty() && hb[0] > 0) {
                const double hn = (double) hb[0];
                std::printf(" hit_real=%.4f hit_swap=%.4f hit_mem=%.4f mem_cpu=%.4f",
                            (double) hb[1] / hn, (double) hb[2] / hn, (double) hb[3] / hn, (double) hb[4] / hn);
            }
            const std::vector<unsigned long long> sp = m.splitpipe_prof();
            if (sp.size() == 7 && sp[6] > 0) {
                const double nr = (double) sp[6];
                std::printf(" sp_pro=%.3f sp_s0=%.3f sp_s1=%.3f sp_wait=%.3f sp_round=%.3f sp_rounds=%llu",
                            sp[0] / nr / 1000, sp[1] / nr / 1000, sp[2] / nr / 1000, sp[3] / nr / 1000,
                            sp[5] / nr / 1000, (unsigned long long) sp[6]);
            }
            std::printf(" engram_ms=%.3f\n", produced > 0 ? d_eg / (double) produced : 0.0);
        };
        const bool spec = m.has_draft() && n_draft > 0 && (r.spec < 0 || r.spec != 0);
        const float floor = r.conf >= 0.0f ? r.conf : floor0;
        std::vector<int> drafts;
        Weights wts;   // (plain sampling's rows)
        std::vector<float> confs;
        std::vector<float> lgw(spec ? (size_t) (n_draft + n_more + 1) * m.vocab() : 0);
        Unpin lgw_unpin{lgw.data(), hy4::Model::pin(lgw.data(), lgw.size() * sizeof(float))};
        std::string fail;
        // one token out: false when the answer ends with it (an end token, max_new, the context)
        auto emit = [&](int t) -> bool {
            std::printf("T %d\n", t);
            ++produced;
            if (in_think && t == r.think_end) in_think = false;
            if (produced % 8 == 0) stat_line();
            std::fflush(stdout);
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
            // the drafts that can still be answer tokens (max_new, the context, the thinking budget)
            long long room = std::min<long long>(r.max_new - produced, m.max_ctx() - pos - 2);
            if (in_think) room = std::min<long long>(room, r.think_budget - produced);
            if (in_think && in.wrap.load()) room = 0;
            int k = 0;
            if (spec && room > 0) {
                if (!m.draft(tok, pos, (int) std::min<long long>(room, n_draft + extra.now()), floor,
                             drafts, confs, err, n_draft, sure)) {
                    fail = err;
                    break;
                }
                while (k < (int) drafts.size() && confs[(size_t) k] >= floor) ++k;
            }
            if (k == 0) {
                extra.seen(0, 0, n_draft);
                if (!m.forward(&tok, 1, pos, 1, lg.data(), err)) {
                    fail = err;
                    break;
                }
                state.push_back(tok);
                if (plain_sampling(r)) {
                    wts.of(lg.data(), m.vocab(), r.temperature, m.row_top(0));
                    tok = wts.draw(std::uniform_real_distribution<double>(0.0, 1.0)(rng));
                } else {
                    tok = mm3::sample::draw(row_dist(lg.data(), m.vocab(), r, state, m.row_top(0)), rng);
                }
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
                if (in.stop.load()) {
                    finish = "cancel";
                    more = false;
                    break;
                }
                if (in_think && x == r.think_end) in_think = false;
                more = emit(x);
                state.push_back(x);
            }
            extra.seen(k, (int) (d_acc - acc0), n_draft);
            if (!more) break;
            tok = next;
        }
        m.set_images({});
        if (!fail.empty()) {
            std::printf("ERR %s\n", fail.c_str());
            std::fprintf(stderr, "hy4: %s\n", fail.c_str());
            finish = "cancel";
            state.clear();
            held.clear();
        }
        if (spec && d_off > 0) std::fprintf(stderr, "maya hy4 serve: %s kept %lld of %lld drafts\n", m.has_dfly2() ? "DFly2" : "MTP", d_acc, d_off);
        stat_line();
        const double t2 = now() * 1e3;
        // (its last two: the routed experts the answer ran in VRAM, of all it ran - the web app's VRAM hit)
        const long long d_ex = (long long) m.stats().experts - ex0, d_cpu = (long long) m.stats().cpu_experts - cpu0;
        // (B3b: finish-tail weak point + the largest 16K-aligned save; inert with the store off,
        //  and before DONE so a completed request is what gets persisted)
        try { kv_store_finish(m, pack, state, held, !fail.empty(), last_saved, kv_writer.get(), last_rid); }
        catch (const std::exception& e) { std::fprintf(stderr, "hy4: kv_store_finish: %s\n", e.what()); }
        catch (...) { std::fprintf(stderr, "hy4: kv_store_finish: unknown failure\n"); }
        std::printf("DONE %lld %zu %.1f %.1f %s %lld %lld %zu %lld %lld\n", produced, r.ids.size(), t1 - t0, t2 - t1,
                    finish, d_acc, d_off, from, std::max(0LL, d_ex - d_cpu), std::max(0LL, d_ex));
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
    }
    slots.finish(state, held, dirty, m.slot_cvec_tag(0));   // (QUIT: the kept conversations to the folder before the engine ends)
    return 0;
}

// --parallel N: the multi-conversation serve loop.  Same request machinery as serve() above - that function's locals
// are the fields of SlotRun here and every request line is tagged with rid - so the two are to be kept in step.  v1 is
// a synchronous token-level rotation: a slot's prefill chunk and its draft -> verify -> accept round run to their own
// logits pickup before another slot is bound, which is what the model's per-slot caches, DFly2 snap cursor and the
// shared (un-copied) scratch require.  No SLOTS / HY4_HOT swaps / PP / restore / streaming here: those are global.
int hy4_multi_serve(hy4::Model& m, const std::vector<int>& eos, int n_draft, float floor0, int n_more, float sure,
                    int need, const std::string& pack) {
    const int N = m.n_seq();
    const int V = m.vocab();
    // (F) prefill slicing: 0 keeps the legacy whole-prompt prefill; >0 yields the round every slice tokens so a
    //  long prompt cannot starve conversations that are already decoding.  Read once at startup, never in the loop.
    const int prefill_slice = [] {
        const char* e = std::getenv("MAYA_HY4_PREFILL_SLICE_TOK");
        const int v = e && *e ? std::atoi(e) : 0;
        return v > 0 ? v : 0;
    }();
    const bool slice_on = prefill_slice > 0;
    // HY4_HOT_MULTI (opt-in, off by default): let the multi-conversation loop settle each finished slot's routes and
    // rebalance experts at a round boundary (all streams drained), so the hot table learns across requests as it does
    // in single-conversation serve(). Expert placement is global (KV stays per-slot), so a swap never mixes sessions;
    // it can change the last-bit rounding of an in-flight answer, hence opt-in only.
    const bool hot_multi = [] {
        const char* e = std::getenv("HY4_HOT_MULTI");
        return e && *e && std::atoi(e) != 0;
    }();

    struct SlotRun {
        bool busy = false, begun = false, ended = false, cancel = false, ok = true;
        bool cvec_on = false;               // effective ctrl switch (cvec or lora) for this request
        bool lora_on = false;               // effective LoRA switch for this request
        Req r;
        std::vector<Pic> pics;
        std::vector<int> state;             // tokens in this slot's caches
        std::vector<Held> held;             // pictures in this slot's caches
        bool dirty = false;
        size_t from = 0, a = 0;             // the prompt's shared start, and the prefill cursor
        size_t kv_saved = 0;                // last 16K boundary written to the KV store
        size_t swa_hi = 0;                  // (B3b) replay window end N; prefill chunks below it align to it

        std::string kv_rid;                 // its checkpoint id (incremental parent)
        int phase = 0;                      // 0 prefill, 1 decode
        double t0 = 0, t1 = 0, t2 = 0;
        unsigned long long seq = 0;
        std::mt19937_64 rng;
        long long produced = 0;
        const char* finish = "length";
        bool in_think = false;
        int tok = -1;
        long long d_off = 0, d_acc = 0;
        long long ex0 = 0, cpu0 = 0;
        double eg0 = 0;
        Extra extra;
        std::vector<int> drafts;
        std::vector<float> confs;
        bool drafts_valid = false;          // SplitPipe: drafts are from the last sampled step (post-draft)
        std::vector<int> sp_win;            // SplitPipe: this step's window (deep-copied into the job)
        long spjob = -1;                    // SplitPipe: submitted stage0 job id
        int spk = 0, spwant = 1;            // SplitPipe: accepted drafts / logits rows
        int64_t sppos = 0;                  // SplitPipe: window start position
        bool sp_spec = false; float sp_floor = 0;
        Weights wts;
        std::vector<float> lg, lgw;         // per-slot pinned logits: taken before another slot is bound
        bool lg_pin = false, lgw_pin = false;
        bool alone = false;
        size_t body = 0;
        std::string err, fail;
    };
    // (the header is serve()'s, with READY declaring multi and pause; max_ctx is per conversation)
    for (const auto& l : m.info_lines()) std::printf("NOTE %s\n", l.c_str());
    const auto& st0 = m.stats();
    std::printf("INFO engine=hy4 engine_kind=hy4 model=Hy4-flash ctx=%lld vram_gb=%.2f dspark=0 mtp=%d experts=%d "
                "vram_slots=%d expert_slots=%d\n",
                (long long) m.max_ctx(), st0.vram_gb, m.has_mtp() && n_draft > 0 ? 1 : 0, st0.experts_all,
                st0.experts_vram, st0.experts_vram);
    for (const auto& l : m.vram_lines()) std::printf("%s\n", l.c_str());
    if (m.has_dfly2()) std::printf("INFO dfly2=%d draft=%d\n", n_draft > 0 ? 1 : 0, n_draft);
    if (!m.room_report().empty()) std::printf("INFO %s\n", m.room_report().c_str());
    if (const hy4::VisionGeo* vg = m.vision())
        std::printf("INFO vision=hy4 image_token=%d image_start=%d image_end=%d vision_patch=%d vision_merge=%d "
                    "vision_max_pixels=%d vision_min_pixels=%d vision_room=%s vision_room_mib=%zu\n", vg->image_token,
                    vg->image_start, vg->image_end, vg->patch, vg->merge, vg->max_pixels, vg->min_pixels,
                    m.vision_room(), m.vision_room_bytes() >> 20);
    else
        for (const auto& l : m.info_lines())
            if (l.rfind("NOTE vision off", 0) == 0) { std::printf("INFO vision=off\n"); break; }
    if (const int short_mib = m.late_check(true); short_mib > 0) std::printf("INFO reserve_short=%d\n", short_mib);
    if (m.cvec_loaded()) {
        std::printf("INFO cvec=1\n");
        std::printf("INFO cvec_default=%d\n", m.cvec_default() ? 1 : 0);
        std::printf("INFO ablate=1\n");
        std::printf("INFO ablate_default=%d\n", m.cvec_default() ? 1 : 0);
    }
    if (m.lora_loaded()) {
        std::printf("INFO lora=1\n");
        std::printf("INFO lora_default=%d\n", m.lora_default() ? 1 : 0);
    }
    std::printf("INFO parallel=%d: %d independent conversations, token-level rotation\n", N, N);
    if (hot_multi)
        std::printf("INFO HY4_HOT: expert placement swaps at round boundaries with --parallel (HY4_HOT_MULTI=1)\n");
    else
        std::printf("INFO HY4_HOT: expert placement stays as loaded with --parallel (no swaps between conversations)\n");
    std::printf("READY %lld stop pause multi=%d\n", (long long) m.max_ctx(), N);
    std::fflush(stdout);
    std::fprintf(stderr, "maya hy4 serve multi=%d: GEN <max_new> [rid=N keys] <ids>; GENI <max_new> [rid=N keys] <file> "
                         "<ids>; STOP <rid>, PAUSE <rid>, QUIT\n", N);
#if defined(SIGPIPE)
    std::signal(SIGPIPE, SIG_IGN);
#endif
    Lines& in = *new Lines;   // (as in serve(): its reader thread outlives a torn-down stack Lines)
    in.start();
    static const bool last_alone = [] {
        const char* e = std::getenv("HY4_LAST_ALONE");
        return !(e && *e && std::atoi(e) == 0);
    }();
    std::vector<SlotRun> S((size_t) N);
    // Per-slot background writers: a boundary is packed on the prefill thread
    // and written here, so the next chunk does not wait for the file/index.
    std::vector<std::unique_ptr<BoundaryWriter>> kw((size_t) N);
    if (hy4::Model::kv_store_enabled())
        for (int i = 0; i < N; ++i) kw[(size_t) i] = std::make_unique<BoundaryWriter>();
    for (SlotRun& R : S) {   // (pinned once, at their final address: a resize after pinning would move them)
        R.lg.assign((size_t) V, 0.0f);
        R.lg_pin = hy4::Model::pin(R.lg.data(), R.lg.size() * sizeof(float));
        if ((n_draft > 0 && m.has_draft()) || m.splitpipe_ok()) {   // SplitPipe stage1 writes logits into lgw
            R.lgw.assign((size_t) (std::max(n_draft, 1) + n_more + 1) * (size_t) V, 0.0f);
            R.lgw_pin = hy4::Model::pin(R.lgw.data(), R.lgw.size() * sizeof(float));
        }
    }
    struct Pending { Req r; std::vector<Pic> pics; };
    std::deque<Pending> waiting;
    unsigned long long counter = 0;
    int prefill_active[2] = {-1, -1}, prefill_rr[2] = {0, 0};   // per cvec group (F prefill slice)
    int active_grp = 0;                                          // alternating cvec group when both are busy
    auto cvec_eff_fn = [&](const Req& r) {
        const char* e1 = std::getenv("HY4_INJECT");
        const char* e2 = std::getenv("HY4_DUMP");
        const bool ref = (e1 && *e1) || (e2 && *e2);
        return m.cvec_loaded() && !ref && (r.cvec < 0 ? m.cvec_default() != 0 : r.cvec != 0);
    };
    auto lora_eff_fn = [&](const Req& r) {
        const char* e1 = std::getenv("HY4_INJECT");
        const char* e2 = std::getenv("HY4_DUMP");
        const bool ref = (e1 && *e1) || (e2 && *e2);
        return m.lora_loaded() && !ref && (r.lora < 0 ? m.lora_default() != 0 : r.lora != 0);
    };
    auto ctrl_effective = [&](const Req& r) { return cvec_eff_fn(r) || lora_eff_fn(r); };
    auto rid_of = [](const std::string& line) {
        std::istringstream is(line);
        for (std::string t; is >> t;)
            if (t.rfind("rid=", 0) == 0) {
                const int v = std::atoi(t.c_str() + 4);
                return v > 0 ? v : 0;
            }
        return 0;
    };
    auto err_line = [](int rid, const char* msg) {
        std::printf("ERR %d %s\n", rid, msg);
        std::fflush(stdout);
    };
    auto done_cancel = [](int rid, size_t n_ids) {
        std::printf("DONE %d 0 %zu 0.0 0.0 cancel 0 0 0 0 0\n", rid, n_ids);
        std::fflush(stdout);
    };
    auto reset_slot = [](SlotRun& R) {   // (keeps the pinned logits, drops the conversation)
        R.busy = R.begun = R.ended = R.cancel = R.ok = false;
        R.cvec_on = false;
        R.lora_on = false;
        R.r = Req();
        R.pics.clear(); R.state.clear(); R.held.clear(); R.drafts.clear(); R.confs.clear();
        R.drafts_valid = false; R.sp_win.clear(); R.spjob = -1; R.spk = 0; R.spwant = 1; R.sppos = 0;
        R.dirty = false; R.from = R.a = 0; R.kv_saved = 0; R.swa_hi = 0; R.kv_rid.clear(); R.phase = 0; R.t0 = R.t1 = R.t2 = 0;
        R.rng = std::mt19937_64(); R.produced = 0; R.finish = "length"; R.in_think = false; R.tok = -1;
        R.d_off = R.d_acc = 0; R.ex0 = R.cpu0 = 0; R.eg0 = 0; R.extra = Extra();
        R.err.clear(); R.fail.clear();
    };
    auto stat_line = [&](SlotRun& R) {   // (engine-wide STAT: no rid, as in serve())
        const double ms = now() * 1e3 - R.t1;
        const long long d_ex = (long long) m.stats().experts - R.ex0;
        // (monitor) clamp rewound global counters (SplitPipe fence merge / warmup
        // rollback): a negative delta is not a real count; keep cpu/engram >= 0
        // and vram_hit <= 1 on the web page.
        const long long d_cpu = std::max<long long>(0, (long long) m.stats().cpu_experts - R.cpu0);
        const double d_eg = std::max<double>(0.0, m.stats().engram_ms - R.eg0);
        std::printf("STAT tok_s=%.2f ms_tok=%.2f vram_hit=%.4f cpu=%.3f", ms > 0 ? 1000.0 * (double) R.produced / ms : 0.0,
                    R.produced > 0 ? ms / (double) R.produced : 0.0,
                    d_ex > 0 ? 1.0 - (double) d_cpu / (double) d_ex : 1.0,
                    R.produced > 0 ? (double) d_cpu / (double) R.produced : 0.0);
        if (R.d_off > 0)
            std::printf(" drafts=%.3f draft_acc=%lld draft_off=%lld", (double) R.d_acc / (double) R.d_off, R.d_acc,
                        R.d_off);
        const std::vector<unsigned long long> hb = m.fetch_hits();
        if (!hb.empty() && hb[0] > 0) {
            const double hn = (double) hb[0];
            std::printf(" hit_real=%.4f hit_swap=%.4f hit_mem=%.4f mem_cpu=%.4f",
                        (double) hb[1] / hn, (double) hb[2] / hn, (double) hb[3] / hn, (double) hb[4] / hn);
        }
        const std::vector<unsigned long long> sp = m.splitpipe_prof();
        if (sp.size() == 7 && sp[6] > 0) {
            const double nr = (double) sp[6];
            std::printf(" sp_pro=%.3f sp_s0=%.3f sp_s1=%.3f sp_wait=%.3f sp_round=%.3f sp_rounds=%llu",
                        sp[0] / nr / 1000, sp[1] / nr / 1000, sp[2] / nr / 1000, sp[3] / nr / 1000,
                        sp[5] / nr / 1000, (unsigned long long) sp[6]);
        }
        std::printf(" engram_ms=%.3f\n", R.produced > 0 ? d_eg / (double) R.produced : 0.0);
    };
    auto begin_request = [&](SlotRun& R, int slot) {   // (called with this slot bound)
        // cvec state change: clear this slot's memory-only cache state before any cache query.
        // R.state/R.held are empty at admit; the model clears weak/snaps/SWA/DFly2 state & updates tag.
        m.ctrl_begin_request(slot, R.cvec_on && cvec_eff_fn(R.r), R.lora_on);
        // (B3b) The same single arbiter as serve().  With the store off this is exactly
        // "from = 0": R.state / R.held are empty at a new request, no restore happens.
        if (kw[(size_t) slot]) kv_store_writer_wait(kw[(size_t) slot].get(), R.kv_rid);
        R.kv_rid.clear();
        m.set_swa_replay(-1, -1);   // (B3b) drop any previous request's replay window
        size_t restored_from = 0;
        R.from = admit_prefix(m, R.r.ids, R.pics, R.state, R.held, pack, R.err, &R.kv_rid, &restored_from);
        R.kv_saved = R.from;   // earlier boundaries are already in the store (or cannot be rebuilt from the rings)
        // (B3b mode B) tail-less disk restore: re-prefill the last REPLAY tokens with
        // indexed layers keeping disk originals.  Keep kv_saved = N (the restored
        // checkpoint) as the save floor; sp_stage_bind snapshots this slot's window.
        if (kv_swa_tail_none() && restored_from > 0) {
            R.kv_saved = restored_from;   // N: do not rewrite the just-restored block
            R.swa_hi = restored_from;     // (B3b) align re-prefill chunks to N
            // (B3b opt-in) slot is already bound here (begin_request contract), so an
            // SWA snapshot hit can put_rows into this slot's live layers directly.
            if (m.swa_snap_hit(R.r.ids.data(), R.r.ids.size(), (int64_t) restored_from, pic_pairs(R.pics))) {
                R.from = restored_from;   // no replay
                std::fprintf(stderr, "hy4: swa snap hit slot %d at %zu (skip re-prefill)\n", slot, restored_from);
            } else {
                const size_t replay = (size_t) std::min<int64_t>(hy4::Model::swa_replay_tokens(), (int64_t) restored_from);
                R.from = restored_from - replay;
                m.set_swa_replay((int64_t) R.from, (int64_t) restored_from);
                std::fprintf(stderr, "hy4: swa re-prefill slot %d %zu..%zu (checkpoint %zu)\n",
                             slot, R.from, restored_from, restored_from);
            }
        }
        // (B3b) A store / weak hit gives this fresh slot a shared prefix it has never
        // read in this request.  Seed both the token history and the prefill cursor so
        // step_prefill continues at R.from instead of re-reading (and re-writing) the
        // first R.from tokens.  With the store off R.from is 0: exactly the old start.
        if (R.from > 0) {
            R.state.assign(R.r.ids.begin(), R.r.ids.begin() + (long) R.from);
            R.a = R.from;
        }
        std::vector<hy4::Model::Image> rows;
        const int itok = m.vision() ? m.vision()->image_token : -1;
        const bool any = !R.pics.empty() ||
                         (itok >= 0 && std::find(R.r.ids.begin(), R.r.ids.end(), itok) != R.r.ids.end());
        if (any && !picture_rows(m, R.pics, R.r.ids, R.from, rows, R.err)) {
            R.fail = R.err;
            R.ended = true;
            return;
        }
        for (const Pic& x : R.pics) R.held.push_back({x.start, x.hash});
        m.set_images(std::move(rows));
        R.alone = R.r.ids.size() > 1 && last_alone;
        R.body = R.alone ? R.r.ids.size() - 1 : R.r.ids.size();
        R.dirty = true;
    };
    // one prefill slice a round (F): a chunk boundary is the pause point, and PP <rid> keeps the watchdog quiet
    auto step_prefill = [&](SlotRun& R, int slot) {
        if (m.sp_dead()) {   // (P2) a stalled/failed stage1 job still owns g1's scratch: do not run the serial path
            R.fail = "SplitPipe: worker failed or stalled (restart the engine)"; R.ended = true; return;
        }
        if (in.asked_stop(R.r.rid)) {
            R.finish = "cancel";
            R.ended = true;   // (a STOP that arrived while queued: do not read any of the prompt)
            return;
        }
        if (in.take_pause(R.r.rid)) {
            if (!slice_on) {
                R.finish = "cancel";   // (legacy: a PAUSE that arrived while queued cancels, as before)
                R.ended = true;
                return;
            }
            return;   // (F: a PAUSE yields this round; the slot keeps R.a / phase for the next one)
        }
        const int C = std::max(1, m.chunk());
        const size_t kv_seg = hy4::kv_store::segment_tokens_from_env();
        // (F) only multi + env>0 slices.  Every forward below is at most C tokens, so HY4_PP's one-shot full-body
        //  path (which cannot stop mid-way) is never taken.  The store prefix (R.from / R.a), the picture rows and
        //  the last-token-alone body are all per-slot and keep their existing semantics.
        const bool sliceable = slice_on && N > 1;
        size_t target = R.r.ids.size();
        if (sliceable) {
            target = std::min(target, R.a + (size_t) prefill_slice);
            if (target < R.r.ids.size() && R.r.ids.size() - target < 64)
                target = R.r.ids.size();   // (no tiny tail slice: keep the absorbed/token path untouched)
        }
        const bool sp_pf = [] {
            const char* v = std::getenv("HY4_SP_PREFILL");
            return v && *v && std::atoi(v) != 0;
        }() && m.sp_prefill_ok() && N >= 2;
        bool use_sp = sp_pf;
        if (use_sp && !m.sp_start(R.err)) use_sp = false;   // (fall back to the serial forward)
        auto wait_pending = [&]() -> bool {
            if (R.spjob < 0) return true;
            const long j = R.spjob; R.spjob = -1;
            if (!m.sp_wait_job(j, slot, R.err)) { R.fail = R.err; R.ended = true; return false; }
            return true;
        };
        bool last = false;
        while (R.a < target && !last) {
            size_t lim = std::min((R.a < R.body ? R.body : R.r.ids.size()) - R.a, target - R.a);
            // (B3b) keep the re-prefill chunk inside [N-REPLAY, N) so the replay
            // gate (p0+T<=replay_hi) holds and indexed originals are not overwritten.
            if (R.a < R.swa_hi) lim = std::min(lim, R.swa_hi - R.a);
            const int T = (int) std::min<size_t>((size_t) C, lim);
            last = R.a + (size_t) T == R.r.ids.size();
            if (use_sp) {
                // stage0 of this chunk runs while the previous chunk's stage1 is still in the worker
                if (!m.sp_prefill_stage0(R.r.ids.data() + R.a, T, (int64_t) R.a, last ? 1 : 0, R.err)) {
                    (void) wait_pending();   // (P1: never leave an orphan stage1 job behind)
                    R.fail = R.err; R.ended = true; return;
                }
                if (!wait_pending()) return;   // (previous stage1 done: view[slot] is free to rebind)
                R.spjob = m.sp_prefill_submit(R.r.ids.data() + R.a, T, (int64_t) R.a, last ? 1 : 0,
                                              last ? R.lg.data() : nullptr, slot, R.err);
                if (R.spjob < 0) { R.fail = R.err; R.ended = true; return; }
            } else {
                if (!m.forward(R.r.ids.data() + R.a, T, (int64_t) R.a, last ? 1 : 0, last ? R.lg.data() : nullptr, R.err)) {
                    R.fail = R.err;
                    R.ended = true;
                    return;
                }
            }
            R.state.insert(R.state.end(), R.r.ids.begin() + (long) R.a, R.r.ids.begin() + (long) R.a + T);
            R.a += (size_t) T;
            // Every 16K boundary is a resumable checkpoint.  With SplitPipe, wait this chunk's stage1 first:
            // the boundary's KV is only complete then (accepted cost; prefill overlap resumes after the save).
            if (hy4::Model::kv_store_enabled() && kv_seg && R.a >= kv_seg) {
                const size_t bmax = (R.a / kv_seg) * kv_seg;
                if (bmax > R.kv_saved) {
                    if (use_sp && !wait_pending()) return;
                    for (size_t b = (R.kv_saved / kv_seg + 1) * kv_seg; b <= bmax; b += kv_seg) {
                        std::string rid;
                        if (!kv_store_boundary_save(m, pack, R.state, R.held, b, R.kv_saved, kw[(size_t) slot].get(), R.kv_rid, &rid)) break;
                        R.kv_saved = b;
                        R.kv_rid = std::move(rid);
                    }
                }
            }
            const double ms = now() * 1e3 - R.t0;
            std::printf("PP %d %zu %zu %.1f %.1f %zu\n", R.r.rid, R.a, R.r.ids.size(), ms,
                        ms > 0 ? 1000.0 * (double) (R.a - R.from) / ms : 0.0, R.from);
            std::fflush(stdout);
            if (in.asked_stop(R.r.rid) && !last) {
                if (!wait_pending()) return;
                if (use_sp) {
                    std::string ignored;
                    if (!m.sp_round_fence(ignored))
                        std::fprintf(stderr, "hy4: prefill cancel fence: %s\n", ignored.c_str());
                }   // (P2: fold stats / consume errors)
                R.cancel = true; R.finish = "cancel"; R.ended = true; return;
            }
            if (sliceable && in.take_pause(R.r.rid)) { if (!wait_pending()) return; break; }   // (F: yield at a chunk boundary)
        }
        if (!wait_pending()) return;   // (the last chunk's stage1: its logits are ready to sample)
        if (use_sp && !m.sp_round_fence(R.err)) {   // (P2: consume stage0/stage1 kernel errors in this request)
            R.fail = R.err; R.ended = true; return;
        }
        if (R.a < R.r.ids.size()) return;   // (F: a slice ended: keep the cursor and phase for the next round)
        kv_store_prompt_boundary(m, pack, R.state, R.held, R.kv_saved, kw[(size_t) slot].get(), R.kv_rid);   // (B3b: RAM weak + prompt-boundary disk ckpt)
        R.t1 = now() * 1e3;
        R.ex0 = (long long) m.stats().experts;
        R.cpu0 = (long long) m.stats().cpu_experts;
        R.eg0 = m.stats().engram_ms;
        R.extra.n_more = n_more;
        R.extra.need = need;
        R.tok = mm3::sample::draw(row_dist(R.lg.data(), V, R.r, R.state, m.row_top(0)), R.rng);
        R.in_think = R.r.think_budget > 0 && R.r.think_end >= 0;
        R.phase = 1;
    };
    // one decode step (one draft -> verify -> accept round when drafts are on), all inside this slot's round
    auto step_decode = [&](SlotRun& R) {
        const int rid = R.r.rid;
        if (m.sp_dead()) {   // (P2) same: never share g1's scratch with a stalled/failed stage1 job
            R.fail = "SplitPipe: worker failed or stalled (restart the engine)"; R.ended = true; return;
        }
        if (in.asked_stop(rid) || in.take_pause(rid)) { R.finish = "cancel"; R.ended = true; return; }
        if (R.in_think && (R.produced >= R.r.think_budget || in.wrap.load()) && R.tok != R.r.think_end)
            R.tok = R.r.think_end;
        auto emit = [&](int t) -> bool {
            std::printf("T %d %d\n", rid, t);
            ++R.produced;
            if (R.in_think && t == R.r.think_end) R.in_think = false;
            if (R.produced % 8 == 0) stat_line(R);
            std::fflush(stdout);
            if (std::find(eos.begin(), eos.end(), t) != eos.end()) { R.finish = "stop"; return false; }
            return R.produced < R.r.max_new && (int64_t) R.state.size() + 2 < m.max_ctx();
        };
        if (!emit(R.tok)) { R.ended = true; return; }
        const int64_t pos = (int64_t) R.state.size();
        long long room = std::min<long long>(R.r.max_new - R.produced, m.max_ctx() - pos - 2);
        if (R.in_think) room = std::min<long long>(room, R.r.think_budget - R.produced);
        if (R.in_think && in.wrap.load()) room = 0;
        const bool spec = m.has_draft() && n_draft > 0 && (R.r.spec < 0 || R.r.spec != 0);
        const float floor = R.r.conf >= 0.0f ? R.r.conf : floor0;
        int k = 0;
        if (spec && room > 0) {
            if (!m.draft(R.tok, pos, (int) std::min<long long>(room, n_draft + R.extra.now()), floor, R.drafts, R.confs,
                         R.err, n_draft, sure)) {
                R.fail = R.err;
                R.ended = true;
                return;
            }
            while (k < (int) R.drafts.size() && R.confs[(size_t) k] >= floor) ++k;
        }
        if (k == 0) {
            R.extra.seen(0, 0, n_draft);
            if (!m.forward(&R.tok, 1, pos, 1, R.lg.data(), R.err)) { R.fail = R.err; R.ended = true; return; }
            R.state.push_back(R.tok);
            if (plain_sampling(R.r)) {
                R.wts.of(R.lg.data(), V, R.r.temperature, m.row_top(0));
                R.tok = R.wts.draw(std::uniform_real_distribution<double>(0.0, 1.0)(R.rng));
            } else {
                R.tok = mm3::sample::draw(row_dist(R.lg.data(), V, R.r, R.state, m.row_top(0)), R.rng);
            }
            return;
        }
        std::vector<int> win(1, R.tok);
        win.insert(win.end(), R.drafts.begin(), R.drafts.begin() + k);
        if (!m.forward(win.data(), k + 1, pos, k + 1, R.lgw.data(), R.err)) { R.fail = R.err; R.ended = true; return; }
        R.state.push_back(R.tok);
        R.d_off += k;
        const long long acc0 = R.d_acc;
        bool more = true;
        int next = -1;
        const bool plain = plain_sampling(R.r);
        for (int i = 0; i <= k && more && plain; ++i) {   // (plain sampling: the rows' weights, no copies)
            R.wts.of(R.lgw.data() + (size_t) i * V, V, R.r.temperature, m.row_top(i));
            std::uniform_real_distribution<double> u01(0.0, 1.0);
            if (i == k) { next = R.wts.draw(u01(R.rng)); break; }
            const int x = R.drafts[(size_t) i];
            if (!(u01(R.rng) < R.wts.p(x))) { next = R.wts.draw(u01(R.rng), x); break; }
            ++R.d_acc;
            if (in.asked_stop(rid)) { R.finish = "cancel"; more = false; break; }
            if (R.in_think && x == R.r.think_end) R.in_think = false;
            more = emit(x);
            R.state.push_back(x);
        }
        for (int i = 0; i <= k && more && !plain; ++i) {
            const auto d = row_dist(R.lgw.data() + (size_t) i * V, V, R.r, R.state, m.row_top(i));
            if (i == k) { next = mm3::sample::draw(d, R.rng); break; }
            const int x = R.drafts[(size_t) i];
            double px = 0;
            for (const auto& [t, q] : d)
                if (t == x) px = q;
            const bool keep = R.r.temperature > 0.0f
                                  ? std::uniform_real_distribution<double>(0.0, 1.0)(R.rng) < px
                                  : d[0].first == x;
            if (!keep) {
                next = R.r.temperature > 0.0f ? mm3::sample::draw(d, R.rng, x) : d[0].first;
                break;
            }
            ++R.d_acc;
            if (in.asked_stop(rid)) { R.finish = "cancel"; more = false; break; }
            if (R.in_think && x == R.r.think_end) R.in_think = false;
            more = emit(x);
            R.state.push_back(x);
        }
        R.extra.seen(k, (int) (R.d_acc - acc0), n_draft);
        if (!more) { R.ended = true; return; }
        R.tok = next;
    };
    // ---- SplitPipe S4c: three-phase decode (original step_decode above is untouched) -----------------
    // emit helper shared by the SplitPipe sample phase; mirrors step_decode's emit exactly.
    auto sp_emit = [&](SlotRun& R, int t) -> bool {
        const int rid = R.r.rid;
        std::printf("T %d %d\n", rid, t);
        ++R.produced;
        if (R.in_think && t == R.r.think_end) R.in_think = false;
        if (R.produced % 8 == 0) stat_line(R);
        std::fflush(stdout);
        if (std::find(eos.begin(), eos.end(), t) != eos.end()) { R.finish = "stop"; return false; }
        return R.produced < R.r.max_new && (int64_t) R.state.size() + 2 < m.max_ctx();
    };
    // Phase A: consume last round's drafts (if valid), build this step's window, compute pos/room.
    auto sp_prologue = [&](SlotRun& R) {
        const int rid = R.r.rid;
        if (in.asked_stop(rid) || in.take_pause(rid)) { R.finish = "cancel"; R.ended = true; return; }
        if (R.in_think && (R.produced >= R.r.think_budget || in.wrap.load()) && R.tok != R.r.think_end)
            R.tok = R.r.think_end;
        if (!sp_emit(R, R.tok)) { R.ended = true; return; }
        const int64_t pos = (int64_t) R.state.size();
        long long room = std::min<long long>(R.r.max_new - R.produced, m.max_ctx() - pos - 2);
        if (R.in_think) room = std::min<long long>(room, R.r.think_budget - R.produced);
        if (R.in_think && in.wrap.load()) room = 0;
        const bool spec = m.has_draft() && n_draft > 0 && (R.r.spec < 0 || R.r.spec != 0);
        const float floor = R.r.conf >= 0.0f ? R.r.conf : floor0;
        int k = 0;
        if (R.drafts_valid && spec && room > 0)
            while (k < (int) R.drafts.size() && R.confs[(size_t) k] >= floor) ++k;
        R.sp_win.assign(1, R.tok);
        R.sp_win.insert(R.sp_win.end(), R.drafts.begin(), R.drafts.begin() + k);
        R.spk = k; R.spwant = k + 1; R.sppos = pos;
        R.sp_spec = spec; R.sp_floor = floor;
    };
    // Phase B: submit stage0 (ids are deep-copied into the job).
    auto sp_submit = [&](SlotRun& R, int slot) {
        std::string e;
        const long j = m.sp_submit_stage0(R.sp_win.data(), (int) R.sp_win.size(), R.sppos, R.spwant,
                                          R.lgw.data(), slot, e);
        if (j < 0) { R.fail = e; R.ended = true; R.drafts_valid = false; }
        else R.spjob = j;
    };
    // Phase C: wait for stage1, sample from the ready lgw, then post this round's drafts for next round.
    auto sp_sample = [&](SlotRun& R, int slot) {
        const int rid = R.r.rid;
        std::string e;
        if (!m.sp_wait_job(R.spjob, slot, e)) {
            R.fail = e; R.ended = true; R.drafts_valid = false; R.drafts.clear(); R.confs.clear(); return;
        }
        const int k = R.spk;
        if (k == 0) R.extra.seen(0, 0, n_draft);
        R.state.push_back(R.tok);
        if (k > 0) R.d_off += k;
        const long long acc0 = R.d_acc;
        bool more = true;
        int next = -1;
        const bool plain = plain_sampling(R.r);
        for (int i = 0; i <= k && more && plain; ++i) {
            R.wts.of(R.lgw.data() + (size_t) i * V, V, R.r.temperature, m.row_top(i));
            std::uniform_real_distribution<double> u01(0.0, 1.0);
            if (i == k) { next = R.wts.draw(u01(R.rng)); break; }
            const int x = R.drafts[(size_t) i];
            if (!(u01(R.rng) < R.wts.p(x))) { next = R.wts.draw(u01(R.rng), x); break; }
            ++R.d_acc;
            if (in.asked_stop(rid)) { R.finish = "cancel"; more = false; break; }
            if (R.in_think && x == R.r.think_end) R.in_think = false;
            more = sp_emit(R, x);
            R.state.push_back(x);
        }
        for (int i = 0; i <= k && more && !plain; ++i) {
            const auto d = row_dist(R.lgw.data() + (size_t) i * V, V, R.r, R.state, m.row_top(i));
            if (i == k) { next = mm3::sample::draw(d, R.rng); break; }
            const int x = R.drafts[(size_t) i];
            double px = 0;
            for (const auto& [t, q] : d) if (t == x) px = q;
            const bool keep = R.r.temperature > 0.0f
                              ? std::uniform_real_distribution<double>(0.0, 1.0)(R.rng) < px
                              : d[0].first == x;
            if (!keep) {
                next = R.r.temperature > 0.0f ? mm3::sample::draw(d, R.rng, x) : d[0].first;
                break;
            }
            ++R.d_acc;
            if (in.asked_stop(rid)) { R.finish = "cancel"; more = false; break; }
            if (R.in_think && x == R.r.think_end) R.in_think = false;
            more = sp_emit(R, x);
            R.state.push_back(x);
        }
        R.extra.seen(k, (int) (R.d_acc - acc0), n_draft);
        if (!more) { R.ended = true; R.drafts_valid = false; return; }
        R.tok = next;
    };
    // Phase D: post next round's drafts.  MUST run only after every stage1 job in the round has been waited,
    // otherwise the worker may still be using the global df/hg scratch on the head GPU (P1 race -> garbled tokens).
    auto sp_next_draft = [&](SlotRun& R, int slot) {
        if (R.ended || !R.sp_spec) { R.drafts.clear(); R.confs.clear(); R.drafts_valid = false; return; }
        std::string e;
        long long room2 = std::min<long long>(R.r.max_new - R.produced, m.max_ctx() - (int64_t) R.state.size() - 2);
        if (R.in_think) room2 = std::min<long long>(room2, R.r.think_budget - R.produced);
        if (room2 > 0) {
            const int n = (int) std::min<long long>(room2, n_draft + R.extra.now());
            if (!m.sp_post_draft(slot, R.tok, (int64_t) R.state.size(), n, R.sp_floor,
                                 R.drafts, R.confs, e, n_draft, sure)) {
                R.fail = e; R.ended = true; R.drafts_valid = false; return;
            }
            R.drafts_valid = true;
        } else { R.drafts.clear(); R.confs.clear(); R.drafts_valid = false; }
    };
    auto admit = [&](SlotRun& R, Pending& p) {
        reset_slot(R);
        R.r = p.r;
        R.cvec_on = ctrl_effective(p.r);
        R.lora_on = lora_eff_fn(p.r);
        R.pics = std::move(p.pics);
        R.busy = true;
        R.seq = ++counter;
        R.rng.seed(R.r.seed != 0 ? R.r.seed : 0x9E3779B97F4A7C15ull * counter);
        R.t0 = now() * 1e3;
    };
    auto finish_slot = [&](int s) {   // (the DONE is emitted after this slot's round, with its rid)
        SlotRun& R = S[(size_t) s];
        m.seq_bind(s);   // (the slot is still bound in the common case; be explicit for the pinned logits / images)
        if (hot_multi && R.t1 > 0)   // settle this slot's own routes into the global hot window; does not move experts
            m.answered(std::max<int64_t>(0, (int64_t) R.r.ids.size() + R.produced - 1));
        if (!R.fail.empty()) {
            std::printf("ERR %d %s\n", R.r.rid, R.fail.c_str());
            std::fprintf(stderr, "hy4: %s\n", R.fail.c_str());
            R.finish = "cancel";
            R.d_acc = R.d_off = 0;
        }
        m.set_images({});
        if (R.t1 <= 0) R.t1 = now() * 1e3;
        if (R.phase != 0 && R.fail.empty()) stat_line(R);
        R.t2 = now() * 1e3;
        const long long d_ex = (long long) m.stats().experts - R.ex0;
        const long long d_cpu = (long long) m.stats().cpu_experts - R.cpu0;
        // (B3b: this slot is bound; finish-tail weak point + largest 16K-aligned save,
        //  before DONE and inert with the store off).  A store/IO failure must never swallow
        //  the request's DONE - otherwise the server's watchdog reads it as a stall.
        try { kv_store_finish(m, pack, R.state, R.held, !R.fail.empty(), R.kv_saved, kw[(size_t) s].get(), R.kv_rid); }
        catch (const std::exception& e) { std::fprintf(stderr, "hy4: kv_store_finish: %s\n", e.what()); }
        catch (...) { std::fprintf(stderr, "hy4: kv_store_finish: unknown failure\n"); }
        std::printf("DONE %d %lld %zu %.1f %.1f %s %lld %lld %zu %lld %lld\n", R.r.rid, R.produced, R.r.ids.size(),
                    R.t1 - R.t0, R.t2 - R.t1, R.finish, R.d_acc, R.d_off, R.from, std::max(0LL, d_ex - d_cpu),
                    std::max(0LL, d_ex));
        std::fflush(stdout);
        std::string perr;
        if (!m.save_profile(perr)) std::fprintf(stderr, "hy4: the expert profile: %s\n", perr.c_str());
        // (no m.answered() / m.idle(): HY4_HOT must not move experts while other slots are in flight)
        reset_slot(R);
    };

    bool quit = false;
    std::string line;
    auto handle_line = [&](const std::string& line) {
        if (line == "QUIT") { quit = true; return; }
        if (line.rfind("GEN ", 0) != 0 && line.rfind("GENI ", 0) != 0) {
            err_line(rid_of(line), "unsupported command (GEN, GENI, STOP, PAUSE, WRAP and QUIT)");
            return;
        }
        Pending p;
        std::string perr;
        if (!parse_gen(line, p.r, &perr) || (line.rfind("GENI ", 0) == 0 && p.r.file.empty())) {
            const int prid = rid_of(line);
            err_line(prid, perr.empty() ? "bad GEN/GENI line" : perr.c_str());
            done_cancel(prid, p.r.ids.size());
            return;
        }
        const int rid = p.r.rid > 0 ? p.r.rid : 0;
        p.r.rid = rid;
        std::string err;
        if (!p.r.file.empty() && !read_pics(p.r.file, p.pics, err)) {
            err_line(rid, err.c_str());
            done_cancel(rid, p.r.ids.size());
            return;
        }
        if ((long long) p.r.ids.size() + std::max(0LL, p.r.max_new) > m.max_ctx()) {
            err_line(rid, "the prompt and max_new are more than the context");
            done_cancel(rid, p.r.ids.size());
            return;
        }
        waiting.push_back(std::move(p));
    };
    while (!quit) {
        while (in.try_next(line)) {   // (drain the input first: STOP/PAUSE of this round take effect at once)
            handle_line(line);
            if (quit) break;
        }
        if (quit) break;
        while (!waiting.empty()) {
            const std::string want_tag = m.ctrl_tag(cvec_eff_fn(waiting.front().r), lora_eff_fn(waiting.front().r));
            int pick = -1;
            for (int s = 0; s < N; ++s)
                if (!S[(size_t) s].busy && m.slot_cvec_tag(s) == want_tag) { pick = s; break; }
            if (pick < 0)
                for (int s = 0; s < N; ++s)
                    if (!S[(size_t) s].busy) { pick = s; break; }
            if (pick < 0) break;
            admit(S[(size_t) pick], waiting.front());
            waiting.pop_front();
        }
        int busy = 0;
        int grp_busy[2] = {0, 0};
        for (const SlotRun& R : S) {
            if (!R.busy) continue;
            ++busy;
            ++grp_busy[R.cvec_on ? 1 : 0];
        }
        if (busy == 0) {   // (nothing in flight: block for the next line)
            if (!in.next(line)) break;
            handle_line(line);
            continue;
        }
        // cvec on/off groups: run the active group this round; if both are busy alternate groups.
        const int grp = (grp_busy[0] && grp_busy[1]) ? (active_grp ? 1 : 0) : (grp_busy[1] ? 1 : 0);
        active_grp = grp ? 0 : 1;
        const int group_busy = grp_busy[grp];
        (void) m.late_check(false);
        std::vector<int> done;
        std::vector<int> round_slots;
        round_slots.reserve((size_t) N);
        if (!slice_on) {
            for (int s = 0; s < N; ++s)
                if (S[(size_t) s].cvec_on == (grp != 0)) round_slots.push_back(s);   // (same group; order preserved)
        } else {
            // (F) decode first, then at most one prefill slice: a long prompt cannot starve slots already decoding.
            for (int s = 0; s < N; ++s)
                if (S[(size_t) s].busy && S[(size_t) s].cvec_on == (grp != 0) && S[(size_t) s].phase == 1)
                    round_slots.push_back(s);
            int pf_slot = -1;
            if (prefill_active[grp] >= 0 && prefill_active[grp] < N &&
                S[(size_t) prefill_active[grp]].busy && S[(size_t) prefill_active[grp]].cvec_on == (grp != 0) &&
                S[(size_t) prefill_active[grp]].phase == 0) {
                pf_slot = prefill_active[grp];         // (finish this conversation's slices before the next one)
            } else {
                prefill_active[grp] = -1;
                for (int k = 0; k < N; ++k) {
                    const int s = (prefill_rr[grp] + k) % N;
                    if (S[(size_t) s].busy && S[(size_t) s].cvec_on == (grp != 0) && S[(size_t) s].phase == 0) {
                        pf_slot = s;
                        prefill_active[grp] = s;
                        prefill_rr[grp] = (s + 1) % N;
                        break;
                    }
                }
            }
            if (pf_slot >= 0) round_slots.push_back(pf_slot);
        }
        // SplitPipe: when two or more decode slots are in flight and every busy slot in this group is decode,
        // submit all their stage0s on the main thread (g0) while the worker runs stage1 (g1).
        std::vector<int> sp_slots;
        sp_slots.reserve((size_t) N);
        for (int s = 0; s < N; ++s) {
            const SlotRun& R = S[(size_t) s];
            if (R.busy && R.cvec_on == (grp != 0) && R.begun && R.phase == 1 && !R.ended) sp_slots.push_back(s);
        }
        const bool spRound = m.sp_active() && !slice_on && sp_slots.size() >= 2 &&
                             sp_slots.size() == (size_t) group_busy;
        if (spRound) {
            std::string se;
            if (!m.sp_start(se)) {   // launch the worker once
                for (int s : sp_slots) { S[(size_t) s].fail = se; S[(size_t) s].ended = true; }
            } else {
                // (HY4_SPLITPIPE_PROF) main-thread stage timing.  When the probe is off, sp_on is false and every
                // clock read below returns 0 without touching steady_clock - so the hot path pays no clock cost.
                const bool sp_on = m.sp_prof_enabled();
                auto now_us = [sp_on] { return sp_on ? (unsigned long long) std::chrono::steady_clock::now().time_since_epoch().count() / 1000 : 0ULL; };
                const unsigned long long rnd0 = now_us();
                // phase A: both prologues (emit tokens, build windows) on the main thread
                const unsigned long long pro0 = now_us();
                for (int s : sp_slots) { try { sp_prologue(S[(size_t) s]); }
                    catch (const std::exception& e) { S[(size_t) s].fail = e.what(); S[(size_t) s].ended = true; }
                    catch (...) { S[(size_t) s].fail = "SP: prologue"; S[(size_t) s].ended = true; } }
                m.sp_prof_add(0, now_us() - pro0);
                // phase B: bind + submit stage0 for both slots; the worker can start the first as soon as posted
                const unsigned long long s00 = now_us();
                for (int s : sp_slots) {
                    SlotRun& R = S[(size_t) s];
                    if (R.ended) continue;
                    m.seq_bind(s);   // live = this slot; sp_stage_bind snapshots live into view[s]
                    try { sp_submit(R, s); }
                    catch (const std::exception& e) { R.fail = e.what(); R.ended = true; R.drafts_valid = false; }
                    catch (...) { R.fail = "SP: submit"; R.ended = true; R.drafts_valid = false; }
                }
                m.sp_prof_add(1, now_us() - s00);
                // phase C: wait both stage1s, sample, post next drafts (head scratch is serialized by the single worker)
                const unsigned long long wt0 = now_us();
                for (int s : sp_slots) {
                    SlotRun& R = S[(size_t) s];
                    if (R.ended) continue;
                    try { sp_sample(R, s); }
                    catch (const std::exception& e) { R.fail = e.what(); R.ended = true; R.drafts_valid = false; }
                    catch (...) { R.fail = "SP: sample"; R.ended = true; R.drafts_valid = false; }
                }
                m.sp_prof_add(3, now_us() - wt0);
                // if a slot failed/ended, its posted stage1 job still must be waited so worker/rx state stays clean
                for (int s : sp_slots) {
                    SlotRun& R = S[(size_t) s];
                    if (R.spjob >= 0 && R.ended) { std::string ignored; m.sp_wait_job(R.spjob, s, ignored); R.spjob = -1; }
                }
                // phase D: now every stage1 job has been waited -> the worker is idle and the global df/hg
                // head scratch is free, so post next round's drafts on the main thread without racing it.
                for (int s : sp_slots) {
                    SlotRun& R = S[(size_t) s];
                    if (R.ended) continue;
                    R.spjob = -1;
                    try { sp_next_draft(R, s); }
                    catch (const std::exception& e) { R.fail = e.what(); R.ended = true; R.drafts_valid = false; }
                    catch (...) { R.fail = "SP: draft"; R.ended = true; R.drafts_valid = false; }
                }
                std::string fe;
                if (!m.sp_round_fence(fe))   // k::errors() single consumption point
                    for (int s : sp_slots) { S[(size_t) s].fail = fe; S[(size_t) s].ended = true; S[(size_t) s].drafts_valid = false; }
                m.sp_prof_add(5, now_us() - rnd0);   // full round wall + bump round count
                for (int s : sp_slots) if (S[(size_t) s].ended) done.push_back(s);
            }
        } else {
            for (int s : round_slots) {
                SlotRun& R = S[(size_t) s];
                if (!R.busy) continue;
                // (v1: settle the previous slot's async logits copies / position scratch before rebinding this one)
                m.sync_all();
                m.seq_bind(s);
                if (!R.begun) {
                    try { begin_request(R, s); }
                    catch (const std::exception& e) { R.fail = e.what(); R.ended = true; }
                    catch (...) { R.fail = "an exception in the request's pictures"; R.ended = true; }
                    R.begun = true;
                }
                if (R.ended) { done.push_back(s); continue; }
                try {
                    if (R.phase == 0) step_prefill(R, s);
                    else step_decode(R);
                } catch (const std::exception& e) {
                    if (R.spjob >= 0) { std::string ignored; m.sp_wait_job(R.spjob, s, ignored); R.spjob = -1; }
                    R.fail = e.what();
                    R.ended = true;   // (one slot's failure never takes the engine down)
                } catch (...) {
                    if (R.spjob >= 0) { std::string ignored; m.sp_wait_job(R.spjob, s, ignored); R.spjob = -1; }
                    R.fail = "an exception in the slot's forward or draft";
                    R.ended = true;
                }
                if (R.ended) done.push_back(s);
            }
        }
        m.sync_all();   // (the pending DONEs' expert counts are only visible after every stream drains)
        for (int s : done) finish_slot(s);
        if (hot_multi && !done.empty())   // round boundary: every stream drained, so a global swap is memory-safe
            m.idle();                      // hot_rebalance moves experts toward the routes just settled
        std::fflush(stdout);
    }
    for (int s = 0; s < N; ++s)
        if (S[(size_t) s].busy) { S[(size_t) s].finish = "cancel"; finish_slot(s); }
    for (SlotRun& R : S) {
        if (R.lg_pin) hy4::Model::unpin(R.lg.data());
        if (R.lgw_pin) hy4::Model::unpin(R.lgw.data());
    }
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
    floor = a.floor < 0 ? (m.has_dfly2() ? 0.8f : 0.55f) : a.floor;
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
            if (!m.forward(win.data(), k + 1, pos, k + 1, lg.data(), err)) return false;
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

int main(int argc, char** argv) {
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
    float sure = 0.8f;
    std::string images, enc_rgb, enc_size, enc_out, kld_save;
    int kv_stream = -1;  // --kv-streaming on: the indexed layers' rows beyond --kv-resident positions in host memory
                         // (auto, the default: where the context or more experts need it - see Options::kv_streaming)
    long long kv_res_arg = 0;
    bool cvec_file_set = false, cvec_scale_set = false;
    bool lora_file_set = false, lora_scale_set = false;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&]() -> std::string {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "%s needs a value\n", a.c_str());
                std::exit(2);
            }
            return argv[++i];
        };
        if (a == "--pack") o.pack = next();
        else if (a == "--control-vector" || a == "--cvec" || a == "--ablate") {
            if (cvec_file_set) {
                std::fprintf(stderr, "--control-vector/--cvec/--ablate: only one vector file is supported\n");
                return 2;
            }
            o.control_vector = next();
            if (o.control_vector.empty()) {
                std::fprintf(stderr, "--control-vector/--cvec/--ablate: a non-empty file path is required\n");
                return 2;
            }
            cvec_file_set = true;
        }
        else if (a == "--cvec-scale" || a == "--ablate-scale") {
            const std::string v = next();
            char* end = nullptr;
            const double d = std::strtod(v.c_str(), &end);
            if (!end || *end != '\0' || !std::isfinite(d) || !(d > 0.0) ||
                d > (double) std::numeric_limits<float>::max()) {
                std::fprintf(stderr, "--cvec-scale/--ablate-scale: finite value > 0 expected\n");
                return 2;
            }
            o.cvec_scale = (float) d;
            cvec_scale_set = true;
        }
        else if (a == "--cvec-default" || a == "--ablate-default") {
            const std::string v = next();
            if (v != "0" && v != "1" && v != "on" && v != "off") {
                std::fprintf(stderr, "--cvec-default/--ablate-default: expected 0, 1, on or off\n");
                return 2;
            }
            o.cvec_default = (v == "1" || v == "on") ? 1 : 0;
        }
        else if (a == "--ablate-layer") {
            (void) next();
            std::fprintf(stderr, "--ablate-layer: not supported for Hy4 (its direction file is multi-point: all layers); "
                         "remove --ablate-layer\n");
            return 2;
        }
        else if (a == "--lora" || a == "--lora-gguf") {
            if (lora_file_set) {
                std::fprintf(stderr, "--lora/--lora-gguf: only one adapter file is supported\n");
                return 2;
            }
            o.lora_file = next();
            if (o.lora_file.empty()) {
                std::fprintf(stderr, "%s: a non-empty file path is required\n", a.c_str());
                return 2;
            }
            lora_file_set = true;
        }
        else if (a == "--lora-scale") {
            const std::string v = next();
            char* end = nullptr;
            const double d = std::strtod(v.c_str(), &end);
            if (!end || *end != '\0' || !std::isfinite(d) || d < 0.0 ||
                d > (double) std::numeric_limits<float>::max()) {
                std::fprintf(stderr, "--lora-scale: finite value >= 0 expected\n");
                return 2;
            }
            o.lora_scale = (float) d;
            lora_scale_set = true;
        }
        else if (a == "--lora-default") {
            const std::string v = next();
            if (v != "0" && v != "1" && v != "on" && v != "off") {
                std::fprintf(stderr, "--lora-default: expected 0, 1, on or off\n");
                return 2;
            }
            o.lora_default = (v == "1" || v == "on") ? 1 : 0;
        }
        else if (a == "--ids") ids_arg = next();
        else if (a == "--gen") gen = std::atoi(next().c_str());
        else if (a == "--gpus") o.gpus = parse_list(next());
        else if (a == "--max-context") o.max_ctx = std::atoll(next().c_str());
        else if (a == "--snap-every") o.snap_every = std::max(0, std::atoi(next().c_str()));   // (restore points)
        else if (a == "--layer-split") {   // (the server's "auto": each GPU filled in turn)
            const std::string v = next();
            o.layer_split = v == "auto" ? std::vector<int>{} : parse_list(v);
        }
        else if (a == "--reserve-gb") o.reserve_gb = std::atof(next().c_str()), o.reserve_given = true;
        else if (a == "--vram-vmm-reserve-mb") {   // 每卡 VMM 池 = free - N MB（0/不设 = 关闭）
            const std::string v = next();
#if defined(_WIN32)
            _putenv_s("MAYA_HY4_VMM_RESERVE_MB", v.c_str());
#else
            setenv("MAYA_HY4_VMM_RESERVE_MB", v.c_str(), 1);
#endif
        }
        else if (a == "--room-report") o.room_report = true;
        else if (a == "--chunk") {   // (auto, the default: the engine's plan picks it)
            const std::string v = next();
            o.prefill_chunk = v == "auto" ? 0 : std::atoi(v.c_str());
        }
        else if (a == "--vram-experts") o.vram_experts = std::atof(next().c_str());
        else if (a == "--cpu-threads") o.cpu_threads = std::atoi(next().c_str());
        else if (a == "--pin-experts") o.pin_experts = true;   // (the CPU lane's expert pages locked in RAM)
        else if (a == "--pin-engram") o.pin_engram = true;     // (the Engram table's pages locked in RAM)
        else if (a == "--gpu-fetch") o.gpu_fetch = next();
        else if (a == "--profile") o.profile = next();
        else if (a == "--tp") {
            const std::string v = next();
            o.tp = v == "auto" ? -1 : std::atoi(v.c_str());
        }
        else if (a == "--peer") {   // (opt-in) peer card index: holds no layers, only a routed-expert pool; -1 off
            const std::string v = next();
            o.peer = v == "off" ? -1 : std::atoi(v.c_str());
        }
        else if (a == "--peer-share") o.peer_share = std::atof(next().c_str());
        else if (a == "--main-gpu") o.main_gpu = std::atoi(next().c_str());
        else if (a == "--profile-out") o.profile_out = next();
        else if (a == "--kld") kld = next();
        else if (a == "--kld-topk") kld = "topk:" + next();
        else if (a == "--chunks") chunks = std::atoi(next().c_str());
        else if (a == "--top") top = true;
        else if (a == "--trace") trace = std::atoi(next().c_str());
        else if (a == "--parallel") o.parallel = std::max(1, std::atoi(next().c_str()));   // --parallel N: N conversations
        else if (a == "--serve") serving = true;
        else if (a == "--bench-lane") bench_layer = std::atoi(next().c_str());
        else if (a == "--bench-experts") bench_n = std::atoi(next().c_str());
        else if (a == "--bench-tokens") bench_t = std::atoi(next().c_str());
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
        else if (a == "--draft") n_draft = std::atoi(next().c_str());
        else if (a == "--draft-floor") floor = (float) std::atof(next().c_str());
        else if (a == "--draft-more") n_more = std::max(0, std::atoi(next().c_str()));
        else if (a == "--draft-sure") sure = (float) std::atof(next().c_str());
        else if (a == "--draft-streak") need = std::max(0, std::atoi(next().c_str()));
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
        else if (a == "--kv-resident") kv_res_arg = std::atoll(next().c_str());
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
            // (D2a) -1 auto, 0 f16, 1 q8, 2 nvfp4, 3 rq4: the hy4::kv_quant::KvFmt codes.  2/3 are refused by
            // Model::load until the D2b kernels can read their rows.
            if (v != "auto" && v != "f16" && v != "q8" && v != "nvfp4" && v != "rq4") {
                std::fprintf(stderr, "--kv: auto, f16, q8, nvfp4 or rq4\n");
                return 2;
            }
            o.kv = v == "auto" ? -1 : v == "q8" ? 1 : v == "nvfp4" ? 2 : v == "rq4" ? 3 : 0;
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
    if (cvec_scale_set && !cvec_file_set) {
        std::fprintf(stderr, "--cvec-scale/--ablate-scale requires --control-vector/--cvec/--ablate FILE\n");
        return 2;
    }
    if (lora_scale_set && !lora_file_set) {
        std::fprintf(stderr, "--lora-scale requires --lora/--lora-gguf FILE\n");
        return 2;
    }
    if (lora_file_set && o.tp > 1) {
        std::fprintf(stderr, "--lora is not supported with --tp>1 (writer a/b dims are full-width)\n");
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
                                      "--trace", "--images", "--kld-save", "--profile-out", "--parallel",
                                      "--control-vector", "--cvec", "--cvec-scale", "--cvec-default",
                                      "--ablate", "--ablate-default", "--ablate-scale", "--ablate-layer",
                                      "--lora", "--lora-gguf", "--lora-scale", "--lora-default"};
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
    // One engine per KV directory: an advisory flock held for the process lifetime.  Kernel drops it on kill -9,
    // so a stale lock never survives.  Prevents two engines sharing a root from corrupting index.db (opt-out off).
    hy4::KvDirLock kv_lock;
    if (hy4::Model::kv_store_enabled()) {
        const char* no = std::getenv("MAYA_HY4_KV_NOLOCK");
        if (!(no && std::atoi(no) != 0)) {
            std::string lerr;
            if (!kv_lock.acquire(kv_store_root(o.pack), lerr)) {
                std::fprintf(stderr, "maya-hy4: %s\n", lerr.c_str());
                return 1;
            }
        }
    }
    for (const auto& l : m.info_lines()) std::fprintf(stderr, "%s\n", l.c_str());
    if (eos.empty()) eos.push_back(m.eos());
    if (n_draft < 0) n_draft = m.draft_default();
    if (m.has_dfly2()) n_draft = std::min(n_draft, m.draft_max());
    // (DFly2: 0.8 - its later drafts are kept less often than the block's and each costs a verified row; measured on a V100
    //  from 0 to all routed experts in VRAM: as fast as 0.55 with most experts in VRAM, 4-30% faster with few)
    if (floor < 0) floor = m.has_dfly2() ? 0.8f : 0.55f;
    // (--draft-more: the MTP block's drafts - the DFly2 drafter's round is one pass of its own count; a step's window,
    //  the token and its drafts, is kMaxWin positions at most: the added drafts within it)
    n_more = m.has_dfly2() ? 0 : std::min(n_more, std::max(0, hy4::k::kMaxWin - 1 - n_draft));
    // (--parallel N: the multi-conversation loop; parallel 1 keeps serve() exactly as it was)
    if (serving)
        return o.parallel > 1 ? hy4_multi_serve(m, eos, n_draft, floor, n_more, sure, need, o.pack)
                              : serve(m, eos, n_draft, floor, n_more, sure, need, o.pack);
    if (kld.rfind("topk:", 0) == 0) return run_kld_topk(m, kld.substr(5), chunks, kld_save);
    if (!kld.empty()) return run_kld(m, kld, chunks, kld_save);
    {
        const char* e1 = std::getenv("HY4_INJECT");
        const char* e2 = std::getenv("HY4_DUMP");
        const bool ref = (e1 && *e1) || (e2 && *e2);
        if ((m.cvec_loaded() || m.lora_loaded()) && !ref)
            m.ctrl_begin_request(0, m.cvec_loaded() && m.cvec_default() != 0,
                                 m.lora_loaded() && m.lora_default() != 0);   // loaded default for direct --ids/--gen
    }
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
        std::vector<float> lw((size_t) (n_draft + n_more + 1) * m.vocab());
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
            if (tok == m.eos() || (int) out.size() >= gen) break;
            const double ta = now();
            if (!m.draft(tok, pos, std::min(n_draft + extra.now(), gen - (int) out.size()), floor,
                         drafts, confs, err, n_draft, sure)) {
                std::fprintf(stderr, "maya-hy4: %s\n", err.c_str());
                return 1;
            }
            t_draft += now() - ta;
            int k = 0;
            while (k < (int) drafts.size() && confs[(size_t) k] >= floor) ++k;
            std::vector<int> win(1, tok);
            win.insert(win.end(), drafts.begin(), drafts.begin() + k);
            const double tb = now();
            if (!m.forward(win.data(), k + 1, pos, k + 1, lw.data(), err)) {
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
                ++acc;
                ++pos;
                if (drafts[(size_t) i] == m.eos() || (int) out.size() >= gen) break;
            }
            extra.seen(k, i, n_draft);
            if (out.back() == m.eos() || (int) out.size() >= gen) break;
            tok = top_of(lw.data() + (size_t) i * m.vocab(), i);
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
