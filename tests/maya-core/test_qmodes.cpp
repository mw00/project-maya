// Project Maya - qwen4moe
//
// The engine's measurement modes (maya-core/q4_modes.cpp, plan 3A's "Checks and measurements"):
//   ppl      --ppl: sequences of token ids, each id scored against the row before it; every number the mode reports is
//            recomputed here from the logits of the same model, read whole and read in windows (which must agree), so
//            the mode's arithmetic and its windowing are both checked against the forward pass itself;
//   kld      --kld: a reference logits file written here (the --kl-divergence-base layout, quantised here) scored
//            against the same model: mean, median, p99 and max KL, the top-1 agreement and both perplexities equal
//            this test's own arithmetic; --kld-save's file is read back and its header, tokens and rows checked
//            against the log-probabilities it must hold; the refusals (magic, vocabulary, context, cut short) too;
//   bench    --bench-lane: the CPU lane on the tiny model's own weights - the layer it picks, the experts and bytes it
//            reports, and timings that are positive (the numbers themselves depend on the host, so nothing more);
//   image    --encode-image / --dump-image on the vision fixture (tests/maya-core/vision/): a raw RGB picture and the
//            same picture as MMI1 give the tower's rows; the dump is the tower's own rows bit for bit, and the golden
//            (chunk0.embd) within the float noise the fixture's README bars (about 2e-4 relative; this test allows
//            1e-3).  The MMI1 picture keeps the text position its file names: with no text model loaded (and so no
//            vocabulary) the mode still reports the rows' multi-section (M-RoPE) positions and the advance
//            max(nx, ny).
// Usage: test_qmodes (from the repository root, as ctest runs it). Absent fixtures skip their part and the run still
// passes; a run in which nothing at all was there says so and reports 0 checks (CTest holds no skip code for this
// test: it is registered by the tests/maya-core/test_*.cpp glob).

#include "q4_backend.h"
#include "q4_modes.h"
#include "q4_model.h"
#include "q4o.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <exception>
#include <filesystem>
#include <fstream>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace {

int  g_checks  = 0;
int  g_fail    = 0;
bool g_ran     = false;

#define CHECKF(cond, ...)                                                        \
    do {                                                                         \
        ++g_checks;                                                              \
        if (!(cond)) {                                                           \
            std::fprintf(stderr, "FAIL %s:%d: %s: ", __FILE__, __LINE__, #cond); \
            std::fprintf(stderr, __VA_ARGS__);                                   \
            std::fprintf(stderr, "\n");                                          \
            ++g_fail;                                                            \
        }                                                                        \
    } while (0)
#define CHECK(cond) CHECKF(cond, "%s", "")

const std::string k_model = "bench/qwen4moe/q4tiny-full.gguf";
const std::string k_mmproj = "tests/maya-core/vision/mmproj-q4vis-tiny-f32.gguf";
const std::string k_square = "tests/maya-core/vision/square.rgb";
const std::string k_golden = "tests/maya-core/vision/square.q4o";

bool exists(const std::string & p) {
    std::error_code ec;
    return std::filesystem::exists(p, ec);
}

std::string tmp_dir() {
    static std::string dir;
    if (dir.empty()) {
        const auto      t = std::chrono::steady_clock::now().time_since_epoch().count();
        std::error_code ec;
        std::filesystem::path p = std::filesystem::temp_directory_path(ec);
        if (ec) {
            p = ".";
        }
        p /= "q4_test_qmodes_" + std::to_string((long long) (t % 1000000007));
        std::filesystem::create_directories(p, ec);
        dir = p.string();
    }
    return dir;
}

std::vector<uint8_t> read_bytes(const std::string & path) {
    std::ifstream f(path, std::ios::binary);
    return std::vector<uint8_t>((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
}

void write_bytes(const std::string & path, const std::vector<uint8_t> & b) {
    std::ofstream f(path, std::ios::binary | std::ios::trunc);
    f.write((const char *) b.data(), (std::streamsize) b.size());
}

std::string refusal(const std::function<void()> & fn) {
    try {
        fn();
    } catch (const std::exception & e) {
        return e.what();
    }
    return "";
}

// --- the logits of the same model, computed here ----------------------------------------------------------------

// Every row of the ids' positions, read in one call (logits_mode::all): rows[p] is the row that predicts ids[p + 1].
std::vector<float> logits_all(q4::backend & be, const std::vector<int32_t> & ids) {
    const int32_t seq = be.seq_new();
    std::vector<float> rows;
    try {
        q4::seq_input     in;
        in.n      = (int64_t) ids.size();
        in.tokens = ids.data();
        q4::append_options o;
        o.logits     = q4::logits_mode::all;
        o.logits_out = &rows;
        be.append(seq, in, o);
    } catch (...) {
        be.seq_free(seq);
        throw;
    }
    be.seq_free(seq);
    return rows;
}

// The row's log-softmax in double, as q4_modes.h describes it: l = mx + log(sum exp(x - mx)), lp = x - l.
void log_softmax(const float * x, uint32_t n, std::vector<double> & lp, double & l) {
    double mx = (double) x[0];
    for (uint32_t i = 1; i < n; ++i) {
        mx = std::max(mx, (double) x[i]);
    }
    double z = 0.0;
    for (uint32_t i = 0; i < n; ++i) {
        z += std::exp((double) x[i] - mx);
    }
    l = mx + std::log(z);
    lp.resize(n);
    for (uint32_t i = 0; i < n; ++i) {
        lp[(size_t) i] = (double) x[i] - l;
    }
}

bool close(double a, double b) {
    const double s = std::max(1.0, std::max(std::fabs(a), std::fabs(b)));
    return std::fabs(a - b) <= 1e-11 * s;
}

// --- --ppl --------------------------------------------------------------------------------------------------------

void part_ppl(q4::backend & be, uint32_t n_vocab) {
    const std::vector<std::vector<int32_t>> seqs = {
        { 3, 17, 42, 9, 100, 5, 61, 7, 2, 33, 8, 19 },  // 12 ids: 11 scored
        { 21 },                                          // one id: nothing to score
        { 4, 4, 250 }                                    // 3 ids: 2 scored
    };
    std::string text;
    for (const auto & s : seqs) {
        for (size_t i = 0; i < s.size(); ++i) {
            text += (i ? "," : "") + std::to_string(s[i]);
        }
        text += "\n";
    }
    const std::string path = tmp_dir() + "/ppl.txt";
    write_bytes(path, std::vector<uint8_t>(text.begin(), text.end()));

    // what the mode must report: each sequence's nll from the rows of one whole-prompt call
    double  nll_all = 0.0;
    int64_t scored  = 0;
    std::vector<double> lp;
    for (const auto & s : seqs) {
        if (s.size() < 2) {
            continue;
        }
        const std::vector<float> rows = logits_all(be, s);
        CHECK(rows.size() == s.size() * (size_t) n_vocab);
        double nll = 0.0;
        for (size_t p = 0; p + 1 < s.size(); ++p) {
            double l = 0.0;
            log_softmax(rows.data() + p * n_vocab, n_vocab, lp, l);
            nll += l - (double) rows[p * n_vocab + (size_t) s[p + 1]];
        }
        nll_all += nll;
        scored += (int64_t) s.size() - 1;
    }

    for (int64_t chunk : { 512, 3 }) {  // (a window shorter than the sequences: chunked must equal one-shot)
        q4::ppl_options o;
        o.path  = path;
        o.chunk = chunk;
        const q4::ppl_result r = q4::run_ppl(be, o);
        CHECKF(r.seq.size() == 2 && r.skipped == 1, "chunk %lld: %zu sequences, %lld skipped", (long long) chunk,
               r.seq.size(), (long long) r.skipped);
        CHECKF(r.scored == 13 && close(r.nll, nll_all), "chunk %lld: nll %.17g, the logits' %.17g", (long long) chunk,
               r.nll, nll_all);
        CHECK(close(r.ppl, std::exp(nll_all / 13.0)));
        if (r.seq.size() == 2) {
            CHECK(r.seq[0].scored == 11 && close(r.seq[0].ppl, std::exp(r.seq[0].nll / 11.0)));
            CHECK(r.seq[1].scored == 2);
        }
        std::printf("ppl: chunk %lld: %lld tokens of %zu sequences, nll %.12f, ppl %.6f\n", (long long) chunk,
                    (long long) r.scored, r.seq.size(), r.nll, r.ppl);
    }

    // refusals: an id outside the vocabulary, a sequence past the context, a file that is not there
    const std::string bad = tmp_dir() + "/ppl_bad.txt";
    write_bytes(bad, std::vector<uint8_t>{'1', ',', '7', '0', '0', '0', '0', '\n'});
    q4::ppl_options o;
    o.path = bad;
    CHECK(!refusal([&] { q4::run_ppl(be, o); }).empty());
    std::string big;
    for (int i = 0; i < 200; ++i) {
        big += (i ? ",5" : "5");
    }
    write_bytes(bad, std::vector<uint8_t>(big.begin(), big.end()));
    CHECKF(refusal([&] { q4::run_ppl(be, o); }).find("context") != std::string::npos, "past the context");
    o.path = tmp_dir() + "/absent.txt";
    CHECK(!refusal([&] { q4::run_ppl(be, o); }).empty());
    std::printf("ppl: refusals checked\n");
}

// --- --kld --------------------------------------------------------------------------------------------------------

struct kld_ref {
    std::vector<uint8_t> bytes;  // the file
    double               kl = 0.0, median = 0.0, p99 = 0.0, max = 0.0;
    double               ppl = 0.0, ppl_ref = 0.0;
    int64_t              same = 0, scored = 0;
};

// Writes a reference file whose rows are the model's own rows quantised as the layout does, and computes what the
// mode must report - this test's own arithmetic, from the same logits.
kld_ref make_ref(q4::backend & be, const std::vector<std::vector<int32_t>> & chunks, uint32_t n_vocab, int32_t n_ctx) {
    kld_ref  out;
    const int64_t first = n_ctx / 2;
    const int64_t nrow  = n_ctx - 1 - first;
    const int64_t nv    = 2 * ((n_vocab + 1) / 2) + 4;
    std::vector<double> lp;
    std::vector<double> kls;
    double              nll_me = 0.0, nll_ref = 0.0;
    std::string         head = "_logits_";
    auto                put4 = [&head](int32_t v) {
        for (int i = 0; i < 4; ++i) {
            head.push_back((char) (uint8_t) ((uint32_t) v >> (8 * i)));
        }
    };
    put4(n_ctx);
    put4((int32_t) n_vocab);
    put4((int32_t) chunks.size());
    for (const auto & t : chunks) {
        for (int32_t id : t) {
            put4(id);
        }
    }
    out.bytes.assign(head.begin(), head.end());
    for (const auto & ids : chunks) {
        const std::vector<float> rows = logits_all(be, ids);
        CHECK(rows.size() == ids.size() * (size_t) n_vocab);
        for (int64_t r = 0; r < nrow; ++r) {
            const float * x = rows.data() + (size_t) (first + r) * n_vocab;
            double        l = 0.0;
            log_softmax(x, n_vocab, lp, l);
            double lo = lp[0], hi = lp[0];
            for (uint32_t i = 1; i < n_vocab; ++i) {
                lo = std::min(lo, lp[i]);
                hi = std::max(hi, lp[i]);
            }
            const float mn = (float) lo;
            const float sc = hi > lo ? (float) ((hi - lo) / 65535.0) : 0.0f;
            std::vector<uint16_t> row((size_t) nv, 0);
            uint32_t              us = 0, um = 0;
            std::memcpy(&us, &sc, 4);
            std::memcpy(&um, &mn, 4);
            row[0] = (uint16_t) (us & 0xffff);
            row[1] = (uint16_t) (us >> 16);
            row[2] = (uint16_t) (um & 0xffff);
            row[3] = (uint16_t) (um >> 16);
            double k = 0.0;
            int    best = 0;
            for (uint32_t i = 0; i < n_vocab; ++i) {
                const uint16_t q = sc > 0.0f ? (uint16_t) std::llround(
                                                  std::min(65535.0, std::max(0.0, (lp[i] - (double) mn) / (double) sc)))
                                            : (uint16_t) 0;
                row[4 + i] = q;
                if (q > row[4 + (size_t) best]) {
                    best = (int) i;
                }
            }
            for (uint32_t i = 0; i < n_vocab; ++i) {
                const double lr = (double) mn + (double) sc * (double) row[4 + i];
                k += std::exp(lr) * (lr - lp[i]);
            }
            const int32_t tok = ids[(size_t) (first + r + 1)];
            nll_me -= lp[(size_t) tok];
            nll_ref -= (double) mn + (double) sc * (double) row[4 + (size_t) tok];
            kls.push_back(k);
            out.scored += 1;
            int top = 0;
            for (uint32_t i = 1; i < n_vocab; ++i) {
                if (x[i] > x[(size_t) top]) {
                    top = (int) i;
                }
            }
            out.same += top == best ? 1 : 0;
            for (uint16_t v : row) {
                out.bytes.push_back((uint8_t) (v & 0xff));
                out.bytes.push_back((uint8_t) (v >> 8));
            }
        }
    }
    std::sort(kls.begin(), kls.end());
    double sum = 0.0;
    for (double k : kls) {
        sum += k;
    }
    out.kl     = sum / (double) kls.size();
    out.median = kls[kls.size() / 2];
    out.p99    = kls[(size_t) ((double) kls.size() * 0.99)];
    out.max    = kls.back();
    out.ppl     = std::exp(nll_me / (double) out.scored);
    out.ppl_ref = std::exp(nll_ref / (double) out.scored);
    return out;
}

void part_kld(q4::backend & be, uint32_t n_vocab, int64_t ctx) {
    const int32_t n_ctx = 12;
    std::vector<std::vector<int32_t>> chunks;
    chunks.push_back({ 5, 9, 13, 200, 7, 33, 88, 2, 61, 17, 40, 3 });
    chunks.push_back({ 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22 });
    (void) ctx;
    const kld_ref want = make_ref(be, chunks, n_vocab, n_ctx);
    const std::string path = tmp_dir() + "/ref.kld";
    write_bytes(path, want.bytes);

    q4::kld_options o;
    o.path   = path;
    o.chunk  = 512;
    o.save   = tmp_dir() + "/mine.kld";
    const q4::kld_result r = q4::run_kld(be, o);
    CHECKF(r.n_ctx == n_ctx && r.n_vocab == (int64_t) n_vocab && r.n_chunk == 2 && r.chunks == 2 && r.scored == 10,
           "geometry %lld/%lld/%lld, %lld chunks, %lld scored", (long long) r.n_ctx, (long long) r.n_vocab,
           (long long) r.n_chunk, (long long) r.chunks, (long long) r.scored);
    CHECKF(close(r.kl, want.kl), "mean KL %.17g, the logits' %.17g", r.kl, want.kl);
    CHECKF(close(r.median, want.median), "median %.17g vs %.17g", r.median, want.median);
    CHECKF(close(r.p99, want.p99), "p99 %.17g vs %.17g", r.p99, want.p99);
    CHECKF(close(r.max, want.max), "max %.17g vs %.17g", r.max, want.max);
    CHECKF(close(r.ppl, want.ppl) && close(r.ppl_ref, want.ppl_ref), "ppl %.17g / %.17g, the logits' %.17g / %.17g",
           r.ppl, r.ppl_ref, want.ppl, want.ppl_ref);
    CHECKF(r.same == want.same, "top-1 same %lld, the logits' %lld", (long long) r.same, (long long) want.same);
    std::printf("kld: %lld positions, mean %.9f, median %.9f, p99 %.9f, max %.9f; top-1 %lld/%lld; ppl %.6f vs "
                "%.6f\n",
                (long long) r.scored, r.kl, r.median, r.p99, r.max, (long long) r.same, (long long) r.scored, r.ppl,
                r.ppl_ref);

    // --chunks 1: the first chunk only, and the save holds just that chunk
    o.chunks = 1;
    o.save   = tmp_dir() + "/one.kld";
    const q4::kld_result r1 = q4::run_kld(be, o);
    CHECKF(r1.chunks == 1 && r1.scored == 5, "%lld chunks, %lld scored", (long long) r1.chunks, (long long) r1.scored);
    const std::vector<uint8_t> saved = read_bytes(o.save);
    CHECK(saved.size() == 8 + 12 + 1 * 12 * 4 + 5 * 644 * 2);
    CHECK(std::memcmp(saved.data(), "_logits_", 8) == 0);
    int32_t hd[3] = { 0, 0, 0 };
    std::memcpy(hd, saved.data() + 8, 12);
    CHECKF(hd[0] == n_ctx && hd[1] == (int32_t) n_vocab && hd[2] == 1, "saved header %d/%d/%d", hd[0], hd[1], hd[2]);
    CHECK(std::memcmp(saved.data() + 20, chunks[0].data(), 12 * 4) == 0);
    // every saved row dequantises to this test's own log-probabilities within one quantisation step
    const int64_t        first = n_ctx / 2, nrow = n_ctx - 1 - first;
    const std::vector<float> rows = logits_all(be, chunks[0]);
    std::vector<double>  lp;
    double               worst = 0.0;
    for (int64_t rr = 0; rr < nrow; ++rr) {
        const uint8_t * p = saved.data() + 8 + 12 + 12 * 4 + (size_t) rr * 644 * 2;
        uint16_t        w[4];
        for (int i = 0; i < 4; ++i) {
            w[i] = (uint16_t) (p[2 * i] | (p[2 * i + 1] << 8));
        }
        uint32_t us = (uint32_t) w[0] | ((uint32_t) w[1] << 16);
        uint32_t um = (uint32_t) w[2] | ((uint32_t) w[3] << 16);
        float    sc = 0.0f, mn = 0.0f;
        std::memcpy(&sc, &us, 4);
        std::memcpy(&mn, &um, 4);
        double l = 0.0;
        log_softmax(rows.data() + (size_t) (first + rr) * n_vocab, n_vocab, lp, l);
        double row_worst = 0.0;
        for (uint32_t i = 0; i < n_vocab; ++i) {
            const uint16_t q  = (uint16_t) (p[8 + 2 * i] | (p[9 + 2 * i] << 8));
            const double   lr = (double) mn + (double) sc * (double) q;
            row_worst         = std::max(row_worst, std::fabs(lr - lp[i]));
        }
        // one uint16 step is sc; a value clamps at the row's ends, so a little more than half a step can go there
        CHECKF(row_worst <= (double) std::fabs(sc) * 0.5 + 1e-6, "row %lld: %.3g off, a step of %.3g",
               (long long) rr, row_worst, (double) sc);
        worst = std::max(worst, row_worst);
    }
    std::printf("kld: --chunks 1 scored %lld rows; the save holds them, worst deviation %.3g\n", (long long) r1.scored,
                worst);

    // and the saved file reads back as a reference of its own (a round trip through both sides of the layout)
    q4::kld_options back;
    back.path = o.save;
    const q4::kld_result r2 = q4::run_kld(be, back);
    CHECKF(r2.kl < 1e-4, "the saved reference scores itself: KL %.3g", r2.kl);
    CHECKF(r2.scored == 5 && r2.chunks == 1, "%lld rows, %lld chunks", (long long) r2.scored, (long long) r2.chunks);

    // The token-only path should generate exactly the same rows across both chunk boundaries.
    q4::kld_options seed;
    seed.tokens_only = true;
    seed.path = tmp_dir() + "/ids.bin";
    seed.save = tmp_dir() + "/baseline.kld";
    std::vector<uint8_t> ids(want.bytes.begin(), want.bytes.begin() + 20 + chunks.size() * n_ctx * 4);
    std::memcpy(ids.data(), "_tokens_", 8);
    write_bytes(seed.path, ids);
    const auto baseline = q4::run_kld(be, seed);
    CHECK(baseline.scored == r.scored && baseline.chunks == r.chunks);
    CHECK(read_bytes(seed.save) == read_bytes(tmp_dir() + "/mine.kld"));
    CHECK(!refusal([&] { q4::run_kld(be, seed); }).empty());
    seed.save = tmp_dir() + "/invalid.kld";
    ids.push_back(0);
    write_bytes(seed.path, ids);
    CHECK(!refusal([&] { q4::run_kld(be, seed); }).empty());
    CHECK(!std::filesystem::exists(seed.save));

    // refusals: not a reference file, another vocabulary, past the context, cut short, a token out of range
    auto bad_file = [&](const std::vector<uint8_t> & b, const char * name) {
        const std::string p = tmp_dir() + "/" + name;
        write_bytes(p, b);
        q4::kld_options x;
        x.path = p;
        return refusal([&] { q4::run_kld(be, x); });
    };
    CHECK(!bad_file(std::vector<uint8_t>(want.bytes.begin(), want.bytes.begin() + 100), "cut.kld").empty());
    std::vector<uint8_t> junk = want.bytes;
    junk[0] = 'X';
    CHECK(!bad_file(junk, "junk.kld").empty());
    std::vector<uint8_t> other = want.bytes;
    int32_t              nv1   = (int32_t) n_vocab + 1;
    std::memcpy(other.data() + 12, &nv1, 4);
    CHECKF(bad_file(other, "vocab.kld").find("logits a row") != std::string::npos, "another vocabulary");
    std::vector<uint8_t> past = want.bytes;
    int32_t              big_ctx = (int32_t) ctx + 1;
    std::memcpy(past.data() + 8, &big_ctx, 4);
    CHECKF(bad_file(past, "past.kld").find("context") != std::string::npos, "past the context");
    std::vector<uint8_t> tok = want.bytes;
    int32_t              high = (int32_t) n_vocab + 5;
    std::memcpy(tok.data() + 20, &high, 4);
    CHECKF(bad_file(tok, "token.kld").find("outside the vocabulary") != std::string::npos, "a token out of range");
    std::printf("kld: refusals checked\n");
}

// --- --bench-lane -------------------------------------------------------------------------------------------------

void part_bench(const q4::model & m) {
    q4::bench_lane_options o;
    o.threads  = 2;
    o.n_tokens = 8;
    o.n_calls  = 2;
    const q4::bench_lane_result r = q4::run_bench_lane(m, o);
    CHECKF(r.layer >= 0 && r.layer < (int) m.hp().n_layer, "layer %d", r.layer);
    CHECK(r.n_expert == m.hp().n_expert && r.n_used == m.hp().n_expert_used[(size_t) r.layer]);
    CHECK(r.n_embd == (int64_t) m.hp().n_embd && r.n_ff == (int64_t) m.hp().n_ff_exp[(size_t) r.layer]);
    CHECK(r.bytes > 0 && r.n_tokens == 8);
    CHECKF(r.at.size() == 2, "%zu measures", r.at.size());
    for (const q4::bench_lane_measure & b : r.at) {
        CHECKF(b.decode_us > 0.0 && b.prefill_ms > 0.0 && b.tokens_s > 0.0, "%d threads: %.1f us, %.2f ms, %.1f t/s",
               b.threads, b.decode_us, b.prefill_ms, b.tokens_s);
    }
    if (r.at.size() == 2) {
        CHECK(r.at[0].threads == 1 && r.at[1].threads == 2);
        std::printf("bench: %s; layer %d, %u experts (%u a token), %llu bytes a token: 1 thread %.1f us/token, %.1f "
                    "t/s prefill; 2 threads %.1f us/token, %.1f t/s\n",
                    r.lane.c_str(), r.layer, r.n_expert, r.n_used, (unsigned long long) r.bytes, r.at[0].decode_us,
                    r.at[0].tokens_s, r.at[1].decode_us, r.at[1].tokens_s);
    }
    // a layer without routed experts is refused
    q4::bench_lane_options bad;
    bad.layer = (int) m.hp().n_layer + 3;
    CHECK(!refusal([&] { q4::run_bench_lane(m, bad); }).empty());
}

// --- --encode-image -----------------------------------------------------------------------------------------------

void part_image() {
    if (!exists(k_mmproj) || !exists(k_square)) {
        std::printf("image: skipped (no %s or %s)\n", k_mmproj.c_str(), k_square.c_str());
        return;
    }
    const std::vector<uint8_t> rgb = read_bytes(k_square);
    CHECK(rgb.size() == 64 * 64 * 3);

    // the raw RGB file with --size
    q4::encode_image_options o;
    o.mmproj     = k_mmproj;
    o.image      = k_square;
    o.width      = 64;
    o.height     = 64;
    o.dump_image = tmp_dir() + "/square.f32";
    o.n_threads  = 2;
    const q4::encode_image_result r = q4::run_encode_image(o);
    CHECKF(r.source.width == 64 && r.source.height == 64 && r.prepared.width == 64 && r.prepared.height == 64,
           "source %dx%d, prepared %dx%d", r.source.width, r.source.height, r.prepared.width, r.prepared.height);
    CHECKF(r.nx == 8 && r.ny == 8 && r.n_rows == 64 && r.n_embd == 64, "nx %d, ny %d, %lld rows of %d", r.nx, r.ny,
           (long long) r.n_rows, r.n_embd);
    CHECK(r.n_pos == 8 && r.p0 == 0);
    const std::vector<uint8_t> dump = read_bytes(o.dump_image);
    CHECKF(dump.size() == 64 * 64 * 4, "%zu bytes", dump.size());

    // the same picture in an MMI1 file, at text position 11.  This mode runs the tower alone - no text model, so no
    // vocabulary to ask for a position type - and a picture's rows still carry the multi-section (M-RoPE) positions:
    // (t, y, x, z) = (11, 11 + i / 8, 11 + i % 8, 0) for row i of the 8 x 8 grid, and the text after the picture
    // advances by max(nx, ny) = 8, not by the 64 rows a plain position would take.
    {
        std::vector<uint8_t> mmi = { 'M', 'M', 'I', '1' };
        auto put = [&](uint64_t v, int n) {
            for (int i = 0; i < n; ++i) {
                mmi.push_back((uint8_t) (v >> (8 * i)));
            }
        };
        put(1, 4);                                  // one picture
        put(11, 8);                                 // its first image token sits at text position 11
        put(64, 4);
        put(64, 4);
        mmi.insert(mmi.end(), rgb.begin(), rgb.end());
        const std::string path = tmp_dir() + "/square.mmi1";
        write_bytes(path, mmi);
        q4::encode_image_options o2 = o;
        o2.image                    = path;
        o2.width                    = 0;
        o2.height                   = 0;
        o2.dump_image               = tmp_dir() + "/square-mmi1.f32";
        const q4::encode_image_result r2 = q4::run_encode_image(o2);
        CHECKF(r2.p0 == 11 && r2.n_pos == 8, "p0 %d, n_pos %d", r2.p0, r2.n_pos);
        CHECKF(r2.n_rows == 64 && r2.pos.size() == (size_t) r2.n_rows * 4, "%lld rows, %zu position values",
               (long long) r2.n_rows, r2.pos.size());
        int bad = 0;
        for (int64_t i = 0; i < r2.n_rows && (size_t) (i * 4 + 3) < r2.pos.size(); ++i) {
            const int32_t * p = r2.pos.data() + i * 4;
            if (p[0] != 11 || p[1] != 11 + (int32_t) (i / 8) || p[2] != 11 + (int32_t) (i % 8) || p[3] != 0) {
                ++bad;
            }
        }
        CHECKF(bad == 0, "%d rows are not at their M-RoPE position", bad);
        CHECK(read_bytes(o2.dump_image) == dump);   // (where the picture sits does not change its rows)
    }

    // the tower's own rows for the same picture: the dump is those, bit for bit (the mode adds no arithmetic of
    // its own beyond the resize and the encode)
    {
        const auto               mp = q4::mmproj::load(k_mmproj);
        q4::vision_options       vo;
        vo.n_threads = 2;
        q4::vision_tower         tw(*mp, vo);
        q4::rgb_image            pic;
        pic.width  = 64;
        pic.height = 64;
        pic.rgb    = rgb;
        const q4::vision_output  rows = tw.encode(tw.prepare(pic), 0);
        CHECK(rows.embd.size() * 4 == dump.size());
        CHECKF(std::memcmp(rows.embd.data(), dump.data(), dump.size()) == 0, "the dump is not the tower's rows");
    }

    // the golden (tests/maya-core/vision/square.q4o: libmtmd's own rows, chunk0.embd): within the float noise the
    // vision fixture's README bars (about 2e-4 relative; this tower's own order is not ggml's)
    if (exists(k_golden)) {
        const q4o::file          f = q4o::read(k_golden);
        const std::vector<float> g = f.at("chunk0.embd").f32();
        CHECK(g.size() == (size_t) r.n_rows * (size_t) r.n_embd);
        double top = 0.0, worst = 0.0;
        for (float v : g) {
            top = std::max(top, (double) std::fabs((double) v));
        }
        for (size_t i = 0; i < g.size() && i < dump.size() / 4; ++i) {
            uint32_t u = 0;
            std::memcpy(&u, dump.data() + 4 * i, 4);
            float v = 0.0f;
            std::memcpy(&v, &u, 4);
            worst = std::max(worst, (double) std::fabs((double) v - (double) g[i]));
        }
        CHECKF(worst <= 1e-3 * std::max(1.0, top), "the golden: worst %.3g, its largest value %.3g", worst, top);
        std::printf("image: the golden, worst %.3g against its largest value %.3g\n", worst, top);
    }

    // the same picture as MMI1 (the server's picture file): the same rows
    std::vector<uint8_t> mmi = { 'M', 'M', 'I', '1', 1, 0, 0, 0 };
    auto put64 = [&mmi](int64_t v) {
        for (int i = 0; i < 8; ++i) {
            mmi.push_back((uint8_t) ((uint64_t) v >> (8 * i)));
        }
    };
    auto put32 = [&mmi](int32_t v) {
        for (int i = 0; i < 4; ++i) {
            mmi.push_back((uint8_t) ((uint32_t) v >> (8 * i)));
        }
    };
    put64(0);
    put32(64);
    put32(64);
    mmi.insert(mmi.end(), rgb.begin(), rgb.end());
    const std::string mmi_path = tmp_dir() + "/square.mmi1";
    write_bytes(mmi_path, mmi);
    q4::encode_image_options o2 = o;
    o2.image                   = mmi_path;
    o2.width                   = 0;
    o2.height                  = 0;
    o2.dump_image              = tmp_dir() + "/square_mmi.f32";
    const q4::encode_image_result r2 = q4::run_encode_image(o2);
    CHECK(r2.source.width == 64 && r2.n_rows == r.n_rows && r2.n_embd == r.n_embd);
    CHECKF(read_bytes(o2.dump_image) == dump, "an MMI1 picture gives other rows");

    // refusals: no --size for a raw file, a file of another size, no --mmproj, no --dump-image
    q4::encode_image_options bad = o;
    bad.width = bad.height = 0;
    CHECK(!refusal([&] { q4::run_encode_image(bad); }).empty());
    bad       = o;
    bad.width = 128;
    bad.height = 128;
    CHECK(!refusal([&] { q4::run_encode_image(bad); }).empty());
    bad    = o;
    bad.mmproj.clear();
    CHECK(!refusal([&] { q4::run_encode_image(bad); }).empty());
    bad    = o;
    bad.dump_image.clear();
    CHECK(!refusal([&] { q4::run_encode_image(bad); }).empty());
    std::printf("image: 64x64 -> %lld rows of %d in %.1f ms (%.1f ms warm); the dump is the tower's rows and the "
                "MMI1 path gives it again\n",
                (long long) r.n_rows, r.n_embd, r.ms, r.ms_warm);
}

}  // namespace

int main() {
    const auto t0 = std::chrono::steady_clock::now();
    std::error_code ec;
    if (!exists(k_model)) {
        std::printf("test_qmodes: skipped (no %s: run tools/qwen4/make_tiny_gguf.py)\n", k_model.c_str());
        part_image();  // (the tower needs no text model)
        std::filesystem::remove_all(tmp_dir(), ec);
        return g_fail ? 1 : 0;
    }
    try {
        const std::unique_ptr<q4::model> m = q4::model::load(k_model);
        q4::cpu_backend_options          bo;
        bo.n_threads = 2;
        bo.n_ctx     = 64;
        bo.n_seq_max = 2;
        std::unique_ptr<q4::backend> be = q4::make_cpu_backend(*m, bo);
        g_ran = true;
        part_ppl(*be, m->hp().n_vocab);
        part_kld(*be, m->hp().n_vocab, bo.n_ctx);
        part_bench(*m);
        part_image();
    } catch (const std::exception & e) {
        std::fprintf(stderr, "FAIL: exception: %s\n", e.what());
        ++g_fail;
    }
    std::filesystem::remove_all(tmp_dir(), ec);
    std::printf("runtime: %.2f s\n", std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
    if (g_fail) {
        std::fprintf(stderr, "test_qmodes: %d of %d check(s) failed\n", g_fail, g_checks);
        return 1;
    }
    if (g_checks == 0) {
        std::printf("test_qmodes: no fixture was there, so 0 checks ran (see the header for the fixtures)\n");
        return 0;
    }
    std::printf("test_qmodes: %d checks passed%s\n", g_checks, g_ran ? "" : " (the vision tower alone)");
    return 0;
}
