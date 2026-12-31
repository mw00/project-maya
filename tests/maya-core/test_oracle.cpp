// Project Maya - qwen4moe
// Specification: llama.cpp PR #33626 (commit c1ba741d), MIT - the dumps compared here are llama.cpp's own, written by
// tools/qwen4/oracle/q4_oracle.cpp and described in tests/maya-core/oracle/README.md.
//
// test_oracle: the CPU reference (maya-core/q4_ref.cpp) against every llama.cpp dump in tests/maya-core/oracle/
// (docs/QWEN4MOE_PLAN.md 1.3, 3.2 and section 5). Every comparison is teacher-forced: the oracle's tokens and
// positions are fed in the oracle's call sizes, and the MTP block gets the oracle's hidden rows.
//   batch        the logits of all 40 rows, and every named tensor of batch.q4o (MoE router, QSA scores, picks and
//                cell selection, PLE) and of batch_probe.q4o (the per-op activations at positions 0, 17 and 39)
//                against the reference's dumps of the same names
//   decode       16 tokens, then one token per call
//   chunked      calls of 5 tokens (n_ubatch 5)
//   seq2         two sequences in one engine, in the oracle's calls
//   state        seq_save after the prompt, the tail decoded in the same engine and in a fresh one after seq_load
//   long         as batch, for the 64-token prompt of long.q4o (sparse, conv): its logits and every-position records,
//                with long.q4o's own QSA picks at near-ties
//   cut          a restore point inside a QSA pool (seq_save / seq_load, what the CPU backend's rp_take /
//                seq_restore hold) where llama.cpp cuts a draft with llama_memory_seq_rm, then other tokens (the
//                cell the cut falls on and the next one change); the restored tail must equal the reference's run
//                without the cut bit for bit, its QSA records too, and the scores of the pools the cut rebuilt
//                must meet the oracle's
//   mtp         the MTP block against a LLAMA_CONTEXT_TYPE_MTP context: the trunk's hidden rows, the catch-up logits
//                of every prompt token and the three draft steps fed the oracle's hidden rows, and the draft of
//                ref_engine::mtp_draft
//   batch_fa     flash attention on, and batch_kvf16 / batch_kvbf16 / batch_kvq8_0 an F16 / BF16 / Q8_0 K/V cache:
//                llama.cpp stores K, V and the indexer keys in that type; the reference rounds them through F16 or
//                Q8_0 when written (ref_options.kv_type) and keeps them in F32 for the BF16 cache, which it does not
//                model, so each has a bar of its own
//   q4tiny-wide  and its 15 quantized copies: the logits at the probe positions. ggml rounds the activations of a
//                BF16 or quantized weight to its vec_dot_type (BF16, Q8_0, Q8_1, Q8_K); the reference runs with the
//                same rounding (ref_options.act_round), and every weight type has a bar of its own
//   q4tiny-conv  (converter-typed BF16), its 5 llama-quantize copies and q4tiny-fp8 (the F8_E4M3 n-gram table): a
//                weight class each (weight_class), whose logits, intermediates and MTP groups have their own bars
// A logits line names the row holding the largest share of the squared error (one row holding most of it is a
// flipped choice). In the mtp catch-up one row that fails its bar on its own while the reference's MTP router is at
// a near-tie is shown, not judged.
// Bars (tests/maya-core/oracle/bars.json, each with the measured value that justified it), per group of comparisons:
// rel = max |ref - oracle| / max |oracle|, NMSE = sum (ref - oracle)^2 / sum oracle^2 over the compared values.
// Logits of F32 or F16 weights with an F32 cache must also meet rel <= 1e-4 (plan 3.2). The top-1 token must agree
// wherever the oracle's top-1/top-2 margin is above top1_margin (1e-3, plan section 5).
// QSA selections and MoE expert choices must be equal sets, except at a swap at the cut between pools (experts) whose
// score is within a tolerance of the k-th one (a near-tie: for experts 2 x the router's bar x the row's largest
// probability). At a QSA near-tie the reference continues with the
// oracle's selection (ref_engine::set_qsa_select): in every run, a token of a sequence that replays the batch
// prompt keeps the pools batch.q4o picked at its position (long.q4o's for the long prompt). A self-check on the batch run shows that forcing the
// oracle's picks everywhere changes no bit where they agree, and that a forced selection is the one used.
// A dump this test does not compare, or a record of a dump it does not read, fails the test, so a new dump cannot be
// skipped silently. A variant without bench/qwen4moe/<variant>.gguf is skipped with a note; a file that is not the
// one the dumps were made from (sha256 in bars.json) fails.
// Usage: test_oracle [--measure] [--oracle DIR]
//   from the repository root, as ctest runs it. --measure also prints the worst value of every group as JSON (to
//   justify the bars in bars.json); --oracle reads DIR/<variant>/*.q4o instead of the committed dumps (e.g. a run
//   of q4_oracle --intermediates all; its extra records then fail as not compared or without a bar).

#include "q4_gguf.h"
#include "q4_model.h"
#include "q4_ref.h"
#include "q4o.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <exception>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iterator>
#include <limits>
#include <map>
#include <memory>
#include <numeric>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using vecf = std::vector<float>;
using veci = std::vector<int32_t>;
using clk  = std::chrono::steady_clock;

constexpr double k_inf = std::numeric_limits<double>::infinity();

std::string       g_oracle_dir = "tests/maya-core/oracle";  // --oracle
const std::string k_bars_path  = "tests/maya-core/oracle/bars.json";
const std::string k_bench_dir  = "bench/qwen4moe";

int  g_fail    = 0;
bool g_measure = false;

void fail(const char * fmt, ...) {
    std::va_list ap;
    va_start(ap, fmt);
    std::fprintf(stderr, "FAIL ");
    std::vfprintf(stderr, fmt, ap);
    std::fprintf(stderr, "\n");
    va_end(ap);
    ++g_fail;
}

std::string fmt(const char * f, ...) {
    char         buf[1024];
    std::va_list ap;
    va_start(ap, f);
    std::vsnprintf(buf, sizeof(buf), f, ap);
    va_end(ap);
    return buf;
}

double seconds_since(clk::time_point t0) {
    return std::chrono::duration<double>(clk::now() - t0).count();
}

bool exists(const std::string & p) {
    std::error_code ec;
    return std::filesystem::exists(p, ec);
}

std::string read_text(const std::string & path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) {
        return std::string();
    }
    std::ostringstream s;
    s << f.rdbuf();
    return s.str();
}

// ---------------------------------------------------------------------------------------------------------------
// a small JSON reader for bars.json: objects, arrays, strings, numbers, true, false, null

struct jv {
    enum kind_t { j_null, j_bool, j_num, j_str, j_arr, j_obj } kind = j_null;
    bool                     b   = false;
    double                   num = 0.0;
    std::string              s;
    std::vector<jv>          items;  // array values, or object values
    std::vector<std::string> keys;   // object keys

    const jv * get(const std::string & k) const {
        for (size_t i = 0; i < keys.size(); ++i) {
            if (keys[i] == k) {
                return &items[i];
            }
        }
        return nullptr;
    }
};

class json_parser {
public:
    explicit json_parser(const std::string & t) : t_(t) {}

    jv parse() {
        jv v = value();
        ws();
        if (p_ != t_.size()) {
            error("text after the value");
        }
        return v;
    }

private:
    const std::string & t_;
    size_t              p_ = 0;

    [[noreturn]] void error(const char * what) const {
        throw std::runtime_error(std::string("json: ") + what + " at byte " + std::to_string(p_));
    }
    void ws() {
        while (p_ < t_.size() && (t_[p_] == ' ' || t_[p_] == '\t' || t_[p_] == '\n' || t_[p_] == '\r')) {
            ++p_;
        }
    }
    bool eat(char c) {
        ws();
        if (p_ < t_.size() && t_[p_] == c) {
            ++p_;
            return true;
        }
        return false;
    }
    std::string str() {
        if (!eat('"')) {
            error("a string is needed");
        }
        std::string o;
        while (true) {
            if (p_ >= t_.size()) {
                error("an unterminated string");
            }
            const char c = t_[p_++];
            if (c == '"') {
                return o;
            }
            if (c != '\\') {
                o += c;
                continue;
            }
            if (p_ >= t_.size()) {
                error("an unterminated escape");
            }
            const char e = t_[p_++];
            switch (e) {
                case '"': o += '"'; break;
                case '\\': o += '\\'; break;
                case '/': o += '/'; break;
                case 'b': o += '\b'; break;
                case 'f': o += '\f'; break;
                case 'n': o += '\n'; break;
                case 'r': o += '\r'; break;
                case 't': o += '\t'; break;
                case 'u': {
                    if (p_ + 4 > t_.size()) {
                        error("a short \\u escape");
                    }
                    const uint32_t c1 = (uint32_t) std::stoul(t_.substr(p_, 4), nullptr, 16);
                    p_ += 4;
                    if (c1 >= 0x80) {
                        error("only ASCII \\u escapes are read");
                    }
                    o += (char) c1;
                    break;
                }
                default: error("an unknown escape");
            }
        }
    }
    jv value() {
        ws();
        if (p_ >= t_.size()) {
            error("a value is needed");
        }
        jv v;
        const char c = t_[p_];
        if (c == '{') {
            ++p_;
            v.kind = jv::j_obj;
            if (eat('}')) {
                return v;
            }
            do {
                v.keys.push_back(str());
                if (!eat(':')) {
                    error("':' is needed");
                }
                v.items.push_back(value());
            } while (eat(','));
            if (!eat('}')) {
                error("'}' is needed");
            }
        } else if (c == '[') {
            ++p_;
            v.kind = jv::j_arr;
            if (eat(']')) {
                return v;
            }
            do {
                v.items.push_back(value());
            } while (eat(','));
            if (!eat(']')) {
                error("']' is needed");
            }
        } else if (c == '"') {
            v.kind = jv::j_str;
            v.s    = str();
        } else if (t_.compare(p_, 4, "true") == 0) {
            p_ += 4;
            v.kind = jv::j_bool;
            v.b    = true;
        } else if (t_.compare(p_, 5, "false") == 0) {
            p_ += 5;
            v.kind = jv::j_bool;
        } else if (t_.compare(p_, 4, "null") == 0) {
            p_ += 4;
        } else {
            const char * b = t_.c_str() + p_;
            char *       e = nullptr;
            v.num          = std::strtod(b, &e);
            if (e == b) {
                error("a value is needed");
            }
            p_ += (size_t) (e - b);
            v.kind = jv::j_num;
        }
        return v;
    }
};

// ---------------------------------------------------------------------------------------------------------------
// SHA-256 (FIPS 180-4), to check that a GGUF is the file the dumps were made from

class sha256 {
public:
    sha256() {
        static const uint32_t h0[8] = { 0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a,
                                        0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19 };
        std::memcpy(h_, h0, sizeof(h_));
    }

    void update(const unsigned char * p, size_t n) {
        bytes_ += n;
        while (n > 0) {
            if (nbuf_ == 0 && n >= 64) {
                block(p);
                p += 64;
                n -= 64;
                continue;
            }
            const size_t k = std::min(n, 64 - nbuf_);
            std::memcpy(buf_ + nbuf_, p, k);
            nbuf_ += k;
            p += k;
            n -= k;
            if (nbuf_ == 64) {
                block(buf_);
                nbuf_ = 0;
            }
        }
    }

    std::string hex() {
        const uint64_t bits = bytes_ * 8;
        unsigned char  pad[72];
        size_t         np = 0;
        pad[np++]         = 0x80;
        while ((nbuf_ + np) % 64 != 56) {
            pad[np++] = 0;
        }
        for (int i = 7; i >= 0; --i) {
            pad[np++] = (unsigned char) (bits >> (8 * i));
        }
        update(pad, np);
        static const char * d = "0123456789abcdef";
        std::string         s;
        for (uint32_t w : h_) {
            for (int i = 7; i >= 0; --i) {
                s += d[(w >> (4 * i)) & 0xF];
            }
        }
        return s;
    }

private:
    uint32_t      h_[8];
    unsigned char buf_[64];
    size_t        nbuf_  = 0;
    uint64_t      bytes_ = 0;

    static uint32_t rotr(uint32_t x, int n) { return (x >> n) | (x << (32 - n)); }

    void block(const unsigned char * p) {
        static const uint32_t K[64] = {
            0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
            0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
            0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
            0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
            0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
            0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
            0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
            0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
        };
        uint32_t w[64];
        for (int i = 0; i < 16; ++i) {
            w[i] = (uint32_t) p[4 * i] << 24 | (uint32_t) p[4 * i + 1] << 16 | (uint32_t) p[4 * i + 2] << 8 |
                   (uint32_t) p[4 * i + 3];
        }
        for (int i = 16; i < 64; ++i) {
            const uint32_t s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
            const uint32_t s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
            w[i]              = w[i - 16] + s0 + w[i - 7] + s1;
        }
        uint32_t a = h_[0], b = h_[1], c = h_[2], d = h_[3], e = h_[4], f = h_[5], g = h_[6], h = h_[7];
        for (int i = 0; i < 64; ++i) {
            const uint32_t S1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
            const uint32_t ch = (e & f) ^ (~e & g);
            const uint32_t t1 = h + S1 + ch + K[i] + w[i];
            const uint32_t S0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
            const uint32_t mj = (a & b) ^ (a & c) ^ (b & c);
            const uint32_t t2 = S0 + mj;
            h                 = g;
            g                 = f;
            f                 = e;
            e                 = d + t1;
            d                 = c;
            c                 = b;
            b                 = a;
            a                 = t1 + t2;
        }
        h_[0] += a;
        h_[1] += b;
        h_[2] += c;
        h_[3] += d;
        h_[4] += e;
        h_[5] += f;
        h_[6] += g;
        h_[7] += h;
    }
};

std::string sha256_file(const std::string & path) {
    std::FILE * fp = std::fopen(path.c_str(), "rb");
    if (fp == nullptr) {
        return std::string();
    }
    sha256                     h;
    std::vector<unsigned char> buf((size_t) 1 << 20);
    size_t                     n;
    while ((n = std::fread(buf.data(), 1, buf.size(), fp)) > 0) {
        h.update(buf.data(), n);
    }
    const bool err = std::ferror(fp) != 0;
    std::fclose(fp);
    return err ? std::string() : h.hex();
}

// ---------------------------------------------------------------------------------------------------------------
// bars

struct bar {
    double      rel       = -1.0;  // < 0: not set
    double      nmse      = -1.0;
    double      meas_rel  = -1.0;  // the measured value that justified it
    double      meas_nmse = -1.0;
    std::string meas_at;
};

struct settings {
    bool                               loaded      = false;
    double                             top1_margin = 1e-3;
    double                             plan_rel    = 1e-4;  // plan 3.2: F32/F16 weights with an F32 cache
    std::map<std::string, double>      qsa_tie_rel;          // per K/V cache type ("f32", "f16")
    double                             moe_tie_rel = 0.0;
    double                             mtp_tie_gap = 0.0;  // the MTP router's near-tie where ggml rounds activations
    std::map<std::string, bar>         bars;
    std::map<std::string, std::string> models;  // GGUF file -> the sha256 the dumps were made from
};

settings g_set;

double num_of(const jv * v, double dflt) {
    return v != nullptr && v->kind == jv::j_num ? v->num : dflt;
}

void load_settings() {
    const std::string text = read_text(k_bars_path);
    if (text.empty()) {
        fail("%s is missing or empty", k_bars_path.c_str());
        return;
    }
    jv root;
    try {
        root = json_parser(text).parse();
    } catch (const std::exception & ex) {
        fail("%s: %s", k_bars_path.c_str(), ex.what());
        return;
    }
    const jv * fmt_v = root.get("format");
    if (fmt_v == nullptr || fmt_v->s != "q4oracle-bars-1") {
        fail("%s: format is not q4oracle-bars-1", k_bars_path.c_str());
        return;
    }
    g_set.top1_margin = num_of(root.get("top1_margin"), -1.0);
    g_set.plan_rel    = num_of(root.get("plan_rel_f32"), -1.0);
    g_set.moe_tie_rel = num_of(root.get("moe_tie_rel"), -1.0);
    g_set.mtp_tie_gap = num_of(root.get("mtp_tie_gap"), -1.0);
    if (g_set.top1_margin < 0 || g_set.plan_rel < 0 || g_set.moe_tie_rel < 0 || g_set.mtp_tie_gap < 0) {
        fail("%s: top1_margin, plan_rel_f32, moe_tie_rel and mtp_tie_gap are needed", k_bars_path.c_str());
    }
    if (const jv * q = root.get("qsa_tie_rel"); q != nullptr && q->kind == jv::j_obj) {
        for (size_t i = 0; i < q->keys.size(); ++i) {
            g_set.qsa_tie_rel[q->keys[i]] = num_of(&q->items[i], -1.0);
        }
    }
    if (const jv * ms = root.get("models"); ms != nullptr && ms->kind == jv::j_obj) {
        for (size_t i = 0; i < ms->keys.size(); ++i) {
            g_set.models[ms->keys[i]] = ms->items[i].s;
        }
    }
    const jv * bs = root.get("bars");
    if (bs == nullptr || bs->kind != jv::j_obj) {
        fail("%s: no \"bars\" object", k_bars_path.c_str());
        return;
    }
    for (size_t i = 0; i < bs->keys.size(); ++i) {
        const jv & e = bs->items[i];
        bar        b;
        b.rel  = num_of(e.get("rel"), -1.0);
        b.nmse = num_of(e.get("nmse"), -1.0);
        if (const jv * m = e.get("measured"); m != nullptr) {
            b.meas_rel  = num_of(m->get("rel"), -1.0);
            b.meas_nmse = num_of(m->get("nmse"), -1.0);
            if (const jv * at = m->get("at"); at != nullptr) {
                b.meas_at = at->s;
            }
        }
        if (b.rel < 0 || b.nmse < 0 || b.meas_rel < 0 || b.meas_nmse < 0) {
            fail("%s: bar %s needs rel, nmse and the measured rel and nmse", k_bars_path.c_str(), bs->keys[i].c_str());
        }
        g_set.bars[bs->keys[i]] = b;
    }
    g_set.loaded = true;
}

// ---------------------------------------------------------------------------------------------------------------
// comparisons

struct stats {
    size_t n       = 0;
    double max_abs = 0.0;
    double max_o   = 0.0;  // max |oracle|
    double se      = 0.0;  // sum (ref - oracle)^2
    double so      = 0.0;  // sum oracle^2
    bool   bad     = false;  // a size mismatch, or a value that is not finite

    double rel() const { return bad ? k_inf : (max_o > 0.0 ? max_abs / max_o : max_abs); }
    double nmse() const { return bad ? k_inf : (so > 0.0 ? se / so : se); }
};

void accumulate(stats & s, const float * ref, const float * ora, size_t n) {
    s.n += n;
    for (size_t i = 0; i < n; ++i) {
        const double r = ref[i], o = ora[i];
        if (!std::isfinite(r) || !std::isfinite(o)) {
            s.bad = true;
            continue;
        }
        const double d = r - o;
        s.max_abs      = std::max(s.max_abs, std::fabs(d));
        s.max_o        = std::max(s.max_o, std::fabs(o));
        s.se += d * d;
        s.so += o * o;
    }
}

stats measure(const vecf & ref, const vecf & ora) {
    stats s;
    if (ref.size() != ora.size()) {
        s.bad = true;
        s.n   = std::max(ref.size(), ora.size());
        return s;
    }
    accumulate(s, ref.data(), ora.data(), ref.size());
    return s;
}

// the worst value of each group in this run
struct worst {
    double      rel = 0.0, nmse = 0.0;
    std::string rel_at, nmse_at;
    int         n = 0;
};

std::map<std::string, worst> g_worst;
int                          g_n_cmp = 0;

// one comparison: a line, and a failure when a bar is exceeded or missing
bool judge(const std::string & variant, const std::string & run, const std::string & tensor, const std::string & group,
           const stats & s, const std::string & extra = std::string()) {
    ++g_n_cmp;
    const auto it  = g_set.bars.find(group);
    const bar *  b = it != g_set.bars.end() ? &it->second : nullptr;
    const bool  ok = b != nullptr && !s.bad && s.rel() <= b->rel && s.nmse() <= b->nmse;
    std::printf("  %-21s %-11s %-30s max_abs %-9.3g rel %-9.3g nmse %-9.3g", variant.c_str(), run.c_str(),
                tensor.c_str(), s.bad ? k_inf : s.max_abs, s.rel(), s.nmse());
    if (b != nullptr) {
        std::printf(" bar %-7.2g %-7.2g", b->rel, b->nmse);
    } else {
        std::printf(" bar (none)       ");
    }
    std::printf(" [%s]%s%s%s\n", group.c_str(), extra.empty() ? "" : " ", extra.c_str(), ok ? "" : "  <-- FAIL");

    worst &           w  = g_worst[group];
    const std::string at = variant + " " + run + " " + tensor;
    ++w.n;
    if (s.rel() > w.rel || w.rel_at.empty()) {
        w.rel    = s.rel();
        w.rel_at = at;
    }
    if (s.nmse() > w.nmse || w.nmse_at.empty()) {
        w.nmse    = s.nmse();
        w.nmse_at = at;
    }
    if (!ok) {
        if (b == nullptr) {
            fail("%s %s %s: no bar for group %s in %s", variant.c_str(), run.c_str(), tensor.c_str(), group.c_str(),
                 k_bars_path.c_str());
        } else {
            fail("%s %s %s: rel %.3g (bar %.3g), nmse %.3g (bar %.3g) [%s]%s%s", variant.c_str(), run.c_str(),
                 tensor.c_str(), s.rel(), b->rel, s.nmse(), b->nmse, group.c_str(), extra.empty() ? "" : " ",
                 extra.c_str());
        }
    }
    return ok;
}

int32_t argmax(const float * x, int64_t n) {
    int32_t best = 0;
    for (int64_t i = 1; i < n; ++i) {
        if (x[i] > x[best]) {
            best = (int32_t) i;
        }
    }
    return best;
}

// the oracle's margin between its largest and second largest value
double top_margin(const float * x, int64_t n) {
    double a = -k_inf, b = -k_inf;
    for (int64_t i = 0; i < n; ++i) {
        const double v = x[i];
        if (v > a) {
            b = a;
            a = v;
        } else if (v > b) {
            b = v;
        }
    }
    return a - b;
}

// logits: the bars of the group, and the top-1 token wherever the oracle's top-1/top-2 margin is above top1_margin
// (plan section 5)
void compare_logits(const std::string & variant, const std::string & run, const std::string & tensor,
                    const std::string & group, const vecf & ref, const vecf & ora, int64_t V,
                    const veci & row_pos = veci()) {
    const stats s       = measure(ref, ora);
    int         checked = 0, agree = 0;
    std::string bad;
    double      worst_se = 0.0;  // the row with the largest squared error: one row holding most of it is a flip
    int64_t     worst_p  = -1;
    if (!s.bad && V > 0) {
        const int64_t rows = (int64_t) ora.size() / V;
        for (int64_t r = 0; r < rows; ++r) {
            const float * o = ora.data() + r * V;
            double        row_se = 0.0;
            for (int64_t i = 0; i < V; ++i) {
                const double e = (double) ref[(size_t) (r * V + i)] - (double) o[i];
                row_se += e * e;
            }
            if (row_se > worst_se) {
                worst_se = row_se;
                worst_p  = r < (int64_t) row_pos.size() ? row_pos[(size_t) r] : r;
            }
            const double  m = top_margin(o, V);
            if (m <= g_set.top1_margin) {
                continue;
            }
            const int32_t a = argmax(ref.data() + r * V, V), b = argmax(o, V);
            const int64_t p = r < (int64_t) row_pos.size() ? row_pos[(size_t) r] : r;
            ++checked;
            if (a == b) {
                ++agree;
            } else {
                bad += fmt(" row %lld: %d vs oracle %d (margin %.3g);", (long long) p, a, b, m);
            }
        }
    }
    std::string extra = fmt("top-1 %d/%d above %.2g", agree, checked, g_set.top1_margin);
    if (worst_p >= 0 && s.se > 0.0 && (int64_t) ora.size() > V) {
        extra += fmt(", worst row %lld (%.0f%% of the squared error)", (long long) worst_p, 100.0 * worst_se / s.se);
    }
    judge(variant, run, tensor, group, s, extra);
    if (agree != checked) {
        fail("%s %s %s: top-1 differs where the oracle's margin is above %.3g:%s", variant.c_str(), run.c_str(),
             tensor.c_str(), g_set.top1_margin, bad.c_str());
    }
    // the plan's ceiling for F32 and F16 weights with an F32 cache (3.2)
    if (group == "logits/F32" || group == "logits/F16" || group == "mtp/F32") {
        if (!(s.rel() <= g_set.plan_rel)) {
            fail("%s %s %s: rel %.3g is above the plan's %.3g for F32/F16 weights with an F32 cache", variant.c_str(),
                 run.c_str(), tensor.c_str(), s.rel(), g_set.plan_rel);
        }
    }
}

// ---------------------------------------------------------------------------------------------------------------
// the dumps

struct dump {
    std::string           variant, run, path;
    q4o::file             f;
    std::set<std::string> read;  // records the test used
    enum class state { pending, compared, skipped } st = state::pending;

    bool                has(const std::string & n) const { return f.has(n); }
    const q4o::record & at(const std::string & n) {
        read.insert(n);
        return f.at(n);
    }
    vecf    f32(const std::string & n) { return at(n).f32(); }
    veci    i32(const std::string & n) { return at(n).i32(); }
    int32_t cfg(const std::string & n) {
        const q4o::record & r = at("cfg." + n);
        if (r.numel() != 1) {
            throw std::runtime_error("cfg." + n + " is not a scalar");
        }
        return (int32_t) r.at(0);
    }
    // every cfg.* record, read
    void read_cfg() {
        for (const q4o::record & r : f.records) {
            if (r.name.rfind("cfg.", 0) == 0) {
                read.insert(r.name);
            }
        }
    }
};

// the reference's dumps of one run: every occurrence of every name, in order
struct ref_tensor_copy {
    std::array<int64_t, 4> ne{};
    vecf                   data;
};

struct ref_dumps {
    std::map<std::string, std::vector<ref_tensor_copy>> by_name;

    q4::ref_dump_fn fn() {
        return [this](const q4::ref_tensor & t) {
            ref_tensor_copy c;
            for (int i = 0; i < 4; ++i) {
                c.ne[(size_t) i] = t.ne[i];
            }
            const int64_t n = t.ne[0] * t.ne[1] * t.ne[2] * t.ne[3];
            c.data.assign(t.data, t.data + n);
            by_name[t.name].push_back(std::move(c));
        };
    }
};

// ---------------------------------------------------------------------------------------------------------------
// one variant

// the QSA selections of the batch run (batch.q4o), by layer and position: the visible pools picked (sorted) and the
// scores of the visible pools
struct qsa_oracle {
    veci                             prompt;  // the run's tokens, at positions 0 .. T-1
    std::string                      src = "batch.q4o";  // the dump they come from
    std::map<int, std::vector<veci>> picks;
    std::map<int, std::vector<vecf>> scores;
};

struct variant_ctx {
    std::string       variant;
    std::string       wtype;  // weight type of the file: F32, or the quantization of a q4tiny-wide copy
    const q4::model * m = nullptr;
    int64_t           V = 0;
    qsa_oracle        qsa;
    qsa_oracle        qsa_long;  // long.q4o's selections: the long run and the cut replay its prompt
};

q4::ref_options opts(int32_t n_ubatch, bool mtp = false) {
    q4::ref_options o;
    o.n_threads = 2;
    o.n_ubatch  = (uint32_t) n_ubatch;
    o.mtp       = mtp;
    o.act_round = true;  // ggml-cpu's activation rounding of BF16 and quantized weights (none for F32 and F16)
    return o;
}

// The reference options of a dump: its micro-batch, MTP, and its K/V cache type. llama.cpp stores K, V and the
// indexer keys in cfg.type_k / cfg.type_v; the reference rounds them when it has that type (F16, Q8_0) and keeps
// them in F32 for an F32 cache and for BF16, which it does not model (ref_options.kv_type).
q4::ref_options opts(dump & d, bool mtp = false) {
    d.read_cfg();
    const int32_t tk = d.cfg("type_k"), tv = d.cfg("type_v");
    if (tk != tv) {
        fail("%s: K cache type %d and V cache type %d differ", d.path.c_str(), tk, tv);
    }
    q4::ref_options o = opts(d.cfg("n_ubatch"), mtp);
    if (tk == 1 || tk == 8) {  // F16, Q8_0
        o.kv_type = (uint32_t) tk;
    } else if (tk != 0 && tk != 30) {  // F32, BF16 (the reference keeps BF16 in F32)
        fail("%s: unsupported K/V cache type %d", d.path.c_str(), tk);
    }
    return o;
}

// the weight class of a variant, which names its groups: F32 (full, sparse, split, wide, dense), the quantization of
// a q4tiny-wide copy, "conv" (the converter-typed BF16 file), "conv-<TYPE>" (its llama-quantize copies), "fp8" (BF16
// with the F8_E4M3 n-gram table)
std::string weight_class(const std::string & variant) {
    if (variant.rfind("q4tiny-wide-", 0) == 0) {
        return variant.substr(12);
    }
    if (variant == "q4tiny-conv" || variant == "q4tiny-fp8" || variant.rfind("q4tiny-conv-", 0) == 0) {
        return variant.substr(7);
    }
    return "F32";
}

std::string kv_name(int32_t t) {
    switch (t) {
        case 0: return "f32";
        case 1: return "f16";
        case 8: return "q8_0";
        case 30: return "bf16";
        default: return "type" + std::to_string(t);
    }
}

// the group of a logits comparison: weight type, then the K/V cache type and flash attention when they are not
// the oracle's defaults (F32 cache, flash attention off)
std::string setting_suffix(dump & d) {
    if (!d.has("cfg.type_k")) {
        return std::string();  // batch_probe: the batch run's settings
    }
    std::string   g;
    const int32_t tk = d.cfg("type_k"), tv = d.cfg("type_v");
    if (tk != 0 || tv != 0) {
        g += "+kv_" + kv_name(tk) + (tv != tk ? "_" + kv_name(tv) : "");
    }
    if (d.cfg("flash_attn") != 0) {
        g += "+fa";
    }
    return g;
}

std::string logits_group(const variant_ctx & c, dump & d) {
    return "logits/" + c.wtype + setting_suffix(d);
}

// a group of the intermediates: act/<name> for F32 files at the oracle's default settings (the bars measured on
// them), act/<class>/<name> for the other weight classes, then the settings as for the logits (the intermediates
// of batch_fa, batch_kv*); the long and cut runs (the 64-token prompt) add "+long", so that their rows do not loosen
// the bars of batch.q4o
std::string act_group(const variant_ctx & c, dump & d, const std::string & base) {
    return (c.wtype == "F32" ? "act/" + base : "act/" + c.wtype + "/" + base) + setting_suffix(d) +
           (d.run == "long" || d.run == "cut" ? "+long" : "");
}

// the oracle's settings the comparisons rely on
void check_cfg(dump & d, int64_t n_tokens) {
    d.read_cfg();
    if (d.cfg("repack") != 0) {
        fail("%s: the oracle ran with repacked weights", d.path.c_str());
    }
    if (d.cfg("n_ctx") < n_tokens) {
        fail("%s: n_ctx %d is below the %lld tokens of the run", d.path.c_str(), d.cfg("n_ctx"), (long long) n_tokens);
    }
    if (d.cfg("n_ubatch") <= 0 || d.cfg("n_batch") < d.cfg("n_ubatch")) {
        fail("%s: n_batch %d / n_ubatch %d", d.path.c_str(), d.cfg("n_batch"), d.cfg("n_ubatch"));
    }
}

// the logits of every token, one sequence, in calls of the given sizes, at the given positions
vecf feed_calls(q4::ref_engine & e, int32_t seq, const veci & toks, const veci & pos, const veci & sizes) {
    vecf   out;
    size_t i = 0;
    for (int32_t n : sizes) {
        if (n <= 0 || i + (size_t) n > toks.size()) {
            throw std::runtime_error("process_sizes do not add up to the tokens");
        }
        q4::ref_span sp;
        sp.seq    = seq;
        sp.n      = n;
        sp.tokens = toks.data() + i;
        sp.pos    = pos.data() + i;
        sp.logits = q4::ref_logits::all;
        q4::ref_output o;
        e.forward({ sp }, &o);
        out.insert(out.end(), o.logits[0].begin(), o.logits[0].end());
        i += (size_t) n;
    }
    if (i != toks.size()) {
        throw std::runtime_error("process_sizes do not add up to the tokens");
    }
    return out;
}

// rows of an [n, V] matrix at the token indices whose positions are listed
vecf rows_at(const vecf & L, int64_t V, const veci & pos, const veci & want) {
    vecf out;
    for (int32_t p : want) {
        const auto it = std::find(pos.begin(), pos.end(), p);
        if (it == pos.end()) {
            throw std::runtime_error("no token at position " + std::to_string(p));
        }
        const int64_t r = it - pos.begin();
        out.insert(out.end(), L.begin() + r * V, L.begin() + (r + 1) * V);
    }
    return out;
}

// "ffn_moe_probs-3#1" -> base "ffn_moe_probs", name "ffn_moe_probs-3", occurrence 1 (-1 without #)
struct split_name {
    std::string name, base;
    int         occ = -1;
};

split_name parse_name(const std::string & full) {
    split_name    s;
    const size_t  h = full.find('#');
    s.name          = h == std::string::npos ? full : full.substr(0, h);
    s.occ           = h == std::string::npos ? -1 : std::stoi(full.substr(h + 1));
    s.base          = s.name;
    const size_t dash = s.name.rfind('-');
    if (dash != std::string::npos && dash + 1 < s.name.size() &&
        s.name.find_first_not_of("0123456789", dash + 1) == std::string::npos) {
        s.base = s.name.substr(0, dash);
    }
    return s;
}

int layer_of(const std::string & name) {
    const size_t dash = name.rfind('-');
    return dash == std::string::npos ? -1 : std::stoi(name.substr(dash + 1));
}

// the reference's tensor for an oracle record name, with the same number of occurrences as the oracle's file holds
const ref_tensor_copy * ref_for(const ref_dumps & rd, const dump & d, const std::string & full, std::string & why) {
    const split_name sn = parse_name(full);
    const auto       it = rd.by_name.find(sn.name);
    if (it == rd.by_name.end()) {
        why = "the reference has no dump named " + sn.name;
        return nullptr;
    }
    size_t n_ora = 0;
    if (sn.occ < 0) {
        n_ora = 1;
    } else {
        for (const q4o::record & r : d.f.records) {
            const split_name o = parse_name(r.name);
            n_ora += o.name == sn.name && o.occ >= 0 ? 1 : 0;
        }
    }
    if (it->second.size() != n_ora) {
        why = fmt("the reference dumps %s %zu time(s), the oracle %zu time(s)", sn.name.c_str(), it->second.size(),
                  n_ora);
        return nullptr;
    }
    return &it->second[(size_t) std::max(0, sn.occ)];
}

// the rows (token axis outermost) of a reference dump of T tokens; empty when the sizes do not fit
vecf ref_rows(const ref_tensor_copy & t, int64_t T, const veci & rows, int64_t row_len) {
    const int64_t n = (int64_t) t.data.size();
    if (T <= 0 || n % T != 0 || n / T != row_len) {
        return vecf();
    }
    vecf out;
    for (int32_t r : rows) {
        out.insert(out.end(), t.data.begin() + (int64_t) r * row_len, t.data.begin() + ((int64_t) r + 1) * row_len);
    }
    return out;
}

int64_t row_len_of(const q4o::record & r) {
    int64_t n = 1;
    for (size_t i = 1; i < r.dims.size(); ++i) {
        n *= (int64_t) r.dims[i];
    }
    return n;
}

veci iota_rows(int64_t n) {
    veci v((size_t) n);
    for (int64_t i = 0; i < n; ++i) {
        v[(size_t) i] = (int32_t) i;
    }
    return v;
}

// ---- QSA: near-ties and forced selection (plan section 5)

// the relative tolerance of a near-tie for the run's K cache type; without one, only equal sets pass
double qsa_tol(int32_t type_k) {
    const auto it = g_set.qsa_tie_rel.find(kv_name(type_k));
    return it != g_set.qsa_tie_rel.end() ? it->second : 0.0;
}

// the pools a QSA layer keeps per token: indexer_top_k / kpool (llm_build_qwen4moe)
int64_t qsa_n_top(const variant_ctx & c) {
    return std::max<int64_t>(1, (int64_t) c.m->hp().indexer_top_k / (int64_t) c.m->hp().kpool);
}

// a near-tie at the cut: both (sorted) sets hold min(n_top, visible) distinct visible pools, and every pool in one
// set only scores within tol of the k-th visible score (a swap at the cut, never a missing or an extra pool)
bool near_tie(const vecf & sc, const veci & a, const veci & b, int64_t n_top, double tol) {
    const int64_t n = std::min<int64_t>(n_top, (int64_t) sc.size());
    if (n <= 0 || (int64_t) a.size() != n || (int64_t) b.size() != n ||
        std::adjacent_find(a.begin(), a.end()) != a.end() || std::adjacent_find(b.begin(), b.end()) != b.end()) {
        return false;
    }
    vecf sorted = sc;
    std::sort(sorted.begin(), sorted.end(), std::greater<float>());
    const double kth   = sorted[(size_t) (n - 1)];
    auto         close = [&](int32_t p) {
        return p >= 0 && p < (int32_t) sc.size() && std::fabs(sc[(size_t) p] - kth) <= tol * std::fabs(kth);
    };
    for (int32_t p : a) {
        if (!std::binary_search(b.begin(), b.end(), p) && !close(p)) {
            return false;
        }
    }
    for (int32_t p : b) {
        if (!std::binary_search(a.begin(), a.end(), p) && !close(p)) {
            return false;
        }
    }
    return true;
}

// the visible pools of a pick row, sorted
veci visible_picks(const int32_t * picked, int64_t n, int64_t n_visible) {
    veci v;
    for (int64_t j = 0; j < n; ++j) {
        if (picked[j] >= 0 && picked[j] < n_visible) {
            v.push_back(picked[j]);
        }
    }
    std::sort(v.begin(), v.end());
    return v;
}

// the selections of a one-call run (batch.q4o, long.q4o); empty when it has none or its positions are not 0 .. T-1
qsa_oracle load_qsa(const variant_ctx & c, dump & d) {
    qsa_oracle    q;
    const veci    toks = d.f.at("tokens").i32(), pos = d.f.at("positions").i32();
    const int64_t T = (int64_t) toks.size(), ratio = c.m->hp().kpool;
    for (int64_t t = 0; t < T; ++t) {
        if (pos.size() != toks.size() || pos[(size_t) t] != t) {
            return q;
        }
    }
    q.prompt = toks;
    q.src    = d.run + ".q4o";
    for (const q4o::record & r : d.f.records) {
        const split_name sn = parse_name(r.name);
        const int        il = layer_of(sn.name);
        if (sn.base != "indexer_top_k" || !d.has("indexer_score-" + std::to_string(il))) {
            continue;  // compare_qsa reports a layer without its scores
        }
        const q4o::record & rs = d.f.at("indexer_score-" + std::to_string(il));
        const veci          k  = r.i32();
        const vecf          sc = rs.f32();
        const int64_t       K = row_len_of(r), P = row_len_of(rs);
        if ((int64_t) k.size() != T * K || (int64_t) sc.size() != T * P) {
            continue;  // and a shape that does not fit
        }
        auto & pk = q.picks[il];
        auto & ps = q.scores[il];
        pk.resize((size_t) T);
        ps.resize((size_t) T);
        for (int64_t t = 0; t < T; ++t) {
            const int64_t n_vis = std::min<int64_t>(P, (t + 1) / ratio);
            pk[(size_t) t]      = visible_picks(k.data() + t * K, K, n_vis);
            ps[(size_t) t].assign(sc.begin() + t * P, sc.begin() + t * P + n_vis);
        }
    }
    return q;
}

// tokens (at positions) that replay the start of the batch prompt
bool replays_prompt(const qsa_oracle & q, const veci & toks, const veci & pos) {
    if (q.picks.empty() || toks.size() > q.prompt.size() || pos.size() != toks.size()) {
        return false;
    }
    for (size_t i = 0; i < toks.size(); ++i) {
        if (toks[i] != q.prompt[i] || pos[i] != (int32_t) i) {
            return false;
        }
    }
    return true;
}

// The selection hook of one run: for the engine sequences that replay the batch prompt, a token whose picks differ
// from batch.q4o's at a near-tie keeps the oracle's pools (all: at every step, for the self-check).
struct qsa_force {
    const qsa_oracle * q     = nullptr;
    double             tol   = 0.0;
    int64_t            n_top = 0;  // the model's, not the engine's step value
    std::set<int32_t>  seqs;
    bool               all = false;
    int                n_steps = 0, n_same = 0, n_forced = 0, n_bad = 0;
    std::string        forced_at, bad_at;

    void setup(const variant_ctx & c, dump & d, std::set<int32_t> s) {
        q     = &c.qsa;
        tol   = qsa_tol(d.cfg("type_k"));
        n_top = qsa_n_top(c);
        seqs  = std::move(s);
    }

    void install(q4::ref_engine & e, const variant_ctx & c, dump & d, std::set<int32_t> s) {
        setup(c, d, std::move(s));
        e.set_qsa_select([this](const q4::ref_qsa_step & st, veci & pools) { return step(st, pools); });
    }

    bool step(const q4::ref_qsa_step & s, veci & pools) {
        if (q == nullptr || !seqs.count(s.seq) || s.rank != s.pos || s.pos < 0 ||
            s.pos >= (int32_t) q->prompt.size()) {
            return false;
        }
        const auto it = q->picks.find(s.il);
        if (it == q->picks.end()) {
            return false;
        }
        const veci & want = it->second[(size_t) s.pos];
        const veci   own  = visible_picks(s.picked, s.n_top, s.n_visible);
        ++n_steps;
        if (own == want) {
            ++n_same;
        } else if (near_tie(q->scores.at(s.il)[(size_t) s.pos], want, own, n_top, tol)) {
            ++n_forced;
            forced_at += fmt(" layer %d position %d;", s.il, s.pos);
        } else {
            ++n_bad;
            bad_at += fmt(" layer %d position %d;", s.il, s.pos);
            if (!all) {
                return false;
            }
        }
        if (all || own != want) {
            pools = want;
            return true;
        }
        return false;
    }

    // a line per run; picks that differ without a near-tie fail (the batch run's are failed by compare_qsa)
    void report(const variant_ctx & c, const dump & d, bool fail_bad, const char * label = "QSA selection") const {
        if (n_steps == 0) {
            return;
        }
        std::printf("  %-21s %-11s %-30s %d steps against %s's picks: same %d, near-ties %d (the oracle's "
                    "pools kept), different %d\n",
                    c.variant.c_str(), d.run.c_str(), label, n_steps, q->src.c_str(), n_same, n_forced, n_bad);
        if (n_forced > 0) {
            std::printf("  %-21s %-11s %-30s NEAR-TIE, continued with the oracle's selection at:%s\n",
                        c.variant.c_str(), d.run.c_str(), label, forced_at.c_str());
        }
        if (fail_bad && n_bad > 0) {
            fail("%s %s: QSA picks other pools than %s, not at a near-tie, at:%s", c.variant.c_str(), d.run.c_str(),
                 q->src.c_str(), bad_at.c_str());
        }
    }
};

// ---- the intermediates of batch.q4o (every position)

// MoE expert choice per row: k distinct experts on both sides and equal sets, except at a swap at the cut: as many
// experts in one set only as in the other (at least one), each with an oracle probability within the row's window of
// the k-th, 2 x rel x max p (absolute): rel is the bar of the router's group (act/.../ffn_moe_probs, 4x its worst
// measured error) and max p the row's largest probability, so the window is the sum of two such errors
void compare_topk(const variant_ctx & c, dump & d, const ref_dumps & rd, const std::string & name, int64_t T) {
    const q4o::record & rec = d.at(name);
    const int           il  = layer_of(name);
    const std::string   pn  = "ffn_moe_probs-" + std::to_string(il);
    const std::string   pg  = act_group(c, d, "ffn_moe_probs");
    const auto          pb  = g_set.bars.find(pg);
    if (pb == g_set.bars.end() || !(pb->second.rel >= 0.0)) {
        fail("%s %s %s: no bar for group %s (the near-tie window)", c.variant.c_str(), d.run.c_str(), name.c_str(),
             pg.c_str());
        return;
    }
    const double        probs_rel = pb->second.rel;
    const veci          ora = rec.i32();
    const int64_t       k   = row_len_of(rec);
    std::string         why;
    const ref_tensor_copy * rt = ref_for(rd, d, name, why);
    if (rt == nullptr || !d.has(pn)) {
        fail("%s %s %s: %s", c.variant.c_str(), d.run.c_str(), name.c_str(), rt ? "no oracle probabilities" : why.c_str());
        return;
    }
    const q4o::record & rp    = d.at(pn);
    const vecf          probs = rp.f32();
    const int64_t       ne    = row_len_of(rp);
    const vecf          ref   = ref_rows(*rt, T, iota_rows(T), k);
    if (ref.empty() || (int64_t) ora.size() != T * k || rp.dims.empty() || (int64_t) rp.dims[0] != T ||
        (int64_t) probs.size() != T * ne || k > ne) {
        fail("%s %s %s: shapes differ", c.variant.c_str(), d.run.c_str(), name.c_str());
        return;
    }
    int n_same_order = 0, n_same_set = 0, n_tie = 0, n_bad = 0;
    for (int64_t t = 0; t < T; ++t) {
        std::vector<int32_t> a(ora.begin() + t * k, ora.begin() + (t + 1) * k), b((size_t) k);
        for (int64_t j = 0; j < k; ++j) {
            b[(size_t) j] = (int32_t) ref[(size_t) (t * k + j)];
        }
        n_same_order += a == b ? 1 : 0;
        std::vector<int32_t> sa = a, sb = b;
        std::sort(sa.begin(), sa.end());
        std::sort(sb.begin(), sb.end());
        auto valid = [&](const std::vector<int32_t> & s) {
            return std::adjacent_find(s.begin(), s.end()) == s.end() && !s.empty() && s.front() >= 0 &&
                   s.back() < (int32_t) ne;
        };
        if (!valid(sa) || !valid(sb)) {
            ++n_bad;  // a repeated or out-of-range expert is never a near-tie
            continue;
        }
        if (sa == sb) {
            ++n_same_set;
            continue;
        }
        // the k-th largest probability of the oracle, the row's window, and the experts in one set only
        vecf pr(probs.begin() + t * ne, probs.begin() + (t + 1) * ne);
        vecf sorted = pr;
        std::sort(sorted.begin(), sorted.end(), std::greater<float>());
        const double kth = sorted[(size_t) (k - 1)];
        const double win = 2.0 * probs_rel * std::fabs((double) sorted[0]);
        std::vector<int32_t> only_a, only_b;
        std::set_difference(sa.begin(), sa.end(), sb.begin(), sb.end(), std::back_inserter(only_a));
        std::set_difference(sb.begin(), sb.end(), sa.begin(), sa.end(), std::back_inserter(only_b));
        bool   tie = !only_a.empty() && only_a.size() == only_b.size();
        double gap = 0.0;
        for (const auto * only : { &only_a, &only_b }) {
            for (int32_t e : *only) {
                gap = std::max(gap, std::fabs((double) pr[(size_t) e] - kth));
            }
        }
        tie = tie && gap <= win;
        if (tie) {
            ++n_tie;
            std::printf("  %-21s %-11s %-30s NEAR-TIE at position %lld (k-th probability %.6g, gap %.3g, window "
                        "%.3g)\n", c.variant.c_str(), d.run.c_str(), name.c_str(), (long long) t, kth, gap, win);
        } else {
            ++n_bad;
        }
    }
    std::printf("  %-21s %-11s %-30s %lld rows: same experts %d, same order %d, near-ties %d, different %d\n",
                c.variant.c_str(), d.run.c_str(), name.c_str(), (long long) T, n_same_set, n_same_order, n_tie, n_bad);
    if (n_bad > 0) {
        fail("%s %s %s: %d row(s) choose other experts, not at a near-tie", c.variant.c_str(), d.run.c_str(),
             name.c_str(), n_bad);
    }
}

// the renormalised weights of the chosen experts, matched by expert id
void compare_weights(const variant_ctx & c, dump & d, const ref_dumps & rd, const std::string & name, int64_t T) {
    const q4o::record &     rec = d.at(name);
    const int               il  = layer_of(name);
    const std::string       tn  = "ffn_moe_topk-" + std::to_string(il);
    const int64_t           k   = row_len_of(rec);
    std::string             why, why2;
    const ref_tensor_copy * rw = ref_for(rd, d, name, why);
    const ref_tensor_copy * rt = ref_for(rd, d, tn, why2);
    if (rw == nullptr || rt == nullptr || !d.has(tn)) {
        fail("%s %s %s: %s", c.variant.c_str(), d.run.c_str(), name.c_str(), rw ? why2.c_str() : why.c_str());
        return;
    }
    const vecf ow = rec.f32();
    const veci ot = d.at(tn).i32();
    const vecf w  = ref_rows(*rw, T, iota_rows(T), k);
    const vecf tk = ref_rows(*rt, T, iota_rows(T), k);
    if (w.empty() || tk.empty() || (int64_t) ow.size() != T * k) {
        fail("%s %s %s: shapes differ", c.variant.c_str(), d.run.c_str(), name.c_str());
        return;
    }
    vecf a, b;  // matched pairs (rows with the same expert set)
    for (int64_t t = 0; t < T; ++t) {
        for (int64_t j = 0; j < k; ++j) {
            const int32_t e = ot[(size_t) (t * k + j)];
            for (int64_t i = 0; i < k; ++i) {
                if ((int32_t) tk[(size_t) (t * k + i)] == e) {
                    a.push_back(w[(size_t) (t * k + i)]);
                    b.push_back(ow[(size_t) (t * k + j)]);
                }
            }
        }
    }
    judge(c.variant, d.run, name, act_group(c, d, "ffn_moe_weights_norm"), measure(a, b),
          fmt("%zu matched", a.size()));
}

// QSA: scores (-inf where a pool is not visible), the picked pools and the cell selection
void compare_qsa(const variant_ctx & c, dump & d, const ref_dumps & rd, int il, int64_t T) {
    const std::string sn = "indexer_score-" + std::to_string(il), kn = "indexer_top_k-" + std::to_string(il),
                      cn = "indexer_sel-" + std::to_string(il);
    if (!d.has(sn) || !d.has(kn) || !d.has(cn)) {
        fail("%s %s: layer %d lacks one of indexer_score, indexer_top_k, indexer_sel", c.variant.c_str(),
             d.run.c_str(), il);
        return;
    }
    const q4o::record &     rs = d.at(sn);
    const q4o::record &     rk = d.at(kn);
    const q4o::record &     rc = d.at(cn);
    std::string             w1, w2, w3;
    const ref_tensor_copy * ts = ref_for(rd, d, sn, w1);
    const ref_tensor_copy * tk = ref_for(rd, d, kn, w2);
    const ref_tensor_copy * tc = ref_for(rd, d, cn, w3);
    if (ts == nullptr || tk == nullptr || tc == nullptr) {
        fail("%s %s layer %d: %s%s%s", c.variant.c_str(), d.run.c_str(), il, w1.c_str(), w2.c_str(), w3.c_str());
        return;
    }
    const int64_t ratio = c.m->hp().kpool;
    const int64_t n_top = qsa_n_top(c);
    const int64_t P_o = row_len_of(rs), K_o = row_len_of(rk), C_o = row_len_of(rc);
    const int64_t P_r = (int64_t) ts->data.size() / T, K_r = (int64_t) tk->data.size() / T,
                  C_r = (int64_t) tc->data.size() / T;
    const vecf    os = rs.f32(), oc = rc.f32();
    const veci    ok = rk.i32();
    // T rows on both sides, and as many picks per row
    auto rows_fit = [T](const q4o::record & r, size_t n, int64_t len) {
        return !r.dims.empty() && (int64_t) r.dims[0] == T && (int64_t) n == T * len;
    };
    if (!rows_fit(rs, os.size(), P_o) || !rows_fit(rk, ok.size(), K_o) || !rows_fit(rc, oc.size(), C_o) ||
        (int64_t) ts->data.size() != T * P_r || (int64_t) tk->data.size() != T * K_r ||
        (int64_t) tc->data.size() != T * C_r) {
        fail("%s %s layer %d: indexer_score, indexer_top_k or indexer_sel do not hold %lld rows", c.variant.c_str(),
             d.run.c_str(), il, (long long) T);
        return;
    }
    if (K_r != K_o) {
        fail("%s %s %s: %lld picks per row, the oracle %lld", c.variant.c_str(), d.run.c_str(), kn.c_str(),
             (long long) K_r, (long long) K_o);
        return;
    }

    const double tol = qsa_tol(d.cfg("type_k"));
    stats        s;
    int          n_mask_bad = 0, n_pick_same = 0, n_tie = 0, n_pick_bad = 0, n_sel_bad = 0, n_dropping = 0;
    for (int64_t t = 0; t < T; ++t) {
        const int64_t n_vis = (t + 1) / ratio;  // the token's rank is its position here (one fresh sequence)
        // scores: finite exactly at the visible pools
        for (int64_t p = 0; p < std::max(P_o, P_r); ++p) {
            const float vo = p < P_o ? os[(size_t) (t * P_o + p)] : -INFINITY;
            const float vr = p < P_r ? ts->data[(size_t) (t * P_r + p)] : -INFINITY;
            const bool  vis = p < n_vis;
            if (std::isfinite(vo) != vis || std::isfinite(vr) != vis) {
                ++n_mask_bad;
            } else if (vis) {
                accumulate(s, &vr, &vo, 1);
            }
        }
        // the picked pools, as sets of visible pools
        const veci po = visible_picks(ok.data() + t * K_o, K_o, n_vis);
        veci       pr;
        for (int64_t j = 0; j < K_r; ++j) {
            pr.push_back((int32_t) tk->data[(size_t) (t * K_r + j)]);
        }
        pr = visible_picks(pr.data(), K_r, n_vis);
        n_dropping += n_vis > n_top ? 1 : 0;
        if (po == pr) {
            ++n_pick_same;
        } else if (near_tie(vecf(os.begin() + t * P_o, os.begin() + t * P_o + std::min(n_vis, P_o)), po, pr, n_top,
                            tol)) {
            ++n_tie;  // forced to the oracle's pools in this run (qsa_force), so the cells below must agree
        } else {
            ++n_pick_bad;
        }
        // the cell selection: 0 = kept, -inf = not; the oracle covers the whole cache, the reference the sequence
        for (int64_t cc = 0; cc < std::max(C_o, C_r); ++cc) {
            const float vo = cc < C_o ? oc[(size_t) (t * C_o + cc)] : -INFINITY;
            const float vr = cc < C_r ? tc->data[(size_t) (t * C_r + cc)] : -INFINITY;
            if ((vo == 0.0f) != (vr == 0.0f) || !(vo == 0.0f || vo == -INFINITY) ||
                !(vr == 0.0f || vr == -INFINITY)) {
                ++n_sel_bad;
                break;
            }
        }
    }
    judge(c.variant, d.run, sn, act_group(c, d, "indexer_score"), s,
          fmt("visibility %s", n_mask_bad ? "DIFFERS" : "same"));
    if (n_mask_bad > 0) {
        fail("%s %s %s: %d score(s) are visible on one side only", c.variant.c_str(), d.run.c_str(), sn.c_str(),
             n_mask_bad);
    }
    std::printf("  %-21s %-11s %-30s %lld rows (%d pick fewer pools than they see): same pools %d, near-ties %d, "
                "different %d\n",
                c.variant.c_str(), d.run.c_str(), kn.c_str(), (long long) T, n_dropping, n_pick_same, n_tie, n_pick_bad);
    std::printf("  %-21s %-11s %-30s %lld rows: %lld differ\n", c.variant.c_str(), d.run.c_str(), cn.c_str(),
                (long long) T, (long long) n_sel_bad);
    if (n_pick_bad > 0) {
        fail("%s %s %s: %d row(s) pick other pools, not at a near-tie", c.variant.c_str(), d.run.c_str(), kn.c_str(),
             n_pick_bad);
    }
    if (n_sel_bad > 0) {
        fail("%s %s %s: %d row(s) select other cells", c.variant.c_str(), d.run.c_str(), cn.c_str(), n_sel_bad);
    }
}

// the float intermediates of a dump at the given rows of the reference run
void compare_tensor(const variant_ctx & c, dump & d, const ref_dumps & rd, const std::string & name, int64_t T,
                    const veci & rows) {
    const q4o::record &     rec = d.at(name);
    std::string             why;
    const ref_tensor_copy * rt  = ref_for(rd, d, name, why);
    if (rt == nullptr) {
        fail("%s %s %s: %s", c.variant.c_str(), d.run.c_str(), name.c_str(), why.c_str());
        return;
    }
    const int64_t rl  = row_len_of(rec);
    const vecf    ref = ref_rows(*rt, T, rows, rl);
    if (ref.empty() || rec.dims.empty() || (int64_t) rec.dims[0] != (int64_t) rows.size()) {
        fail("%s %s %s: shape %s vs the reference's ne %lld %lld %lld %lld", c.variant.c_str(), d.run.c_str(),
             name.c_str(), rec.shape_str().c_str(), (long long) rt->ne[0], (long long) rt->ne[1],
             (long long) rt->ne[2], (long long) rt->ne[3]);
        return;
    }
    // the row with the largest |diff| (a rounding flip of an activation shows as one row)
    const vecf ora   = rec.f32();
    int64_t    w_row = -1;
    double     w_abs = 0.0;
    for (size_t i = 0; i < ref.size() && i < ora.size() && rl > 0; ++i) {
        const double e = std::fabs((double) ref[i] - (double) ora[i]);
        if (e > w_abs) {
            w_abs = e;
            w_row = rows[(size_t) ((int64_t) i / rl)];
        }
    }
    judge(c.variant, d.run, name, act_group(c, d, parse_name(name).base), measure(ref, ora),
          w_row >= 0 ? fmt("worst row %lld", (long long) w_row) : std::string());
}

bool is_run_record(const std::string & n) {
    return n == "tokens" || n == "positions" || n == "process_sizes" || n == "logit_positions" || n == "logits" ||
           n == "probe_positions" || n.rfind("cfg.", 0) == 0;
}

// ---- the runs

// The forced-selection mode itself, on the batch run of a variant whose QSA drops pools: forcing batch.q4o's picks
// at every step gives the same logits bit for bit (they agree here), and a token forced to other pools keeps
// exactly their cells (indexer_sel) while the rows before it do not move.
void check_forcing(const variant_ctx & c, dump & d, const veci & toks, const veci & pos, const veci & sizes,
                   const vecf & all) {
    const qsa_oracle & q  = c.qsa;
    int                il = -1;
    int32_t            t  = -1;  // the last position of the first layer where fewer pools are kept than seen
    for (const auto & kv : q.picks) {
        for (size_t p = 0; p < kv.second.size(); ++p) {
            if (kv.second[p].size() < q.scores.at(kv.first)[p].size() && (il < 0 || il == kv.first)) {
                il = kv.first;
                t  = (int32_t) p;
            }
        }
    }
    if (il < 0 || toks.size() != q.prompt.size()) {
        return;  // every visible pool is kept: nothing to force
    }
    // 1. the oracle's picks at every step
    vecf L1;
    int  n_steps = 0;
    {
        qsa_force      f;
        q4::ref_engine e(*c.m, opts(d));
        const int32_t  s = e.seq_new();
        f.all            = true;
        f.install(e, c, d, { s });
        L1      = feed_calls(e, s, toks, pos, sizes);
        n_steps = f.n_steps;
    }
    if (L1 != all) {
        fail("%s %s: forcing %s's picks at every step moves the logits", c.variant.c_str(), d.run.c_str(),
             q.src.c_str());
    }
    // 2. at (il, t) the visible pools with the lowest scores instead of the picked ones
    const vecf & sc   = q.scores.at(il)[(size_t) t];
    const veci & kept = q.picks.at(il)[(size_t) t];
    veci         order(sc.size());
    std::iota(order.begin(), order.end(), 0);
    std::stable_sort(order.begin(), order.end(), [&](int32_t a, int32_t b) { return sc[(size_t) a] < sc[(size_t) b]; });
    veci other(order.begin(), order.begin() + (int64_t) kept.size());
    std::sort(other.begin(), other.end());
    ref_dumps rd;
    vecf      L2;
    {
        qsa_force      f;  // near-ties elsewhere as in the batch run
        q4::ref_engine e(*c.m, opts(d));
        const int32_t  s = e.seq_new();
        f.setup(c, d, { s });
        e.set_dump(rd.fn());
        e.set_qsa_select([&](const q4::ref_qsa_step & st, veci & pools) {
            if (st.il != il || st.pos != t) {
                return f.step(st, pools);
            }
            pools = other;
            return true;
        });
        L2 = feed_calls(e, s, toks, pos, sizes);
    }
    // the cells kept at (il, t): the forced pools' and the tail
    const int64_t ratio = c.m->hp().kpool;
    std::set<int64_t> want;
    for (int32_t p : other) {
        for (int64_t m = 0; m < ratio; ++m) {
            want.insert(p * ratio + m);
        }
    }
    for (int64_t k = 0; k < (t + 1) % ratio; ++k) {
        want.insert(t - k);
    }
    const auto        it = rd.by_name.find("indexer_sel-" + std::to_string(il));
    std::set<int64_t> got;
    bool              sel_ok = it != rd.by_name.end() && it->second.size() == 1;
    if (sel_ok) {
        const ref_tensor_copy & sel     = it->second[0];
        const int64_t           n_cells = sel.ne[0];
        for (int64_t cc = 0; cc < n_cells; ++cc) {
            if (sel.data[(size_t) (t * n_cells + cc)] == 0.0f) {
                got.insert(cc);
            }
        }
        sel_ok = got == want;
    }
    const auto V      = (size_t) c.V;
    const bool before = std::equal(L2.begin(), L2.begin() + (int64_t) (t * V), all.begin());
    double     moved  = 0.0;
    for (size_t i = (size_t) t * V; i < ((size_t) t + 1) * V && i < L2.size(); ++i) {
        moved = std::max(moved, (double) std::fabs(L2[i] - all[i]));
    }
    std::string ps, ks;
    for (int32_t p : other) {
        ps += fmt(" %d", p);
    }
    for (int32_t p : kept) {
        ks += fmt(" %d", p);
    }
    std::printf("  %-21s %-11s %-30s %s's picks forced at all %d steps: logits %s; layer %d position %d forced "
                "to pools%s (the oracle's:%s): indexer_sel %s, rows 0..%d %s, row %d moves by %.3g\n",
                c.variant.c_str(), d.run.c_str(), "forced selection (self-check)", q.src.c_str(), n_steps,
                L1 == all ? "identical" : "DIFFER", il, t, ps.c_str(), ks.c_str(), sel_ok ? "as forced" : "DIFFERS",
                t - 1, before ? "identical" : "MOVED", t, moved);
    if (!sel_ok || !before || !(moved > 0.0)) {
        fail("%s %s: a forced QSA selection at layer %d position %d is not the one used", c.variant.c_str(),
             d.run.c_str(), il, t);
    }
}

// batch (and batch_probe): the logits, then every intermediate
void run_batch(const variant_ctx & c, dump & d, dump * probe) {
    const veci toks = d.i32("tokens"), pos = d.i32("positions"), sizes = d.i32("process_sizes");
    const veci lp   = d.i32("logit_positions");
    const vecf L    = d.f32("logits");
    const auto T    = (int64_t) toks.size();
    check_cfg(d, T);

    bool need_dumps = probe != nullptr;
    for (const q4o::record & r : d.f.records) {
        need_dumps = need_dumps || !is_run_record(r.name);
    }
    if (need_dumps && sizes.size() != 1) {
        fail("%s: intermediates of a run of %zu calls", d.path.c_str(), sizes.size());
        return;
    }

    qsa_force      qf;
    q4::ref_engine e(*c.m, opts(d));
    ref_dumps      rd;
    if (need_dumps) {
        e.set_dump(rd.fn());
    }
    const int32_t s = e.seq_new();
    if (replays_prompt(c.qsa, toks, pos)) {
        qf.install(e, c, d, { s });
    }
    const vecf all = feed_calls(e, s, toks, pos, sizes);
    e.set_dump(nullptr);
    e.set_qsa_select(nullptr);
    compare_logits(c.variant, d.run, "logits", logits_group(c, d), rows_at(all, c.V, pos, lp), L, c.V, lp);
    qf.report(c, d, false);
    if (!need_dumps) {
        return;
    }
    if (T > d.cfg("n_ubatch")) {
        fail("%s: the intermediates span several micro-batches", d.path.c_str());
        return;
    }
    // the reference's result_output is the logits it returned
    {
        std::string             why;
        const auto              it = rd.by_name.find("result_output");
        const ref_tensor_copy * ro = it != rd.by_name.end() && it->second.size() == 1 ? &it->second[0] : nullptr;
        if (ro == nullptr || ro->data != all) {
            fail("%s %s: the reference's result_output dump is not its logits", c.variant.c_str(), d.run.c_str());
        }
    }

    std::set<int> qsa_layers;
    for (const q4o::record & r : d.f.records) {
        if (is_run_record(r.name)) {
            continue;
        }
        const split_name sn = parse_name(r.name);
        if (sn.base == "indexer_score" || sn.base == "indexer_top_k" || sn.base == "indexer_sel") {
            qsa_layers.insert(layer_of(sn.name));
        } else if (sn.base == "ffn_moe_topk") {
            compare_topk(c, d, rd, r.name, T);
        } else if (sn.base == "ffn_moe_weights_norm") {
            compare_weights(c, d, rd, r.name, T);
        } else if (r.type == q4o::dtype::f32) {
            compare_tensor(c, d, rd, r.name, T, iota_rows(T));
        } else {
            fail("%s: record %s (%s) has no comparison", d.path.c_str(), r.name.c_str(), q4o::dtype_name(r.type));
        }
    }
    for (int il : qsa_layers) {
        compare_qsa(c, d, rd, il, T);
    }
    if (qf.n_bad == 0) {
        check_forcing(c, d, toks, pos, sizes, all);
    }

    if (probe != nullptr) {
        probe->st         = dump::state::compared;
        const veci ptoks  = probe->i32("tokens");
        const veci prows  = probe->i32("probe_positions");
        if (ptoks != toks) {
            fail("%s: its tokens are not the batch run's", probe->path.c_str());
        }
        veci rows;
        for (int32_t p : prows) {
            const auto it = std::find(pos.begin(), pos.end(), p);
            if (it == pos.end()) {
                fail("%s: no token at probe position %d", probe->path.c_str(), p);
                return;
            }
            rows.push_back((int32_t) (it - pos.begin()));
        }
        for (const q4o::record & r : probe->f.records) {
            if (r.name == "tokens" || r.name == "probe_positions") {
                continue;
            }
            if (r.type != q4o::dtype::f32) {
                fail("%s: record %s (%s) has no comparison", probe->path.c_str(), r.name.c_str(),
                     q4o::dtype_name(r.type));
                continue;
            }
            compare_tensor(c, *probe, rd, r.name, T, rows);
        }
    }
}

// decode, chunked, batch_fa, batch_kvf16: one sequence in the oracle's calls
void run_calls(const variant_ctx & c, dump & d) {
    const veci toks = d.i32("tokens"), pos = d.i32("positions"), sizes = d.i32("process_sizes");
    const veci lp   = d.i32("logit_positions");
    const vecf L    = d.f32("logits");
    check_cfg(d, (int64_t) toks.size());
    qsa_force      qf;
    q4::ref_engine e(*c.m, opts(d));
    const int32_t  s = e.seq_new();
    if (replays_prompt(c.qsa, toks, pos)) {
        qf.install(e, c, d, { s });
    }
    const vecf all = feed_calls(e, s, toks, pos, sizes);
    compare_logits(c.variant, d.run, "logits", logits_group(c, d), rows_at(all, c.V, pos, lp), L, c.V, lp);
    qf.report(c, d, true);
}

// seq2: the oracle's calls, each split into one span per run of tokens of one sequence
void run_seq2(const variant_ctx & c, dump & d) {
    const veci toks = d.i32("tokens"), seqs = d.i32("seq_ids"), pos = d.i32("positions");
    const veci sizes = d.i32("process_sizes");
    const vecf L     = d.f32("logits");
    check_cfg(d, (int64_t) toks.size());
    qsa_force                  qf;
    q4::ref_engine             e(*c.m, opts(d));
    std::map<int32_t, int32_t> ids;  // oracle sequence id -> the engine's
    for (int32_t s : seqs) {
        if (!ids.count(s)) {
            ids[s] = e.seq_new();
        }
    }
    std::set<int32_t> replay;  // the engine sequences that replay the batch prompt
    for (const auto & id : ids) {
        veci st, sp;
        for (size_t i = 0; i < toks.size(); ++i) {
            if (seqs[i] == id.first) {
                st.push_back(toks[i]);
                sp.push_back(pos[i]);
            }
        }
        if (replays_prompt(c.qsa, st, sp)) {
            replay.insert(id.second);
        }
    }
    if (!replay.empty()) {
        qf.install(e, c, d, replay);
    }
    if ((int32_t) ids.size() > d.cfg("n_seq_max")) {
        fail("%s: more sequences than n_seq_max", d.path.c_str());
    }
    vecf   all;
    size_t i = 0;
    for (int32_t n : sizes) {
        std::vector<q4::ref_span> spans;
        for (size_t j = i; j < i + (size_t) n;) {
            size_t k = j;
            while (k < i + (size_t) n && seqs[k] == seqs[j]) {
                ++k;
            }
            q4::ref_span sp;
            sp.seq    = ids[seqs[j]];
            sp.n      = (int64_t) (k - j);
            sp.tokens = toks.data() + j;
            sp.pos    = pos.data() + j;
            sp.logits = q4::ref_logits::all;
            spans.push_back(sp);
            j = k;
        }
        q4::ref_output o;
        e.forward(spans, &o);
        for (const vecf & l : o.logits) {
            all.insert(all.end(), l.begin(), l.end());
        }
        i += (size_t) n;
    }
    if (i != toks.size()) {
        throw std::runtime_error("process_sizes do not add up to the tokens");
    }
    compare_logits(c.variant, d.run, "logits", logits_group(c, d), all, L, c.V);
    qf.report(c, d, true);
}

// state: save after the prompt, the tail continued and restored in a fresh engine
void run_state(const variant_ctx & c, dump & d) {
    const veci    pt = d.i32("prompt_tokens"), tt = d.i32("tokens"), tp = d.i32("positions");
    const vecf    L = d.f32("logits"), Lc = d.f32("logits_continue");
    const int64_t llama_bytes = (int64_t) d.at("state_bytes").at(0);
    check_cfg(d, (int64_t) (pt.size() + tt.size()));

    qsa_force      qf;
    q4::ref_engine a(*c.m, opts(d));
    const int32_t  sa = a.seq_new();
    veci           pp((size_t) pt.size());
    std::iota(pp.begin(), pp.end(), 0);
    if (replays_prompt(c.qsa, pt, pp)) {
        qf.install(a, c, d, { sa });
    }
    a.forward_tokens(sa, pt, q4::ref_logits::last);
    const std::vector<uint8_t> saved = a.seq_save(sa);
    auto tail = [&](q4::ref_engine & e, int32_t s) {
        vecf out;
        for (size_t i = 0; i < tt.size(); ++i) {
            q4::ref_span sp;
            sp.seq    = s;
            sp.n      = 1;
            sp.tokens = tt.data() + i;
            sp.pos    = tp.data() + i;
            sp.logits = q4::ref_logits::all;
            q4::ref_output o;
            e.forward({ sp }, &o);
            out.insert(out.end(), o.logits[0].begin(), o.logits[0].end());
        }
        return out;
    };
    const vecf     cont = tail(a, sa);
    q4::ref_engine b(*c.m, opts(d));
    const int32_t  sb = b.seq_new();
    b.seq_load(sb, saved.data(), saved.size());
    const vecf restored = tail(b, sb);
    compare_logits(c.variant, d.run, "logits_continue", logits_group(c, d), cont, Lc, c.V, tp);
    compare_logits(c.variant, d.run, "logits", logits_group(c, d), restored, L, c.V, tp);
    if (restored != cont) {
        fail("%s state: the reference's restored run differs from its continued run", c.variant.c_str());
    }
    std::printf("  %-21s %-11s %-30s llama.cpp %lld bytes, the reference %zu bytes (formats differ)\n",
                c.variant.c_str(), d.run.c_str(), "state_bytes", (long long) llama_bytes, saved.size());
    qf.report(c, d, true);
}

// the QSA records of the cut's tail, its first call: n rows at positions cut .. cut+n-1 of one sequence. rd: the
// reference with the cut (restored), rd2: without it.
void compare_cut_qsa(const variant_ctx & c, dump & d, const ref_dumps & rd, const ref_dumps & rd2, int64_t n,
                     int32_t cut) {
    const int64_t ratio = c.m->hp().kpool, n_top = qsa_n_top(c);
    const int64_t first = cut / ratio;  // the pool the cut falls in; the pools after it are new as well
    const double  tol   = qsa_tol(d.cfg("type_k"));
    int           n_layers = 0;
    for (const q4o::record & r : d.f.records) {
        const split_name sn = parse_name(r.name);
        if (sn.base != "indexer_score") {
            continue;
        }
        ++n_layers;
        const int         il = layer_of(sn.name);
        const std::string kn = "indexer_top_k-" + std::to_string(il);
        if (!d.has(kn)) {
            fail("%s %s layer %d: indexer_score without indexer_top_k", c.variant.c_str(), d.run.c_str(), il);
            continue;
        }
        const q4o::record & rs = d.at(r.name);
        const q4o::record & rk = d.at(kn);
        // the reference: one dump of each in that call, the same bits with and without the cut
        auto one = [](const ref_dumps & x, const std::string & nm) -> const ref_tensor_copy * {
            const auto it = x.by_name.find(nm);
            return it != x.by_name.end() && it->second.size() == 1 ? &it->second[0] : nullptr;
        };
        const ref_tensor_copy *ts = one(rd, sn.name), *tk = one(rd, kn), *ts2 = one(rd2, sn.name), *tk2 = one(rd2, kn);
        if (ts == nullptr || tk == nullptr || ts2 == nullptr || tk2 == nullptr) {
            fail("%s %s layer %d: the reference does not dump %s and %s once in the tail's first call",
                 c.variant.c_str(), d.run.c_str(), il, sn.name.c_str(), kn.c_str());
            continue;
        }
        if (ts->data != ts2->data || tk->data != tk2->data) {
            fail("%s %s layer %d: the reference's QSA records of the tail differ with and without the cut (a stale "
                 "pooled key)", c.variant.c_str(), d.run.c_str(), il);
        }
        const vecf    os = rs.f32();
        const veci    ok = rk.i32();
        const int64_t P_o = row_len_of(rs), K_o = row_len_of(rk);
        const int64_t P_r = (int64_t) ts->data.size() / n, K_r = (int64_t) tk->data.size() / n;
        if (rs.dims.empty() || (int64_t) rs.dims[0] != n || rk.dims.empty() || (int64_t) rk.dims[0] != n ||
            (int64_t) os.size() != n * P_o || (int64_t) ok.size() != n * K_o ||
            (int64_t) ts->data.size() != n * P_r || (int64_t) tk->data.size() != n * K_r || K_r != K_o) {
            fail("%s %s layer %d: the tail's QSA records do not hold %lld rows of the same picks", c.variant.c_str(),
                 d.run.c_str(), il, (long long) n);
            continue;
        }
        stats all, rebuilt;
        int   n_mask_bad = 0, n_same = 0, n_tie = 0, n_bad = 0;
        for (int64_t t = 0; t < n; ++t) {
            const int64_t n_vis = (cut + t + 1) / ratio;
            for (int64_t p = 0; p < std::max(P_o, P_r); ++p) {
                const float vo  = p < P_o ? os[(size_t) (t * P_o + p)] : -INFINITY;
                const float vr  = p < P_r ? ts->data[(size_t) (t * P_r + p)] : -INFINITY;
                const bool  vis = p < n_vis;
                if (std::isfinite(vo) != vis || std::isfinite(vr) != vis) {
                    ++n_mask_bad;
                } else if (vis) {
                    accumulate(all, &vr, &vo, 1);
                    if (p >= first) {
                        accumulate(rebuilt, &vr, &vo, 1);
                    }
                }
            }
            const veci po = visible_picks(ok.data() + t * K_o, K_o, n_vis);
            veci       pr;
            for (int64_t j = 0; j < K_r; ++j) {
                pr.push_back((int32_t) tk->data[(size_t) (t * K_r + j)]);
            }
            pr = visible_picks(pr.data(), K_r, n_vis);
            if (po == pr) {
                ++n_same;
            } else if (near_tie(vecf(os.begin() + t * P_o, os.begin() + t * P_o + std::min(n_vis, P_o)), po, pr,
                                n_top, tol)) {
                ++n_tie;
            } else {
                ++n_bad;
            }
        }
        const std::string group = act_group(c, d, "indexer_score");
        judge(c.variant, d.run, sn.name + " (tail)", group, all,
              fmt("rows %d..%lld, visibility %s", cut, (long long) (cut + n - 1), n_mask_bad ? "DIFFERS" : "same"));
        judge(c.variant, d.run, sn.name + " (rebuilt pools)", group, rebuilt,
              fmt("pools %lld.. of rows %d..%lld: %zu scores", (long long) first, cut, (long long) (cut + n - 1),
                  rebuilt.n));
        std::printf("  %-21s %-11s %-30s %lld rows: same pools %d, near-ties %d, different %d\n", c.variant.c_str(),
                    d.run.c_str(), (kn + " (tail)").c_str(), (long long) n, n_same, n_tie, n_bad);
        if (rebuilt.n == 0) {
            fail("%s %s layer %d: no row of the tail's first call sees the pool the cut falls in", c.variant.c_str(),
                 d.run.c_str(), il);
        }
        if (n_mask_bad > 0) {
            fail("%s %s %s (tail): %d score(s) are visible on one side only", c.variant.c_str(), d.run.c_str(),
                 sn.name.c_str(), n_mask_bad);
        }
        if (n_bad > 0) {
            fail("%s %s %s (tail): %d row(s) keep other pools, not at a near-tie", c.variant.c_str(), d.run.c_str(),
                 kn.c_str(), n_bad);
        }
    }
    if (n_layers == 0) {
        fail("%s: no QSA records of the tail's first call", d.path.c_str());
    }
}

// cut: where llama.cpp cuts the draft back with llama_memory_seq_rm, the reference takes a restore point at cut_pos
// (seq_save inside the call that crosses it: what the CPU backend's rp_take holds) and restores it (seq_load, as
// seq_restore) after the calls before the cut; then the tail. The same tokens without the cut (the calls before it
// stopped at cut_pos, then the tail) must give the restored tail bit for bit, and logits_straight. The QSA records of
// the tail's first call: the reference's equal bit for bit with and without the cut, and its scores against the
// oracle's, also for the pools the cut rebuilt alone (the pool cut_pos falls in and the ones after it): a stale pooled
// key there shows even where it changes no pick.
void run_cut(const variant_ctx & c, dump & d) {
    const veci    toks = d.i32("tokens"), pos = d.i32("positions"), sizes = d.i32("process_sizes");
    const vecf    L = d.f32("logits"), Ls = d.f32("logits_straight");
    const int32_t n_before = (int32_t) d.at("cut_calls").at(0), cut = (int32_t) d.at("cut_pos").at(0);
    check_cfg(d, (int64_t) toks.size());
    size_t n_pre = 0;
    for (int32_t k = 0; k < n_before && k < (int32_t) sizes.size(); ++k) {
        n_pre += (size_t) sizes[(size_t) k];
    }
    bool ok = n_before >= 1 && n_before < (int32_t) sizes.size() && n_pre < toks.size() && cut > 0 &&
              cut < (int32_t) n_pre && pos.size() == toks.size() && d.cfg("n_rs_seq") > 0;
    for (size_t i = 0; ok && i < toks.size(); ++i) {
        ok = pos[i] == (i < n_pre ? (int32_t) i : cut + (int32_t) (i - n_pre));
    }
    const size_t  n_tail = toks.size() - n_pre;
    const int64_t ratio  = c.m->hp().kpool;
    if (!ok || Ls.size() != n_tail * (size_t) c.V) {
        fail("%s: not a cut run (cut_calls %d, cut_pos %d, n_rs_seq %d)", d.path.c_str(), n_before, cut,
             d.cfg("n_rs_seq"));
        return;
    }
    if (ratio <= 1 || cut % ratio == 0) {
        fail("%s: cut_pos %d is not inside a QSA pool (ratio %lld)", d.path.c_str(), cut, (long long) ratio);
        return;
    }
    // the tokens before the cut replay long.q4o's prompt: its QSA picks at near-ties, as in the long run
    variant_ctx cl = c;
    cl.qsa         = c.qsa_long;
    const veci pre_t(toks.begin(), toks.begin() + (int64_t) n_pre), pre_p(pos.begin(), pos.begin() + (int64_t) n_pre);
    const bool force = replays_prompt(cl.qsa, pre_t, pre_p);

    auto fwd = [&](q4::ref_engine & e, int32_t s, size_t i, size_t n, vecf & out) {
        if (n == 0) {
            return;
        }
        q4::ref_span sp;
        sp.seq    = s;
        sp.n      = (int64_t) n;
        sp.tokens = toks.data() + i;
        sp.pos    = pos.data() + i;
        sp.logits = q4::ref_logits::all;
        q4::ref_output o;
        e.forward({ sp }, &o);
        out.insert(out.end(), o.logits[0].begin(), o.logits[0].end());
    };
    // with_cut: every call before the cut, the one that crosses cut_pos split there; else they stop at cut_pos
    auto replay = [&](bool with_cut, qsa_force & qf, vecf & pre, vecf & tail, ref_dumps & rd) {
        q4::ref_engine e(*c.m, opts(d));
        const int32_t  s = e.seq_new();
        if (force) {
            qf.install(e, cl, d, { s });
        }
        std::vector<uint8_t> saved;
        size_t               i = 0;
        for (int32_t k = 0; k < n_before; ++k) {
            const size_t n = (size_t) sizes[(size_t) k];
            const size_t a = (size_t) std::clamp<int64_t>((int64_t) cut - pos[i], 0, (int64_t) n);
            fwd(e, s, i, a, pre);
            if (e.seq_n_tokens(s) == cut && saved.empty()) {
                saved = e.seq_save(s);
            }
            if (with_cut) {
                fwd(e, s, i + a, n - a, pre);
            }
            i += n;
        }
        e.set_qsa_select(nullptr);  // the tail is not the long prompt
        if (with_cut) {
            e.seq_load(s, saved.data(), saved.size());
        }
        if (saved.empty() || e.seq_n_tokens(s) != cut) {
            fail("%s %s: the reference holds %lld tokens at the cut, not %d", c.variant.c_str(), d.run.c_str(),
                 (long long) e.seq_n_tokens(s), cut);
        }
        for (size_t k = (size_t) n_before; k < sizes.size(); ++k) {
            if (k == (size_t) n_before) {
                e.set_dump(rd.fn());  // the tail's first call: its QSA records
            }
            fwd(e, s, i, (size_t) sizes[k], tail);
            e.set_dump(nullptr);
            i += (size_t) sizes[k];
        }
        if (i != toks.size()) {
            throw std::runtime_error("process_sizes do not add up to the tokens");
        }
    };
    qsa_force qf, qf2;
    vecf      pre, tail, pre2, tail2;
    ref_dumps rd, rd2;
    replay(true, qf, pre, tail, rd);
    replay(false, qf2, pre2, tail2, rd2);
    vecf all = pre;
    all.insert(all.end(), tail.begin(), tail.end());
    const veci tp(pos.begin() + (int64_t) n_pre, pos.end());
    compare_logits(c.variant, d.run, "logits", logits_group(c, d), all, L, c.V, pos);
    compare_logits(c.variant, d.run, "logits_straight", logits_group(c, d), tail2, Ls, c.V, tp);
    compare_cut_qsa(c, d, rd, rd2, (int64_t) sizes[(size_t) n_before], cut);
    std::printf("  %-21s %-11s %-30s restore point at %d (pool of cells %lld..%lld), n_rs_seq %d: the restored tail "
                "%s the straight one\n",
                c.variant.c_str(), d.run.c_str(), "restore", cut, (long long) (cut / ratio * ratio),
                (long long) (cut / ratio * ratio + ratio - 1), d.cfg("n_rs_seq"), tail == tail2 ? "equals" : "DIFFERS from");
    if (tail != tail2) {
        fail("%s cut: the reference's restored tail differs from its run without the cut", c.variant.c_str());
    }
    qf.report(cl, d, true);
    qf2.report(cl, d, true, "QSA selection (no cut)");
}

// mtp: the MTP block, teacher-forced with the oracle's hidden rows, and through mtp_draft
void run_mtp(const variant_ctx & c, dump & d) {
    const veci    toks = d.i32("tokens"), pos = d.i32("positions");
    const vecf    h_in = d.f32("mtp_h_in"), mtp_logits = d.f32("mtp_logits");
    const veci    dt = d.i32("draft_tokens"), dp = d.i32("draft_positions"), da = d.i32("draft_argmax");
    const vecf    dh = d.f32("draft_h_in"), dl = d.f32("draft_logits");
    const auto    T  = (int64_t) toks.size();
    const int64_t n_steps = (int64_t) dt.size();
    check_cfg(d, T + n_steps);
    if (!c.m->has_mtp()) {
        fail("%s: an mtp dump for a model without a usable MTP block (%s)", d.path.c_str(), c.m->mtp_note().c_str());
        return;
    }
    if (n_steps < 1) {
        fail("%s: no draft steps", d.path.c_str());
        return;
    }
    qsa_force      qf;
    q4::ref_engine em(*c.m, opts(d, true));
    const int64_t  E = em.hc_dim();
    if ((int64_t) h_in.size() != T * E || (int64_t) dh.size() != n_steps * E) {
        fail("%s: hidden rows of %zu values, the reference's are %lld wide", d.path.c_str(), h_in.size(), (long long) E);
        return;
    }

    // 1. the target: its hidden rows (h_nextn) against the rows the oracle fed (shifted by one, row 0 zero)
    const int32_t st = em.seq_new();
    if (replays_prompt(c.qsa, toks, pos)) {
        qf.install(em, c, d, { st });
    }
    vecf h_rows;
    em.set_dump([&](const q4::ref_tensor & t) {
        if (std::strcmp(t.name, "h_nextn") == 0) {
            h_rows.insert(h_rows.end(), t.data, t.data + t.ne[0] * t.ne[1]);
        }
    });
    {
        q4::ref_span sp;
        sp.seq    = st;
        sp.n      = T;
        sp.tokens = toks.data();
        sp.pos    = pos.data();
        sp.logits = q4::ref_logits::last;
        em.forward({ sp });
    }
    em.set_dump(nullptr);
    if ((int64_t) h_rows.size() != T * E) {
        fail("%s: the reference dumped %zu h_nextn values", d.path.c_str(), h_rows.size());
        return;
    }
    {
        bool zero = true;
        for (int64_t i = 0; i < E; ++i) {
            zero = zero && h_in[(size_t) i] == 0.0f;
        }
        if (!zero) {
            fail("%s: mtp_h_in row 0 is not zero", d.path.c_str());
        }
        const vecf ref(h_rows.begin(), h_rows.end() - E), ora(h_in.begin() + E, h_in.end());
        judge(c.variant, d.run, "mtp_h_in (trunk h_nextn)", "hidden/" + c.wtype, measure(ref, ora),
              fmt("rows 1..%lld", (long long) (T - 1)));
    }

    // 2. the catch-up, one token per step with the oracle's hidden row. Every row is judged, except that mtp.q4o has
    //    no router record: a row that fails the group's bar on its own (rel, nmse, top-1) while the MTP block's own
    //    router (as the reference computes it) is at a near-tie is shown, not judged: the gap between the last chosen
    //    and the first unchosen probability within moe_tie_rel x the k-th probability for F32 and F16 weights, within
    //    mtp_tie_gap where ggml rounds the activations (bars.json, tie_rules). At most one row is excused, and at
    //    least one is judged.
    const std::string mg = "mtp/" + c.wtype;
    const auto        mb = g_set.bars.find(mg);
    auto row_fails = [&](const vecf & r, const float * o) {
        const stats st = measure(r, vecf(o, o + c.V));
        if (mb == g_set.bars.end() || st.bad || st.rel() > mb->second.rel || st.nmse() > mb->second.nmse) {
            return true;
        }
        if ((mg == "mtp/F32") && st.rel() > g_set.plan_rel) {
            return true;
        }
        return top_margin(o, c.V) > g_set.top1_margin && argmax(r.data(), c.V) != argmax(o, c.V);
    };
    int           n_excused = 0;
    const int32_t sm = em.seq_new();
    vecf          lg((size_t) c.V), ho((size_t) E), catchup, catchup_ora;
    veci          catchup_pos;
    vecf          probs;
    int64_t       n_used = 0;
    em.set_dump([&](const q4::ref_tensor & t) {
        if (t.name == nullptr || t.data == nullptr) {
            return;
        }
        if (std::strncmp(t.name, "ffn_moe_probs-", 14) == 0) {
            probs.assign(t.data, t.data + t.ne[0] * t.ne[1]);
        } else if (std::strncmp(t.name, "ffn_moe_topk-", 13) == 0) {
            n_used = t.ne[0];
        }
    });
    const bool rounded = c.wtype != "F32" && c.wtype != "F16";
    for (int64_t k = 0; k < T; ++k) {
        probs.clear();
        em.mtp_step(sm, toks[(size_t) k], pos[(size_t) k], h_in.data() + k * E, lg.data(), ho.data());
        double gap = k_inf, kth = 0.0;
        if (n_used > 0 && (int64_t) probs.size() > n_used) {
            vecf p = probs;
            std::sort(p.begin(), p.end(), std::greater<float>());
            kth = p[(size_t) n_used - 1];
            gap = kth - (double) p[(size_t) n_used];
        }
        const double tie = rounded ? g_set.mtp_tie_gap : g_set.moe_tie_rel * std::fabs(kth);
        const float * o   = mtp_logits.data() + k * c.V;
        if (gap <= tie && (int64_t) mtp_logits.size() >= (k + 1) * c.V && row_fails(lg, o)) {
            const stats st1 = measure(lg, vecf(o, o + c.V));
            std::printf("  %-21s %-11s %-30s position %d: fails %s on its own while the MTP router is at a near-tie "
                        "(gap %.3g, near-tie %.3g): rel %.3g nmse %.3g, not judged\n", c.variant.c_str(),
                        d.run.c_str(), "mtp_logits", pos[(size_t) k], mg.c_str(), gap, tie, st1.rel(), st1.nmse());
            ++n_excused;
            continue;
        }
        catchup.insert(catchup.end(), lg.begin(), lg.end());
        if ((int64_t) mtp_logits.size() >= (k + 1) * c.V) {
            catchup_ora.insert(catchup_ora.end(), o, o + c.V);
        }
        catchup_pos.push_back(pos[(size_t) k]);
    }
    em.set_dump(nullptr);
    if (mtp_logits.size() != (size_t) (T * c.V)) {
        catchup_ora = mtp_logits;  // a size mismatch: the comparison fails on it
    }
    compare_logits(c.variant, d.run, "mtp_logits", mg, catchup, catchup_ora, c.V, catchup_pos);
    if (n_excused > 1 || catchup_pos.empty()) {
        fail("%s mtp_logits: %d catch-up row(s) excused at a near-tie, %zu judged (at most 1 excused, at least 1 "
             "judged)", c.variant.c_str(), n_excused, catchup_pos.size());
    }

    // 3. the draft steps, each with the oracle's token and hidden row; the block's own hidden row against the
    //    oracle's next input
    vecf steps;
    for (int64_t s = 0; s < n_steps; ++s) {
        em.mtp_step(sm, dt[(size_t) s], dp[(size_t) s], dh.data() + s * E, lg.data(), ho.data());
        steps.insert(steps.end(), lg.begin(), lg.end());
        if (s + 1 < n_steps) {
            const vecf ora(dh.begin() + (s + 1) * E, dh.begin() + (s + 2) * E);
            judge(c.variant, d.run, fmt("draft_h_in[%lld] (step %lld out)", (long long) (s + 1), (long long) s),
                  "hidden/" + c.wtype, measure(ho, ora));
        }
    }
    compare_logits(c.variant, d.run, "draft_logits", "mtp/" + c.wtype, steps, dl, c.V, dp);
    for (int64_t s = 0; s < n_steps; ++s) {
        if (s + 1 < n_steps && da[(size_t) s] != dt[(size_t) (s + 1)]) {
            fail("%s: draft_argmax[%lld] is not the next draft token", d.path.c_str(), (long long) s);
        }
    }

    // 4. the same draft through ref_engine::mtp_draft (the reference's own hidden rows and MTP cache); step s is
    //    compared while its input token (the reference's draft of step s-1) is the oracle's
    const q4::ref_draft dr = em.mtp_draft(st, dt[0], (int) n_steps, 0.0f, true);
    if ((int64_t) dr.tokens.size() != n_steps || (int64_t) dr.logits.size() != n_steps) {
        fail("%s: mtp_draft gave %zu tokens and %zu rows of logits for %lld steps", d.path.c_str(), dr.tokens.size(),
             dr.logits.size(), (long long) n_steps);
        return;
    }
    int64_t n_same = 1;
    while (n_same < n_steps && dr.tokens[(size_t) (n_same - 1)] == dt[(size_t) n_same]) {
        ++n_same;
    }
    vecf api;
    for (int64_t s = 0; s < n_same; ++s) {
        api.insert(api.end(), dr.logits[(size_t) s].begin(), dr.logits[(size_t) s].end());
    }
    if (n_same < n_steps) {
        std::printf("  %-21s %-11s %-30s step %lld drafts %d, the oracle %d: steps 0..%lld compared\n",
                    c.variant.c_str(), d.run.c_str(), "mtp_draft", (long long) (n_same - 1),
                    dr.tokens[(size_t) (n_same - 1)], dt[(size_t) n_same], (long long) (n_same - 1));
    }
    compare_logits(c.variant, d.run, "mtp_draft logits", "mtp/" + c.wtype, api,
                   vecf(dl.begin(), dl.begin() + n_same * c.V), c.V, dp);
    em.set_qsa_select(nullptr);
    qf.report(c, d, true);
}

// ---------------------------------------------------------------------------------------------------------------

void compare_variant(const std::string & variant, std::map<std::string, dump *> & runs) {
    const auto        t0   = clk::now();
    const std::string file = variant + ".gguf";
    const std::string path = k_bench_dir + "/" + file;
    auto              skip_all = [&](const char * why) {
        for (auto & r : runs) {
            r.second->st = dump::state::skipped;
        }
        std::printf("%s: skipped, %zu dump(s) not compared (%s)\n", variant.c_str(), runs.size(), why);
    };
    if (!exists(path)) {
        skip_all(("no " + path + ": python3 tools/qwen4/make_tiny_gguf.py --out " + k_bench_dir +
                  " --variant all [--quantize]").c_str());
        return;
    }
    const auto want = g_set.models.find(file);
    if (want == g_set.models.end()) {
        fail("%s: %s does not name the sha256 of %s", variant.c_str(), k_bars_path.c_str(), file.c_str());
    } else {
        const std::string got = sha256_file(path);
        if (got != want->second) {
            fail("%s: %s has sha256 %s, the dumps were made from %s (regenerate the file or the dumps)",
                 variant.c_str(), path.c_str(), got.c_str(), want->second.c_str());
            skip_all("not the file of the dumps");
            return;
        }
    }

    std::unique_ptr<q4::model> m;
    try {
        m = q4::model::load(path);
    } catch (const std::exception & ex) {
        fail("%s: %s", path.c_str(), ex.what());
        skip_all("the file did not load");
        return;
    }
    variant_ctx c;
    c.variant = variant;
    c.m       = m.get();
    c.V       = m->hp().n_vocab;
    c.wtype   = weight_class(variant);
    if (const auto bi = runs.find("batch"); bi != runs.end()) {
        try {
            c.qsa = load_qsa(c, *bi->second);
        } catch (const std::exception & ex) {
            fail("%s: %s", bi->second->path.c_str(), ex.what());
        }
    }
    if (const auto li = runs.find("long"); li != runs.end()) {
        try {
            c.qsa_long = load_qsa(c, *li->second);
        } catch (const std::exception & ex) {
            fail("%s: %s", li->second->path.c_str(), ex.what());
        }
    }
    std::printf("%s: n_embd %u, hc %u, %u layers%s, %u experts (%u used), QSA ratio %u top_k %u, vocab %u, "
                "weights %s\n",
                variant.c_str(), m->hp().n_embd, m->hp().hc_mult, m->hp().n_layer, m->has_mtp() ? " + MTP" : "",
                m->hp().n_expert, m->hp().n_expert_used.empty() ? 0 : m->hp().n_expert_used[0], m->hp().kpool,
                m->hp().indexer_top_k, m->hp().n_vocab, c.wtype.c_str());

    for (auto & r : runs) {
        dump & d = *r.second;
        if (d.run == "batch_probe") {
            continue;  // with batch
        }
        try {
            if (d.run == "batch") {
                auto pi = runs.find("batch_probe");
                run_batch(c, d, pi != runs.end() ? pi->second : nullptr);
            } else if (d.run == "batch_fa" || d.run == "batch_kvf16" || d.run == "batch_kvbf16" ||
                       d.run == "batch_kvq8_0") {
                bool inter = false;  // sparse and conv: with the QSA and MoE records of every position
                for (const q4o::record & rec : d.f.records) {
                    inter = inter || !is_run_record(rec.name);
                }
                if (inter) {
                    // a cache type moves the oracle's own picks: load them from this run when it has them
                    variant_ctx cd = c;
                    if (d.run != "batch" && d.run != "long") {
                        qsa_oracle own = load_qsa(c, d);
                        if (!own.picks.empty()) {
                            cd.qsa = own;
                        }
                    }
                    run_batch(cd, d, nullptr);
                } else {
                    run_calls(c, d);
                }
            } else if (d.run == "long") {
                variant_ctx cl = c;  // its own QSA picks at near-ties: its prompt is longer than batch.q4o's
                cl.qsa         = c.qsa_long;
                run_batch(cl, d, nullptr);
            } else if (d.run == "cut") {
                run_cut(c, d);
            } else if (d.run == "decode" || d.run == "chunked") {
                run_calls(c, d);
            } else if (d.run == "seq2") {
                run_seq2(c, d);
            } else if (d.run == "state") {
                run_state(c, d);
            } else if (d.run == "mtp") {
                run_mtp(c, d);
            } else {
                continue;  // unknown: reported as not compared
            }
            d.st = dump::state::compared;
        } catch (const std::exception & ex) {
            fail("%s %s: %s", variant.c_str(), d.run.c_str(), ex.what());
            d.st = dump::state::compared;
        }
    }
    std::printf("%s: %.2f s\n", variant.c_str(), seconds_since(t0));
}

void print_measured() {
    std::printf("measured (the worst value of each group in this run):\n{\n");
    size_t i = 0;
    for (const auto & w : g_worst) {
        std::printf("  \"%s\": {\"rel\": %.3g, \"nmse\": %.3g, \"rel_at\": \"%s\", \"nmse_at\": \"%s\", \"n\": %d}%s\n",
                    w.first.c_str(), w.second.rel, w.second.nmse, w.second.rel_at.c_str(), w.second.nmse_at.c_str(),
                    w.second.n, ++i < g_worst.size() ? "," : "");
    }
    std::printf("}\n");
}

}  // namespace

int main(int argc, char ** argv) {
    const auto t0 = clk::now();
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--measure") == 0) {
            g_measure = true;
        } else if (std::strcmp(argv[i], "--oracle") == 0 && i + 1 < argc) {
            g_oracle_dir = argv[++i];
        } else {
            std::fprintf(stderr, "usage: test_oracle [--measure] [--oracle DIR]\n");
            return 2;
        }
    }
    if (!exists(g_oracle_dir)) {
        std::printf("test_oracle: skipped (no %s/; run it from the repository root)\n", g_oracle_dir.c_str());
        return 0;
    }
    load_settings();

    // every dump under the oracle directory: <variant>/<run>.q4o
    std::vector<std::unique_ptr<dump>> dumps;
    std::error_code                    ec;
    for (auto it = std::filesystem::recursive_directory_iterator(g_oracle_dir, ec);
         !ec && it != std::filesystem::recursive_directory_iterator(); it.increment(ec)) {
        if (it->path().extension() != ".q4o") {
            continue;
        }
        auto d     = std::make_unique<dump>();
        d->path    = it->path().generic_string();
        d->run     = it->path().stem().string();
        d->variant = it->path().parent_path().filename().string();
        try {
            d->f = q4o::read(d->path);
        } catch (const std::exception & ex) {
            fail("%s", ex.what());
            d->st = dump::state::compared;
        }
        dumps.push_back(std::move(d));
    }
    std::sort(dumps.begin(), dumps.end(), [](const auto & a, const auto & b) { return a->path < b->path; });
    std::printf("test_oracle: %zu dumps in %s/\n", dumps.size(), g_oracle_dir.c_str());

    std::map<std::string, std::map<std::string, dump *>> by_variant;
    for (auto & d : dumps) {
        by_variant[d->variant][d->run] = d.get();
    }
    for (auto & v : by_variant) {
        compare_variant(v.first, v.second);
    }

    // every dump compared (or skipped with its variant), and every record of a compared dump read
    int n_compared = 0, n_skipped = 0;
    for (auto & d : dumps) {
        if (d->st == dump::state::pending) {
            fail("%s: not compared (no comparison for a %s run)", d->path.c_str(), d->run.c_str());
            continue;
        }
        if (d->st == dump::state::skipped) {
            ++n_skipped;
            continue;
        }
        ++n_compared;
        for (const q4o::record & r : d->f.records) {
            if (!d->read.count(r.name)) {
                fail("%s: record %s was not compared", d->path.c_str(), r.name.c_str());
            }
        }
    }

    std::printf("groups (worst of this run / bar):\n");
    for (const auto & w : g_worst) {
        const auto it = g_set.bars.find(w.first);
        std::printf("  %-28s %4d comparisons  rel %-9.3g nmse %-9.3g", w.first.c_str(), w.second.n, w.second.rel,
                    w.second.nmse);
        if (it != g_set.bars.end()) {
            std::printf(" bar rel %-8.2g nmse %-8.2g (set from rel %.3g, nmse %.3g)", it->second.rel, it->second.nmse,
                        it->second.meas_rel, it->second.meas_nmse);
        }
        std::printf("\n");
    }
    if (g_measure) {
        print_measured();
    }
    std::printf("test_oracle: %d dumps compared, %d skipped, %d comparisons, %.2f s\n", n_compared, n_skipped, g_n_cmp,
                seconds_since(t0));
    if (g_fail) {
        std::fprintf(stderr, "test_oracle: %d check(s) failed\n", g_fail);
        return 1;
    }
    std::printf("test_oracle: all checks passed\n");
    return 0;
}
