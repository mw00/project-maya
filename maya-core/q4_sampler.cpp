// SPDX-License-Identifier: Apache-2.0
// Spec: docs/maya-core/spec/grammar.md
// Project Maya - Maya-Core
//
// The token sampler (q4_sampler.h): the chain, its integer weights and the generator.

#include "q4_sampler.h"

#include "q4_dev.h"
#include "q4_gguf.h"  // q4::error
#include "gpu/q4g_topp.h"

#include <algorithm>
#include <atomic>
#include <cfloat>
#include <chrono>
#include <cmath>
#include <cstring>
#include <limits>
#include <random>
#include <string>

namespace q4 {

namespace {

constexpr float    kInf      = std::numeric_limits<float>::infinity();
constexpr double   kLog2e    = 1.4426950408889634;      // log2(e), the nearest double
constexpr double   kWeightZ  = 41.0;                    // y >= 41: 2^40 * 2^-y < 1, weight 0
constexpr double   kOneQ40   = 1099511627776.0;         // 2^40, the most likely token's weight
constexpr uint64_t kLn2Q32   = 2977044472u;             // ln(2) * 2^32, rounded
constexpr int32_t  kMaxVocab = 1 << 23;                 // n_vocab * 2^40 stays within 2^63
constexpr size_t   kHeapMaxK = 1024;                    // top_k above this: nth_element instead of a heap
constexpr int32_t  kLpBlock  = 256;                     // fill_lp's exps, a block at a time
constexpr int32_t  kScanBlock = 256;                    // the scans' blocks (a block's largest key first)
constexpr int32_t  kKeyFltMax = 0x7f7fffff;             // FLT_MAX's scan key
constexpr int32_t  kKeyNegInf = -2139095041;            // -inf's scan key (0x807fffff)

// 2^31 * 2^(-i/64), rounded to nearest (i = 0 .. 63)
constexpr uint32_t kPow2Q31[64] = {
    2147483648u, 2124350982u, 2101467502u, 2078830522u, 2056437387u, 2034285470u, 2012372174u, 1990694927u,
    1969251188u, 1948038440u, 1927054196u, 1906295993u, 1885761398u, 1865448001u, 1845353420u, 1825475297u,
    1805811301u, 1786359126u, 1767116489u, 1748081133u, 1729250827u, 1710623359u, 1692196547u, 1673968228u,
    1655936265u, 1638098541u, 1620452965u, 1602997467u, 1585730000u, 1568648537u, 1551751076u, 1535035634u,
    1518500250u, 1502142985u, 1485961921u, 1469955159u, 1454120821u, 1438457051u, 1422962010u, 1407633882u,
    1392470869u, 1377471191u, 1362633090u, 1347954824u, 1333434672u, 1319070932u, 1304861917u, 1290805962u,
    1276901417u, 1263146652u, 1249540052u, 1236080024u, 1222764986u, 1209593378u, 1196563654u, 1183674286u,
    1170923762u, 1158310587u, 1145833280u, 1133490379u, 1121280436u, 1109202018u, 1097253708u, 1085434106u,
};

inline uint64_t rotl(uint64_t x, int k) { return (x << k) | (x >> (64 - k)); }

// +inf as FLT_MAX; NaN stays NaN (every comparison with it is false, so it is never a candidate)
inline float finite_top(float v) { return std::min(v, FLT_MAX); }

// A logit as an unsigned key in the same order: a larger logit, a larger key; -0 and +0 the same key (not NaN).
inline uint32_t order_key(float v) {
    uint32_t b;
    std::memcpy(&b, &v, sizeof b);
    if ((b & 0x7fffffffu) == 0) {
        return 0x80000000u;  // -0 as +0
    }
    return (b & 0x80000000u) ? ~b : (b | 0x80000000u);
}

// A logit's scan key: a signed integer in the same order, -0 and +0 one key, NaN below everything (INT32_MIN), +inf
// one above FLT_MAX's. Integer operations only (a float comparison would keep compilers from vectorising a loop
// of them unless traps are off).
inline int32_t scan_key(uint32_t u) {
    const uint32_t mag = u & 0x7fffffffu;
    uint32_t       k   = u ^ ((0u - (u >> 31)) & 0x7fffffffu);  // negative: the magnitude's bits flipped
    k &= 0u - (uint32_t) (mag != 0);                            // -0 as +0
    const uint32_t nan = 0u - (uint32_t) (mag > 0x7f800000u);
    k                  = (k & ~nan) | (0x80000000u & nan);      // NaN: the smallest key
    int32_t s;
    std::memcpy(&s, &k, sizeof s);
    return s;
}

inline int32_t scan_key(float v) {
    uint32_t u;
    std::memcpy(&u, &v, sizeof u);
    return scan_key(u);
}

// The value of a scan key (not NaN's).
inline float key_value(int32_t k) {
    uint32_t u;
    std::memcpy(&u, &k, sizeof u);
    u ^= (0u - (u >> 31)) & 0x7fffffffu;
    float v;
    std::memcpy(&v, &u, sizeof v);
    return v;
}

// The largest scan key of x[0, n), +inf counted as FLT_MAX (finite_top's view): -inf's key or below when nothing
// there has a chance. The loop vectorises.
inline int32_t block_max_key(const float * x, int32_t n) {
    int32_t m = std::numeric_limits<int32_t>::min();
    for (int32_t j = 0; j < n; ++j) {
        uint32_t u;
        std::memcpy(&u, x + j, sizeof u);
        const int32_t k = scan_key(u);
        m               = k > m ? k : m;
    }
    return m < kKeyFltMax ? m : kKeyFltMax;
}

// The weight at scale s (log2(e) / T) of a logit l below the row's largest, lmax.
inline uint64_t weight(float lmax, float l, double s) {
    return sampling_detail::pow2_neg_q40(((double) lmax - (double) l) * s);
}

[[noreturn]] void bad(const std::string & what) { throw error("sampling: " + what); }

// exp(x) = 2^i * exp(r): i the nearest integer to x log2(e), r = x - i ln 2 (|r| <= 0.35) with ln 2 split in two
// so that i * hi is exact, exp(r) by its Taylor polynomial of degree 7 (truncation 5e-9). No libm call, and the
// selects work on the bits (a float comparison would keep compilers from vectorising the loop unless traps are
// off), so a loop of them vectorises. Reported numbers only (LP rows).
inline float exp_lp(float x) {
    uint32_t b;
    std::memcpy(&b, &x, sizeof b);
    const uint32_t mag  = b & 0x7fffffffu;
    const uint32_t neg  = b >> 31;
    // live: not a NaN, and x >= 0 (exp 1) or x > -87 (0x42ae0000 = 87.0f): 2^i stays a normal float
    const uint32_t live = (uint32_t) (mag <= 0x7f800000u) & ((neg ^ 1u) | (uint32_t) (mag < 0x42ae0000u));
    const uint32_t xb   = b & (0u - (live & neg));  // x itself, or +0 (x >= 0, or no chance)
    float          xc;
    std::memcpy(&xc, &xb, sizeof xc);
    const int   i  = -(int) (0.5f - xc * 1.44269504088896341f);  // nearest integer to x log2(e), -126 .. 0
    const float fi = (float) i;
    const float r  = (xc - fi * 0.693145751953125f) - fi * 1.42860682030941723212e-6f;
    float       p  = 1.98412698412698413e-04f;  // 1/7!
    p              = p * r + 1.38888888888888889e-03f;
    p              = p * r + 8.33333333333333333e-03f;
    p              = p * r + 4.16666666666666667e-02f;
    p              = p * r + 1.66666666666666667e-01f;
    p              = p * r + 0.5f;
    p              = p * r + 1.0f;
    p              = p * r + 1.0f;
    const int32_t bits = (i + 127) << 23;
    float         s;
    std::memcpy(&s, &bits, sizeof s);
    const float res = p * s;
    uint32_t    rb;
    std::memcpy(&rb, &res, sizeof rb);
    rb &= 0u - live;  // no chance: +0
    float out;
    std::memcpy(&out, &rb, sizeof out);
    return out;
}

}  // namespace

// ---------------------------------------------------------------------------------------------------------------
// integer helpers and the LP rows' exp

namespace sampling_detail {

uint64_t splitmix64(uint64_t & state) {
    state += 0x9E3779B97F4A7C15ull;
    uint64_t z = state;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
}

uint64_t mulhi64(uint64_t a, uint64_t b) {
    const uint64_t a0 = a & 0xffffffffu, a1 = a >> 32;
    const uint64_t b0 = b & 0xffffffffu, b1 = b >> 32;
    const uint64_t p00 = a0 * b0, p01 = a0 * b1, p10 = a1 * b0, p11 = a1 * b1;
    const uint64_t mid = (p00 >> 32) + (p01 & 0xffffffffu) + (p10 & 0xffffffffu);  // < 2^34
    return p11 + (p01 >> 32) + (p10 >> 32) + (mid >> 32);
}

// 2^40 * 2^-y, truncated, within 2e-9 relative for y < 10 and 2 units below. y = n + f: 2^-f = 2^(-i/64) * 2^-r
// with i the top 6 bits of f (the table) and r < 1/64 the rest: 2^-r = exp(-t), t = r ln 2 < 0.011, by its cubic.
uint64_t pow2_neg_q40(double y) {
    if (!(y < kWeightZ)) {
        return 0;  // also +inf and NaN
    }
    if (!(y > 0.0)) {
        return uint64_t(1) << 40;
    }
    const uint64_t q  = (uint64_t) (int64_t) (y * 4294967296.0);  // y in Q32 (exact scaling; truncated); < 2^38
    const uint32_t n  = (uint32_t) (q >> 32);           // 0 .. 40
    const uint32_t f  = (uint32_t) (q & 0xffffffffu);
    const uint64_t r  = f & 0x3ffffffu;                 // Q32, < 2^26
    const uint64_t t  = (r * kLn2Q32) >> 32;            // Q32, < 2^26
    const uint64_t t2 = (t * t) >> 32;
    const uint64_t t3 = (t2 * t) >> 32;
    const uint64_t e  = (uint64_t(1) << 32) - t + (t2 >> 1) - t3 / 6;  // exp(-t) in Q32, <= 2^32
    const uint64_t m  = uint64_t(kPow2Q31[f >> 26]) * e;                // Q63, <= 2^63
    return m >> (23 + n);
}

float exp_neg(float x) { return exp_lp(x); }

}  // namespace sampling_detail

// ---------------------------------------------------------------------------------------------------------------
// generator

void rng256::seed(uint64_t s) {
    uint64_t x = s;
    for (uint64_t & v : s_) {
        v = sampling_detail::splitmix64(x);
    }
}

void rng256::set_state(uint64_t a, uint64_t b, uint64_t c, uint64_t d) {
    s_[0] = a;
    s_[1] = b;
    s_[2] = c;
    s_[3] = d;
}

uint64_t rng256::next() {
    const uint64_t out = rotl(s_[1] * 5, 7) * 9;
    const uint64_t t   = s_[1] << 17;
    s_[2] ^= s_[0];
    s_[3] ^= s_[1];
    s_[1] ^= s_[2];
    s_[0] ^= s_[3];
    s_[2] ^= t;
    s_[3] = rotl(s_[3], 45);
    return out;
}

double rng256::uniform() { return (double) (next() >> 11) * (1.0 / 9007199254740992.0); }

// ---------------------------------------------------------------------------------------------------------------
// sampler: settings and history

sampler::sampler(int32_t n_vocab) : n_vocab_(n_vocab) {
    if (n_vocab < 1 || n_vocab > kMaxVocab) {
        throw error("sampler: n_vocab " + std::to_string(n_vocab) + " is outside 1.." + std::to_string(kMaxVocab));
    }
    reset(sampling_params{}, 0);
}

uint64_t sampler::entropy_seed() {
    static std::atomic<uint64_t> calls{0};
    uint64_t x = (uint64_t) std::chrono::high_resolution_clock::now().time_since_epoch().count();
    try {
        std::random_device rd;
        x ^= ((uint64_t) rd() << 32) ^ (uint64_t) rd();
    } catch (...) {
        // no entropy source: the clock and the counter alone
    }
    x ^= (calls.fetch_add(1) + 1) * 0xD1B54A32D192ED03ull;
    return sampling_detail::splitmix64(x);
}

void sampler::reset(const sampling_params & p, uint64_t seed) {
    if (std::isnan(p.temperature)) {
        bad("temperature is not a number");
    }
    if (std::isnan(p.top_p)) {
        bad("top_p is not a number");
    }
    if (std::isnan(p.min_p)) {
        bad("min_p is not a number");
    }
    if (!std::isfinite(p.repeat_penalty) || !(p.repeat_penalty > 0.0f) || !std::isfinite(1.0f / p.repeat_penalty)) {
        bad("penalty_repeat must be finite and greater than 0");
    }
    if (!std::isfinite(p.frequency_penalty)) {
        bad("penalty_freq must be finite");
    }
    if (!std::isfinite(p.presence_penalty)) {
        bad("penalty_present must be finite");
    }
    if (p.penalty_last_n < -1) {
        bad("penalty_last_n: -1 (the whole history), 0 (no penalties) or a number of tokens");
    }
    for (const auto & b : p.logit_bias) {
        if (b.first < 0 || b.first >= n_vocab_) {
            bad("logit_bias: token " + std::to_string(b.first) + " is outside the vocabulary (n_vocab " +
                std::to_string(n_vocab_) + ")");
        }
        if (std::isnan(b.second)) {
            bad("logit_bias: the bias of token " + std::to_string(b.first) + " is not a number");
        }
    }

    // the draw's scale: a temperature of +inf gives 0 (uniform), a tiny one a huge but finite scale (the maxima
    // alone); greedy has none (and no division by 0)
    grammar_.reset(); pieces_.reset(); ends_.reset(); grammar_after_ = -1;
    p_      = p;
    greedy_ = !(p.temperature > 0.0f);
    s1_     = kLog2e;
    sT_     = greedy_ ? 0.0 : kLog2e / (double) p.temperature;
    pen_on_ = p.penalty_last_n != 0 &&
              (p.repeat_penalty != 1.0f || p.frequency_penalty != 0.0f || p.presence_penalty != 0.0f);
    adjust_ = pen_on_ || !p.logit_bias.empty();

    const size_t V = (size_t) n_vocab_;
    if (adjust_ && work_.size() != V) {
        work_.resize(V);
    }
    if (!greedy_ && cand_.size() != V) {
        cand_.resize(V);
        idx_.resize(V);
        hist_.resize(2048);
    }
    const size_t want = (size_t) std::min<int64_t>(std::max<int32_t>(p.logprobs, 0), n_vocab_);
    if (lp_heap_.size() < want) {
        lp_heap_.resize(want);
    }

    clear_history();
    if (pen_on_) {
        if (cnt_.size() != V) {
            cnt_.assign(V, 0);
            seen_.resize(V);
            slot_.resize(V);
        }
        if (p.penalty_last_n > 0) {
            ring_.reserve(std::min<size_t>((size_t) p.penalty_last_n, 4096));
        }
    }

    rng_.seed(seed);
    seed_  = seed;
    draws_ = 0;
    wsum_  = 0;
}

void sampler::clear_history() {
    for (size_t k = 0; k < seen_n_; ++k) {
        cnt_[(size_t) seen_[k]] = 0;
    }
    seen_n_    = 0;
    ring_head_ = 0;
    ring_.clear();
}

void sampler::count(int32_t id) {
    if (cnt_[(size_t) id]++ == 0) {
        slot_[(size_t) id] = (int32_t) seen_n_;
        seen_[seen_n_++]   = id;
    }
}

void sampler::uncount(int32_t id) {
    if (--cnt_[(size_t) id] == 0) {
        const int32_t at   = slot_[(size_t) id];
        const int32_t last = seen_[--seen_n_];
        seen_[(size_t) at] = last;
        slot_[(size_t) last] = at;
    }
}

void sampler::constrain(const grammar &state, std::shared_ptr<const std::vector<std::string>> pieces,
                        std::shared_ptr<const std::vector<uint8_t>> ends, int32_t after) {
    if (!pieces || !ends || pieces->size() != size_t(n_vocab_) || ends->size() != size_t(n_vocab_))
        bad("grammar vocabulary size mismatch");
    if (after < -1 || after >= n_vocab_) bad("grammar activation token outside vocabulary");
    grammar_after_ = after;
    work_.resize(size_t(n_vocab_));
    grammar_ = state; pieces_ = std::move(pieces); ends_ = std::move(ends); adjust_ = true;
}

void sampler::accept(int32_t id) {
    if (grammar_ && grammar_after_ >= 0) {
        if (id == grammar_after_) grammar_after_ = -1;
    } else if (grammar_) {
        if (id < 0 || id >= n_vocab_) throw grammar_error("grammar: grammar token outside vocabulary");
        if ((*ends_)[size_t(id)]) {
            if (!grammar_->complete()) throw grammar_error("grammar: grammar ended before completion");
        } else if ((*pieces_)[size_t(id)].empty() || !grammar_->feed((*pieces_)[size_t(id)])) {
            throw grammar_error("grammar: token violates grammar");
        }
    }
    if (!pen_on_ || id < 0 || id >= n_vocab_) {
        return;
    }
    const int32_t window = p_.penalty_last_n;
    if (window > 0) {
        if (ring_.size() < (size_t) window) {
            ring_.push_back(id);
        } else {
            uncount(ring_[ring_head_]);
            ring_[ring_head_] = id;
            ring_head_        = (ring_head_ + 1) % (size_t) window;
        }
    }
    count(id);
}

void sampler::accept(const int32_t * ids, size_t n) {
    if (!pen_on_ || ids == nullptr) {
        return;
    }
    size_t start = 0;
    if (p_.penalty_last_n > 0) {  // only the last penalty_last_n valid ids can still be in the window
        size_t valid = 0;
        start        = n;
        while (start > 0 && valid < (size_t) p_.penalty_last_n) {
            --start;
            if (ids[start] >= 0 && ids[start] < n_vocab_) {
                ++valid;
            }
        }
    }
    for (size_t i = start; i < n; ++i) {
        accept(ids[i]);
    }
}

void sampler::advance(uint64_t n) {
    if (greedy_) {
        return;
    }
    for (uint64_t k = 0; k < n; ++k) {
        rng_.next();
    }
    draws_ += n;
}

// ---------------------------------------------------------------------------------------------------------------
// sampler: the chain

// Steps 1-2. The penalties are computed in double: v * repeat_penalty and c * frequency_penalty are exact there
// (24-bit by 24-bit, and a count below 2^29 by 24 bits), so a fused multiply-add rounds exactly as the separate
// operations do, and the one rounding to float is the same on every compiler.
const float * sampler::adjusted(const float * logits) {
    if (!adjust_) {
        return logits;
    }
    float * w = work_.data();
    std::memcpy(w, logits, sizeof(float) * (size_t) n_vocab_);
    for (const auto & b : p_.logit_bias) {
        w[b.first] += b.second;
    }
    if (pen_on_) {
        const bool   rep = p_.repeat_penalty != 1.0f;
        const double rp  = p_.repeat_penalty;
        const double fq  = p_.frequency_penalty;
        const double pr  = p_.presence_penalty;
        for (size_t k = 0; k < seen_n_; ++k) {
            const int32_t id = seen_[k];
            double        v  = w[id];
            if (rep) {
                v = v <= 0.0 ? v * rp : v / rp;
            }
            v -= (double) cnt_[(size_t) id] * fq + pr;
            w[id] = (float) v;
        }
    }
    if (grammar_ && grammar_after_ < 0) {
        for (int32_t id = 0; id < n_vocab_; ++id) {
            if (!std::isfinite(w[id])) continue;
            const bool allowed = (*ends_)[size_t(id)] ? grammar_->complete() : grammar_->allows((*pieces_)[size_t(id)]);
            if (!allowed) w[id] = -kInf;
        }
    }
    return w;
}

// The largest logit's id, the lowest of equal ones; -1 when every logit is -inf or NaN. A block at a time: its
// largest key first (a vectorised loop), and only a block that beats the blocks before it is searched.
int32_t sampler::argmax(const float * src) const {
    int32_t best = -1;
    int32_t bk   = kKeyNegInf;  // -inf and NaN never win
    for (int32_t i0 = 0; i0 < n_vocab_; i0 += kScanBlock) {
        const int32_t nb = std::min(kScanBlock, n_vocab_ - i0);
        const int32_t m  = block_max_key(src + i0, nb);
        if (m > bk) {  // strict: a maximum equal to an earlier block's keeps the earlier id
            bk = m;
            for (int32_t j = 0; j < nb; ++j) {
                if (std::min(scan_key(src[i0 + j]), kKeyFltMax) == m) {  // the block's first
                    best = i0 + j;
                    break;
                }
            }
        }
    }
    return best;
}

// Keeps only the most likely of c[0, n) (in c[0]); 1.
size_t sampler::keep_best(size_t n, bool sorted) {
    cand * c = cand_.data();
    if (!sorted) {
        size_t best = 0;
        for (size_t j = 1; j < n; ++j) {
            if (better(c[j], c[best])) {
                best = j;
            }
        }
        c[0] = c[best];
    }
    return n > 0 ? 1 : 0;
}

// top_p's cut without sorting. c[0, n) is in id order with its weights at temperature 1, target in (0, total]:
// keeps, still in id order, exactly the tokens a walk in better() order keeps - those before the first place where
// the running weight reaches target, that place included. The cut's logit is found by its order key, 11 + 11 + 10
// bits at a time (a histogram of weight by bucket, read from the top: the same test, (double) run >= target, as
// the walk; the sums are monotone, so the walk's place lies in the first bucket whose end passes the test), then
// the tokens of that logit are walked in id order.
size_t sampler::nucleus(size_t n, double target) {
    cand *     c     = cand_.data();
    uint64_t * h     = hist_.data();
    int32_t *  idx   = idx_.data();
    uint64_t   above = 0;  // the weight of the tokens before the current bucket; (double) above < target

    // level 1: the key's top 11 bits, over c itself
    std::fill(h, h + 2048, uint64_t(0));
    for (size_t j = 0; j < n; ++j) {
        h[order_key(c[j].logit) >> 21] += c[j].w;
    }
    uint32_t b = 2047;
    while (b > 0 && (double) (above + h[b]) < target) {
        above += h[b];
        --b;
    }
    uint32_t kcut = b << 21;
    size_t   m    = 0;
    for (size_t j = 0; j < n; ++j) {
        if ((order_key(c[j].logit) >> 21) == b) {
            idx[m++] = (int32_t) j;
        }
    }

    // levels 2 and 3: the next 11 bits, then the last 10, over that bucket's tokens
    static const int      shift[2] = { 10, 0 };
    static const uint32_t mask[2]  = { 0x7ffu, 0x3ffu };
    for (int lv = 0; lv < 2; ++lv) {
        std::fill(h, h + mask[lv] + 1, uint64_t(0));
        for (size_t t = 0; t < m; ++t) {
            const cand & x = c[idx[t]];
            h[(order_key(x.logit) >> shift[lv]) & mask[lv]] += x.w;
        }
        b = mask[lv];
        while (b > 0 && (double) (above + h[b]) < target) {
            above += h[b];
            --b;
        }
        kcut |= b << shift[lv];
        size_t kept = 0;
        for (size_t t = 0; t < m; ++t) {
            if (((order_key(c[idx[t]].logit) >> shift[lv]) & mask[lv]) == b) {
                idx[kept++] = idx[t];
            }
        }
        m = kept;
    }

    // the tokens of the cut's logit (one key), in id order
    int32_t cut = m > 0 ? c[idx[m - 1]].id : -1;
    for (size_t t = 0; t < m; ++t) {
        above += c[idx[t]].w;
        if ((double) above >= target) {
            cut = c[idx[t]].id;
            break;
        }
    }
    size_t out = 0;
    for (size_t j = 0; j < n; ++j) {
        const uint32_t kj = order_key(c[j].logit);
        if (kj > kcut || (kj == kcut && c[j].id <= cut)) {
            c[out++] = c[j];
        }
    }
    return out;
}

// Steps 3-6 over src. Leaves the tokens that can be drawn in cand_[0, n), in id order, with their weights at the
// request's temperature (cand::w), and their sum in wsum_. 0 when every token is banned.
size_t sampler::filter(const float * src) {
    const int32_t V      = n_vocab_;
    cand *        c      = cand_.data();
    size_t        n      = 0;
    bool          sorted = false;  // c[0, n) in the order of better(); else in id order
    bool          have1  = false;  // c[j].w are the weights at temperature 1, total1 their sum
    uint64_t      total1 = 0;
    float         lmax   = -kInf;
    const bool    use_p  = p_.top_p < 1.0f;
    const bool    use_m  = p_.min_p > 0.0f;
    const int32_t k      = p_.top_k;

    // step 3: the candidates
    if (k > 0 && k < V && (size_t) k <= kHeapMaxK) {
        // a heap of the k best so far whose top is the worst of them; a later id never displaces an equal logit.
        // Once it is full, a block whose largest key does not beat the worst is skipped whole.
        const size_t kk = (size_t) k;
        for (int32_t i0 = 0; i0 < V; i0 += kScanBlock) {
            const int32_t nb = std::min(kScanBlock, V - i0);
            if (n == kk && block_max_key(src + i0, nb) <= scan_key(c[0].logit)) {
                continue;
            }
            for (int32_t i = i0; i < i0 + nb; ++i) {
                const float v = finite_top(src[i]);
                if (n < kk) {
                    if (!(v > -kInf)) {
                        continue;
                    }
                    c[n++] = cand{ v, i, 0 };
                    std::push_heap(c, c + n, better_t());
                } else if (v > c[0].logit) {
                    std::pop_heap(c, c + n, better_t());
                    c[n - 1] = cand{ v, i, 0 };
                    std::push_heap(c, c + n, better_t());
                }
            }
        }
        if (n == 0) {
            return 0;
        }
        std::sort(c, c + n, better_t());
        sorted = true;
        lmax   = c[0].logit;
    } else if (k > 0 && k < V) {
        // a large k: the k-th best by selection, then the tokens up to it again in id order (no sort)
        const size_t kk = (size_t) k;
        for (int32_t i = 0; i < V; ++i) {
            const float v = finite_top(src[i]);
            if (v > -kInf) {
                c[n++] = cand{ v, i, 0 };
            }
        }
        if (n == 0) {
            return 0;
        }
        if (n > kk) {
            std::nth_element(c, c + (kk - 1), c + n, better_t());  // a total order: the same k-th token everywhere
            const cand last = c[kk - 1];
            n               = 0;
            for (int32_t i = 0; i < V; ++i) {
                const float v = finite_top(src[i]);
                if (v > -kInf && !better(last, cand{ v, i, 0 })) {
                    c[n++] = cand{ v, i, 0 };
                }
            }
        }
        for (size_t j = 0; j < n; ++j) {
            lmax = std::max(lmax, c[j].logit);
        }
    } else {
        const int32_t mk = block_max_key(src, V);
        if (mk <= kKeyNegInf) {
            return 0;  // every logit -inf or NaN
        }
        lmax = key_value(mk);
        if (!use_p && !use_m) {  // the whole row at the temperature: its weights at once
            uint64_t total = 0;
            for (int32_t i = 0; i < V; ++i) {
                const float v = finite_top(src[i]);
                if (v > -kInf) {
                    const uint64_t w = weight(lmax, v, sT_);
                    if (w > 0) {
                        c[n++] = cand{ v, i, w };
                        total += w;
                    }
                }
            }
            wsum_ = total;
            return n;
        }
        // The candidates with their weights at temperature 1, leaving out those whose weight there is 0 (y1 >= 41):
        // min_p drops them, and for top_p they add nothing to the total and come after its cut (a smaller logit
        // than the cut's, which has a weight), so whatever their weight at the temperature they are never drawn.
        // With min_p and no top_p, also those past ycut: there pow2_neg_q40(y) <= 2^40 2^-y (1 + 4e-9) + 2.5 is
        // below min_p's floor, so min_p's exact test would drop them as well (ycut's margin covers libm's log2; the
        // most likely token, y1 = 0, always stays).
        double ycut = kWeightZ;
        if (use_m && !use_p && p_.min_p <= 1.0f && (double) p_.min_p * kOneQ40 > 4.0) {
            ycut = std::log2(kOneQ40 * (1.0 + 4e-9) / ((double) p_.min_p * kOneQ40 - 2.5)) + 1e-9;
        }
        for (int32_t i = 0; i < V; ++i) {
            const float v = finite_top(src[i]);
            if (v > -kInf) {
                const double y1 = ((double) lmax - (double) v) * s1_;
                if (y1 < kWeightZ && y1 <= ycut) {
                    const uint64_t w1 = sampling_detail::pow2_neg_q40(y1);  // = weight(lmax, v, s1_)
                    c[n++]            = cand{ v, i, w1 };
                    total1 += w1;
                }
            }
        }
        have1 = true;
    }
    return cut(n, sorted, have1, total1, lmax);
}

// Steps 4-6 over cand_[0, n): in better() order when sorted (else id order), with the weights at temperature 1
// when have1 (their sum total1), lmax the largest logit among them.
size_t sampler::cut(size_t n, bool sorted, bool have1, uint64_t total1, float lmax) {
    cand *     c     = cand_.data();
    const bool use_p = p_.top_p < 1.0f;
    const bool use_m = p_.min_p > 0.0f;

    // step 4: top_p, at temperature 1
    if (use_p) {
        if (!have1) {
            for (size_t j = 0; j < n; ++j) {
                c[j].w = weight(lmax, c[j].logit, s1_);
                total1 += c[j].w;
            }
            have1 = true;
        }
        const double target = (double) p_.top_p * (double) total1;  // <= total1: top_p < 1
        if (!(target > 0.0)) {
            n = keep_best(n, sorted);  // top_p <= 0: the most likely token
        } else if (sorted) {
            uint64_t run = 0;
            for (size_t j = 0; j < n; ++j) {
                run += c[j].w;
                if ((double) run >= target) {
                    n = j + 1;
                    break;
                }
            }
        } else {
            n = nucleus(n, target);
        }
    }

    // step 5: min_p, at temperature 1, against the most likely token (weight 2^40)
    if (use_m) {
        if (!have1) {
            for (size_t j = 0; j < n; ++j) {
                c[j].w = weight(lmax, c[j].logit, s1_);
            }
            have1 = true;
        }
        const double floor_w = (double) p_.min_p * kOneQ40;
        size_t       m       = 0;
        for (size_t j = 0; j < n; ++j) {
            if ((double) c[j].w >= floor_w) {
                c[m++] = c[j];
            }
        }
        n = m > 0 ? m : keep_best(n, sorted);  // none: min_p above 1, the most likely token alone
    }

    // step 6: the temperature (at 1 the weights are already there); the draw's order is the id order
    if (sorted) {
        std::sort(c, c + n, [](const cand & a, const cand & b) { return a.id < b.id; });
    }
    uint64_t total = 0;
    if (have1 && sT_ == s1_) {
        for (size_t j = 0; j < n; ++j) {
            total += c[j].w;
        }
    } else {
        for (size_t j = 0; j < n; ++j) {
            c[j].w = weight(lmax, c[j].logit, sT_);
            total += c[j].w;
        }
    }
    wsum_ = total;  // >= 2^40: the most likely token is always kept
    return n;
}

int32_t sampler::draw(size_t n) {
    const uint64_t target = sampling_detail::mulhi64(rng_.next(), wsum_);  // uniform in [0, wsum_)
    ++draws_;
    const cand * c   = cand_.data();
    uint64_t     run = 0;
    int32_t      id  = c[n - 1].id;
    for (size_t j = 0; j < n; ++j) {
        run += c[j].w;
        if (run > target) {
            id = c[j].id;
            break;
        }
    }
    return id;
}

int32_t sampler::sample(const float * logits, logprob_out * lp) {
    const float * src = adjusted(logits);
    int32_t       id  = -1;
    if (greedy_) {
        id = argmax(src);
    } else {
        const size_t n = filter(src);
        if (n > 0) {
            id = draw(n);
        }
    }
    if (lp != nullptr) {
        fill_lp(src, id, *lp);
    }
    return id;
}

bool sampler::sample_device_async(q4_dev_ops & ops, const q4_launch & l, const float * d_logits, int32_t * d_out_tok) {
    if (!gpu_eligible() || d_logits == nullptr || d_out_tok == nullptr) {
        return false;
    }
    const rng256   saved_rng   = rng_;
    const uint64_t saved_draws = draws_;
    q4a_topp       a{};
    a.logits      = d_logits;
    a.out_token   = d_out_tok;
    a.n_vocab     = n_vocab_;
    a.top_k       = p_.top_k;
    a.temperature = p_.temperature;
    a.top_p       = p_.top_p;
    a.min_p       = p_.min_p;
    a.flags       = 0u;
    if (!greedy_) {
        a.rng_u64 = rng_.next();
        ++draws_;
    }
    if (!ops.topp_sample(l, a)) {
        rng_   = saved_rng;
        draws_ = saved_draws;
        return false;
    }
    return true;
}

int32_t sampler::sample_device(q4_dev_ops & ops, const q4_launch & l, const float * d_logits, int32_t * d_out_tok,
                               logprob_out * lp) {
    if (d_logits == nullptr) {
        bad("sample_device: null device logits pointer");
    }
    if (lp == nullptr && d_out_tok != nullptr) {
        const rng256   saved_rng   = rng_;
        const uint64_t saved_draws = draws_;
        if (sample_device_async(ops, l, d_logits, d_out_tok)) {
            int32_t tok = -1;
            ops.copy(l, &tok, d_out_tok, sizeof(tok));
            if (tok < 0) {
                rng_   = saved_rng;
                draws_ = saved_draws;
            }
            return tok;
        }
    }
    if (dev_buf_.size() != (size_t) n_vocab_) {
        dev_buf_.resize((size_t) n_vocab_);
    }
    ops.copy(l, dev_buf_.data(), d_logits, sizeof(float) * (size_t) n_vocab_);
    return sample(dev_buf_.data(), lp);
}

int32_t sampler::top_need() const {
    const int32_t k = p_.top_k;
    return !greedy_ && !adjust_ && k > 0 && k < n_vocab_ && (size_t) k <= kHeapMaxK ? k : 0;
}

// filter()'s step 3 with the heap reads the row's k best in better() order, sorts them and takes the first as lmax;
// a row whose logits are all finite gives these very candidates, so steps 4-6 and the draw run on the same input.
int32_t sampler::sample_top(const top_logit * t, size_t n) {
    if (greedy_ || adjust_) {
        bad("sample_top: the request needs the whole row");
    }
    cand * c = cand_.data();
    size_t m = 0;
    for (size_t j = 0; j < n && m < cand_.size(); ++j) {
        const float v = finite_top(t[j].v);
        if (v > -kInf && t[j].id >= 0 && t[j].id < n_vocab_) {
            c[m++] = cand{ v, t[j].id, 0 };
        }
    }
    if (m == 0) {
        return -1;
    }
    const size_t k = cut(m, /*sorted=*/true, /*have1=*/false, 0, c[0].logit);
    return k > 0 ? draw(k) : -1;
}

void sampler::logprobs(const float * logits, int32_t id, logprob_out & out) { fill_lp(adjusted(logits), id, out); }

void sampler::distribution(const float * logits, std::vector<std::pair<int32_t, double>> & out) {
    out.clear();
    const float * src = adjusted(logits);
    if (greedy_) {
        const int32_t id = argmax(src);
        if (id >= 0) {
            out.emplace_back(id, 1.0);
        }
        return;
    }
    const size_t n = filter(src);
    for (size_t j = 0; j < n; ++j) {
        if (cand_[j].w > 0) {
            out.emplace_back(cand_[j].id, (double) cand_[j].w / (double) wsum_);
        }
    }
}

// The LP row: log-softmax of src at temperature 1 over the whole vocabulary (reported numbers, not decisions).
void sampler::fill_lp(const float * src, int32_t id, logprob_out & out) {
    out.id      = id;
    out.logprob = -kInf;
    out.top.clear();
    const int32_t V    = n_vocab_;
    const size_t  want = (size_t) std::min<int64_t>(std::max<int32_t>(p_.logprobs, 0), V);
    cand *        h    = lp_heap_.data();
    size_t        hn   = 0;
    int32_t       mk   = kKeyNegInf;  // the largest key
    // the largest logit, and the `want` best (a heap whose top is the worst), a block at a time: a block whose
    // largest key does not beat the full heap's worst only counts for the largest
    for (int32_t i0 = 0; i0 < V; i0 += kScanBlock) {
        const int32_t nb = std::min(kScanBlock, V - i0);
        const int32_t bm = block_max_key(src + i0, nb);
        mk               = std::max(mk, bm);
        if (want == 0 || bm <= kKeyNegInf || (hn == want && bm <= scan_key(h[0].logit))) {
            continue;
        }
        for (int32_t i = i0; i < i0 + nb; ++i) {
            const float v = finite_top(src[i]);
            if (!(v > -kInf)) {
                continue;
            }
            if (hn < want) {
                h[hn++] = cand{ v, i, 0 };
                std::push_heap(h, h + hn, better_t());
            } else if (v > h[0].logit) {
                std::pop_heap(h, h + hn, better_t());
                h[hn - 1] = cand{ v, i, 0 };
                std::push_heap(h, h + hn, better_t());
            }
        }
    }
    if (mk <= kKeyNegInf) {
        return;  // nothing has a chance
    }
    const float lmax = key_value(mk);

    // log-sum-exp: the exps a block at a time (a loop without a reduction, which compilers vectorise), summed in
    // double over 8 lanes in a fixed order. x - lmax: <= 0; +inf (lmax is then FLT_MAX), as finite_top, gives 1;
    // -inf and NaN give 0.
    float  e[kLpBlock];
    double acc[8] = { 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0 };
    for (int32_t i0 = 0; i0 < V; i0 += kLpBlock) {
        const int32_t nb = std::min(kLpBlock, V - i0);
        const float * x  = src + i0;
        for (int32_t j = 0; j < nb; ++j) {
            e[j] = exp_lp(x[j] - lmax);
        }
        int32_t j = 0;
        for (; j + 8 <= nb; j += 8) {
            for (int q = 0; q < 8; ++q) {
                acc[q] += (double) e[j + q];
            }
        }
        for (; j < nb; ++j) {
            acc[0] += (double) e[j];
        }
    }
    const double sum  = ((acc[0] + acc[1]) + (acc[2] + acc[3])) + ((acc[4] + acc[5]) + (acc[6] + acc[7]));
    const double logz = (double) lmax + std::log(sum);  // sum >= 1: the largest logit's own term

    if (id >= 0 && id < V) {
        const float v = finite_top(src[id]);
        if (v > -kInf) {
            out.logprob = (float) ((double) v - logz);
        }
    }
    std::sort(h, h + hn, better_t());
    for (size_t j = 0; j < hn; ++j) {
        out.top.emplace_back(h[j].id, (float) ((double) h[j].logit - logz));
    }
}

}  // namespace q4
