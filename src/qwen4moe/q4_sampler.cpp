// Project Maya - qwen4moe
//
// The token sampler (q4_sampler.h): the chain, its integer weights and the generator.

#include "q4_sampler.h"

#include "q4_gguf.h"  // q4::error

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
constexpr int32_t  kMaxVocab = 1 << 23;                 // n_vocab * 2^40 stays below 2^63
constexpr size_t   kHeapMaxK = 1024;                    // top_k above this: nth_element instead of a heap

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

// The weight at scale s (log2(e) / T) of a logit l below the row's largest, lmax.
inline uint64_t weight(float lmax, float l, double s) {
    return sampling_detail::pow2_neg_q40(((double) lmax - (double) l) * s);
}

[[noreturn]] void bad(const std::string & what) { throw error("sampling: " + what); }

}  // namespace

// ---------------------------------------------------------------------------------------------------------------
// integer helpers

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
    const uint64_t q  = (uint64_t) (y * 4294967296.0);  // y in Q32 (a scaling by 2^32 is exact; truncated)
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

}  // namespace sampling_detail

// ---------------------------------------------------------------------------------------------------------------
// generator

void rng256::seed(uint64_t s) {
    uint64_t x = s;
    for (uint64_t & v : s_) {
        v = sampling_detail::splitmix64(x);
    }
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
// sampler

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

    p_      = p;
    s1_     = kLog2e;
    sT_     = kLog2e / (double) p.temperature;  // +inf -> 0 (uniform); a tiny one -> inf (greedy)
    greedy_ = !(p.temperature > 0.0f) || !std::isfinite(sT_);
    pen_on_ = p.penalty_last_n != 0 &&
              (p.repeat_penalty != 1.0f || p.frequency_penalty != 0.0f || p.presence_penalty != 0.0f);
    adjust_ = pen_on_ || !p.logit_bias.empty();

    const size_t V = (size_t) n_vocab_;
    if (adjust_ && work_.size() != V) {
        work_.resize(V);
    }
    if (!greedy_ && cand_.size() != V) {
        cand_.resize(V);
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
    draws_ = 0;
    wsum_  = 0;
}

void sampler::clear_history() {
    for (size_t k = 0; k < seen_n_; ++k) {
        cnt_[seen_[k]] = 0;
    }
    seen_n_    = 0;
    ring_head_ = 0;
    ring_.clear();
}

void sampler::count(int32_t id) {
    if (cnt_[id]++ == 0) {
        slot_[id]         = (int32_t) seen_n_;
        seen_[seen_n_++] = id;
    }
}

void sampler::uncount(int32_t id) {
    if (--cnt_[id] == 0) {
        const int32_t at   = slot_[id];
        const int32_t last = seen_[--seen_n_];
        seen_[at]          = last;
        slot_[last]        = at;
    }
}

void sampler::accept(int32_t id) {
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
            v -= (double) cnt_[id] * fq + pr;
            w[id] = (float) v;
        }
    }
    return w;
}

int32_t sampler::argmax(const float * src) const {
    int32_t best = -1;
    float   bv   = -kInf;
    for (int32_t i = 0; i < n_vocab_; ++i) {
        const float v = finite_top(src[i]);
        if (v > bv) {  // strict: the first (lowest id) of equal maxima stays; NaN and -inf never win
            bv   = v;
            best = i;
        }
    }
    return best;
}

// Steps 3-6 over src. Leaves the tokens that can be drawn in cand_[0, n), in id order, with their weights at the
// request's temperature (cand::w), and their sum in wsum_. 0 when every token is banned.
size_t sampler::filter(const float * src) {
    const int32_t V      = n_vocab_;
    cand *        c      = cand_.data();
    size_t        n      = 0;
    bool          sorted = false;  // c[0, n) in the order of better(); else in id order
    float         lmax   = -kInf;
    const bool    use_p  = p_.top_p < 1.0f;
    const bool    use_m  = p_.min_p > 0.0f;
    const int32_t k      = p_.top_k;

    // step 3: the candidates
    if (k > 0 && k < V) {
        const size_t kk = (size_t) k;
        if (kk <= kHeapMaxK) {
            // a heap of the k best so far whose top is the worst of them; a later id never displaces an equal logit
            for (int32_t i = 0; i < V; ++i) {
                const float v = finite_top(src[i]);
                if (n < kk) {
                    if (!(v > -kInf)) {
                        continue;
                    }
                    c[n++] = cand{ v, i, 0 };
                    std::push_heap(c, c + n, better);
                } else if (v > c[0].logit) {
                    std::pop_heap(c, c + n, better);
                    c[n - 1] = cand{ v, i, 0 };
                    std::push_heap(c, c + n, better);
                }
            }
        } else {
            for (int32_t i = 0; i < V; ++i) {
                const float v = finite_top(src[i]);
                if (v > -kInf) {
                    c[n++] = cand{ v, i, 0 };
                }
            }
            if (n > kk) {
                std::nth_element(c, c + kk, c + n, better);  // a total order: the same k tokens everywhere
                n = kk;
            }
        }
        if (n == 0) {
            return 0;
        }
        std::sort(c, c + n, better);
        sorted = true;
        lmax   = c[0].logit;
    } else {
        for (int32_t i = 0; i < V; ++i) {
            const float v = finite_top(src[i]);
            if (v > lmax) {
                lmax = v;
            }
        }
        if (!(lmax > -kInf)) {
            return 0;
        }
        // Leave out the tokens whose weight is 0 at every step still to come: they can never be drawn and add
        // nothing to top_p's total. The test is the weights' own arithmetic, at the smaller of the two scales.
        const double sp = (use_p || use_m) ? std::min(s1_, sT_) : sT_;
        for (int32_t i = 0; i < V; ++i) {
            const float v = finite_top(src[i]);
            if (v > -kInf && ((double) lmax - (double) v) * sp < kWeightZ) {
                c[n++] = cand{ v, i, 0 };
            }
        }
    }

    // step 4: top_p, at temperature 1
    if (use_p) {
        uint64_t total = 0;
        for (size_t j = 0; j < n; ++j) {
            c[j].w = weight(lmax, c[j].logit, s1_);
            total += c[j].w;
        }
        const double target   = (double) p_.top_p * (double) total;
        size_t       keep     = n;
        size_t       sorted_n = sorted ? n : 0;  // c[0, sorted_n) is in its final order
        uint64_t     run      = 0;
        for (size_t j = 0; j < n; ++j) {
            if (j == sorted_n) {  // order the next stretch: 256 tokens, then 8 times more each time
                const size_t m = std::min(n, std::max<size_t>(256, 8 * sorted_n));
                std::partial_sort(c + j, c + m, c + n, better);
                sorted_n = m;
            }
            run += c[j].w;
            if ((double) run >= target) {  // reached by the last token at the latest: top_p < 1
                keep = j + 1;
                break;
            }
        }
        n      = keep;
        sorted = true;
    }

    // step 5: min_p, at temperature 1, against the most likely token (weight 2^40)
    if (use_m) {
        if (!use_p) {
            for (size_t j = 0; j < n; ++j) {
                c[j].w = weight(lmax, c[j].logit, s1_);
            }
        }
        const double floor_w = (double) p_.min_p * kOneQ40;
        size_t       m       = 0;
        for (size_t j = 0; j < n; ++j) {
            if ((double) c[j].w >= floor_w) {
                c[m++] = c[j];
            }
        }
        if (m == 0) {  // min_p above 1: the most likely token alone
            size_t best = 0;
            for (size_t j = 1; j < n; ++j) {
                if (better(c[j], c[best])) {
                    best = j;
                }
            }
            c[0] = c[best];
            m    = 1;
        }
        n = m;
    }

    // step 6: the temperature; the draw's order is the id order
    if (sorted) {
        std::sort(c, c + n, [](const cand & a, const cand & b) { return a.id < b.id; });
    }
    uint64_t total = 0;
    for (size_t j = 0; j < n; ++j) {
        c[j].w = weight(lmax, c[j].logit, sT_);
        total += c[j].w;
    }
    wsum_ = total;  // >= 2^40: the most likely token is always kept
    return n;
}

int32_t sampler::sample(const float * logits, logprob_out * lp) {
    const float * src = adjusted(logits);
    int32_t       id  = -1;
    if (greedy_) {
        id = argmax(src);
    } else {
        const size_t n = filter(src);
        if (n > 0) {
            const uint64_t target = sampling_detail::mulhi64(rng_.next(), wsum_);  // uniform in [0, wsum_)
            ++draws_;
            const cand * c   = cand_.data();
            uint64_t     run = 0;
            id               = c[n - 1].id;
            for (size_t j = 0; j < n; ++j) {
                run += c[j].w;
                if (run > target) {
                    id = c[j].id;
                    break;
                }
            }
        }
    }
    if (lp != nullptr) {
        fill_lp(src, id, *lp);
    }
    return id;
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

// The LP row: log-softmax of src at temperature 1 over the whole vocabulary (reported numbers, not decisions:
// libm's exp is fine here).
void sampler::fill_lp(const float * src, int32_t id, logprob_out & out) {
    out.id      = id;
    out.logprob = -kInf;
    out.top.clear();
    const int32_t V    = n_vocab_;
    const size_t  want = (size_t) std::min<int64_t>(std::max<int32_t>(p_.logprobs, 0), V);
    cand *        h    = lp_heap_.data();
    size_t        hn   = 0;
    float         lmax = -kInf;
    for (int32_t i = 0; i < V; ++i) {  // the largest logit, and the `want` best (a heap whose top is the worst)
        const float v = finite_top(src[i]);
        if (!(v > -kInf)) {
            continue;
        }
        if (v > lmax) {
            lmax = v;
        }
        if (hn < want) {
            h[hn++] = cand{ v, i, 0 };
            std::push_heap(h, h + hn, better);
        } else if (want > 0 && v > h[0].logit) {
            std::pop_heap(h, h + hn, better);
            h[hn - 1] = cand{ v, i, 0 };
            std::push_heap(h, h + hn, better);
        }
    }
    if (!(lmax > -kInf)) {
        return;  // nothing has a chance
    }
    double sum = 0.0;
    for (int32_t i = 0; i < V; ++i) {
        const float d = finite_top(src[i]) - lmax;
        if (d > -104.0f) {  // exp underflows to 0 in float below
            sum += (double) std::exp(d);
        }
    }
    const double logz = (double) lmax + std::log(sum);
    if (id >= 0 && id < V) {
        const float v = finite_top(src[id]);
        if (v > -kInf) {
            out.logprob = (float) ((double) v - logz);
        }
    }
    std::sort(h, h + hn, better);
    for (size_t j = 0; j < hn; ++j) {
        out.top.emplace_back(h[j].id, (float) ((double) h[j].logit - logz));
    }
}

}  // namespace q4
