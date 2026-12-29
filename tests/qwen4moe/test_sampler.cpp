// Project Maya - qwen4moe
//
// Tests for the token sampler (src/qwen4moe/q4_sampler.cpp): the generator against its reference streams, the
// integer weights and the LP rows' exp, the defaults (the protocol's: greedy), greedy and its ties, each knob alone
// against a distribution worked out here, the chain's order, the penalties' window, the logit bias, the
// log-probabilities, fixed seeds giving fixed token sequences (pinned with an independent model of the chain, so a
// change of generator or arithmetic is caught), the fast paths against the chain written plainly (exact weights and
// the same draw), draws against the distribution, no allocation per token, and the time per sample on a 252k
// vocabulary.
//   test_sampler          runs everything (the speed lines are printed: "speed ... ms/sample")

#include "q4_gguf.h"  // q4::error
#include "q4_sampler.h"

#include <algorithm>
#include <cfloat>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <initializer_list>
#include <limits>
#include <new>
#include <random>
#include <string>
#include <utility>
#include <vector>

// Every allocation of this program is counted, to check that sampling allocates nothing per token.
static long long g_allocs = 0;

void * operator new(std::size_t n) {
    ++g_allocs;
    if (void * p = std::malloc(n ? n : 1)) {
        return p;
    }
    throw std::bad_alloc();
}
void * operator new[](std::size_t n) {
    ++g_allocs;
    if (void * p = std::malloc(n ? n : 1)) {
        return p;
    }
    throw std::bad_alloc();
}
void operator delete(void * p) noexcept { std::free(p); }
void operator delete[](void * p) noexcept { std::free(p); }
void operator delete(void * p, std::size_t) noexcept { std::free(p); }
void operator delete[](void * p, std::size_t) noexcept { std::free(p); }

namespace {

int g_fail = 0;

#define CHECK(cond)                                                              \
    do {                                                                         \
        if (!(cond)) {                                                           \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
            ++g_fail;                                                            \
        }                                                                        \
    } while (0)

using dist_t = std::vector<std::pair<int32_t, double>>;
using ids_t  = std::vector<int32_t>;

const float kInf = std::numeric_limits<float>::infinity();
const float kNaN = std::numeric_limits<float>::quiet_NaN();

// softmax of (id, logit) at temperature t, in id order: the distribution worked out by hand
dist_t softmax(std::vector<std::pair<int32_t, double>> il, double t) {
    double m = -std::numeric_limits<double>::infinity();
    for (const auto & x : il) {
        m = std::max(m, x.second);
    }
    double sum = 0.0;
    for (const auto & x : il) {
        sum += std::exp((x.second - m) / t);
    }
    dist_t out;
    for (const auto & x : il) {
        out.emplace_back(x.first, std::exp((x.second - m) / t) / sum);
    }
    std::sort(out.begin(), out.end());
    return out;
}

// (id, logit) of the given ids of a row
std::vector<std::pair<int32_t, double>> pick(const std::vector<float> & l, const ids_t & ids) {
    std::vector<std::pair<int32_t, double>> out;
    for (int32_t i : ids) {
        out.emplace_back(i, (double) l[(size_t) i]);
    }
    return out;
}

bool same(const dist_t & got, const dist_t & want, double tol, int line) {
    bool ok = got.size() == want.size();
    for (size_t i = 0; ok && i < got.size(); ++i) {
        ok = got[i].first == want[i].first && std::fabs(got[i].second - want[i].second) <= tol;
    }
    if (!ok) {
        std::fprintf(stderr, "  line %d: distribution differs\n    got :", line);
        for (const auto & x : got) {
            std::fprintf(stderr, " %d:%.9f", x.first, x.second);
        }
        std::fprintf(stderr, "\n    want:");
        for (const auto & x : want) {
            std::fprintf(stderr, " %d:%.9f", x.first, x.second);
        }
        std::fprintf(stderr, "\n");
    }
    return ok;
}
#define CHECK_DIST(got, want, tol) CHECK(same((got), (want), (tol), __LINE__))

dist_t dist_of(q4::sampler & s, const std::vector<float> & l) {
    dist_t d;
    s.distribution(l.data(), d);
    return d;
}

ids_t ids_of(const dist_t & d) {
    ids_t out;
    for (const auto & x : d) {
        out.push_back(x.first);
    }
    return out;
}

q4::sampling_params at_temp(float t) {
    q4::sampling_params p;
    p.temperature = t;
    return p;
}

std::vector<float> logs(const std::vector<double> & probs) {
    std::vector<float> out;
    for (double x : probs) {
        out.push_back((float) std::log(x));
    }
    return out;
}

template <typename F> bool throws(F && f, const char * needle) {
    try {
        f();
    } catch (const q4::error & e) {
        return std::string(e.what()).find(needle) != std::string::npos;
    }
    return false;
}

// ---------------------------------------------------------------------------------------------------------------

void test_rng() {
    uint64_t st = 0;
    CHECK(q4::sampling_detail::splitmix64(st) == 0xe220a8397b1dcdafull);  // splitmix64's reference first output
    // xoshiro256** seeded with four splitmix64 outputs (an independent implementation's streams)
    const uint64_t want0[4]  = { 0x99ec5f36cb75f2b4ull, 0xbf6e1f784956452aull, 0x1a5f849d4933e6e0ull,
                                 0x6aa594f1262d2d2cull };
    const uint64_t want42[4] = { 0x15780b2e0c2ec716ull, 0x6104d9866d113a7eull, 0xae17533239e499a1ull,
                                 0xecb8ad4703b360a1ull };
    const uint64_t wantd[4]  = { 0x9e32cfb5bb93eebbull, 0x16006bd9d4ac0014ull, 0x8ada5d6d34b6538eull,
                                 0x7c327ca32346a238ull };
    q4::rng256 r0(0), r42(42), rd(0xDEADBEEFCAFEF00Dull);
    for (int k = 0; k < 4; ++k) {
        CHECK(r0.next() == want0[k]);
        CHECK(r42.next() == want42[k]);
        CHECK(rd.next() == wantd[k]);
    }
    r0.seed(0);
    CHECK(r0.next() == want0[0]);
    // xoshiro256**'s published test vector: the raw state {1, 2, 3, 4}
    const uint64_t want1234[10] = { 11520ull,
                                    0ull,
                                    1509978240ull,
                                    1215971899390074240ull,
                                    1216172134540287360ull,
                                    607988272756665600ull,
                                    16172922978634559625ull,
                                    8476171486693032832ull,
                                    10595114339597558777ull,
                                    2904607092377533576ull };
    q4::rng256     raw;
    raw.set_state(1, 2, 3, 4);
    for (uint64_t w : want1234) {
        CHECK(raw.next() == w);
    }
    q4::rng256 a(5), b(5);
    bool in_range = true, from_bits = true;
    for (int k = 0; k < 1000; ++k) {
        const double u = a.uniform();
        in_range       = in_range && u >= 0.0 && u < 1.0;
        from_bits      = from_bits && u == (double) (b.next() >> 11) * (1.0 / 9007199254740992.0);
    }
    CHECK(in_range);
    CHECK(from_bits);

    using q4::sampling_detail::mulhi64;
    CHECK(mulhi64(~0ull, ~0ull) == 0xfffffffffffffffeull);
    CHECK(mulhi64(1ull << 63, 2) == 1);
    CHECK(mulhi64(0x123456789ABCDEF0ull, 0x0FEDCBA987654321ull) == 0x121fa00ad77d742ull);
    CHECK(mulhi64(12345, 67890) == 0);
}

void test_weights() {
    using q4::sampling_detail::pow2_neg_q40;
    const uint64_t one = 1ull << 40;
    CHECK(pow2_neg_q40(0.0) == one);
    CHECK(pow2_neg_q40(-1.0) == one);
    CHECK(pow2_neg_q40(1.0) == one / 2);
    CHECK(pow2_neg_q40(20.0) == 1ull << 20);
    CHECK(pow2_neg_q40(40.0) == 1);
    CHECK(pow2_neg_q40(40.5) == 0);
    CHECK(pow2_neg_q40(41.0) == 0);
    CHECK(pow2_neg_q40(1e300) == 0);
    CHECK(pow2_neg_q40(std::numeric_limits<double>::infinity()) == 0);
    CHECK(pow2_neg_q40(std::numeric_limits<double>::quiet_NaN()) == 0);
    double   worst_rel = 0.0, worst_abs = 0.0;
    bool     monotone  = true;
    uint64_t prev      = one;
    for (int k = 0; k <= 41 * 4096; ++k) {
        const double   y     = k / 4096.0 + 1e-7 * (k % 7);
        const uint64_t w     = pow2_neg_q40(y);
        const double   exact = std::ldexp(std::exp2(-y), 40);
        const double   err   = std::fabs((double) w - exact);
        if (y < 10.0) {
            worst_rel = std::max(worst_rel, err / exact);
        } else {
            worst_abs = std::max(worst_abs, err);
        }
        monotone = monotone && w <= prev;
        prev     = w;
    }
    CHECK(worst_rel < 4e-9);
    CHECK(worst_abs <= 2.5);
    CHECK(monotone);
    std::printf("weights: max rel err %.2e (y < 10), max abs err %.2f units (y >= 10)\n", worst_rel, worst_abs);

    // the LP rows' exp: 0 for -inf, NaN and from -87 down; 1 from 0 up (+inf: a +inf logit less FLT_MAX); within
    // float rounding of exp between
    using q4::sampling_detail::exp_neg;
    CHECK(exp_neg(0.0f) == 1.0f);
    CHECK(exp_neg(-0.0f) == 1.0f);
    CHECK(exp_neg(2.5f) == 1.0f);
    CHECK(exp_neg(kInf) == 1.0f);
    CHECK(exp_neg(-kInf) == 0.0f);
    CHECK(exp_neg(kNaN) == 0.0f);
    CHECK(exp_neg(-kNaN) == 0.0f);
    CHECK(exp_neg(-87.0f) == 0.0f);
    CHECK(exp_neg(-1000.0f) == 0.0f);
    CHECK(exp_neg(-FLT_MAX) == 0.0f);
    CHECK(exp_neg(-86.99f) > 1.6e-38f && exp_neg(-86.99f) < 1.7e-38f);  // still a normal float
    double worst_exp = 0.0;
    for (int k = 0; k < 869990; ++k) {  // x from 0 down to just above -87
        const float  x  = -(float) k * 1e-4f - (float) (k % 13) * 1e-6f;
        const double ex = std::exp((double) x);
        worst_exp       = std::max(worst_exp, std::fabs((double) exp_neg(x) - ex) / ex);
    }
    CHECK(worst_exp < 1e-6);
    std::printf("LP exp: max rel err %.2e (-87 < x <= 0)\n", worst_exp);
}

// The defaults are a GEN line without sampler keys: greedy, nothing else.
void test_defaults() {
    const q4::sampling_params d;
    CHECK(d.temperature <= 0.0f);
    CHECK(d.top_k <= 0 && d.top_p >= 1.0f && d.min_p <= 0.0f);
    CHECK(d.repeat_penalty == 1.0f && d.frequency_penalty == 0.0f && d.presence_penalty == 0.0f);
    CHECK(d.penalty_last_n == 64 && d.logit_bias.empty() && d.logprobs == 0);
    q4::sampler              s(4);  // a new sampler is greedy until a reset says otherwise
    const std::vector<float> l = { 0.0f, 2.0f, 1.0f, 2.0f };
    CHECK(s.greedy());
    CHECK(s.sample(l.data()) == 1);
    s.reset(d, 99);
    CHECK(s.greedy() && s.sample(l.data()) == 1 && s.draws() == 0);
}

void test_greedy() {
    q4::sampler s(5);
    s.reset(at_temp(0.0f), 1);
    CHECK(s.greedy());
    std::vector<float> l = { 1, 3, 3, 2, 3 };
    CHECK(s.sample(l.data()) == 1);  // three maxima: the lowest id
    s.reset(at_temp(-1.0f), 1);
    CHECK(s.sample(l.data()) == 1);
    q4::sampling_params p = at_temp(0.0f);  // greedy whatever the filters say
    p.top_k               = 1;
    p.top_p               = 0.1f;
    p.min_p               = 0.5f;
    s.reset(p, 1);
    CHECK(s.sample(l.data()) == 1);
    CHECK_DIST(dist_of(s, l), (dist_t{ { 1, 1.0 } }), 0.0);

    l = { kNaN, 2, kNaN, 5, -kInf };  // a NaN never wins
    CHECK(s.sample(l.data()) == 3);
    l = { 1, FLT_MAX, kInf, 0, 0 };   // +inf counts as FLT_MAX: a tie, the lower id
    CHECK(s.sample(l.data()) == 1);
    l = { -kInf, kNaN, -kInf, -kInf, kNaN };
    CHECK(s.sample(l.data()) == -1);  // nothing can be picked
    CHECK(dist_of(s, l).empty());

    p                    = at_temp(0.0f);
    p.logit_bias         = { { 3, -kInf } };  // the largest banned: the next, the lower id of a tie
    s.reset(p, 1);
    l = { 0, 2, 1, 9, 2 };
    CHECK(s.sample(l.data()) == 1);

    p                = at_temp(0.0f);
    p.repeat_penalty = 2.0f;  // 3 / 2 = 1.5 < 2: the penalty moves greedy's pick
    s.reset(p, 1);
    s.accept(3);
    l = { 0, 2, 1, 3, 2 };
    CHECK(s.sample(l.data()) == 1);
    CHECK(s.draws() == 0);  // greedy never draws
}

void test_temperature() {
    q4::sampler              s(5);
    const std::vector<float> l = { 0, 1, 2, 3, -1 };
    for (float t : { 0.5f, 1.0f, 2.0f, 7.0f }) {
        s.reset(at_temp(t), 1);
        CHECK(!s.greedy());
        CHECK_DIST(dist_of(s, l), softmax(pick(l, { 0, 1, 2, 3, 4 }), (double) t), 1e-8);
    }
    s.reset(at_temp(kInf), 1);  // infinite temperature: uniform
    CHECK_DIST(dist_of(s, l), (dist_t{ { 0, 0.2 }, { 1, 0.2 }, { 2, 0.2 }, { 3, 0.2 }, { 4, 0.2 } }), 0.0);
    s.reset(at_temp(1e-30f), 1);  // tiny: every other weight rounds to 0, the draw still happens
    CHECK_DIST(dist_of(s, l), (dist_t{ { 3, 1.0 } }), 0.0);
    CHECK(s.sample(l.data()) == 3);
    CHECK(s.draws() == 1);
}

void test_top_k() {
    q4::sampler              s(5);
    const std::vector<float> l = { 3, 2, 2, 1, 0.5f };
    q4::sampling_params      p = at_temp(1.0f);
    p.top_k                    = 2;  // the tie at 2 goes to id 1
    s.reset(p, 1);
    CHECK_DIST(dist_of(s, l), softmax(pick(l, { 0, 1 }), 1.0), 1e-8);
    p.top_k = 3;
    s.reset(p, 1);
    CHECK_DIST(dist_of(s, l), softmax(pick(l, { 0, 1, 2 }), 1.0), 1e-8);
    for (int k : { 0, -1, 5, 9 }) {
        p.top_k = k;
        s.reset(p, 1);
        CHECK_DIST(dist_of(s, l), softmax(pick(l, { 0, 1, 2, 3, 4 }), 1.0), 1e-8);
    }
    p.top_k = 1;
    s.reset(p, 1);
    CHECK(s.sample(l.data()) == 0);
    CHECK(s.draws() == 1);  // one token left: still one draw

    // ties across the boundary, on the heap path (k <= 1024) and the selection path (k > 1024)
    for (int big = 0; big < 2; ++big) {
        const int32_t      V = big ? 3000 : 100;
        const int32_t      k = big ? 1500 : 20;
        std::vector<float> m((size_t) V);
        for (int32_t i = 0; i < V; ++i) {
            m[(size_t) i] = (float) (i % 7);
        }
        ids_t order((size_t) V);
        for (int32_t i = 0; i < V; ++i) {
            order[(size_t) i] = i;
        }
        std::sort(order.begin(), order.end(), [&](int32_t a, int32_t b) {
            return m[(size_t) a] > m[(size_t) b] || (m[(size_t) a] == m[(size_t) b] && a < b);
        });
        ids_t want(order.begin(), order.begin() + k);
        std::sort(want.begin(), want.end());
        q4::sampler sk(V);
        p.top_k = k;
        sk.reset(p, 1);
        CHECK(ids_of(dist_of(sk, m)) == want);
    }
}

void test_top_p() {
    q4::sampler              s(5);
    const std::vector<float> l = logs({ 0.5, 0.25, 0.125, 0.0625, 0.0625 });
    q4::sampling_params      p = at_temp(1.0f);
    struct {
        float top_p;
        ids_t keep;
    } cases[] = {
        { 0.8f, { 0, 1, 2 } }, { 0.7f, { 0, 1 } },       { 0.4f, { 0 } },          { 0.0f, { 0 } },
        { -1.0f, { 0 } },      { 0.9f, { 0, 1, 2, 3 } }, { 0.95f, { 0, 1, 2, 3, 4 } }, { 1.0f, { 0, 1, 2, 3, 4 } },
    };
    for (const auto & c : cases) {
        p.top_p = c.top_p;
        s.reset(p, 1);
        CHECK_DIST(dist_of(s, l), softmax(pick(l, c.keep), 1.0), 1e-8);
    }
    // the same probabilities at other ids: the tie at 0.0625 goes to the lower id (0, not 3)
    const std::vector<float> l2 = logs({ 0.0625, 0.125, 0.5, 0.0625, 0.25 });
    p.top_p                     = 0.9f;
    s.reset(p, 1);
    CHECK_DIST(dist_of(s, l2), softmax(pick(l2, { 0, 1, 2, 4 }), 1.0), 1e-8);

    // a 5000-token row, nearly flat, so the nucleus runs past the first 256 and 2048 sorted tokens; checked
    // against a full sort and a softmax in double
    const int32_t      V = 5000;
    std::vector<float> m((size_t) V);
    q4::rng256         g(99);
    for (auto & x : m) {
        x = (float) (g.uniform() * 0.75);
    }
    q4::sampler sv(V);
    for (float tp : { 0.03f, 0.5f, 0.9f, 0.99f }) {
        p.top_p = tp;
        sv.reset(p, 1);
        ids_t order((size_t) V);
        for (int32_t i = 0; i < V; ++i) {
            order[(size_t) i] = i;
        }
        std::sort(order.begin(), order.end(), [&](int32_t a, int32_t b) {
            return m[(size_t) a] > m[(size_t) b] || (m[(size_t) a] == m[(size_t) b] && a < b);
        });
        double total = 0.0;
        for (float x : m) {
            total += std::exp((double) x - (double) m[(size_t) order[0]]);
        }
        double run  = 0.0;
        size_t keep = 0;
        while (keep < order.size()) {
            run += std::exp((double) m[(size_t) order[keep]] - (double) m[(size_t) order[0]]) / total;
            ++keep;
            if (run >= (double) tp) {
                break;
            }
        }
        ids_t want(order.begin(), order.begin() + (std::ptrdiff_t) keep);
        std::sort(want.begin(), want.end());
        CHECK_DIST(dist_of(sv, m), softmax(pick(m, want), 1.0), 1e-9);
    }
}

void test_min_p() {
    q4::sampler              s(5);
    const std::vector<float> l = { 0, -1, -2, -3, -4 };
    q4::sampling_params      p = at_temp(1.0f);
    struct {
        float min_p;
        ids_t keep;
    } cases[] = { { 0.2f, { 0, 1 } }, { 0.1f, { 0, 1, 2 } }, { 1.0f, { 0 } }, { 1.5f, { 0 } },
                  { 0.0f, { 0, 1, 2, 3, 4 } }, { -0.5f, { 0, 1, 2, 3, 4 } } };
    for (const auto & c : cases) {
        p.min_p = c.min_p;
        s.reset(p, 1);
        CHECK_DIST(dist_of(s, l), softmax(pick(l, c.keep), 1.0), 1e-8);
    }
    const std::vector<float> t = { 1, 1, 0 };  // two maxima
    q4::sampler              s3(3);
    p.min_p = 1.0f;
    s3.reset(p, 1);
    CHECK_DIST(dist_of(s3, t), (dist_t{ { 0, 0.5 }, { 1, 0.5 } }), 0.0);
    p.min_p = 2.0f;  // above 1: the most likely alone, the lower id of a tie
    s3.reset(p, 1);
    CHECK_DIST(dist_of(s3, t), (dist_t{ { 0, 1.0 } }), 0.0);
}

void test_penalties() {
    q4::sampler              s(4);
    const std::vector<float> l = { 1.0f, 2.0f, 0.5f, -1.0f };
    q4::sampling_params      p = at_temp(1.0f);

    p.repeat_penalty = 2.0f;  // positive logits divided, negative ones multiplied
    s.reset(p, 1);
    s.accept(1);
    s.accept(3);
    CHECK_DIST(dist_of(s, l), softmax({ { 0, 1.0 }, { 1, 1.0 }, { 2, 0.5 }, { 3, -2.0 } }, 1.0), 1e-7);

    p.repeat_penalty    = 1.0f;  // frequency: per occurrence; presence: once
    p.frequency_penalty = 0.5f;
    p.presence_penalty  = 0.25f;
    s.reset(p, 1);
    for (int32_t id : { 2, 2, 2, 0 }) {
        s.accept(id);
    }
    CHECK_DIST(dist_of(s, l), softmax({ { 0, 0.25 }, { 1, 2.0 }, { 2, -1.25 }, { 3, -1.0 } }, 1.0), 1e-7);

    p.repeat_penalty = 2.0f;  // all three: 2 / 2 - 2 * 0.5 - 0.25
    s.reset(p, 1);
    s.accept(1);
    s.accept(1);
    CHECK_DIST(dist_of(s, l), softmax({ { 0, 1.0 }, { 1, -0.25 }, { 2, 0.5 }, { 3, -1.0 } }, 1.0), 1e-7);

    // the window: the last 2 tokens, all of them, none
    p                   = at_temp(1.0f);
    p.frequency_penalty = 1.0f;
    const ids_t hist    = { 0, 1, 2 };
    for (int32_t last_n : { 2, -1, 0 }) {
        p.penalty_last_n = last_n;
        s.reset(p, 1);
        s.accept(hist.data(), hist.size());
        const double a = last_n == -1 ? 1.0 : 0.0, b = last_n != 0 ? 1.0 : 0.0;
        CHECK_DIST(dist_of(s, l), softmax({ { 0, 1.0 - a }, { 1, 2.0 - b }, { 2, 0.5 - b }, { 3, -1.0 } }, 1.0),
                   1e-7);
    }

    // a batch is n single accepts; ids outside the vocabulary (a picture's slots) are skipped and take no place
    p.penalty_last_n = 3;
    const ids_t batch = { 3, 1, -1, 2, 7, 2, 0, -5, 1 };
    q4::sampler one(4), many(4);
    one.reset(p, 1);
    many.reset(p, 1);
    for (int32_t id : batch) {
        one.accept(id);
    }
    many.accept(batch.data(), batch.size());
    CHECK_DIST(dist_of(many, l), dist_of(one, l), 0.0);
    CHECK_DIST(dist_of(one, l), softmax({ { 0, 0.0 }, { 1, 1.0 }, { 2, -0.5 }, { 3, -1.0 } }, 1.0), 1e-7);

    // a long random history against counts over the window: with all logits 0 and frequency_penalty 1, every
    // token's logprob plus its count is the same number
    for (int32_t window : { 37, -1 }) {
        const int32_t       V = 16;
        q4::sampler         sw(V);
        q4::sampling_params pw = at_temp(1.0f);
        pw.frequency_penalty   = 1.0f;
        pw.penalty_last_n      = window;
        pw.logprobs            = V;
        sw.reset(pw, 1);
        const std::vector<float> zero((size_t) V, 0.0f);
        ids_t                    seq;
        q4::rng256               g(7);
        bool                     ok = true;
        q4::logprob_out          lp;
        for (int step = 0; step < 1000; ++step) {
            const int32_t id = (int32_t) (g.next() % (uint64_t) V);
            sw.accept(id);
            seq.push_back(id);
            std::vector<int> cnt((size_t) V, 0);
            const size_t     from = window > 0 && seq.size() > (size_t) window ? seq.size() - (size_t) window : 0;
            for (size_t j = from; j < seq.size(); ++j) {
                ++cnt[(size_t) seq[j]];
            }
            sw.logprobs(zero.data(), 0, lp);
            double first = 0.0;
            for (size_t j = 0; j < lp.top.size(); ++j) {
                const double v = (double) lp.top[j].second + cnt[(size_t) lp.top[j].first];
                if (j == 0) {
                    first = v;
                }
                ok = ok && std::fabs(v - first) < 1e-3;
            }
            ok = ok && lp.top.size() == (size_t) V;
        }
        CHECK(ok);
    }
}

void test_logit_bias() {
    q4::sampler              s(4);
    const std::vector<float> l = { 0.0f, 1.0f, 2.0f, 0.5f };
    q4::sampling_params      p = at_temp(1.0f);
    p.logit_bias               = { { 0, 1.5f }, { 3, -kInf } };
    s.reset(p, 1);
    CHECK_DIST(dist_of(s, l), softmax({ { 0, 1.5 }, { 1, 1.0 }, { 2, 2.0 } }, 1.0), 1e-8);
    p.logit_bias = { { 1, 0.5f }, { 1, 0.25f } };  // an id twice: both
    s.reset(p, 1);
    CHECK_DIST(dist_of(s, l), softmax({ { 0, 0.0 }, { 1, 1.75 }, { 2, 2.0 }, { 3, 0.5 } }, 1.0), 1e-8);
    p.logit_bias = { { 1, kInf } };  // +inf forces the token
    s.reset(p, 1);
    CHECK_DIST(dist_of(s, l), (dist_t{ { 1, 1.0 } }), 0.0);
    CHECK(s.sample(l.data()) == 1);

    p.logit_bias = { { 2, -kInf } };  // the most likely banned: never drawn
    s.reset(p, 3);
    bool never = true;
    for (int k = 0; k < 20000; ++k) {
        never = never && s.sample(l.data()) != 2;
    }
    CHECK(never);

    p.logit_bias = { { 4, 1.0f } };
    CHECK(throws([&] { s.reset(p, 1); }, "logit_bias"));
    p.logit_bias = { { -1, 1.0f } };
    CHECK(throws([&] { s.reset(p, 1); }, "logit_bias"));
    p.logit_bias = { { 1, kNaN } };
    CHECK(throws([&] { s.reset(p, 1); }, "logit_bias"));
}

void test_chain_order() {
    q4::sampling_params p = at_temp(1.0f);

    // 1-2: the bias before the penalty: (1 + 1) / 2 = 1, not 1 / 2 + 1 = 1.5
    {
        q4::sampler              s(2);
        const std::vector<float> l = { 1.0f, 1.25f };
        p                          = at_temp(1.0f);
        p.logit_bias               = { { 0, 1.0f } };
        p.repeat_penalty           = 2.0f;
        s.reset(p, 1);
        s.accept(0);
        const dist_t got = dist_of(s, l);
        CHECK_DIST(got, softmax({ { 0, 1.0 }, { 1, 1.25 } }, 1.0), 1e-8);
        CHECK(got.size() == 2 && std::fabs(got[0].second - softmax({ { 0, 1.5 }, { 1, 1.25 } }, 1.0)[0].second) > 0.1);
    }
    // 2-3: the penalties before top_k: the penalised leader drops out
    {
        q4::sampler              s(3);
        const std::vector<float> l = { 3.0f, 2.0f, 1.0f };
        p                          = at_temp(1.0f);
        p.repeat_penalty           = 10.0f;
        p.top_k                    = 1;
        s.reset(p, 1);
        s.accept(0);
        CHECK_DIST(dist_of(s, l), (dist_t{ { 1, 1.0 } }), 0.0);
    }
    q4::sampler              s4(4);
    const std::vector<float> l4 = logs({ 0.4, 0.3, 0.2, 0.1 });
    // 3-4: top_k, then top_p over what top_k left (0.4 / 0.7 = 0.57 >= 0.5 alone); the other way round keeps 0 and 1
    p       = at_temp(1.0f);
    p.top_k = 2;
    p.top_p = 0.5f;
    s4.reset(p, 1);
    CHECK_DIST(dist_of(s4, l4), (dist_t{ { 0, 1.0 } }), 0.0);
    // 4-5: top_p (0.4 + 0.3 + 0.2 reaches 0.75), then min_p 0.4 (0.2 >= 0.16 stays): 0, 1, 2. min_p first would
    // leave 0, 1, 2 and top_p over them (0.44 + 0.33 >= 0.75) only 0 and 1
    p       = at_temp(1.0f);
    p.top_p = 0.75f;
    p.min_p = 0.4f;
    s4.reset(p, 1);
    CHECK_DIST(dist_of(s4, l4), softmax(pick(l4, { 0, 1, 2 }), 1.0), 1e-8);
    // 4-6 and 5-6: top_p and min_p see temperature 1. At 0.25 first, 0.5^4 : 0.3^4 : 0.2^4 would leave 0 alone.
    q4::sampler              s3(3);
    const std::vector<float> l3 = logs({ 0.5, 0.3, 0.2 });
    p                           = at_temp(0.25f);
    p.top_p                     = 0.7f;
    s3.reset(p, 1);
    CHECK_DIST(dist_of(s3, l3), softmax(pick(l3, { 0, 1 }), 0.25), 1e-8);
    p       = at_temp(0.25f);
    p.min_p = 0.5f;
    s3.reset(p, 1);
    CHECK_DIST(dist_of(s3, l3), softmax(pick(l3, { 0, 1 }), 0.25), 1e-8);
}

// Sequences pinned with an independent model of the chain (the same generator, weights and order written again
// in Python): any change of the generator, the weights or the order of the draw shows here.
void test_seed() {
    std::vector<float> la(32), lc(300);
    for (int i = 0; i < 32; ++i) {
        la[(size_t) i] = (float) ((i * 7919) % 41) * 0.125f - 2.5f;
    }
    for (int i = 0; i < 300; ++i) {
        lc[(size_t) i] = (float) ((i * 7919) % 301) * 0.015625f - 2.0f;
    }
    auto run = [](q4::sampler & s, const std::vector<float> & l, int n) {
        ids_t out;
        for (int k = 0; k < n; ++k) {
            const int32_t id = s.sample(l.data());
            s.accept(id);
            out.push_back(id);
        }
        return out;
    };
    // A: temperature 0.9 over the whole row
    q4::sampler a(32);
    a.reset(at_temp(0.9f), 1234);
    const ids_t want_a = { 5, 27, 24, 27, 6, 27, 18, 10, 20, 20, 19, 11, 6, 20, 13, 27, 20, 27, 27, 27, 26, 12, 13, 5 };
    CHECK(run(a, la, 24) == want_a);
    CHECK(a.draws() == 24);
    // B: every knob, the penalties' window moving with the answer
    q4::sampling_params pb = at_temp(0.7f);
    pb.top_k               = 8;
    pb.top_p               = 0.9f;
    pb.min_p               = 0.05f;
    pb.repeat_penalty      = 1.3f;
    pb.frequency_penalty   = 0.1f;
    pb.presence_penalty    = 0.2f;
    pb.penalty_last_n      = 6;
    q4::sampler b(32);
    b.reset(pb, 42);
    const ids_t want_b = { 6, 19, 26, 27, 27, 20, 20, 26, 19, 13, 20, 6, 27, 12, 26, 27, 19, 26, 20, 20, 6, 6, 13, 27 };
    CHECK(run(b, la, 24) == want_b);
    // C: top_p alone on 300 tokens (the sorted stretch of the full row)
    q4::sampling_params pc = at_temp(1.0f);
    pc.top_p               = 0.8f;
    q4::sampler c(300);
    c.reset(pc, 7);
    const ids_t want_c = { 210, 84,  249, 291, 294, 262, 19, 35, 122, 45,  165, 220,
                           281, 265, 139, 168, 77,  142, 48, 42, 54,  194, 200, 84 };
    CHECK(run(c, lc, 24) == want_c);

    // the same seed again: the same tokens; another seed: others; a copy goes on as the original
    b.reset(pb, 42);
    CHECK(run(b, la, 24) == want_b);
    q4::sampler b2(32);
    b2.reset(pb, 42);
    CHECK(run(b2, la, 24) == want_b);
    b2.reset(pb, 43);
    CHECK(run(b2, la, 24) != want_b);
    b.reset(pb, 42);
    run(b, la, 10);
    q4::sampler b3 = b;
    CHECK(run(b3, la, 14) == ids_t(want_b.begin() + 10, want_b.end()));
    CHECK(run(b, la, 14) == ids_t(want_b.begin() + 10, want_b.end()));

    // a request that goes on from one whose first 10 tokens were sampled: reset, the history, advance(10)
    q4::sampler a2(32);
    a2.reset(at_temp(0.9f), 1234);
    a2.advance(10);
    CHECK(a2.draws() == 10);
    CHECK(run(a2, la, 14) == ids_t(want_a.begin() + 10, want_a.end()));
    q4::sampler b4(32);
    b4.reset(pb, 42);
    b4.accept(want_b.data(), 10);
    b4.advance(10);
    CHECK(run(b4, la, 14) == ids_t(want_b.begin() + 10, want_b.end()));
    a2.reset(at_temp(0.0f), 1234);  // greedy: nothing to skip
    a2.advance(5);
    CHECK(a2.draws() == 0);
}

// The chain written plainly - a full sort, then the walks q4_sampler.h describes - with the sampler's own integer
// weights. The fast paths (top_k's heap and its selection, top_p's histogram, min_p's early cut, the weights at
// temperature 1 kept for the draw) must keep exactly the same tokens with exactly the same weights, and the draw
// must pick the same token from the same 64-bit number.
struct ref_out {
    std::vector<std::pair<int32_t, uint64_t>> w;  // (id, weight at the temperature), id order; greedy: one, weight 1
    uint64_t                                  total = 0;
};

ref_out reference(const std::vector<float> & logits, const q4::sampling_params & p, const ids_t & hist) {
    using q4::sampling_detail::pow2_neg_q40;
    const size_t       V = logits.size();
    std::vector<float> w(logits);
    for (const auto & b : p.logit_bias) {
        w[(size_t) b.first] += b.second;
    }
    if (p.penalty_last_n != 0 &&
        (p.repeat_penalty != 1.0f || p.frequency_penalty != 0.0f || p.presence_penalty != 0.0f)) {
        ids_t valid;
        for (int32_t id : hist) {
            if (id >= 0 && (size_t) id < V) {
                valid.push_back(id);
            }
        }
        const size_t last_n = p.penalty_last_n > 0 ? (size_t) p.penalty_last_n : valid.size();
        const size_t from   = valid.size() > last_n ? valid.size() - last_n : 0;
        std::vector<int> cnt(V, 0);
        for (size_t j = from; j < valid.size(); ++j) {
            ++cnt[(size_t) valid[j]];
        }
        for (size_t i = 0; i < V; ++i) {
            if (cnt[i] > 0) {
                double v = w[i];
                if (p.repeat_penalty != 1.0f) {
                    v = v <= 0.0 ? v * (double) p.repeat_penalty : v / (double) p.repeat_penalty;
                }
                v -= (double) cnt[i] * (double) p.frequency_penalty + (double) p.presence_penalty;
                w[i] = (float) v;
            }
        }
    }
    struct cnd {
        float   l;
        int32_t id;
    };
    std::vector<cnd> c;
    for (size_t i = 0; i < V; ++i) {
        const float v = std::min(w[i], FLT_MAX);
        if (v > -kInf) {
            c.push_back({ v, (int32_t) i });
        }
    }
    ref_out out;
    if (c.empty()) {
        return out;
    }
    std::sort(c.begin(), c.end(),
              [](const cnd & a, const cnd & b) { return a.l > b.l || (a.l == b.l && a.id < b.id); });
    if (!(p.temperature > 0.0f)) {
        out.w.emplace_back(c[0].id, 1);
        out.total = 1;
        return out;
    }
    if (p.top_k > 0 && (size_t) p.top_k < c.size()) {
        c.resize((size_t) p.top_k);
    }
    const float  lmax = c[0].l;
    const double s1   = 1.4426950408889634;
    auto         w1   = [&](float l) { return pow2_neg_q40(((double) lmax - (double) l) * s1); };
    if (p.top_p < 1.0f) {
        uint64_t total = 0;
        for (const cnd & x : c) {
            total += w1(x.l);
        }
        const double target = (double) p.top_p * (double) total;
        size_t       keep   = 1;
        if (target > 0.0) {
            uint64_t run = 0;
            keep         = c.size();
            for (size_t j = 0; j < c.size(); ++j) {
                run += w1(c[j].l);
                if ((double) run >= target) {
                    keep = j + 1;
                    break;
                }
            }
        }
        c.resize(keep);
    }
    if (p.min_p > 0.0f) {
        const double     floor_w = (double) p.min_p * 1099511627776.0;
        std::vector<cnd> kept;
        for (const cnd & x : c) {
            if ((double) w1(x.l) >= floor_w) {
                kept.push_back(x);
            }
        }
        if (kept.empty()) {
            kept.push_back(c[0]);
        }
        c = kept;
    }
    std::sort(c.begin(), c.end(), [](const cnd & a, const cnd & b) { return a.id < b.id; });
    const double sT = s1 / (double) p.temperature;
    for (const cnd & x : c) {
        const uint64_t wt = pow2_neg_q40(((double) lmax - (double) x.l) * sT);
        if (wt > 0) {
            out.w.emplace_back(x.id, wt);
            out.total += wt;
        }
    }
    return out;
}

void test_reference() {
    q4::rng256 g(20261203);
    auto       pick_of = [&](std::initializer_list<double> xs) {
        const size_t j = (size_t) (g.next() % xs.size());
        return *(xs.begin() + j);
    };
    int    cases = 0, mismatches = 0, draws_checked = 0;
    dist_t d;
    for (int it = 0; it < 1500; ++it) {
        const int32_t V = (int32_t) pick_of({ 1, 2, 3, 7, 50, 300, 1100, 3000 });
        // the row: continuous, or on a coarse grid (many ties), with a spread from flat to very wide
        const int    shape  = (int) (g.next() % 4);
        const double spread = pick_of({ 0.01, 0.5, 2.5, 8.0, 40.0 });
        std::vector<float> l((size_t) V);
        for (auto & x : l) {
            const double u = g.uniform() * 2.0 - 1.0;
            x              = (float) (u * spread);
            if (shape == 1) {
                x = std::round(x * 4.0f) / 4.0f;
            } else if (shape == 2) {
                x = (float) (int) (g.next() % 5) - 2.0f;
            }
        }
        if (shape == 3 && V > 2) {  // a few non-finite logits
            l[(size_t) (g.next() % (uint64_t) V)] = -kInf;
            l[(size_t) (g.next() % (uint64_t) V)] = kNaN;
            if (g.next() % 4 == 0) {
                l[(size_t) (g.next() % (uint64_t) V)] = kInf;
            }
        }
        q4::sampling_params p;
        p.temperature = (float) pick_of({ 0.0, 0.05, 0.5, 0.7, 1.0, 1.0, 1.3, 3.0, 1e30 });
        p.top_k       = (int32_t) pick_of({ 0, 0, 1, 2, 5, 40, 64, 1023, 1024, 1025, 2000, 2999, 3000, 5000 });
        p.top_p       = (float) pick_of({ 1.0, 1.0, 0.0, 0.05, 0.5, 0.9, 0.95, 0.999 });
        p.min_p       = (float) pick_of({ 0.0, 0.0, 0.01, 0.05, 0.2, 1.0, 1.5 });
        if (g.next() % 3 == 0) {
            p.repeat_penalty    = (float) pick_of({ 1.0, 1.1, 1.5, 0.8 });
            p.frequency_penalty = (float) pick_of({ 0.0, 0.1, -0.2, 1.0 });
            p.presence_penalty  = (float) pick_of({ 0.0, 0.3, -0.5 });
            p.penalty_last_n    = (int32_t) pick_of({ -1, 0, 1, 4, 64 });
        }
        if (g.next() % 3 == 0) {
            const int nb = 1 + (int) (g.next() % 4);
            for (int j = 0; j < nb; ++j) {  // one draw per statement: the same cases from every compiler
                const int32_t bid = (int32_t) (g.next() % (uint64_t) V);
                const float   bv  = (float) pick_of({ -kInf, -100.0, -1.5, 0.25, 3.0, 100.0 });
                p.logit_bias.emplace_back(bid, bv);
            }
        }
        ids_t hist;
        for (int j = (int) (g.next() % 40); j > 0; --j) {
            hist.push_back((int32_t) (g.next() % (uint64_t) (V + 2)) - 1);  // -1 and V: skipped
        }
        const uint64_t seed = g.next();

        q4::sampler s(V);
        s.reset(p, seed);
        s.accept(hist.data(), hist.size());
        const ref_out r = reference(l, p, hist);
        s.distribution(l.data(), d);
        bool ok = d.size() == r.w.size();
        for (size_t j = 0; ok && j < d.size(); ++j) {
            ok = d[j].first == r.w[j].first && d[j].second == (double) r.w[j].second / (double) r.total;
        }
        // the draw: the first token whose running weight passes floor(x * W / 2^64), x the generator's first output
        int32_t want = -1;
        if (!r.w.empty()) {
            if (s.greedy()) {
                want = r.w[0].first;
            } else {
                q4::rng256     rr(seed);
                const uint64_t target = q4::sampling_detail::mulhi64(rr.next(), r.total);
                uint64_t       run    = 0;
                for (const auto & x : r.w) {
                    run += x.second;
                    if (run > target) {
                        want = x.first;
                        break;
                    }
                }
            }
        }
        const int32_t got = s.sample(l.data());
        ok                = ok && got == want && s.draws() == (s.greedy() || r.w.empty() ? 0u : 1u);
        draws_checked += want >= 0 && !s.greedy() ? 1 : 0;
        ++cases;
        if (!ok) {
            if (++mismatches <= 5) {
                std::fprintf(stderr,
                             "  reference mismatch: V %d T %g top_k %d top_p %g min_p %g rp %g fq %g pr %g last_n %d "
                             "biases %zu: %zu vs %zu tokens, drew %d want %d\n",
                             V, (double) p.temperature, p.top_k, (double) p.top_p, (double) p.min_p,
                             (double) p.repeat_penalty, (double) p.frequency_penalty, (double) p.presence_penalty,
                             p.penalty_last_n, p.logit_bias.size(), d.size(), r.w.size(), got, want);
            }
        }
    }
    CHECK(mismatches == 0);
    std::printf("reference: %d random rows and settings, %d mismatches (%d draws checked)\n", cases, mismatches,
                draws_checked);
}

void test_logprobs() {
    const int32_t      V = 50;
    std::vector<float> l((size_t) V);
    for (int32_t i = 0; i < V; ++i) {
        l[(size_t) i] = (float) ((i * 37) % 50) * 0.1f - 2.0f;
    }
    double m = -1e30, z = 0.0;
    for (float x : l) {
        m = std::max(m, (double) x);
    }
    for (float x : l) {
        z += std::exp((double) x - m);
    }
    const double logz = m + std::log(z);

    q4::sampler         s(V);
    q4::sampling_params p = at_temp(0.7f);
    p.logprobs            = V;
    s.reset(p, 5);
    q4::logprob_out lp;
    const int32_t   id = s.sample(l.data(), &lp);
    CHECK(lp.id == id && lp.top.size() == (size_t) V);
    double sum = 0.0;
    bool   ordered = true, exact = true, own = false;
    for (size_t j = 0; j < lp.top.size(); ++j) {
        sum += std::exp((double) lp.top[j].second);
        ordered = ordered && (j == 0 || lp.top[j - 1].second >= lp.top[j].second);
        exact   = exact && std::fabs(lp.top[j].second - ((double) l[(size_t) lp.top[j].first] - logz)) < 1e-5;
        own     = own || (lp.top[j].first == id && lp.top[j].second == lp.logprob);
    }
    CHECK(std::fabs(sum - 1.0) < 1e-5);
    CHECK(ordered && exact && own);
    CHECK(std::fabs(lp.logprob - ((double) l[(size_t) id] - logz)) < 1e-5);

    // the same numbers at any temperature, greedy included, and for a forced token (no draw)
    for (float t : { 0.3f, 2.0f, 0.0f }) {
        p.temperature = t;
        p.logprobs    = 3;
        s.reset(p, 9);
        q4::logprob_out lt;
        s.sample(l.data(), &lt);
        CHECK(lt.top.size() == 3);
        for (size_t j = 0; j < lt.top.size(); ++j) {
            CHECK(lt.top[j] == lp.top[j]);
        }
        const uint64_t  before = s.draws();
        q4::logprob_out forced;
        s.logprobs(l.data(), 17, forced);
        CHECK(forced.id == 17 && s.draws() == before);
        CHECK(std::fabs(forced.logprob - ((double) l[17] - logz)) < 1e-5);
    }
    p.logprobs = 0;  // the token's own only
    s.reset(p, 9);
    s.sample(l.data(), &lp);
    CHECK(lp.top.empty() && lp.logprob < 0.0f && lp.logprob > -10.0f);
    p.logprobs = 1000;  // more than the vocabulary: all of it
    s.reset(p, 9);
    s.sample(l.data(), &lp);
    CHECK(lp.top.size() == (size_t) V);

    // ties: the lower id first; after the bias and penalties; a banned token: -inf and not listed
    q4::sampler              s4(4);
    const std::vector<float> t4 = { 1.0f, 2.0f, 2.0f, 0.0f };
    q4::sampling_params      p4 = at_temp(0.0f);
    p4.logprobs                 = 4;
    s4.reset(p4, 1);
    s4.sample(t4.data(), &lp);
    CHECK(lp.id == 1 && lp.top.size() == 4 && lp.top[0].first == 1 && lp.top[1].first == 2 &&
          lp.top[2].first == 0 && lp.top[3].first == 3);
    p4.logit_bias     = { { 3, -kInf }, { 0, 0.5f } };
    p4.repeat_penalty = 2.0f;
    s4.reset(p4, 1);
    s4.accept(1);
    s4.sample(t4.data(), &lp);  // row after bias and penalty: 1.5, 1.0, 2.0, -inf
    const double z4 = std::log(std::exp(1.5) + std::exp(1.0) + std::exp(2.0));
    CHECK(lp.id == 2 && lp.top.size() == 3);
    CHECK(lp.top.size() == 3 && lp.top[0].first == 2 && lp.top[1].first == 0 && lp.top[2].first == 1);
    CHECK(std::fabs(lp.top[1].second - (1.5 - z4)) < 1e-6 && std::fabs(lp.top[2].second - (1.0 - z4)) < 1e-6);
    s4.logprobs(t4.data(), 3, lp);
    CHECK(lp.id == 3 && lp.logprob == -kInf);

    // nothing can be picked: -1, and no chance for anything
    const std::vector<float> none = { -kInf, kNaN, -kInf, -kInf };
    p4                            = at_temp(0.8f);
    p4.logprobs                   = 2;
    s4.reset(p4, 1);
    CHECK(s4.sample(none.data(), &lp) == -1);
    CHECK(lp.id == -1 && lp.logprob == -kInf && lp.top.empty() && s4.draws() == 0);

    // a row of several blocks with a short last one, a wide spread and some -inf / NaN / +inf: every listed number
    // against the log-softmax in double, and the probabilities summing to 1
    for (int variant = 0; variant < 3; ++variant) {
        const int32_t      W = 1000 + 37 * variant;
        std::vector<float> row((size_t) W);
        q4::rng256         g(400 + (uint64_t) variant);
        for (auto & x : row) {
            x = (float) ((g.uniform() * 2.0 - 1.0) * (variant == 0 ? 3.0 : 30.0));
        }
        row[7]   = -kInf;
        row[500] = kNaN;
        if (variant == 2) {
            row[123] = kInf;  // FLT_MAX: the others have no chance at all
        }
        auto value = [&](int32_t t) { return std::min((double) row[(size_t) t], (double) FLT_MAX); };  // NaN stays
        double mm = -std::numeric_limits<double>::infinity(), zz = 0.0;
        for (int32_t i = 0; i < W; ++i) {
            if (value(i) > mm) {
                mm = value(i);
            }
        }
        for (int32_t i = 0; i < W; ++i) {
            if (value(i) > -std::numeric_limits<double>::infinity()) {
                zz += std::exp(value(i) - mm);
            }
        }
        const double        lz = mm + std::log(zz);
        q4::sampler         sw(W);
        q4::sampling_params pw = at_temp(1.0f);
        pw.logprobs            = W;
        sw.reset(pw, 1);
        q4::logprob_out lw;
        sw.sample(row.data(), &lw);
        // the error against double, relative beyond 1 (a token with no chance beside a +inf one reads -3.4e38)
        auto   err   = [&](int32_t t, float got) { return std::fabs((double) got - (value(t) - lz)) /
                                                     std::max(1.0, std::fabs(value(t) - lz)); };
        double worst = err(lw.id, lw.logprob), total = 0.0;
        for (const auto & x : lw.top) {
            worst = std::max(worst, err(x.first, x.second));
            total += std::exp((double) x.second);
        }
        CHECK(lw.top.size() == (size_t) W - 2);  // the -inf and the NaN are not listed
        CHECK(worst < 4e-6);
        CHECK(std::fabs(total - 1.0) < 1e-5);
        if (variant == 2) {
            CHECK(lw.id == 123 && lw.top[0].first == 123 && lw.top[0].second == 0.0f && lw.logprob == 0.0f);
        }
        std::printf("logprobs: %d tokens, max err %.2e against double, probabilities sum to 1 %+.1e\n", W, worst,
                    total - 1.0);
    }
}

// Draws against distribution(): frequencies within 6 standard deviations, and nothing outside it.
void test_statistics() {
    const std::vector<float> l = { 1.2f, -0.4f, 2.0f, 0.3f, 1.9f, -2.0f, 0.8f, 1.1f, -0.1f, 0.0f, 2.2f, 0.6f };
    q4::sampling_params      a = at_temp(0.8f);
    a.top_k                    = 6;
    a.top_p                    = 0.9f;
    a.min_p                    = 0.03f;
    q4::sampling_params b      = at_temp(1.3f);
    for (const auto & p : { a, b }) {
        q4::sampler s(12);
        s.reset(p, 2024);
        const dist_t     d = dist_of(s, l);
        const int        n = 200000;
        std::vector<int> hits(12, 0);
        for (int k = 0; k < n; ++k) {
            const int32_t id = s.sample(l.data());
            CHECK(id >= 0 && id < 12);
            ++hits[(size_t) id];
        }
        std::vector<double> want(12, 0.0);
        for (const auto & x : d) {
            want[(size_t) x.first] = x.second;
        }
        double worst = 0.0;
        for (size_t i = 0; i < 12; ++i) {
            const double f     = (double) hits[i] / n;
            const double sigma = std::sqrt(std::max(want[i] * (1.0 - want[i]), 1e-12) / n);
            if (want[i] == 0.0) {
                CHECK(hits[i] == 0);
            } else {
                worst = std::max(worst, std::fabs(f - want[i]) / sigma);
            }
        }
        CHECK(worst < 6.0);
        CHECK(s.draws() == (uint64_t) n);
    }
}

void test_edges() {
    CHECK(throws([] { q4::sampler s(0); }, "n_vocab"));
    CHECK(throws([] { q4::sampler s(-3); }, "n_vocab"));
    CHECK(throws([] { q4::sampler s(1 << 24); }, "n_vocab"));

    q4::sampler              one(1);  // one token: always it
    const std::vector<float> l1 = { -7.0f };
    q4::logprob_out          lp;
    one.reset(at_temp(0.9f), 3);
    CHECK(one.sample(l1.data(), &lp) == 0 && lp.logprob == 0.0f);
    one.reset(at_temp(0.0f), 3);
    CHECK(one.sample(l1.data()) == 0);

    q4::sampler         s(5);
    q4::sampling_params ok = at_temp(0.6f);
    s.reset(ok, 1);
    struct {
        void (*set)(q4::sampling_params &);
        const char * key;
    } bad[] = {
        { [](q4::sampling_params & p) { p.temperature = kNaN; }, "temperature" },
        { [](q4::sampling_params & p) { p.top_p = kNaN; }, "top_p" },
        { [](q4::sampling_params & p) { p.min_p = kNaN; }, "min_p" },
        { [](q4::sampling_params & p) { p.repeat_penalty = 0.0f; }, "penalty_repeat" },
        { [](q4::sampling_params & p) { p.repeat_penalty = -1.0f; }, "penalty_repeat" },
        { [](q4::sampling_params & p) { p.repeat_penalty = kInf; }, "penalty_repeat" },
        { [](q4::sampling_params & p) { p.repeat_penalty = 1e-40f; }, "penalty_repeat" },
        { [](q4::sampling_params & p) { p.frequency_penalty = kInf; }, "penalty_freq" },
        { [](q4::sampling_params & p) { p.presence_penalty = kNaN; }, "penalty_present" },
        { [](q4::sampling_params & p) { p.penalty_last_n = -2; }, "penalty_last_n" },
    };
    for (const auto & b : bad) {
        q4::sampling_params p = ok;
        b.set(p);
        CHECK(throws([&] { s.reset(p, 1); }, b.key));
        CHECK(s.params().temperature == 0.6f);  // a refused reset changes nothing
    }
    // large windows are fine: the ring grows with the history, not to the window
    q4::sampling_params w = ok;
    w.penalty_last_n      = 2000000000;
    w.presence_penalty    = 1.0f;
    s.reset(w, 1);
    for (int k = 0; k < 100; ++k) {
        s.accept(k % 5);
    }
    const std::vector<float> l = { 0, 0, 0, 0, 0 };
    CHECK(dist_of(s, l).size() == 5);
}

// sample_top on a row's top list draws what sample() draws on the row itself (the GPU verify step's lists)
void test_top_list() {
    std::mt19937 g(1234);
    for (const int32_t V : { 300, 5000, 70001 }) {
        std::vector<float>          row((size_t) V);
        std::vector<q4::top_logit>  all((size_t) V);
        for (const int32_t k : { 1, 2, 7, 20, 32 }) {
            for (const float tp : { 1.0f, 0.95f, 0.5f, 0.0f }) {
                for (const float mp : { 0.0f, 0.05f }) {
                    for (const float temp : { 0.3f, 1.0f, 2.5f }) {
                        q4::sampling_params sp;
                        sp.temperature = temp;
                        sp.top_k       = k;
                        sp.top_p       = tp;
                        sp.min_p       = mp;
                        q4::sampler a(V), b(V);
                        a.reset(sp, 77 + (uint64_t) k);
                        b.reset(sp, 77 + (uint64_t) k);
                        CHECK(b.top_need() == k);
                        for (int it = 0; it < 12; ++it) {
                            // a coarse grid of values gives ties at the cut; some -0 and +0
                            std::uniform_int_distribution<int> q(-40, 12);
                            for (int32_t i = 0; i < V; ++i) {
                                const int r = q(g);
                                row[(size_t) i] = r == 0 ? ((i & 1) ? -0.0f : 0.0f) : (float) r * 0.37f;
                            }
                            for (int32_t i = 0; i < V; ++i) {
                                all[(size_t) i] = q4::top_logit{ row[(size_t) i], i };
                            }
                            std::partial_sort(all.begin(), all.begin() + k, all.end(),
                                              [](const q4::top_logit & x, const q4::top_logit & y) {
                                                  return x.v > y.v || (x.v == y.v && x.id < y.id);
                                              });
                            const int32_t ta = a.sample(row.data());
                            const int32_t tb = b.sample_top(all.data(), (size_t) k);
                            CHECK(ta == tb);
                            CHECK(a.draws() == b.draws());
                            a.accept(ta);
                            b.accept(tb);
                        }
                    }
                }
            }
        }
    }
    // the requests that need the whole row
    q4::sampling_params sp;
    q4::sampler         s(1000);
    s.reset(sp, 1);
    CHECK(s.top_need() == 0);  // greedy
    sp.temperature = 1.0f;
    s.reset(sp, 1);
    CHECK(s.top_need() == 0);  // no top_k
    sp.top_k = 1000;
    s.reset(sp, 1);
    CHECK(s.top_need() == 0);  // the whole vocabulary
    sp.top_k = 20;
    s.reset(sp, 1);
    CHECK(s.top_need() == 20);
    sp.logit_bias = { { 3, 1.0f } };
    s.reset(sp, 1);
    CHECK(s.top_need() == 0);  // a bias
    sp.logit_bias.clear();
    sp.repeat_penalty = 1.1f;
    s.reset(sp, 1);
    CHECK(s.top_need() == 0);  // penalties
}

void test_no_alloc() {
    const int32_t      V = 4096;
    std::vector<float> l((size_t) V);
    q4::rng256         g(11);
    for (auto & x : l) {
        x = (float) (g.uniform() * 12.0 - 6.0);
    }
    q4::sampling_params full = at_temp(0.8f);
    full.top_k               = 40;
    full.top_p               = 0.95f;
    full.min_p               = 0.05f;
    full.repeat_penalty      = 1.1f;
    full.frequency_penalty   = 0.2f;
    full.penalty_last_n      = 64;
    full.logit_bias          = { { 5, 2.0f }, { 9, -kInf } };
    full.logprobs            = 5;
    q4::sampling_params nucleus = at_temp(1.0f);
    nucleus.top_p               = 0.9f;
    nucleus.logprobs            = 20;
    q4::sampling_params greedy  = at_temp(0.0f);
    greedy.logprobs             = 3;
    greedy.presence_penalty     = 0.5f;
    greedy.penalty_last_n       = -1;
    q4::sampler     s(V);
    q4::logprob_out lp;
    dist_t          d;
    d.reserve((size_t) V);  // the caller's vectors: sized once by the caller (their growth is not the sampler's)
    lp.top.reserve(32);
    for (const auto & p : { full, nucleus, greedy }) {
        s.reset(p, 77);
        s.accept(s.sample(l.data(), &lp));  // the first token of a request may size what it needs
        s.distribution(l.data(), d);
        const long long before = g_allocs;
        for (int k = 0; k < 50; ++k) {
            s.accept(s.sample(l.data(), &lp));
            s.distribution(l.data(), d);
        }
        CHECK(g_allocs == before);
    }
}

void test_speed() {
    const int32_t      V = 252000;
    std::vector<float> l((size_t) V);
    q4::rng256         g(31);
    for (int32_t i = 0; i < V; i += 2) {  // normal logits (sd 2.5), by Box-Muller
        const double r = std::sqrt(-2.0 * std::log(1.0 - g.uniform())), a = 6.283185307179586 * g.uniform();
        l[(size_t) i] = (float) (2.5 * r * std::cos(a));
        if (i + 1 < V) {
            l[(size_t) i + 1] = (float) (2.5 * r * std::sin(a));
        }
    }
    struct cfg {
        const char *        name;
        q4::sampling_params p;
    };
    std::vector<cfg> cfgs;
    q4::sampling_params p = at_temp(0.0f);
    cfgs.push_back({ "greedy", p });
    p.logprobs = 20;
    cfgs.push_back({ "greedy + logprobs 20", p });
    p       = at_temp(0.8f);
    p.top_k = 40;
    p.top_p = 0.95f;
    p.min_p = 0.05f;
    cfgs.push_back({ "llama.cpp defaults (T 0.8, top_k 40, top_p 0.95, min_p 0.05)", p });
    p       = at_temp(0.7f);
    p.top_k = 20;
    p.top_p = 0.8f;
    cfgs.push_back({ "T 0.7, top_k 20, top_p 0.8", p });
    p.repeat_penalty    = 1.1f;
    p.frequency_penalty = 0.1f;
    p.penalty_last_n    = 64;
    for (int32_t i = 0; i < 8; ++i) {
        p.logit_bias.emplace_back(i * 1000, -1.0f);
    }
    cfgs.push_back({ "the same + penalties (last 64) + 8 biases", p });
    p          = at_temp(0.7f);
    p.top_k    = 20;
    p.top_p    = 0.8f;
    p.logprobs = 20;
    cfgs.push_back({ "T 0.7, top_k 20, top_p 0.8 + logprobs 20", p });
    cfgs.push_back({ "T 1.0, whole row", at_temp(1.0f) });
    p       = at_temp(1.0f);
    p.top_p = 0.95f;
    cfgs.push_back({ "T 1.0, top_p 0.95 alone", p });
    p       = at_temp(1.0f);
    p.min_p = 0.05f;
    cfgs.push_back({ "T 1.0, min_p 0.05 alone", p });

    q4::sampler     s(V);
    q4::logprob_out lp;
    for (const auto & c : cfgs) {
        s.reset(c.p, 5);
        q4::logprob_out * out = c.p.logprobs > 0 ? &lp : nullptr;
        for (int k = 0; k < 2; ++k) {
            s.accept(s.sample(l.data(), out));
        }
        const int  n  = 30;
        const auto t0 = std::chrono::steady_clock::now();
        for (int k = 0; k < n; ++k) {
            s.accept(s.sample(l.data(), out));
        }
        const double ms =
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / n;
        std::printf("speed %-62s %.3f ms/sample (n_vocab %d)\n", c.name, ms, V);
        CHECK(ms < 250.0);  // a bound for a broken path (a sort per token is ~20 ms), not a benchmark
    }
}

}  // namespace

int main() {
    test_rng();
    test_weights();
    test_defaults();
    test_greedy();
    test_temperature();
    test_top_k();
    test_top_p();
    test_min_p();
    test_penalties();
    test_logit_bias();
    test_chain_order();
    test_seed();
    test_reference();
    test_logprobs();
    test_statistics();
    test_edges();
    test_top_list();
    test_no_alloc();
    test_speed();
    if (g_fail) {
        std::fprintf(stderr, "test_sampler: %d check(s) failed\n", g_fail);
        return 1;
    }
    std::printf("test_sampler: all checks passed\n");
    return 0;
}
