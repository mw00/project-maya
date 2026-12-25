// Project Maya - qwen4moe
//
// test_fused_metal.cpp - the Metal backend's fused launches against their separate ones, bit for bit: hc_combine then
// the grouped norm (q4m_hc_combine_norm, metal/q4m_norm.metal) against q4m_hc_combine then q4m_norm, on the decode
// shape (T 1, hc 4, n_embd 2048) and odd ones, with and without the norm's weights; and the layouts the fused launch
// declines. Without a Metal GPU of family Apple7 on macOS 27 it skips (exit 77).

#include "metal/q4m_ctx.h"
#include "metal/q4m_launch.h"

#include "gpu/q4a_hc.h"
#include "gpu/q4a_norm.h"
#include "q4_gguf.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

namespace {

int failures = 0;

void check(bool ok, const std::string & what) {
    std::printf("%s %s\n", ok ? "PASS" : "FAIL", what.c_str());
    failures += ok ? 0 : 1;
}

// the context and the launchers alone: every kernel family of q4_dev_ops refused
struct launchers_only final : q4m_ops_base {
    using q4m_ops_base::q4m_ops_base;
#define Q4M_STUB(name, arg) \
    void name(const q4_launch &, const arg &) override { throw q4::error("launchers_only: no " #name); }
    Q4_DEV_FAMILIES(Q4M_STUB)
#undef Q4M_STUB
};

std::vector<float> normal(size_t n, uint32_t seed, float scale = 1.0f) {
    std::vector<float> v(n);
    uint32_t           x = seed;
    for (size_t i = 0; i < n; i += 2) {  // Box-Muller over an LCG
        x             = x * 1664525u + 1013904223u;
        const float u = ((float) (x >> 8) + 0.5f) / 16777216.0f;
        x             = x * 1664525u + 1013904223u;
        const float w = ((float) (x >> 8) + 0.5f) / 16777216.0f;
        const float m = std::sqrt(-2.0f * std::log(u)) * scale;
        v[i]          = m * std::cos(6.2831853f * w);
        if (i + 1 < n) {
            v[i + 1] = m * std::sin(6.2831853f * w);
        }
    }
    return v;
}

struct dev_buf {
    q4m_ops_base & o;
    float *        p = nullptr;
    size_t         n = 0;
    dev_buf(q4m_ops_base & ops, const std::vector<float> & v) : o(ops), n(v.size()) {
        p = static_cast<float *>(o.alloc(0, n * sizeof(float), q4_mem::device));
        o.copy(q4_launch{ 0, q4_queue_compute }, p, v.data(), n * sizeof(float));
    }
    ~dev_buf() { o.release(0, p, q4_mem::device); }
    std::vector<float> read() const {
        std::vector<float> v(n);
        o.copy(q4_launch{ 0, q4_queue_compute }, v.data(), p, n * sizeof(float));
        return v;
    }
};

bool same_bits(const std::vector<float> & a, const std::vector<float> & b) {
    return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0;
}

// one shape: the separate launches on one copy of the residual, the fused one on another
void combine_norm_case(q4m_ops_base & o, int T, int hc, int E, bool weights, uint32_t seed) {
    const q4_launch    l{ 0, q4_queue_compute };
    const int64_t      D = (int64_t) hc * E;
    const auto         res0 = normal((size_t) (T * D), seed);
    const auto         blk  = normal((size_t) T * E, seed + 1);
    const auto         inj  = normal((size_t) T * hc, seed + 2, 2.0f);
    const auto         gam  = normal((size_t) hc * E, seed + 3);
    dev_buf            r_a(o, res0), r_b(o, res0), b(o, blk), in(o, inj), g(o, gam);
    const std::vector<float> zero((size_t) (T * D), 0.0f);
    dev_buf                  y_a(o, zero), y_b(o, zero);
    q4a_hc_combine     c{};
    c.ldr    = (int32_t) D;
    c.blk    = b.p;
    c.ldb    = E;
    c.inject = in.p;
    c.T      = T;
    c.hc     = hc;
    c.n_embd = E;
    q4a_norm n{};
    n.ldx      = E;
    n.ldy      = E;
    n.rows     = T * hc;
    n.n        = E;
    n.eps      = 1e-6f;
    n.w        = weights ? g.p : nullptr;
    n.w_groups = weights ? hc : 1;

    c.res = r_a.p;
    n.x   = r_a.p;
    n.y   = y_a.p;
    q4m_hc_combine(o, l, c);
    q4m_norm(o, l, n);
    c.res         = r_b.p;
    n.x           = r_b.p;
    n.y           = y_b.p;
    const bool ok = q4m_hc_combine_norm(o, l, c, n);
    o.sync(l);
    const std::string tag = "hc_combine_norm T " + std::to_string(T) + ", hc " + std::to_string(hc) + ", n_embd " +
                            std::to_string(E) + (weights ? ", grouped weights" : ", no weights");
    check(ok && same_bits(r_a.read(), r_b.read()) && same_bits(y_a.read(), y_b.read()),
          tag + ": the residual and the norm bit for bit as the two launches");
}

}  // namespace

int main() {
    std::unique_ptr<q4m_ops_base> ops;
    try {
        ops = std::make_unique<launchers_only>(std::vector<int>{});
    } catch (const q4::error & e) {
        std::printf("SKIP %s\n", e.what());
        return 77;
    }
    q4m_ops_base & o = *ops;

    combine_norm_case(o, 1, 4, 2048, true, 11);   // the decode step of the real model
    combine_norm_case(o, 5, 4, 2048, true, 12);   // a verify window
    combine_norm_case(o, 3, 4, 1000, false, 13);  // a width no work-group divides
    combine_norm_case(o, 2, 3, 333, true, 14);

    // the layouts the fused launch declines, queueing nothing: rows that are not the combine's streams, an output on
    // the residual
    {
        const q4_launch l{ 0, q4_queue_compute };
        const int       T = 2, hc = 4, E = 256;
        dev_buf         r(o, normal((size_t) T * hc * E, 21)), b(o, normal((size_t) T * E, 22)),
            in(o, normal((size_t) T * hc, 23)), y(o, std::vector<float>((size_t) T * hc * E, 0.0f));
        q4a_hc_combine c{};
        c.res    = r.p;
        c.ldr    = hc * E;
        c.blk    = b.p;
        c.ldb    = E;
        c.inject = in.p;
        c.T      = T;
        c.hc     = hc;
        c.n_embd = E;
        q4a_norm n{};
        n.x        = r.p;
        n.ldx      = E;
        n.y        = y.p;
        n.ldy      = E;
        n.rows     = T * hc;
        n.n        = E;
        n.eps      = 1e-6f;
        n.w_groups = 1;
        const uint64_t before = o.launches();
        q4a_norm       other  = n;
        other.x               = y.p;  // another input
        q4a_norm half         = n;
        half.rows             = T;  // fewer rows
        q4a_norm onto         = n;
        onto.y                = r.p + 1;  // the output on the residual
        check(!q4m_hc_combine_norm(o, l, c, other) && !q4m_hc_combine_norm(o, l, c, half) &&
                  !q4m_hc_combine_norm(o, l, c, onto) && o.launches() == before,
              "hc_combine_norm: declined, nothing queued, for another input, fewer rows, an output on the residual");
        o.sync(l);
    }

    std::printf("%s: %d failure(s), %llu kernels launched\n", failures ? "FAILED" : "PASSED", failures,
                (unsigned long long) o.launches());
    return failures ? 1 : 0;
}
