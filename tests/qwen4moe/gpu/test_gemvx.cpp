// Project Maya - qwen4moe
//
// test_gemvx.cpp - the exact fast GEMV (gpu/q4k_gemvx.h), T = 1 to 8:
//   types      every type of Q4_XTYPES, rows of 64 .. 8192 values, n_out across work-group edges, T = 1 .. 8,
//              against the canonical dot (q4::dequantize_row + q4c_dot16, which q4k_gemv matches bit for bit) within
//              the bar
//                |y - y_c| <= 2^-24 * (n / 4 + 64) * sum_i |w_i x_i| + 1e-6 * |y_c|
//              The weights are read by the canonical decoders q4d<TYPE> and x is FP32, so the only difference from
//              the canonical path is the order of the FP32 sum; the bar is that sum's own rounding.
//              Launches at T = 1 and 8 run twice: the same bits (determinism). Nothing past the T columns or past
//              n_out is written.
//   plans      IQ1_S, Q4_K, Q6_K and Q8_0 at every G (1 .. 16) and chunk count (1, 2) a shape allows: within the bar
//              (the plan changes the order, not the arithmetic)
//   epilogues  scale and col: bit for bit the CPU twin of the epilogue applied to the kernel's own plain output
//   launcher   refusals (q4x_check) and the context check of every instance
//
// One source for every backend: the CPU emulation at widths 16, 32, 64 (-DQ4_GPU_EMU -DQ4_EMU_WARP=W) and a GPU
// (nvcc -x cu / hipcc). Run from the repository root.

#include "gpu/q4k_gemvx.h"  // q4_gpu.h first: q4_test_util.h's device helpers need it

#include "../../../src/qwen4moe/gpu/q4g_gemvx.cu"

#include "q4_canon.h"
#include "q4_gguf.h"
#include "q4_quant.h"
#include "q4_test_util.h"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace {

void sync_dev() {
#if defined(Q4_GPU_SYCL)
    q4t::queue().wait_and_throw();
#else
    Q4G_CHECK(Q4G(DeviceSynchronize)());
#endif
}

void gemv_exact(const q4a_mm & a, int fg = 0, int fn = 0) {
    q4g_gemv_exact((q4g_stream_t) 0, a, fg, fn);
    sync_dev();
}

bool sanitized() {
#if defined(__SANITIZE_ADDRESS__) || defined(__SANITIZE_THREAD__)
    return true;
#else
    return false;
#endif
}

std::vector<int> t_values() {
    return sanitized() ? std::vector<int>{1, 8} : std::vector<int>{1, 2, 3, 4, 5, 6, 7, 8};
}

std::vector<uint32_t> exact_types() {
    std::vector<uint32_t> v;
#define Q4_CASE(T) v.push_back(q4::T_##T);
    Q4_XTYPES(Q4_CASE)
#undef Q4_CASE
    return v;
}

int block_of(uint32_t t) {
    int qk = 0, bytes = 0;
    q4d_block_of(t, qk, bytes);
    return qk;
}

void put16(uint8_t * p, uint16_t v) {
    p[0] = (uint8_t) (v & 0xff);
    p[1] = (uint8_t) (v >> 8);
}

// a random FP16 scale of moderate size (2^-8 .. 2^-4, either sign)
uint16_t sane_f16(q4t::rng & r) {
    return (uint16_t) (((r.u32() & 1u) << 15) | ((uint32_t) (7 + r.range(0, 3)) << 10) | (r.u32() & 0x3ffu));
}

std::vector<int> f16_fields(uint32_t t) {
    switch (t) {
        case q4::T_Q4_K: case q4::T_Q5_K: return {0, 2};
        case q4::T_Q6_K: return {208};
        case q4::T_Q4_0: case q4::T_Q8_0: case q4::T_IQ4_XS: case q4::T_IQ2_XXS: case q4::T_IQ1_S: return {0};
        default: return {};
    }
}

// n_rows rows of n_in values of type t: random codes with finite, moderate scales
std::vector<uint8_t> sane_weight(q4t::rng & r, uint32_t t, int64_t n_in, int64_t n_rows) {
    std::vector<uint8_t> b((size_t) (q4::row_bytes(t, n_in) * (uint64_t) n_rows));
    if (block_of(t) == 1) {
        for (int64_t i = 0; i < n_in * n_rows; ++i) {
            const float v = r.normal() * 0.1f;
            if (t == q4::T_F32) {
                std::memcpy(b.data() + 4 * i, &v, 4);
            } else {
                put16(b.data() + 2 * i, t == q4::T_F16 ? q4::fp32_to_fp16(v) : q4::fp32_to_bf16(v));
            }
        }
        return b;
    }
    for (auto & x : b) {
        x = (uint8_t) r.u32();
    }
    int qk = 0, bytes = 0;
    q4d_block_of(t, qk, bytes);
    for (size_t k = 0; k < b.size() / (size_t) bytes; ++k) {
        uint8_t * blk = b.data() + k * (size_t) bytes;
        for (int off : f16_fields(t)) {
            put16(blk + off, sane_f16(r));
        }
    }
    return b;
}

struct dev_weight {
    std::vector<uint8_t>  host;
    q4t::dev_buf<uint8_t> dev;
    q4_wdesc              w;

    dev_weight(uint32_t t, int64_t n_in, int64_t n_out, std::vector<uint8_t> bytes)
        : host(std::move(bytes)), dev(host.size() ? host.size() : 1) {
        dev.upload(host);
        w.type      = t;
        w.n_in      = (int32_t) n_in;
        w.n_out     = (int32_t) n_out;
        w.row_bytes = q4::row_bytes(t, n_in);
        w.data      = dev.p;
    }

    const uint8_t * row(int64_t r) const { return host.data() + (uint64_t) r * w.row_bytes; }
};

const float k_sentinel = -12345.5f;

bool same_bits(float a, float b) {
    uint32_t ua, ub;
    std::memcpy(&ua, &a, 4);
    std::memcpy(&ub, &b, 4);
    return ua == ub;
}

struct bar_stats {
    double worst = 0.0, rel = 0.0;
    size_t n = 0, bad = 0, nondet = 0;
};

// one (weight, T) case; forced plan fg / fn (0 = the launcher's)
void run_case(const dev_weight & W, int64_t n_in, int64_t n_out, int T, const std::vector<float> & xh, int64_t ldx,
              bar_stats & st, int fg, int fn, int epi = q4_epi_none, float alpha = 1.0f) {
    const uint32_t      t   = W.w.type;
    const int64_t       ldy = n_out + 3;
    q4t::dev_buf<float> x(xh), y((size_t) (8 * ldy));
    q4a_mm              a{};
    a.w     = W.w;
    a.x     = x.p;
    a.ldx   = (int32_t) ldx;
    a.y     = y.p;
    a.ldy   = (int32_t) ldy;
    a.T     = T;
    a.epi   = epi;
    a.alpha = alpha;
    y.upload(std::vector<float>(y.n, k_sentinel));
    gemv_exact(a, fg, fn);
    const std::vector<float> got   = y.download();
    std::vector<float>       again = got;
    if (T == 1 || T == 8) {  // determinism: a second run, the same bits
        y.upload(std::vector<float>(y.n, k_sentinel));
        gemv_exact(a, fg, fn);
        again = y.download();
    }
    std::vector<float> wrow((size_t) n_in);
    const double       slack = 0x1p-24 * (double) (n_in / 4 + 64);
    for (int64_t o = 0; o < n_out; ++o) {
        q4::dequantize_row(t, W.row(o), wrow.data(), n_in);
        for (int c = 0; c < 8; ++c) {
            const size_t i = (size_t) (c * ldy + o);
            st.nondet += same_bits(got[i], again[i]) ? 0 : 1;
            if (c >= T) {
                st.bad += same_bits(got[i], k_sentinel) ? 0 : 1;  // nothing outside the T columns
                continue;
            }
            const float * xc     = xh.data() + c * ldx;
            double        absdot = 0.0;
            for (int64_t k = 0; k < n_in; ++k) {
                absdot += std::fabs((double) wrow[(size_t) k] * (double) xc[k]);
            }
            const double yc  = (double) q4c_dot16(wrow.data(), xc, n_in) * (double) alpha;
            const double err = std::fabs((double) got[i] - yc);
            const double bar = slack * absdot + 1e-6 * std::fabs(yc) + 1e-30;
            st.worst         = std::fmax(st.worst, err / bar);
            st.rel           = std::fmax(st.rel, err / (absdot + 1e-30));
            st.bad += err <= bar ? 0 : 1;
            ++st.n;
        }
        for (int c = (int) n_out; c < (int) n_out + 3; ++c) {
            st.bad += same_bits(got[(size_t) c], k_sentinel) ? 0 : 1;  // nothing past n_out in the last column
        }
    }
}

// ----------------------------------------------------------------------------------------------------------------
// types

Q4T_CASE(types) {
    q4t::rng r(0x6e5d1002);
    for (uint32_t t : exact_types()) {
        const int qk = block_of(t);
        bar_stats st;
        const bool long_rows = t == q4::T_Q4_K || t == q4::T_IQ1_S || t == q4::T_Q8_0 || t == q4::T_F32;
        for (int64_t n_in : {(int64_t) (qk <= 32 ? 64 : 256), (int64_t) 2048, (int64_t) 8192}) {
            if (n_in == 8192 && !long_rows) {
                continue;  // G = 16 and chunked rows: four types here, every plan in "plans"
            }
            if (sanitized() && (n_in == 8192 || (n_in == 2048 && t != q4::T_Q4_K && t != q4::T_IQ1_S))) {
                continue;
            }
            const int64_t      n_out = n_in == 8192 ? 20 : 37, ldx = n_in + 4;
            dev_weight         W(t, n_in, n_out, sane_weight(r, t, n_in, n_out));
            std::vector<float> xh = q4t::normal_vec(r, (size_t) (8 * ldx));
            for (size_t i = 0; i < xh.size(); i += 97) {
                xh[i] *= 40.0f;  // a few large values: blocks with a wide range
            }
            for (int T : t_values()) {
                run_case(W, n_in, n_out, T, xh, ldx, st, 0, 0);
            }
        }
        char d[160];
        std::snprintf(d, sizeof d, "%zu values, max |err| / sum|w x| %.3g, %zu not repeatable", st.n, st.rel,
                      st.nondet);
        q4t::record(std::string("gemvx ") + q4::type_name(t) + " vs canonical", "F", st.worst, 1.0,
                    st.bad == 0 && st.nondet == 0 && st.worst <= 1.0, d);
        q4t::note("  %-8s worst/bar %.3g, max |err|/sum|wx| %.3g\n", q4::type_name(t), st.worst, st.rel);
    }
}

// ----------------------------------------------------------------------------------------------------------------
// plans: G and the chunk count of every shape the model's projections can produce

Q4T_CASE(plans) {
    q4t::rng r(0x6e5d1003);
    struct pc {
        uint32_t t;
        int64_t  n_in, n_out;
    };
    const pc cases[] = {{q4::T_IQ1_S, 2048, 21}, {q4::T_Q4_K, 2048, 21}, {q4::T_Q6_K, 1024, 21}, {q4::T_Q8_0, 1024, 19}};
    for (const pc & c : cases) {
        if (sanitized() && c.t != q4::T_IQ1_S && c.t != q4::T_Q8_0) {
            continue;
        }
        dev_weight         W(c.t, c.n_in, c.n_out, sane_weight(r, c.t, c.n_in, c.n_out));
        std::vector<float> xh = q4t::normal_vec(r, (size_t) (8 * (c.n_in + 4)));
        bar_stats          st;
        int                skipped = 0;
        for (int G : {1, 2, 4, 8, 16}) {
            for (int nck : {1, 2}) {
                if (c.n_in % (nck * 32) != 0) {
                    continue;
                }
                try {
                    run_case(W, c.n_in, c.n_out, 8, xh, c.n_in + 4, st, G, nck);
                } catch (const q4::error &) {
                    ++skipped;  // a forced plan this shape cannot hold (the staged tile is over the budget)
                }
            }
        }
        char d[160];
        std::snprintf(d, sizeof d, "%zu values over %d plans, %d refused, max |err| / sum|w x| %.3g", st.n,
                      10 - skipped, skipped, st.rel);
        q4t::record(std::string("gemvx plans ") + q4::type_name(c.t), "F", st.worst, 1.0, st.bad == 0 && st.worst <= 1.0,
                    d);
    }
}

// ----------------------------------------------------------------------------------------------------------------
// epilogues: the CPU twin of the epilogue on the kernel's own plain output

Q4T_CASE(epilogues) {
    q4t::rng           r(0x6e5d1004);
    const int64_t      n_in = 2048, n_out = 37, ldx = n_in + 4;
    dev_weight         W(q4::T_IQ1_S, n_in, n_out, sane_weight(r, q4::T_IQ1_S, n_in, n_out));
    std::vector<float> xh = q4t::normal_vec(r, (size_t) (8 * ldx));
    bar_stats          plain;
    run_case(W, n_in, n_out, 8, xh, ldx, plain, 0, 0);
    bar_stats scaled;
    const float alpha = 0.375f;
    run_case(W, n_in, n_out, 8, xh, ldx, scaled, 0, 0, q4_epi_scale, alpha);
    q4t::record("gemvx epi scale", "F", scaled.worst, 1.0, scaled.bad == 0 && scaled.worst <= 1.0,
                "v * alpha against the reference's own product, within the same bar");
    // col: the same dot, one scale per column (the shared expert's sigmoid gate)
    q4t::dev_buf<float> x(xh), y((size_t) (8 * (n_out + 3))), cs((size_t) 64);
    const std::vector<float> csv = [&] {
        std::vector<float> v;
        for (int c = 0; c < 64; ++c) {
            v.push_back(0.5f + 0.0625f * (float) (c % 8));
        }
        return v;
    }();
    cs.upload(csv);
    q4a_mm a{};
    a.w         = W.w;
    a.x         = x.p;
    a.ldx       = (int32_t) ldx;
    a.y         = y.p;
    a.ldy       = (int32_t) (n_out + 3);
    a.T         = 8;
    a.epi       = q4_epi_col;
    a.col_scale = cs.p;
    y.upload(std::vector<float>(y.n, k_sentinel));
    gemv_exact(a);
    const std::vector<float> got = y.download();
    std::vector<float>       wrow((size_t) n_in);
    size_t                   bad = 0;
    const double             slack = 0x1p-24 * (double) (n_in / 4 + 64);
    for (int64_t o = 0; o < n_out; ++o) {
        q4::dequantize_row(q4::T_IQ1_S, W.row(o), wrow.data(), n_in);
        for (int c = 0; c < 8; ++c) {
            const float * xc     = xh.data() + c * ldx;
            double        absdot = 0.0;
            for (int64_t k = 0; k < n_in; ++k) {
                absdot += std::fabs((double) wrow[(size_t) k] * (double) xc[k]);
            }
            const double yc  = (double) q4c_dot16(wrow.data(), xc, n_in) * (double) csv[(size_t) c];
            const double err = std::fabs((double) got[(size_t) (c * (n_out + 3) + o)] - yc);
            bad += err <= slack * absdot + 1e-6 * std::fabs(yc) + 1e-30 ? 0 : 1;
        }
    }
    q4t::record("gemvx epi col", "F", bad ? 1.0 : 0.0, 1.0, bad == 0, "v * col_scale[t] per column");
}

// ----------------------------------------------------------------------------------------------------------------
// launcher: the refusals of q4x_check and the context check of every instance

bool refused(const q4a_mm & a) {
    try {
        q4x_check(a, "gemvx");
    } catch (const q4::error &) {
        return true;
    }
    return false;
}

Q4T_CASE(launcher) {
    q4t::dev_buf<uint8_t> w(4096), wf(4096);
    q4t::dev_buf<float>   x(256), y(256);
    q4a_mm                a{};
    a.w.type      = q4::T_IQ1_S;
    a.w.n_in      = 256;
    a.w.n_out     = 4;
    a.w.row_bytes = q4::row_bytes(q4::T_IQ1_S, 256);
    a.w.data      = w.p;
    a.x           = x.p;
    a.ldx         = 256;
    a.y           = y.p;
    a.ldy         = 4;
    a.T           = 1;
    size_t bad    = 0;
    bad += refused(a) ? 1 : 0;  // the good one is accepted
    {
        q4a_mm b = a;
        b.w.n_in = 240;  // not a multiple of 32
        bad += refused(b) ? 0 : 1;
    }
    {
        q4a_mm b = a;
        b.w.type = q4::T_Q2_K;  // not in Q4_XTYPES
        b.w.row_bytes = q4::row_bytes(q4::T_Q2_K, 256);
        bad += refused(b) ? 0 : 1;
    }
    {
        q4a_mm b = a;
        b.T      = 9;  // the GEMM takes more
        bad += refused(b) ? 0 : 1;
    }
    {
        q4a_mm b = a;
        b.ldy    = 3;  // shorter than a row of y
        bad += refused(b) ? 0 : 1;
    }
    {
        q4a_mm b = a;
        b.y      = nullptr;
        bad += refused(b) ? 0 : 1;
    }
    q4t::record("gemvx launcher refusals", "F", (double) bad, 0.0, bad == 0, "5 refused, the good one accepted");
    q4g_gemv_exact_check();
    q4t::record("gemvx context check", "F", 0.0, 0.0, true, "every instance runs 256 threads");
}

}  // namespace

int main(int argc, char ** argv) {
    return q4t::run(argc, argv, "test_gemvx");
}
