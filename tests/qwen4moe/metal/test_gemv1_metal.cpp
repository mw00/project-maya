// Project Maya - qwen4moe
//
// test_gemv1_metal.cpp - the T = 1 GEMV of Q8_0 rows on the Mac's GPU (metal/q4m_gemv1.metal, the decode column),
// through q4_dev_ops::mm at T = 1:
//   canonical  n_out across work-group edges (40, 64, 260, 1100), n_in 512 .. 8192 (K = n_in / 512 odd and even), every
//              epilogue (scale, col, scale_silu_lo with and without y2): bit for bit q4c_gemv_row (q4_canon.h) with the
//              CPU twin of the epilogue; an x that is not 16-byte aligned and an n_in that is not a multiple of 512
//              (the q4k_gemv path) the same
//   fast       set_fast(true): outputs of 1 .. 1024 rows (the fast kernel's; wider ones keep the canonical kernel) and
//              n_in 256 .. 8192, against the canonical dot within
//                |y - y_c| <= 2^-18 * sum_i |w_i x_i|
//              (FP32 x, so only FP32 rounding: per thread fewer than n / 256 + 8 roundings of a block dot, the 32-lane
//              simd_sum and the SG partial sums, each of terms bounded by sum |w_i x_i|); two launches give the same
//              bits; the epilogues bit for bit their CPU twin applied to the kernel's own plain output
//   columns    set_fast(true), T = 2 to 8 (a verify step): every column bit for bit the T = 1 fast launch on that
//              column, plain, with the col epilogue and with gathered columns
//   bench      with Q4_GEMV1_BENCH=1 only: us per call at the decode shapes of Qwen4-35B-A3B, canonical and fast;
//              weights rotated through 256 MB (no SLC reuse)
// Without an Apple7 GPU under macOS 27 it skips (exit 77). Run from anywhere.

#include "metal/q4m_ctx.h"
#include "q4_canon.h"
#include "q4_dev_forward.h"
#include "q4_exact.h"
#include "q4_gguf.h"
#include "q4_quant.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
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

uint64_t rng_state = 0x2545f4914f6cdd1dull;

uint32_t rnd() {
    rng_state ^= rng_state << 13;
    rng_state ^= rng_state >> 7;
    rng_state ^= rng_state << 17;
    return (uint32_t) (rng_state >> 16);
}

float rnd_f(float lo, float hi) {
    return lo + (hi - lo) * (float) (rnd() & 0xffffff) / 16777216.0f;
}

// NaN = NaN, and a subnormal is the zero of its sign: Apple GPUs flush FP32 subnormals (GPU_DESIGN.md 5.7)
bool same_bits(float a, float b) {
    if (std::isnan(a) && std::isnan(b)) {
        return true;
    }
    if (std::fpclassify(b) == FP_SUBNORMAL) {
        b = std::copysign(0.0f, b);
    }
    uint32_t x, y;
    std::memcpy(&x, &a, 4);
    std::memcpy(&y, &b, 4);
    return x == y;
}

// Q8_0 rows: random codes, scales of either sign between 2^-10 and 2^-6
std::vector<uint8_t> q8_rows(int n_rows, int n_in) {
    const uint64_t       rb = q4::row_bytes(q4::T_Q8_0, n_in);
    std::vector<uint8_t> raw((size_t) (rb * (uint64_t) n_rows));
    for (int r = 0; r < n_rows; ++r) {
        for (int b = 0; b < n_in / 32; ++b) {
            uint8_t *      blk = raw.data() + rb * (uint64_t) r + 34 * b;
            const uint16_t h   = (uint16_t) (((rnd() & 1u) << 15) | ((5u + rnd() % 4u) << 10) | (rnd() & 0x3ffu));
            std::memcpy(blk, &h, 2);
            for (int j = 0; j < 32; ++j) {
                blk[2 + j] = (uint8_t) rnd();
            }
        }
    }
    return raw;
}

struct dev_buf {
    q4_dev_ops & ops;
    void *       p = nullptr;
    size_t       n = 0;
    dev_buf(q4_dev_ops & o, size_t bytes) : ops(o), n(bytes) { p = ops.alloc(0, bytes ? bytes : 1, q4_mem::device); }
    ~dev_buf() { ops.release(0, p, q4_mem::device); }
    template <class T> T * as() const { return static_cast<T *>(p); }
};

const q4_launch L{ 0, q4_queue_compute };

std::unique_ptr<q4_dev_ops> make_ops() {
    q4::gpu_backend_options opt;
    return q4::make_gpu_dev_ops(opt);
}

void set_fast(q4_dev_ops & ops, bool on) {
    q4_dev_fb * fb = dynamic_cast<q4_dev_fb *>(&ops);
    if (fb != nullptr) {
        fb->set_fast_class(q4fast_attn);
        fb->set_fast(on);
    }
}

// The epilogue's CPU twin (gpu/q4k_gemv.h q4k_mm_store) on the dot v of row r (cs: the column's col_scale): the value,
// and whether it goes to y2
float epilogue(const q4a_mm & a, float cs, int r, float v, bool & to_y2) {
    to_y2 = false;
    if (a.epi == q4_epi_scale) {
        return v * a.alpha;
    }
    if (a.epi == q4_epi_col) {
        return v * cs;
    }
    if (a.epi == q4_epi_scale_silu_lo) {
        v = v * a.alpha;
        if (r < a.n_lo) {
            return q4x_silu(v);
        }
        to_y2 = a.y2 != nullptr;
        return v;
    }
    return v;
}

// One shape's weights, x and outputs on the device
struct problem {
    int                  n_out, n_in;
    uint64_t             rb;
    std::vector<uint8_t> raw;
    std::vector<float>   x;      // n_in + 4 values (an x offset by one float reads 1 .. n_in)
    std::vector<float>   plain;  // q4c_gemv_row of every row with x (offset 0)
    std::vector<float>   sabs;   // sum_i |w_i x_i| per row
    float                cs = 0.75f;
    dev_buf              w, dx, dy, dy2, dcs;
    problem(q4_dev_ops & ops, int o, int n)
        : n_out(o), n_in(n), rb(q4::row_bytes(q4::T_Q8_0, n)), raw(q8_rows(o, n)), x((size_t) n + 4),
          w(ops, raw.size()), dx(ops, ((size_t) n + 4) * 4), dy(ops, (size_t) o * 4), dy2(ops, (size_t) o * 4),
          dcs(ops, 4) {
        for (float & v : x) {
            v = rnd_f(-1.0f, 1.0f);
        }
        ops.copy(L, w.p, raw.data(), raw.size());
        ops.copy(L, dx.p, x.data(), x.size() * 4);
        ops.copy(L, dcs.p, &cs, 4);
        plain.resize((size_t) o);
        sabs.resize((size_t) o);
        std::vector<float> dec((size_t) n);
        for (int r = 0; r < o; ++r) {
            const uint8_t * row = raw.data() + rb * (uint64_t) r;
            plain[(size_t) r]   = q4c_gemv_row(q4::T_Q8_0, row, x.data(), n);
            q4::dequantize_row(q4::T_Q8_0, row, dec.data(), n);
            double s = 0.0;
            for (int i = 0; i < n; ++i) {
                s += std::fabs((double) dec[(size_t) i] * (double) x[(size_t) i]);
            }
            sabs[(size_t) r] = (float) s;
        }
    }
    q4a_mm args(int epi, bool y2, int xoff) const {
        q4a_mm a{};
        a.w.data      = w.as<uint8_t>();
        a.w.type      = q4::T_Q8_0;
        a.w.n_in      = n_in;
        a.w.n_out     = n_out;
        a.w.row_bytes = rb;
        a.x           = dx.as<float>() + xoff;
        a.ldx         = n_in;
        a.y           = dy.as<float>();
        a.ldy         = n_out;
        a.T           = 1;
        a.epi         = epi;
        a.alpha       = 0.375f;
        if (epi == q4_epi_col) {
            a.col_scale = dcs.as<float>();
        }
        if (epi == q4_epi_scale_silu_lo) {
            a.n_lo = n_out - n_out / 8;
            if (y2) {
                a.y2   = dy2.as<float>();
                a.ldy2 = n_out;
            }
        }
        return a;
    }
    // y and y2 after one launch (both filled with NaN first)
    void run(q4_dev_ops & ops, const q4a_mm & a, std::vector<float> & y, std::vector<float> & y2) const {
        ops.fill(L, dy.p, 0xff, (size_t) n_out * 4);
        ops.fill(L, dy2.p, 0xff, (size_t) n_out * 4);
        ops.mm(L, a);
        y.resize((size_t) n_out);
        y2.resize((size_t) n_out);
        ops.copy(L, y.data(), dy.p, y.size() * 4);
        ops.copy(L, y2.data(), dy2.p, y2.size() * 4);
        ops.sync(L);
    }
    // rows of the launch's output that differ from the twin of its epilogue on the dots v
    size_t epi_bad(const q4a_mm & a, const std::vector<float> & v, const std::vector<float> & y,
                   const std::vector<float> & y2) const {
        size_t bad = 0;
        for (int r = 0; r < n_out; ++r) {
            bool        to_y2 = false;
            const float want  = epilogue(a, cs, r, v[(size_t) r], to_y2);
            const float got   = to_y2 ? y2[(size_t) (r - a.n_lo)] : y[(size_t) r];
            bad += same_bits(got, want) ? 0 : 1;
        }
        return bad;
    }
};

const int k_epis[][2] = { { q4_epi_none, 0 },          { q4_epi_scale, 0 },         { q4_epi_col, 0 },
                          { q4_epi_scale_silu_lo, 0 }, { q4_epi_scale_silu_lo, 1 } };

std::string shape_name(int n_out, int n_in) {
    return std::to_string(n_out) + " x " + std::to_string(n_in);
}

std::string epi_name(int epi, int y2) {
    return epi == q4_epi_none ? "none" : epi == q4_epi_scale ? "scale" : epi == q4_epi_col ? "col"
           : y2 ? "scale_silu_lo + y2" : "scale_silu_lo";
}

void test_canonical(q4_dev_ops & ops, int n_out, int n_in) {
    problem            p(ops, n_out, n_in);
    std::vector<float> y, y2;
    for (const auto & e : k_epis) {
        const q4a_mm a = p.args(e[0], e[1] != 0, 0);
        p.run(ops, a, y, y2);
        const size_t bad = p.epi_bad(a, p.plain, y, y2);
        check(bad == 0, "canonical " + shape_name(n_out, n_in) + " epi " + epi_name(e[0], e[1]) + ": " +
                            std::to_string(bad) + " rows differ from q4c_gemv_row");
    }
    // x one float in: not 16-byte aligned (the q4k_gemv path)
    std::vector<float> want((size_t) n_out);
    for (int r = 0; r < n_out; ++r) {
        want[(size_t) r] = q4c_gemv_row(q4::T_Q8_0, p.raw.data() + p.rb * (uint64_t) r, p.x.data() + 1, n_in);
    }
    const q4a_mm a = p.args(q4_epi_none, false, 1);
    p.run(ops, a, y, y2);
    const size_t bad = p.epi_bad(a, want, y, y2);
    check(bad == 0, "canonical " + shape_name(n_out, n_in) + " x at +4 bytes: " + std::to_string(bad) +
                        " rows differ from q4c_gemv_row");
}

void test_fast(q4_dev_ops & ops, int n_out, int n_in) {
    problem            p(ops, n_out, n_in);
    std::vector<float> y, y2, y_again, y2_again;
    const q4a_mm       a0 = p.args(q4_epi_none, false, 0);
    p.run(ops, a0, y, y2);
    p.run(ops, a0, y_again, y2_again);
    size_t same = 0, bad = 0;
    double worst = 0.0;
    for (int r = 0; r < n_out; ++r) {
        same += same_bits(y[(size_t) r], y_again[(size_t) r]) ? 1 : 0;
        const double err = std::fabs((double) y[(size_t) r] - (double) p.plain[(size_t) r]);
        const double bar = 0x1p-18 * (double) p.sabs[(size_t) r] + 1e-30;
        worst            = std::fmax(worst, err / bar);
        bad += err <= bar ? 0 : 1;
    }
    char w[32];
    std::snprintf(w, sizeof w, "%.3g", worst);
    check(bad == 0, "fast " + shape_name(n_out, n_in) + ": " + std::to_string(bad) + " rows out of the bar (worst " +
                        w + " of it)");
    check(same == (size_t) n_out, "fast " + shape_name(n_out, n_in) + ": two launches, " +
                                      std::to_string((size_t) n_out - same) + " rows differ");
    for (const auto & e : k_epis) {
        if (e[0] == q4_epi_none) {
            continue;
        }
        const q4a_mm a = p.args(e[0], e[1] != 0, 0);
        p.run(ops, a, y_again, y2_again);
        const size_t eb = p.epi_bad(a, y, y_again, y2_again);
        check(eb == 0, "fast " + shape_name(n_out, n_in) + " epi " + epi_name(e[0], e[1]) + ": " +
                           std::to_string(eb) + " rows differ from the twin on the plain output");
    }
}

// A verify step under set_fast: T columns (ldx n_in + 4, every column 16-byte aligned) through mm, each column
// against the T = 1 launch on it
void test_columns(q4_dev_ops & ops, int n_out, int n_in) {
    const int            ldx = n_in + 4;
    problem              p(ops, n_out, n_in);
    std::vector<float>   xs((size_t) 8 * ldx);
    for (float & v : xs) {
        v = rnd_f(-1.0f, 1.0f);
    }
    dev_buf dx(ops, xs.size() * 4), dy(ops, (size_t) 8 * n_out * 4), d1(ops, (size_t) n_out * 4),
        dcs(ops, 8 * 4), dcols(ops, 8 * 4);
    float   cs[8];
    int32_t cols[8];
    for (int t = 0; t < 8; ++t) {
        cs[t]   = 0.25f + 0.125f * (float) t;
        cols[t] = 7 - t;
    }
    ops.copy(L, dx.p, xs.data(), xs.size() * 4);
    ops.copy(L, dcs.p, cs, sizeof cs);
    ops.copy(L, dcols.p, cols, sizeof cols);
    std::vector<float> one((size_t) n_out), y((size_t) 8 * n_out);
    for (int T : { 2, 3, 5, 8 }) {
        for (int mode = 0; mode < 3; ++mode) {  // plain, col epilogue, gathered columns with the col epilogue
            q4a_mm a = p.args(mode == 0 ? q4_epi_none : q4_epi_col, false, 0);
            a.x      = dx.as<float>();
            a.ldx    = ldx;
            a.y      = dy.as<float>();
            a.ldy    = n_out;
            a.T      = T;
            if (mode > 0) {
                a.col_scale = dcs.as<float>();
            }
            if (mode == 2) {
                a.cols = dcols.as<int32_t>();
            }
            ops.fill(L, dy.p, 0xff, (size_t) 8 * n_out * 4);
            ops.mm(L, a);
            ops.copy(L, y.data(), dy.p, y.size() * 4);
            ops.sync(L);
            size_t bad = 0;
            for (int t = 0; t < T; ++t) {
                const int ct = mode == 2 ? 7 - t : t;
                q4a_mm    k  = p.args(mode == 0 ? q4_epi_none : q4_epi_col, false, 0);
                k.x          = dx.as<float>() + (size_t) ct * ldx;
                k.y          = d1.as<float>();
                k.col_scale  = mode > 0 ? dcs.as<float>() + t : nullptr;
                ops.mm(L, k);
                ops.copy(L, one.data(), d1.p, one.size() * 4);
                ops.sync(L);
                for (int r = 0; r < n_out; ++r) {
                    bad += same_bits(y[(size_t) ct * n_out + r], one[(size_t) r]) ? 0 : 1;
                }
            }
            check(bad == 0, "columns " + shape_name(n_out, n_in) + " T " + std::to_string(T) +
                                (mode == 0 ? " plain" : mode == 1 ? " epi col" : " gathered, epi col") + ": " +
                                std::to_string(bad) + " cells differ from the T = 1 launch on the column");
        }
    }
}

void bench() {
    const std::pair<int, int> shapes[] = { { 512, 2048 },  { 260, 8192 },  { 64, 2048 },   { 2048, 512 },
                                           { 2048, 4096 }, { 12288, 2048 }, { 8192, 2048 } };
    const char *              names[]  = { "canonical", "fast" };
    for (int mode = 0; mode < 2; ++mode) {
        std::unique_ptr<q4_dev_ops> ops = make_ops();
        set_fast(*ops, mode == 1);
        std::printf("bench: %s\n", names[mode]);
        for (const auto & s : shapes) {
            const int      n_out = s.first, n_in = s.second;
            const uint64_t rb = q4::row_bytes(q4::T_Q8_0, n_in), bytes = rb * (uint64_t) n_out;
            const int      copies = (int) std::max<uint64_t>(2, (256ull << 20) / bytes);
            std::vector<uint8_t> raw = q8_rows(n_out, n_in);
            dev_buf              w(*ops, bytes * (uint64_t) copies), dx(*ops, (size_t) n_in * 4), dy(*ops, (size_t) n_out * 4);
            for (int c = 0; c < copies; ++c) {
                ops->copy(L, w.as<uint8_t>() + bytes * (uint64_t) c, raw.data(), bytes);
            }
            ops->fill(L, dx.p, 0, (size_t) n_in * 4);
            q4a_mm a{};
            a.w.type      = q4::T_Q8_0;
            a.w.n_in      = n_in;
            a.w.n_out     = n_out;
            a.w.row_bytes = rb;
            a.x           = dx.as<float>();
            a.ldx         = n_in;
            a.y           = dy.as<float>();
            a.ldy         = n_out;
            a.T           = 1;
            const int reps = 400;
            auto      run  = [&](int n) {
                for (int i = 0; i < n; ++i) {
                    a.w.data = w.as<uint8_t>() + bytes * (uint64_t) (i % copies);
                    ops->mm(L, a);
                }
            };
            run(50);
            ops->sync(L);
            std::vector<double> us;
            for (int k = 0; k < 5; ++k) {
                run(reps);
                const auto t0 = std::chrono::steady_clock::now();
                ops->sync(L);
                us.push_back(std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / reps);
            }
            std::sort(us.begin(), us.end());
            std::printf("  %6d x %5d  %7.2f us/call  %6.1f GB/s\n", n_out, n_in, us[2], (double) bytes / (us[2] * 1e3));
        }
    }
}

}  // namespace

int main() {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    if (q4m_probe_devices().empty()) {
        std::printf("test_gemv1_metal: no Metal GPU of family Apple7 under macOS 27 here: skipped\n");
        return 77;
    }
    if (const char * e = std::getenv("Q4_GEMV1_BENCH"); e != nullptr && std::atoi(e) != 0) {
        bench();
        return 0;
    }
    {
        std::unique_ptr<q4_dev_ops> ops = make_ops();
        set_fast(*ops, false);
        for (const auto & s : { std::pair<int, int>{ 40, 512 }, { 64, 1024 }, { 37, 1536 }, { 260, 8192 },
                                { 1100, 2048 }, { 300, 4096 }, { 40, 768 } }) {
            test_canonical(*ops, s.first, s.second);
        }
        set_fast(*ops, true);
        for (const auto & s : { std::pair<int, int>{ 40, 256 }, { 64, 512 }, { 37, 768 }, { 1, 2048 },
                                { 260, 8192 }, { 1024, 2048 }, { 513, 4096 }, { 2049, 512 } }) {
            test_fast(*ops, s.first, s.second);
        }
        for (const auto & s : { std::pair<int, int>{ 512, 2048 }, { 40, 512 }, { 260, 8192 } }) {
            test_columns(*ops, s.first, s.second);
        }
    }
    std::printf("test_gemv1_metal: %s (%d failures)\n", failures ? "FAILED" : "ok", failures);
    return failures ? 1 : 0;
}
