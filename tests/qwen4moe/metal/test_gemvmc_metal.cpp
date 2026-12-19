// Project Maya - qwen4moe
//
// test_gemvmc_metal.cpp - the GEMV of 2 to 8 columns over Q8_0 rows on the Mac's GPU (metal/q4m_gemvmc.metal, a verify
// step's projections), through q4_dev_ops::mm with MAYA_Q4M_MULTICOL unset (on):
//   canonical  T = 2, 3, 4, 5 and 8; n_out across work-group edges and both launches (40, 64, 1100, 33000 rows:
//              one row a 16-group, then two), n_in 512 .. 4096; every epilogue (scale, col per launch
//              column, scale_silu_lo with and without y2) and the cols gather / scatter: bit for bit q4c_gemv_row
//              (q4_canon.h) with the CPU twin of the epilogue, nothing outside the T columns written; an x that is
//              not 16-byte aligned and an n_in that is not a multiple of 512 (the q4k_gemv path) the same
// Without an Apple7 GPU under macOS 27 it skips (exit 77). Run from anywhere.

#include "metal/q4m_ctx.h"
#include "q4_canon.h"
#include "q4_dev_forward.h"
#include "q4_exact.h"
#include "q4_gguf.h"
#include "q4_quant.h"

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

uint64_t rng_state = 0x9e3779b97f4a7c15ull;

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
    dev_buf(q4_dev_ops & o, size_t bytes) : ops(o) { p = ops.alloc(0, bytes ? bytes : 1, q4_mem::device); }
    ~dev_buf() { ops.release(0, p, q4_mem::device); }
    template <class T> T * as() const { return static_cast<T *>(p); }
};

const q4_launch L{ 0, q4_queue_compute };
constexpr int   k_tmax = 8;

// the epilogue's CPU twin (gpu/q4k_gemv.h q4k_mm_store) on the dot v of row r (cs: the launch column's col_scale)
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

// One shape's weights and 8 columns of x (ldx = n_in + 4: every column 16-byte aligned) on the device
struct problem {
    int                  n_out, n_in, ldx;
    uint64_t             rb;
    std::vector<uint8_t> raw;
    std::vector<float>   x;  // [k_tmax][ldx]
    std::vector<float>   cs;
    dev_buf              w, dx, dy, dy2, dcs, dcols;
    problem(q4_dev_ops & ops, int o, int n)
        : n_out(o), n_in(n), ldx(n + 4), rb(q4::row_bytes(q4::T_Q8_0, n)), raw(q8_rows(o, n)),
          x((size_t) k_tmax * (size_t) (n + 4)), cs(k_tmax), w(ops, raw.size()), dx(ops, x.size() * 4),
          dy(ops, (size_t) k_tmax * (size_t) o * 4), dy2(ops, (size_t) k_tmax * (size_t) o * 4), dcs(ops, k_tmax * 4),
          dcols(ops, k_tmax * 4) {
        for (float & v : x) {
            v = rnd_f(-1.0f, 1.0f);
        }
        for (int t = 0; t < k_tmax; ++t) {
            cs[(size_t) t] = 0.25f + 0.125f * (float) t;
        }
        int32_t cols[k_tmax];
        for (int t = 0; t < k_tmax; ++t) {
            cols[t] = k_tmax - 1 - t;  // reversed: column t reads x row 7 - t and writes y row 7 - t
        }
        ops.copy(L, w.p, raw.data(), raw.size());
        ops.copy(L, dx.p, x.data(), x.size() * 4);
        ops.copy(L, dcs.p, cs.data(), cs.size() * 4);
        ops.copy(L, dcols.p, cols, sizeof cols);
    }
    q4a_mm args(int T, int epi, bool y2, int xoff, bool gather) const {
        q4a_mm a{};
        a.w.data      = w.as<uint8_t>();
        a.w.type      = q4::T_Q8_0;
        a.w.n_in      = n_in;
        a.w.n_out     = n_out;
        a.w.row_bytes = rb;
        a.x           = dx.as<float>() + xoff;
        a.ldx         = ldx;
        a.y           = dy.as<float>();
        a.ldy         = n_out;
        a.T           = T;
        a.epi         = epi;
        a.alpha       = 0.375f;
        if (gather) {
            a.cols = dcols.as<int32_t>();
        }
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
    // the launch's y and y2 against the twin; rows of the 8 x 8 output rows outside the launch must keep their NaN
    size_t bad_rows(q4_dev_ops & ops, const q4a_mm & a, bool gather, int xoff) const {
        ops.fill(L, dy.p, 0xff, (size_t) k_tmax * (size_t) n_out * 4);
        ops.fill(L, dy2.p, 0xff, (size_t) k_tmax * (size_t) n_out * 4);
        ops.mm(L, a);
        std::vector<float> y((size_t) k_tmax * (size_t) n_out), y2(y.size());
        ops.copy(L, y.data(), dy.p, y.size() * 4);
        ops.copy(L, y2.data(), dy2.p, y2.size() * 4);
        ops.sync(L);
        std::vector<uint8_t> want_y(y.size(), 0), want_y2(y.size(), 0);  // the cells the launch writes
        size_t               bad = 0;
        for (int t = 0; t < a.T; ++t) {
            const int     ct = gather ? k_tmax - 1 - t : t;
            const float * xc = x.data() + (size_t) ct * (size_t) ldx + xoff;
            for (int r = 0; r < n_out; ++r) {
                const float v     = q4c_gemv_row(q4::T_Q8_0, raw.data() + rb * (uint64_t) r, xc, n_in);
                bool        to_y2 = false;
                const float want  = epilogue(a, cs[(size_t) t], r, v, to_y2);
                const size_t at   = to_y2 ? (size_t) ct * (size_t) n_out + (size_t) (r - a.n_lo)
                                          : (size_t) ct * (size_t) n_out + (size_t) r;
                (to_y2 ? want_y2 : want_y)[at] = 1;
                bad += same_bits((to_y2 ? y2 : y)[at], want) ? 0 : 1;
            }
        }
        for (size_t i = 0; i < y.size(); ++i) {
            bad += (!want_y[i] && !std::isnan(y[i])) || (!want_y2[i] && !std::isnan(y2[i])) ? 1 : 0;
        }
        return bad;
    }
};

const int k_epis[][2] = { { q4_epi_none, 0 },          { q4_epi_scale, 0 },         { q4_epi_col, 0 },
                          { q4_epi_scale_silu_lo, 0 }, { q4_epi_scale_silu_lo, 1 } };

std::string epi_name(int epi, int y2) {
    return epi == q4_epi_none ? "none" : epi == q4_epi_scale ? "scale" : epi == q4_epi_col ? "col"
           : y2 ? "scale_silu_lo + y2" : "scale_silu_lo";
}

void test_shape(q4_dev_ops & ops, int n_out, int n_in) {
    problem           p(ops, n_out, n_in);
    const std::string shape = std::to_string(n_out) + " x " + std::to_string(n_in);
    for (int T : { 2, 3, 4, 5, 8 }) {
        const std::string tt = " T " + std::to_string(T);
        for (const auto & e : k_epis) {
            const size_t bad = p.bad_rows(ops, p.args(T, e[0], e[1] != 0, 0, false), false, 0);
            check(bad == 0, shape + tt + " epi " + epi_name(e[0], e[1]) + ": " + std::to_string(bad) +
                                " cells differ from q4c_gemv_row or were written outside the launch");
        }
        size_t bad = p.bad_rows(ops, p.args(T, q4_epi_col, false, 0, true), true, 0);
        check(bad == 0, shape + tt + " cols gathered, epi col: " + std::to_string(bad) + " cells differ");
        bad = p.bad_rows(ops, p.args(T, q4_epi_none, false, 1, false), false, 1);
        check(bad == 0, shape + tt + " x at +4 bytes (the q4k_gemv path): " + std::to_string(bad) + " cells differ");
    }
}

}  // namespace

int main() {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    if (q4m_probe_devices().empty()) {
        std::printf("test_gemvmc_metal: no Metal GPU of family Apple7 under macOS 27 here: skipped\n");
        return 77;
    }
    unsetenv("MAYA_Q4M_MULTICOL");
    q4::gpu_backend_options     opt;
    std::unique_ptr<q4_dev_ops> ops = q4::make_gpu_dev_ops(opt);
    for (const auto & s : { std::pair<int, int>{ 40, 512 }, { 64, 1024 }, { 37, 1536 }, { 1100, 2048 }, { 260, 4096 },
                            { 33000, 512 }, { 40, 768 } }) {
        test_shape(*ops, s.first, s.second);
    }
    std::printf("test_gemvmc_metal: %s (%d failures)\n", failures ? "FAILED" : "ok", failures);
    return failures ? 1 : 0;
}
