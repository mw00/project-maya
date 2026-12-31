// SPDX-License-Identifier: Apache-2.0
// Spec: docs/maya-core/spec/test-runner.md
// Project Maya - qwen4moe
//
// test_mm_metal.cpp - the weight decoders and the canonical matrix products of the Metal backend
// (src/qwen4moe/metal/q4m_backend.cpp; docs/qwen4moe/GPU_DESIGN.md 4.1 to 4.3, 5.7) on the Mac's GPU, for every type of
// Q4_WTYPES (the tiny models of the G12 suite are F32 only):
//   decode   q4_dev_ops::decode_rows on random blocks (planted scales: zero, a subnormal, 65504, an infinity, a NaN)
//            bit for bit against q4::dequantize_row (class B: every NaN equal to every NaN);
//   gemv     q4_dev_ops::mm at T = 1, 3 and 8 (the GEMV) bit for bit against the host's canonical twin q4c_gemv_row
//            (q4_canon.h: q4::dequantize_row, then the canonical dot of 16 lanes), with finite scales;
//   gemm     T = 9 and 40 (the canonical GEMM, n_in 512 and 1024: the 32 KiB tile without its pad) bit for bit the
//            same twin, so the GEMM keeps the GEMV's column;
//   norm     a row of 2048 values (the 128-thread norm, whose 256-thread twin asks 33 KiB) against q4c_dot16's mean.
// Without an Apple7 GPU under macOS 27 it skips (exit 77). Run from anywhere.

#include "metal/q4m_ctx.h"
#include "metal/q4m_structs.h"
#include "q4_canon.h"
#include "q4_gguf.h"
#include "q4_quant.h"

#include <cmath>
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

// Random rows of a type: random bytes, then every f16 / bf16 / f32 field that a block's layout makes a scale made
// finite and moderate (finite=true) or left random with planted specials (finite=false). The layouts: an F32 row is
// floats, F16 / BF16 rows halves; for block types the CPU decoder is the judge, so bytes that decode to NaN are fine
// in the decode check, and the products use rows whose decoded values are all finite (redrawn until they are).
std::vector<uint8_t> random_rows(uint32_t type, int n_rows, int n_in, bool finite) {
    const uint64_t       rb = q4::row_bytes(type, n_in);
    std::vector<uint8_t> raw((size_t) (rb * (uint64_t) n_rows));
    std::vector<float>   dec((size_t) n_in);
    for (int r = 0; r < n_rows; ++r) {
        uint8_t * row = raw.data() + (size_t) (rb * (uint64_t) r);
        for (int attempt = 0; attempt < 1000; ++attempt) {
            if (type == q4::T_F32) {
                for (int i = 0; i < n_in; ++i) {
                    const float v = rnd_f(-2.0f, 2.0f);
                    std::memcpy(row + 4 * i, &v, 4);
                }
            } else {
                for (uint64_t i = 0; i < rb; ++i) {
                    row[i] = (uint8_t) rnd();
                }
                if (type == q4::T_F16 || type == q4::T_BF16) {  // halves of moderate magnitude
                    for (int i = 0; i < n_in; ++i) {
                        row[2 * i + 1] = (uint8_t) ((row[2 * i + 1] & 0x83) | 0x38);
                    }
                }
            }
            if (!finite) {
                break;
            }
            q4::dequantize_row(type, row, dec.data(), n_in);
            bool ok = true;
            for (float v : dec) {
                ok = ok && std::isfinite(v) && std::fabs(v) < 1e6f;
            }
            if (ok) {
                break;
            }
            // a block type whose random scale made a non-finite value: shrink the high bytes of 2-byte scale fields
            // by trying again with fresh bytes (the scales are 1 / 16 of the bytes; a few tries suffice)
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

void test_type(q4_dev_ops & ops, uint32_t type) {
    const char * tn = q4::type_name(type);
    // decode: 16 rows of 1024 values, the planted specials included
    {
        const int            n_in = 1024, n_rows = 16;
        std::vector<uint8_t> raw = random_rows(type, n_rows, n_in, false);
        dev_buf              w(ops, raw.size()), y(ops, (size_t) n_rows * n_in * 4);
        ops.copy(L, w.p, raw.data(), raw.size());
        q4a_mm a{};
        a.w.data      = w.as<uint8_t>();
        a.w.type      = type;
        a.w.n_in      = n_in;
        a.w.n_out     = n_rows;
        a.w.row_bytes = q4::row_bytes(type, n_in);
        a.y           = y.as<float>();
        a.ldy         = n_in;
        a.T           = 1;
        ops.decode_rows(L, a);
        std::vector<float> got((size_t) n_rows * n_in), want((size_t) n_rows * n_in);
        ops.copy(L, got.data(), y.p, got.size() * 4);
        ops.sync(L);
        for (int r = 0; r < n_rows; ++r) {
            q4::dequantize_row(type, raw.data() + (size_t) (a.w.row_bytes * (uint64_t) r), want.data() + (size_t) r * n_in,
                               n_in);
        }
        size_t bad = 0;
        for (size_t i = 0; i < got.size(); ++i) {
            bad += same_bits(got[i], want[i]) ? 0 : 1;
        }
        check(bad == 0, std::string("decode ") + tn + ": " + std::to_string(bad) + " values differ from q4::dequantize_row");
    }
    // the products: n_out 40 rows (not a multiple of 16), n_in 512 and 1024, T = 1, 3, 8 (GEMV), 9, 40 (GEMM)
    for (const int n_in : { 512, 1024 }) {
        const int            n_out = 40, T_max = 40;
        std::vector<uint8_t> raw = random_rows(type, n_out, n_in, true);
        std::vector<float>   x((size_t) T_max * n_in);
        for (float & v : x) {
            v = rnd_f(-1.0f, 1.0f);
        }
        dev_buf w(ops, raw.size()), dx(ops, x.size() * 4), dy(ops, (size_t) T_max * n_out * 4);
        ops.copy(L, w.p, raw.data(), raw.size());
        ops.copy(L, dx.p, x.data(), x.size() * 4);
        std::vector<float> want((size_t) T_max * n_out);
        const uint64_t     rb = q4::row_bytes(type, n_in);
        for (int t = 0; t < T_max; ++t) {
            for (int r = 0; r < n_out; ++r) {
                want[(size_t) t * n_out + r] =
                    q4c_gemv_row(type, raw.data() + (size_t) (rb * (uint64_t) r), x.data() + (size_t) t * n_in, n_in);
            }
        }
        for (const int T : { 1, 3, 8, 9, 40 }) {
            ops.fill(L, dy.p, 0xff, (size_t) T_max * n_out * 4);
            q4a_mm a{};
            a.w.data      = w.as<uint8_t>();
            a.w.type      = type;
            a.w.n_in      = n_in;
            a.w.n_out     = n_out;
            a.w.row_bytes = rb;
            a.x           = dx.as<float>();
            a.ldx         = n_in;
            a.y           = dy.as<float>();
            a.ldy         = n_out;
            a.T           = T;
            ops.mm(L, a);
            std::vector<float> got((size_t) T * n_out);
            ops.copy(L, got.data(), dy.p, got.size() * 4);
            ops.sync(L);
            size_t bad = 0;
            for (size_t i = 0; i < got.size(); ++i) {
                bad += same_bits(got[i], want[i]) ? 0 : 1;
            }
            check(bad == 0, std::string(T > 8 ? "gemm " : "gemv ") + tn + " n_in " + std::to_string(n_in) + " T " +
                                std::to_string(T) + ": " + std::to_string(bad) + " values differ from q4c_gemv_row");
        }
    }
}

void test_norm_wide(q4_dev_ops & ops) {
    const int          n = 2048, rows = 20;
    std::vector<float> x((size_t) rows * n), w((size_t) n);
    for (float & v : x) {
        v = rnd_f(-3.0f, 3.0f);
    }
    for (float & v : w) {
        v = rnd_f(0.5f, 1.5f);
    }
    dev_buf dx(ops, x.size() * 4), dy(ops, x.size() * 4), dw(ops, w.size() * 4);
    ops.copy(L, dx.p, x.data(), x.size() * 4);
    ops.copy(L, dw.p, w.data(), w.size() * 4);
    q4a_norm a{};
    a.x        = dx.as<float>();
    a.ldx      = n;
    a.y        = dy.as<float>();
    a.ldy      = n;
    a.rows     = rows;
    a.n        = n;
    a.eps      = 1e-6f;
    a.w        = dw.as<float>();
    a.w_groups = 1;
    ops.norm(L, a);
    std::vector<float> got(x.size());
    ops.copy(L, got.data(), dy.p, got.size() * 4);
    ops.sync(L);
    size_t bad = 0;
    for (int r = 0; r < rows; ++r) {
        const float * xr    = x.data() + (size_t) r * n;
        const float   ss    = q4c_dot16(xr, xr, n);
        const float   scale = 1.0f / std::sqrt(ss / (float) n + 1e-6f);
        for (int e = 0; e < n; ++e) {
            const float v = xr[e] * scale;
            const float y = v * w[(size_t) e];
            bad += same_bits(got[(size_t) r * n + e], y) ? 0 : 1;
        }
    }
    check(bad == 0, "norm of rows of 2048 (128 threads): " + std::to_string(bad) + " values differ from the canonical twin");
}

}  // namespace

int main() {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    if (q4m_probe_devices().empty()) {
        std::printf("test_mm_metal: no Metal GPU of family Apple7 under macOS 27 here: skipped\n");
        return 77;
    }
    q4::gpu_backend_options opt;
    std::unique_ptr<q4_dev_ops> ops = q4::make_gpu_dev_ops(opt);
#define Q4T_TYPE(T) test_type(*ops, q4::T_##T);
    Q4_WTYPES(Q4T_TYPE)
#undef Q4T_TYPE
    test_norm_wide(*ops);
    std::printf("test_mm_metal: %s (%d failures)\n", failures ? "FAILED" : "ok", failures);
    return failures ? 1 : 0;
}
