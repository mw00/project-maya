// Project Maya - qwen4moe
//
// test_exl3.cpp - EXL3 weights on the CPU (q4_exl3.h, docs/qwen4moe/EXL3.md) against exllamav3's own decoders, through
// the goldens of tests/qwen4moe/exl3_goldens.json (ref/exllamav3-qwen4/make_exl3_goldens.py):
//   tiles     exl3_decode_tile on real tiles (q_proj K 4, lm_head K 8, MUL1) and random ones (MCG K 3, K 5; 3INST
//             K 2): every value's FP16 bits equal exllamav3's reconstruct
//   matrix    exl3_dequantize of a 128 x 256 matrix (Hadamard, suh, svh): within exllamav3's own FP16 roundings (it
//             rounds after each transform and scaling): |d| <= 1e-3 of the largest |w|, RMS(d) <= 5e-4 RMS(w)
//   rings     exl3_ring_row on rows of the real n-gram table (shard edges, the last head): exllamav3's
//             ngram_codec.dequant_rows, float for float
//   matmul    exl3_matmul = the dequantized matrix times x (double), single- and multi-threaded alike
//   codebook  MUL1 values in [-10.4, 3.5], every entry an FP16 value
//   lanes     every bitrate and codebook on random matrices through the CPU's vector lanes (AVX2, AVX-512, those this
//             CPU runs) against the scalar path (their transforms, tile products and sums), within 1e-5 of the
//             largest |y|
//   batch     exl3_matmul_batch of several matrices = each one's exl3_matmul, bit for bit

#include "q4_check.h"
#include "q4_exl3.h"
#include "q4_gguf.h"
#include "q4_quant.h"

#include <cmath>
#include <functional>
#include <random>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

namespace {

int g_fail = 0;

#define CHECKF(cond, ...)                                                        \
    do {                                                                         \
        if (!(cond)) {                                                           \
            ++g_fail;                                                            \
            std::fprintf(stderr, "test_exl3:%d: FAILED %s: ", __LINE__, #cond); \
            std::fprintf(stderr, __VA_ARGS__);                                   \
            std::fprintf(stderr, "\n");                                          \
        }                                                                        \
    } while (0)

using q4::check::json;

std::vector<uint16_t> u16s(const json & a) {
    std::vector<uint16_t> v;
    for (const json & x : a.a) {
        v.push_back((uint16_t) x.i);
    }
    return v;
}

std::vector<float> f32s(const json & a) {
    std::vector<float> v;
    for (const json & x : a.a) {
        v.push_back((float) x.d);
    }
    return v;
}

void tiles(const json & g) {
    int n = 0;
    for (const json & t : g.at("tiles").a) {
        const int             K  = (int) t.at("K").i;
        const int             cb = (int) t.at("cb").i;
        std::vector<uint16_t> w  = u16s(t.at("words"));
        std::vector<uint16_t> e  = u16s(t.at("fp16"));
        CHECKF(w.size() == (size_t) (16 * K) && e.size() == 256, "%s: golden sizes", t.at("name").s.c_str());
        float out[256];
        q4::exl3_decode_tile(reinterpret_cast<const uint8_t *>(w.data()), K, q4::exl3_codebook(cb), out);
        int bad = 0;
        for (int i = 0; i < 256; ++i) {
            bad += q4::fp32_to_fp16(out[i]) != e[(size_t) i];
        }
        CHECKF(bad == 0, "%s (K %d, codebook %d): %d of 256 values differ from exllamav3's", t.at("name").s.c_str(),
               K, cb, bad);
        ++n;
    }
    std::printf("tiles: %d, bit for bit\n", n);
}

void matrix(const json & g) {
    const json &          m     = g.at("matrix");
    const int             K     = (int) m.at("K").i;
    const int64_t         n_in  = m.at("n_in").i, n_out = m.at("n_out").i;
    std::vector<uint16_t> tr    = u16s(m.at("words"));
    std::vector<uint16_t> suh   = u16s(m.at("suh")), svh = u16s(m.at("svh"));
    std::vector<float>    w_ref = f32s(m.at("w_in_out"));  // [in][out]
    q4::exl3_side         side;
    side.K   = K;
    side.cb  = (int) m.at("cb").i;
    side.suh = suh.data();
    side.svh = svh.data();
    q4::gguf_tensor t;
    t.name   = "golden";
    t.n_dims = 2;
    t.ne[0]  = n_in;
    t.ne[1]  = n_out;
    t.type   = q4::T_EXL3_BASE + (uint32_t) K;
    t.data   = reinterpret_cast<const uint8_t *>(tr.data());
    t.nbytes = tr.size() * 2;
    t.x3     = &side;
    std::vector<float> w((size_t) (n_in * n_out));  // [out][in]
    q4::exl3_dequantize(t, 0, w.data());
    double mx = 0.0, worst = 0.0;
    for (float v : w_ref) {
        mx = std::max(mx, (double) std::fabs(v));
    }
    double ss_d = 0.0, ss_w = 0.0;
    for (int64_t o = 0; o < n_out; ++o) {
        for (int64_t i = 0; i < n_in; ++i) {
            const double mine = w[(size_t) (o * n_in + i)], ref = w_ref[(size_t) (i * n_out + o)];
            const double d    = std::fabs(mine - ref);
            worst             = std::max(worst, d);
            ss_d += d * d;
            ss_w += ref * ref;
        }
    }
    CHECKF(worst <= 1e-3 * mx, "matrix: worst |d| %.3g, largest |w| %.3g", worst, mx);
    CHECKF(std::sqrt(ss_d) <= 5e-4 * std::sqrt(ss_w), "matrix: RMS(d) %.3g of RMS(w) %.3g", std::sqrt(ss_d),
           std::sqrt(ss_w));
    std::printf("matrix %lld x %lld: worst |d| %.3g of %.3g (exllamav3 stores FP16)\n", (long long) n_in,
                (long long) n_out, worst, mx);

    // matmul: exl3_matmul against the dequantized matrix (double), on 3 inputs, 1 and 4 threads
    std::vector<float> x((size_t) (3 * n_in));
    for (size_t i = 0; i < x.size(); ++i) {
        x[i] = (float) std::sin(0.37 * (double) i) * 1.5f;
    }
    for (int th : {1, 4}) {
        std::vector<float> y((size_t) (3 * n_out));
        q4::exl3_matmul(t, 0, x.data(), n_in, 3, y.data(), n_out, th);
        double wy = 0.0, my = 0.0;
        for (int64_t tt = 0; tt < 3; ++tt) {
            for (int64_t o = 0; o < n_out; ++o) {
                double r = 0.0;
                for (int64_t i = 0; i < n_in; ++i) {
                    r += (double) w[(size_t) (o * n_in + i)] * (double) x[(size_t) (tt * n_in + i)];
                }
                wy = std::max(wy, std::fabs(r - (double) y[(size_t) (tt * n_out + o)]));
                my = std::max(my, std::fabs(r));
            }
        }
        CHECKF(wy <= 1e-5 * my, "matmul (%d threads): worst |d| %.3g of %.3g", th, wy, my);
    }
}

void rings(const json & g) {
    std::vector<uint64_t> offs;
    for (const json & x : g.at("head_offsets").a) {
        offs.push_back((uint64_t) x.i);
    }
    int n = 0;
    for (const json & r : g.at("rings").a) {
        std::vector<uint16_t> words = u16s(r.at("words")), bias16 = u16s(r.at("bias"));
        std::vector<float>    want  = f32s(r.at("f32"));
        const int64_t         dim   = (int64_t) want.size();
        const uint64_t        row   = (uint64_t) r.at("row").i;
        const int64_t         head  = r.at("head").i;
        // a table of one row: the golden row's words at its own index (row_bytes apart, the rows before unused)
        std::vector<uint16_t> bias((size_t) (offs.size() * dim), 0);
        std::copy(bias16.begin(), bias16.end(), bias.begin() + head * dim);
        q4::exl3_side side;
        side.K            = 4;
        side.cb           = 2;
        side.head_bias    = bias.data();
        side.head_offsets = offs;
        q4::gguf_tensor t;
        t.name                 = "ring";
        t.ne[0]                = dim;
        t.ne[1]                = (int64_t) row + 1;
        t.type                 = q4::T_EXL3_RING + 4;
        t.x3                   = &side;
        const uint64_t      rb = q4::row_bytes(t.type, dim);
        CHECKF(rb == words.size() * 2, "ring row %llu: %llu bytes, the golden has %zu", (unsigned long long) row,
               (unsigned long long) rb, words.size() * 2);
        // point data so that row `row` lands on the golden's words
        t.data = reinterpret_cast<const uint8_t *>(words.data()) - row * rb;
        std::vector<float> got((size_t) dim);
        q4::exl3_ring_row(t, row, got.data());
        int bad = 0;
        for (int64_t i = 0; i < dim; ++i) {
            bad += got[(size_t) i] != want[(size_t) i];
        }
        CHECKF(bad == 0, "ring row %llu (head %lld): %d of %lld values differ from exllamav3's",
               (unsigned long long) row, (long long) head, bad, (long long) dim);
        ++n;
    }
    std::printf("ring rows: %d, float for float\n", n);
}

void codebook() {
    const float * cb = q4::exl3_codebook(2);
    float         lo = 1e30f, hi = -1e30f;
    int           not16 = 0;
    for (uint32_t s = 0; s < 65536; ++s) {
        lo = std::min(lo, cb[s]);
        hi = std::max(hi, cb[s]);
        not16 += q4::fp16_to_fp32(q4::fp32_to_fp16(cb[s])) != cb[s];
    }
    CHECKF(lo > -10.5f && hi < 3.6f && not16 == 0, "MUL1: range [%g, %g], %d values not FP16", lo, hi, not16);
}

// a random EXL3 matrix: its tensor and the storage it points into
struct rnd_mat {
    std::vector<uint8_t>  tr;
    std::vector<uint16_t> suh, svh;
    q4::exl3_side         side;
    q4::gguf_tensor       t;
    rnd_mat(std::mt19937 & r, int K, int cb, int64_t n_in, int64_t n_out, int64_t slices = 1) {
        tr.resize(q4::exl3_slice_bytes(K, n_in, n_out) * (uint64_t) slices);
        for (uint8_t & b : tr) {
            b = (uint8_t) r();
        }
        suh.resize((size_t) (n_in * slices));
        svh.resize((size_t) (n_out * slices));
        for (uint16_t & h : suh) {
            h = q4::fp32_to_fp16(((r() & 1) ? 1.0f : -1.0f) * (0.5f + (float) (r() % 100) / 100.0f));
        }
        for (uint16_t & h : svh) {
            h = q4::fp32_to_fp16(((r() & 1) ? 1.0f : -1.0f) * (0.5f + (float) (r() % 100) / 100.0f));
        }
        side.K   = K;
        side.cb  = cb;
        side.suh = suh.data();
        side.svh = svh.data();
        t.name   = "rnd";
        t.n_dims = 3;
        t.ne[0]  = n_in;
        t.ne[1]  = n_out;
        t.ne[2]  = slices;
        t.type   = q4::T_EXL3_BASE + (uint32_t) K;
        t.data   = tr.data();
        t.nbytes = tr.size();
        t.x3     = &side;
    }
};

void lanes() {
    const int best = q4::exl3_simd_best();
    std::printf("lanes: this CPU runs up to %s\n", best == 2 ? "AVX-512" : best == 1 ? "AVX2" : "the scalar path");
    std::mt19937 r(7);
    int          n = 0;
    for (int K = 1; K <= 8; ++K) {
        for (int cb = 0; cb <= 2; ++cb) {
            for (int64_t shp = 0; shp < 2; ++shp) {
                const int64_t n_in = shp ? 256 : 128, n_out = shp ? 384 : 256, T = shp ? 3 : 1;
                rnd_mat       m(r, K, cb, n_in, n_out);
                std::vector<float> x((size_t) (T * n_in));
                for (float & v : x) {
                    v = (float) ((int) (r() % 2001) - 1000) / 700.0f;
                }
                std::vector<float> y0((size_t) (T * n_out));
                q4::exl3_matmul(m.t, 0, x.data(), n_in, T, y0.data(), n_out, 1, 0);
                double mx = 0.0;
                for (float v : y0) {
                    mx = std::max(mx, (double) std::fabs(v));
                }
                for (int lvl = 1; lvl <= best; ++lvl) {
                    std::vector<float> y((size_t) (T * n_out));
                    q4::exl3_matmul(m.t, 0, x.data(), n_in, T, y.data(), n_out, 2, lvl);
                    double worst = 0.0;
                    for (size_t i = 0; i < y.size(); ++i) {
                        worst = std::max(worst, std::fabs((double) y[i] - (double) y0[i]));
                    }
                    CHECKF(worst <= 1e-5 * mx, "lane %d, K %d, codebook %d, %lld x %lld: worst |d| %.3g of %.3g", lvl, K,
                           cb, (long long) n_in, (long long) n_out, worst, mx);
                    ++n;
                }
            }
        }
    }
    std::printf("lanes: %d products against the scalar path\n", n);
}

void batch() {
    std::mt19937 r(11);
    rnd_mat      a(r, 4, 2, 256, 384), b(r, 3, 1, 128, 256), e(r, 4, 2, 512, 256, 3);
    const int    best = q4::exl3_simd_best();
    std::vector<float> xa(2 * 256), xb(128), xe(4 * 512);
    for (auto * v : {&xa, &xb, &xe}) {
        for (float & f : *v) {
            f = (float) ((int) (r() % 2001) - 1000) / 900.0f;
        }
    }
    std::vector<float> ya(2 * 384), yb(256), ye(4 * 256), wa(2 * 384), wb(256), we(4 * 256);
    std::vector<q4::exl3_job> jobs = {{&a.t, 0, xa.data(), 256, 2, ya.data(), 384},
                                      {&b.t, 0, xb.data(), 128, 1, yb.data(), 256},
                                      {&e.t, 2, xe.data(), 512, 4, ye.data(), 256}};
    auto serial = [](int64_t n, const std::function<void(int64_t, int64_t)> & fn) { fn(0, n); };
    q4::exl3_matmul_batch(jobs, serial, best);
    q4::exl3_matmul(a.t, 0, xa.data(), 256, 2, wa.data(), 384, 1, best);
    q4::exl3_matmul(b.t, 0, xb.data(), 128, 1, wb.data(), 256, 1, best);
    q4::exl3_matmul(e.t, 2, xe.data(), 512, 4, we.data(), 256, 1, best);
    CHECKF(ya == wa && yb == wb && ye == we, "batch: the results differ from the products one by one");
    std::printf("batch: 3 products, bit for bit\n");
}

}  // namespace

int main() {
    const std::string path = "tests/qwen4moe/exl3_goldens.json";
    std::ifstream     f(path, std::ios::binary);
    if (!f) {
        std::fprintf(stderr, "test_exl3: %s is missing (run from the repository root)\n", path.c_str());
        return 1;
    }
    std::ostringstream s;
    s << f.rdbuf();
    try {
        const json g = q4::check::parse_json(s.str());
        tiles(g);
        matrix(g);
        rings(g);
        codebook();
        lanes();
        batch();
    } catch (const std::exception & e) {
        std::fprintf(stderr, "test_exl3: %s\n", e.what());
        return 1;
    }
    if (g_fail) {
        std::fprintf(stderr, "test_exl3: %d check(s) failed\n", g_fail);
        return 1;
    }
    std::printf("test_exl3: all checks passed\n");
    return 0;
}
