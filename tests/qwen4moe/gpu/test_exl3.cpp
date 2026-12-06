// Project Maya - qwen4moe
//
// test_exl3.cpp - EXL3 matrices on the GPU (gpu/q4k_exl3.h, gpu/q4g_exl3.cu; docs/qwen4moe/EXL3.md), against the CPU's
// q4::exl3_matmul (q4_exl3.h), on random trellises (every bit pattern is a valid encoding) and sign-scale vectors:
//   product     bitrates 1 to 8, the three codebooks, n_in / n_out from one block of 128 up, T = 1 to 11 (every
//               column count of the kernel, more than one launch of 8 columns), the input split over 1 slice and over
//               the launcher's own choice: within 2e-5 of the largest |y| of the CPU's result (the two add in
//               different orders)
//   epilogues   scale, col, scale_silu_lo with and without y2, the cols gather / scatter: the same bar, against the
//               CPU's result through the same epilogue
//   repeat      the same launch twice: the same bits
//   refusals    a weight without suh / svh, sizes not in blocks of 128, grouped tiles
//
// Built as the CPU emulation at widths 16, 32 and 64 (q4_gpu_test_exl3_w<W>), and for a GPU.

#include "gpu/q4k_exl3.h"  // q4_gpu.h first: q4_test_util.h's device helpers need it

#include "../../../src/qwen4moe/gpu/q4g_exl3.cu"

#include "q4_exl3.h"
#include "q4_gguf.h"
#include "q4_quant.h"
#include "q4_test_util.h"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

namespace {

void sync_dev() {
    Q4G_CHECK(Q4G(DeviceSynchronize)());
}

bool light() {
#if defined(__SANITIZE_ADDRESS__)
    return true;
#else
    const char * e = std::getenv("Q4_TEST_LIGHT");
    return e && std::strcmp(e, "1") == 0;
#endif
}

// a random EXL3 matrix on the host (its gguf_tensor) and on the device (its descriptor)
struct exl3_mat {
    int                   K, cb;
    int64_t               n_in, n_out;
    std::vector<uint8_t>  tr;
    std::vector<uint16_t> suh, svh;
    q4::exl3_side         side;
    q4::gguf_tensor       t;
    std::unique_ptr<q4t::dev_buf<uint8_t>>  d_tr;
    std::unique_ptr<q4t::dev_buf<uint16_t>> d_suh, d_svh;
    q4_wdesc              w;

    exl3_mat(q4t::rng & r, int K_, int cb_, int64_t n_in_, int64_t n_out_)
        : K(K_), cb(cb_), n_in(n_in_), n_out(n_out_) {
        tr.resize(q4::exl3_slice_bytes(K, n_in, n_out));
        for (uint8_t & b : tr) {
            b = (uint8_t) (r.next() & 255u);
        }
        auto sign_scales = [&](int64_t n) {
            std::vector<uint16_t> v((size_t) n);
            for (uint16_t & h : v) {
                const float m = 0.5f + (float) (r.next() % 1000u) / 1000.0f;
                h             = q4::fp32_to_fp16((r.next() & 1u) ? m : -m);
            }
            return v;
        };
        suh       = sign_scales(n_in);
        svh       = sign_scales(n_out);
        side.K    = K;
        side.cb   = cb;
        side.suh  = suh.data();
        side.svh  = svh.data();
        t.name    = "exl3";
        t.n_dims  = 2;
        t.ne[0]   = n_in;
        t.ne[1]   = n_out;
        t.type    = q4::T_EXL3_BASE + (uint32_t) K;
        t.data    = tr.data();
        t.nbytes  = tr.size();
        t.x3      = &side;
        d_tr.reset(new q4t::dev_buf<uint8_t>(tr));
        d_suh.reset(new q4t::dev_buf<uint16_t>(suh));
        d_svh.reset(new q4t::dev_buf<uint16_t>(svh));
        w.data      = d_tr->p;
        w.type      = t.type;
        w.n_in      = (int32_t) n_in;
        w.n_out     = (int32_t) n_out;
        w.row_bytes = q4::row_bytes(t.type, n_in);
        w.suh       = d_suh->p;
        w.svh       = d_svh->p;
        w.cb        = cb;
    }
};

// the GPU product, ks slices (0: the launcher's choice for a 36-unit device)
void gpu_mm(const q4a_mm & a, int ks) {
    if (ks == 0) {
        ks = q4g_exl3_slices(a, 36);
    }
    q4t::dev_buf<float> xh((size_t) (8 * a.w.n_in));
    q4t::dev_buf<float> part((size_t) (ks * 8 * a.w.n_out));
    q4g_exl3_mm((q4g_stream_t) 0, a, ks, xh.p, ks > 1 ? part.p : nullptr);
    sync_dev();
}

float silu(float v) {
    return v / (1.0f + std::exp(-v));
}

// the CPU's y for rows x[cols[t]] (or x[t]), through the epilogue of a
std::vector<float> cpu_mm(const exl3_mat & m, const std::vector<float> & x, int64_t ldx, const q4a_mm & a,
                          const std::vector<int32_t> & cols, const std::vector<float> & cs, int64_t rows,
                          std::vector<float> * y2) {
    std::vector<float> y((size_t) (rows * a.ldy), 0.0f), v((size_t) m.n_out);
    for (int t = 0; t < a.T; ++t) {
        const int ct = cols.empty() ? t : cols[(size_t) t];
        q4::exl3_matmul(m.t, 0, x.data() + (int64_t) ct * ldx, ldx, 1, v.data(), m.n_out, 1);
        for (int64_t o = 0; o < m.n_out; ++o) {
            float val = v[(size_t) o];
            if (a.epi == q4_epi_scale) {
                val *= a.alpha;
            } else if (a.epi == q4_epi_col) {
                val *= cs[(size_t) t];
            } else if (a.epi == q4_epi_scale_silu_lo) {
                val *= a.alpha;
                if (o < a.n_lo) {
                    val = silu(val);
                } else if (y2 != nullptr) {
                    (*y2)[(size_t) (ct * a.ldy2 + (o - a.n_lo))] = val;
                    continue;
                }
            }
            y[(size_t) (ct * a.ldy + o)] = val;
        }
    }
    return y;
}

// |g - r| <= bar * max |r| over the rows written
bool close(const std::string & what, const std::vector<float> & g, const std::vector<float> & r, double bar) {
    double mx = 0.0, worst = 0.0;
    for (size_t i = 0; i < r.size(); ++i) {
        mx = std::max(mx, (double) std::fabs(r[i]));
    }
    size_t bad = 0;
    for (size_t i = 0; i < r.size(); ++i) {
        const double d = std::fabs((double) g[i] - (double) r[i]);
        worst          = std::max(worst, d / std::max(mx, 1e-30));
        bad += !(d <= bar * mx) || std::isnan(g[i]);
    }
    return q4t::record(what, "N", worst, bar, bad == 0, bad ? std::to_string(bad) + " values off" : std::string());
}

Q4T_CASE(product) {
    q4t::rng r(0xe3130001);
    struct shape {
        int64_t n_in, n_out;
    };
    const std::vector<shape> shapes = light() ? std::vector<shape>{{256, 384}}
                                              : std::vector<shape>{{128, 128}, {256, 384}, {2048, 512}, {512, 2048}};
    for (int K : light() ? std::vector<int>{2, 4, 8} : std::vector<int>{1, 2, 3, 4, 5, 6, 7, 8}) {
        for (int cb = 0; cb <= 2; ++cb) {
            for (const shape & sh : shapes) {
                if ((K != 4 || cb != 2) && sh.n_in * sh.n_out > 256 * 384) {
                    continue;  // the large shapes at the real model's bitrate and codebook only (K 4, mul1)
                }
                exl3_mat           m(r, K, cb, sh.n_in, sh.n_out);
                const int64_t      rows = 11;
                std::vector<float> x    = q4t::normal_vec(r, (size_t) (rows * sh.n_in));
                q4t::dev_buf<float> dx(x), dy((size_t) (rows * sh.n_out));
                const bool big = sh.n_in * sh.n_out > 256 * 384;
                for (int T : light() || big ? std::vector<int>{1, 9} : std::vector<int>{1, 2, 3, 8, 11}) {
                    for (int ks : {1, 0}) {
                        q4a_mm a{};
                        a.w   = m.w;
                        a.x   = dx.p;
                        a.ldx = (int32_t) sh.n_in;
                        a.y   = dy.p;
                        a.ldy = (int32_t) sh.n_out;
                        a.T   = T;
                        gpu_mm(a, ks);
                        std::vector<float> g = dy.download(), want = cpu_mm(m, x, sh.n_in, a, {}, {}, rows, nullptr);
                        g.resize((size_t) (T * sh.n_out));
                        want.resize(g.size());
                        close("K" + std::to_string(K) + " cb" + std::to_string(cb) + " " + std::to_string(sh.n_in) +
                                  "x" + std::to_string(sh.n_out) + " T" + std::to_string(T) +
                                  (ks ? " one slice" : " split"),
                              g, want, 2e-5);
                    }
                }
            }
        }
    }
}

Q4T_CASE(epilogues) {
    q4t::rng           r(0xe3130002);
    exl3_mat           m(r, 4, 2, 512, 384);
    const int64_t      rows = 13, ldx = 512, ldy = 384 + 3, ldy2 = 300, n_lo = 128;
    std::vector<float> x  = q4t::normal_vec(r, (size_t) (rows * ldx));
    std::vector<float> cs = q4t::uniform_vec(r, (size_t) rows, 0.0f, 1.0f);
    q4t::dev_buf<float> dx(x), dy((size_t) (rows * ldy)), dy2((size_t) (rows * ldy2)), dcs(cs);
    for (int epi = 0; epi <= 4; ++epi) {  // 4: scale_silu_lo with y2
        for (int gather = 0; gather < 2; ++gather) {
            for (int T : {3, 10}) {
                std::vector<int32_t> ch;
                for (int c = 0; c < T; ++c) {
                    ch.push_back((int32_t) ((5 * c + 2) % rows));
                }
                q4t::dev_buf<int32_t> dcols(ch);
                q4a_mm                a{};
                a.w         = m.w;
                a.x         = dx.p;
                a.ldx       = (int32_t) ldx;
                a.y         = dy.p;
                a.ldy       = (int32_t) ldy;
                a.T         = T;
                a.alpha     = 0.37f;
                a.epi       = epi == 4 ? q4_epi_scale_silu_lo : epi;
                a.n_lo      = (int32_t) n_lo;
                a.col_scale = dcs.p;
                a.cols      = gather ? dcols.p : nullptr;
                if (epi == 4) {
                    a.y2   = dy2.p;
                    a.ldy2 = (int32_t) ldy2;
                }
                std::vector<float> zero_y((size_t) (rows * ldy), 0.0f), zero_y2((size_t) (rows * ldy2), 0.0f);
                dy.upload(zero_y);
                dy2.upload(zero_y2);
                gpu_mm(a, 0);
                std::vector<float> y2w = zero_y2;
                std::vector<float> want =
                    cpu_mm(m, x, ldx, a, gather ? ch : std::vector<int32_t>{}, cs, rows, epi == 4 ? &y2w : nullptr);
                const std::string what = "epi " + std::to_string(epi) + (gather ? " gather" : "") + " T" +
                                         std::to_string(T);
                close(what, dy.download(), want, 2e-5);
                if (epi == 4) {
                    close(what + " y2", dy2.download(), y2w, 2e-5);
                }
            }
        }
    }
}

Q4T_CASE(repeat) {
    q4t::rng           r(0xe3130003);
    exl3_mat           m(r, 4, 2, 2048, 512);
    std::vector<float> x = q4t::normal_vec(r, (size_t) (8 * 2048));
    q4t::dev_buf<float> dx(x), dy((size_t) (8 * 512));
    q4a_mm a{};
    a.w   = m.w;
    a.x   = dx.p;
    a.ldx = 2048;
    a.y   = dy.p;
    a.ldy = 512;
    a.T   = 8;
    gpu_mm(a, 0);
    const std::vector<float> first = dy.download();
    gpu_mm(a, 0);
    q4t::check_bits("split product twice", dy.download(), first);
}

Q4T_CASE(refusals) {
    q4t::rng r(0xe3130004);
    exl3_mat m(r, 4, 2, 256, 256);
    q4t::dev_buf<float> dx((size_t) 256), dy((size_t) 256), xh((size_t) (8 * 256));
    auto refused = [&](const char * what, q4a_mm a) {
        bool threw = false;
        try {
            q4g_exl3_mm((q4g_stream_t) 0, a, 1, xh.p, nullptr);
        } catch (const q4::error &) {
            threw = true;
        }
        Q4T_CHECK(threw, "%s: not refused", what);
    };
    q4a_mm a{};
    a.w   = m.w;
    a.x   = dx.p;
    a.ldx = 256;
    a.y   = dy.p;
    a.ldy = 256;
    a.T   = 1;
    q4a_mm b = a;
    b.w.suh  = nullptr;
    refused("no suh", b);
    b       = a;
    b.w.n_in = 200;
    refused("n_in not in blocks of 128", b);
    b         = a;
    int32_t t3[3] = {0, 0, 1};
    b.tiles   = t3;
    b.n_tiles = 1;
    refused("grouped tiles", b);
    bool threw = false;
    try {
        q4g_exl3_mm((q4g_stream_t) 0, a, 2, xh.p, nullptr);
    } catch (const q4::error &) {
        threw = true;
    }
    Q4T_CHECK(threw, "a split product without its partial sums: not refused");
}

}  // namespace

int main(int argc, char ** argv) {
    return q4t::run(argc, argv, "test_exl3");
}
