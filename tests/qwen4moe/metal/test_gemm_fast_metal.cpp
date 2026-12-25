// Project Maya - qwen4moe
//
// test_gemm_fast_metal.cpp - the fast prompt GEMM of the Metal backend (src/qwen4moe/metal/q4m_gemm_fast.metal,
// q4m_gemm_fast in metal/q4m_backend.cpp) against the canonical GEMM (q4m_gemm, bit for bit the GEMV's column) on the
// Mac's GPU:
//   dense      every weight type of Q4_WTYPES at T = 9 .. 100 and n_out across the 64-row tile edge, the element types
//              at a length 32 does not divide: within N(1e-5) (4.0's classes; the canonical products summed in
//              another order), stored where the canonical GEMM stores and nowhere else
//   wide       activations up to 2^20 and F32 weight rows near 1e6 (past F16's range): N(1e-5) still, since weights and
//              activations stay FP32
//   epilogues  scale, col, scale_silu_lo with y2, the cols gather / scatter and the F8_E4M3 tensor scale: the same
//              bars against the canonical GEMM with the same epilogue
//   grouped    the grouped launch (tiles, 4.7) over three experts, tiles of 1 to 64 columns, one expert not resident
//              (its slots stay unwritten), against the canonical grouped GEMM
//   shapes     the real model's expert shapes (2048 -> 512, 512 -> 2048; Q6_K and Q8_0) dense and grouped over 256
//              experts with random routing of eight slots a token, T = 57 and 512: the same bars
//   bench      with Q4_GEMM_BENCH=1 only: time per call of the canonical and the fast GEMM at the real model's prompt
//              shapes (A35: the expert FFN as one grouped launch over 256 experts with eight
//              slots per token, the q and o projections), T = 57 and 512
// Run from the repository root. Without an Apple7 GPU under macOS 27 the test exits 77 (skipped).

#define Q4_TEST_METAL 1
#define Q4_GPU_EMU    1
#define Q4_EMU_WARP   32

#include "gpu/q4k_gemm.h"  // q4_gpu.h first: q4_test_util.h's device helpers need it
#include "gpu/q4a_moe.h"    // q4a_moe_tile_cap
#include "metal/q4t_metal.h"
#include "q4_gguf.h"
#include "q4_quant.h"
#include "q4_test_util.h"

#include <algorithm>
#include <chrono>
#include <cinttypes>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace {

const float k_sentinel = -12345.5f;

void sync_dev() {
    q4t::metal_ops().sync(q4t::metal_launch);
}

// the two bodies: 0 canonical, 1 fast
void launch_path(int path, const q4a_mm & a) {
    if (path == 0) {
        q4m_gemm(q4t::metal_ops(), q4t::metal_launch, a);
    } else {
        q4m_gemm_fast(q4t::metal_ops(), q4t::metal_launch, a);
    }
}

void run_path(int path, const q4a_mm & a) {
    launch_path(path, a);
    sync_dev();
}

const char * tname(uint32_t t) {
    return q4::type_name(t);
}

int block_of(uint32_t t) {
    int qk = 0, bytes = 0;
    q4d_block_of(t, qk, bytes);
    return qk;
}

std::vector<uint32_t> all_types() {
    std::vector<uint32_t> v;
#define Q4_CASE(T) v.push_back(q4::T_##T);
    Q4_WTYPES(Q4_CASE)
#undef Q4_CASE
    return v;
}

void put16(uint8_t * p, uint16_t v) {
    p[0] = (uint8_t) (v & 0xff);
    p[1] = (uint8_t) (v >> 8);
}

// a random FP16 scale of moderate size (2^-8 .. 2^-4, either sign)
uint16_t sane_f16(q4t::rng & r) {
    return (uint16_t) (((r.u32() & 1u) << 15) | ((uint32_t) (7 + r.range(0, 3)) << 10) | (r.u32() & 0x3ffu));
}

// the FP16 fields of a block (q4k_decode.h's layouts)
std::vector<int> f16_fields(uint32_t t) {
    switch (t) {
        case q4::T_Q4_1: case q4::T_Q5_1: case q4::T_Q4_K: case q4::T_Q5_K: return {0, 2};
        case q4::T_Q2_K: return {80, 82};
        case q4::T_Q3_K: return {108};
        case q4::T_Q6_K: return {208};
        case q4::T_Q4_0: case q4::T_Q5_0: case q4::T_Q8_0: case q4::T_IQ4_NL: case q4::T_IQ2_XXS: case q4::T_IQ2_XS:
        case q4::T_IQ2_S: case q4::T_IQ3_XXS: case q4::T_IQ3_S: case q4::T_IQ1_S: case q4::T_IQ4_XS: return {0};
        default: return {};
    }
}

// n_rows rows of n_in values of type t: random codes with finite, moderate scales (tests/qwen4moe/gpu/test_gemm.cpp)
std::vector<uint8_t> sane_weight(q4t::rng & r, uint32_t t, int64_t n_in, int64_t n_rows) {
    const uint64_t       rb = q4::row_bytes(t, n_in);
    std::vector<uint8_t> b((size_t) (rb * (uint64_t) n_rows));
    const int            qk = block_of(t);
    if (qk == 1) {
        const int64_t n = n_in * n_rows;
        for (int64_t i = 0; i < n; ++i) {
            const float v = r.normal() * 0.1f;
            if (t == q4::T_F32) {
                std::memcpy(b.data() + 4 * i, &v, 4);
            } else if (t == q4::T_F16) {
                put16(b.data() + 2 * i, q4::fp32_to_fp16(v));
            } else if (t == q4::T_BF16) {
                put16(b.data() + 2 * i, q4::fp32_to_bf16(v));
            } else {
                b[(size_t) i] = q4::fp32_to_e4m3(v * 5.0f);
            }
        }
        return b;
    }
    for (auto & x : b) {
        x = (uint8_t) r.u32();
    }
    int bytes = 0;
    q4d_block_of(t, bytes, bytes);
    const size_t nb = b.size() / (size_t) bytes;
    for (size_t k = 0; k < nb; ++k) {
        uint8_t * blk = b.data() + k * (size_t) bytes;
        for (int off : f16_fields(t)) {
            put16(blk + off, sane_f16(r));
        }
        if (t == q4::T_IQ1_M) {  // the FP16 scale is the top nibbles of the four 16-bit words at 48 .. 55
            const uint16_t h = sane_f16(r);
            for (int q = 0; q < 4; ++q) {
                blk[48 + 2 * q + 1] = (uint8_t) ((blk[48 + 2 * q + 1] & 0x0f) | (((h >> (4 * q)) & 15) << 4));
            }
        }
        if (t == q4::T_MXFP4) {
            blk[0] = (uint8_t) (118 + r.range(0, 6));
        }
        if (t == q4::T_NVFP4) {
            for (int q = 0; q < 4; ++q) {
                blk[q] = (uint8_t) (0x28 + r.range(0, 15));
            }
        }
    }
    return b;
}

// one weight on the device (n_exp experts of n_out rows each, back to back)
struct dev_weight {
    q4t::dev_buf<uint8_t> dev;
    q4_wdesc              w;

    dev_weight(uint32_t t, int64_t n_in, int64_t n_out, const std::vector<uint8_t> & bytes, int n_exp = 1)
        : dev(bytes.size() ? bytes.size() : 1) {
        dev.upload(bytes);
        w.type          = t;
        w.n_in          = (int32_t) n_in;
        w.n_out         = (int32_t) n_out;
        w.row_bytes     = q4::row_bytes(t, n_in);
        w.data          = dev.p;
        w.expert_stride = n_exp > 1 ? w.row_bytes * (uint64_t) n_out : 0;
    }
};

// class N(eps)'s numbers over one column: the largest of |y - y_c|_2 / (eps |y_c|_2) and max |y - y_c| / (10 eps
// max |y_c|) (tests/qwen4moe/gpu/test_gemm.cpp's tally_N); a NaN or an infinity on either side fails
void tally_N(const std::vector<float> & got, const std::vector<float> & ref, double eps, double & worst,
             std::string & ex, const std::string & what) {
    double d2 = 0.0, r2 = 0.0, dm = 0.0, rm = 0.0;
    size_t bad = got.size() != ref.size() ? 1 : 0;
    for (size_t i = 0; i < got.size() && i < ref.size(); ++i) {
        if (!std::isfinite(got[i]) || !std::isfinite(ref[i])) {
            ++bad;
            continue;
        }
        const double d = (double) got[i] - (double) ref[i];
        d2 += d * d;
        r2 += (double) ref[i] * (double) ref[i];
        dm = std::fmax(dm, std::fabs(d));
        rm = std::fmax(rm, std::fabs((double) ref[i]));
    }
    const double l2  = r2 > 0 ? std::sqrt(d2 / r2) / eps : (d2 == 0 ? 0.0 : INFINITY);
    const double lmx = rm > 0 ? dm / rm / (10.0 * eps) : (dm == 0 ? 0.0 : INFINITY);
    const double e   = (bad != 0 || std::isnan(l2) || std::isnan(lmx)) ? INFINITY : std::fmax(l2, lmx);
    if (!(e <= worst)) {
        worst = e;
        ex    = what;
    }
}

constexpr double k_eps = 1e-5;  // the canonical products, summed in another order

// One launch through the canonical body and through the fast one, compared row by row of y (and y2): N(eps) of the
// values both stored, and a count of the places only one of them stored (y and y2 hold the sentinel before each).
struct cmp_result {
    double      worst = 0.0;
    std::string ex;
    size_t      n = 0, bad_store = 0;
};

void compare(const q4a_mm & a, q4t::dev_buf<float> & y, q4t::dev_buf<float> * y2, const std::string & what,
             cmp_result & res) {
    std::vector<float> got[2][2];
    for (int path = 0; path < 2; ++path) {
        y.upload(std::vector<float>(y.n, k_sentinel));
        if (y2) {
            y2->upload(std::vector<float>(y2->n, k_sentinel));
        }
        run_path(path, a);
        got[path][0] = y.download();
        if (y2) {
            got[path][1] = y2->download();
        }
    }
    for (int b = 0; b < (y2 ? 2 : 1); ++b) {
        const std::vector<float> & c  = got[0][b];
        const std::vector<float> & f  = got[1][b];
        const int64_t              ld = b == 0 ? a.ldy : a.ldy2;
        for (int64_t row = 0; row < (int64_t) c.size() / ld; ++row) {
            std::vector<float> gv, rv;
            for (int64_t o = 0; o < ld; ++o) {
                const size_t i  = (size_t) (row * ld + o);
                const bool   cs = !q4t::same_bits(c[i], k_sentinel);
                const bool   fs = !q4t::same_bits(f[i], k_sentinel);
                if (cs != fs) {
                    ++res.bad_store;
                } else if (cs) {
                    gv.push_back(f[i]);
                    rv.push_back(c[i]);
                }
            }
            res.n += gv.size();
            if (!gv.empty()) {
                char m[160];
                std::snprintf(m, sizeof m, "%s, %s row %" PRId64, what.c_str(), b == 0 ? "y" : "y2", row);
                tally_N(gv, rv, k_eps, res.worst, res.ex, m);
            }
        }
    }
}

void report(const std::string & what, const cmp_result & r) {
    q4t::record(what + ", " + std::to_string(r.n) + " values, worst at " + r.ex, "N(1e-5)", r.worst, 1.0,
                r.worst <= 1.0 && r.n > 0);
    q4t::record(what + ": stored where the canonical GEMM stores, nowhere else", "B", (double) r.bad_store, 0.0,
                r.bad_store == 0);
}

q4a_mm plain(const q4_wdesc & w, const q4t::dev_buf<float> & x, int64_t ldx, q4t::dev_buf<float> & y, int64_t ldy,
             int T) {
    q4a_mm a{};
    a.w   = w;
    a.x   = x.p;
    a.ldx = (int32_t) ldx;
    a.y   = y.p;
    a.ldy = (int32_t) ldy;
    a.T   = T;
    return a;
}

// ----------------------------------------------------------------------------------------------------------------

Q4T_CASE(dense) {
    q4t::rng r(0x6e3f0001);
    for (uint32_t t : all_types()) {
        const int qk = block_of(t);
        // a length 32 does not divide for the element types (the last round's tail), else one of whole blocks
        const std::vector<int64_t> lens =
            qk == 1 ? std::vector<int64_t>{100, 256} : std::vector<int64_t>{qk < 256 ? (96 + qk - 1) / qk * qk : 256};
        cmp_result res;
        for (int64_t n_in : lens) {
            for (int64_t n_out : {70, 129}) {  // across the 64-row tile edge
                const int64_t       ldx = n_in + 2, ldy = n_out + 1;
                dev_weight          W(t, n_in, n_out, sane_weight(r, t, n_in, n_out));
                q4t::dev_buf<float> x(q4t::normal_vec(r, (size_t) (100 * ldx))), y((size_t) (101 * ldy));
                for (int T : {9, 17, 33, 65, 100}) {
                    char b[96];
                    std::snprintf(b, sizeof b, "n_in %" PRId64 " n_out %" PRId64 " T %d", n_in, n_out, T);
                    compare(plain(W.w, x, ldx, y, ldy, T), y, nullptr, b, res);
                }
            }
        }
        report(std::string("fast ") + tname(t) + " = canonical GEMM", res);
    }
}

// activations past F16's range and an F32 weight with rows near 1e6 (test_gemm.cpp's fast_weight)
Q4T_CASE(wide) {
    q4t::rng      r(0x6e3f0002);
    const int64_t n_in = 256, n_out = 70, ldx = n_in, ldy = n_out;
    for (uint32_t t : {q4::T_F32, q4::T_Q6_K, q4::T_Q8_0}) {
        std::vector<uint8_t> wb = sane_weight(r, t, n_in, n_out);
        if (t == q4::T_F32) {
            for (int64_t o = 1; o < n_out; o += 4) {
                for (int64_t k = 0; k < n_in; ++k) {
                    float v = 0.0f;
                    std::memcpy(&v, wb.data() + 4 * (o * n_in + k), 4);
                    v *= 8388608.0f;
                    std::memcpy(wb.data() + 4 * (o * n_in + k), &v, 4);
                }
            }
        }
        dev_weight         W(t, n_in, n_out, wb);
        std::vector<float> xh = q4t::normal_vec(r, (size_t) (65 * ldx));
        for (size_t i = 0; i < xh.size(); ++i) {  // every third value large, the others small
            xh[i] *= (i % 3 == 0) ? 1048576.0f : 1.0f / 1048576.0f;
        }
        q4t::dev_buf<float> x(xh), y((size_t) (65 * ldy));
        cmp_result          res;
        for (int T : {17, 65}) {
            compare(plain(W.w, x, ldx, y, ldy, T), y, nullptr, "T " + std::to_string(T), res);
        }
        report(std::string("fast ") + tname(t) + " = canonical GEMM, activations to 2^20" +
                   (t == q4::T_F32 ? ", weight rows near 1e6" : ""),
               res);
    }
}

Q4T_CASE(epilogues) {
    q4t::rng      r(0x6e3f0003);
    const int64_t n_in = 256, n_out = 77, ldx = n_in + 1, ldy = n_out + 2;
    const int     T = 41;
    for (uint32_t t : {q4::T_Q6_K, q4::T_Q8_0, q4::T_F8_E4M3}) {
        dev_weight W(t, n_in, n_out, sane_weight(r, t, n_in, n_out));
        W.w.scale = t == q4::T_F8_E4M3 ? 0.375f : 1.0f;
        q4t::dev_buf<float>  x(q4t::normal_vec(r, (size_t) (T * ldx))), y((size_t) (T * ldy)), y2((size_t) (T * 40));
        q4t::dev_buf<float>  cs(q4t::normal_vec(r, (size_t) T));
        std::vector<int32_t> perm((size_t) T);
        for (int i = 0; i < T; ++i) {
            perm[(size_t) i] = (i * 7) % T;  // a permutation (7 and 41 are coprime)
        }
        q4t::dev_buf<int32_t> cols(perm);
        cmp_result            res;
        for (int e = 0; e < 5; ++e) {
            q4a_mm                a    = plain(W.w, x, ldx, y, ldy, T);
            const char *          what = "none";
            q4t::dev_buf<float> * py2  = nullptr;
            switch (e) {
                case 0: break;
                case 1: a.epi = q4_epi_scale, a.alpha = 0.25f, what = "scale"; break;
                case 2: a.epi = q4_epi_col, a.col_scale = cs.p, what = "col"; break;
                case 3:
                    a.epi = q4_epi_scale_silu_lo, a.alpha = 0.5f, a.n_lo = 37, a.y2 = y2.p, a.ldy2 = 40, a.ldy = 37;
                    py2 = &y2, what = "scale_silu_lo + y2";
                    break;
                case 4: a.cols = cols.p, what = "cols"; break;
            }
            compare(a, y, py2, what, res);
        }
        report(std::string("fast ") + tname(t) + " epilogues = canonical GEMM", res);
    }
}

Q4T_CASE(grouped) {
    q4t::rng r(0x6e3f0004);
    for (uint32_t t : {q4::T_Q6_K, q4::T_Q8_0, q4::T_Q4_K, q4::T_F32, q4::T_BF16}) {
        const int            qk = block_of(t);
        const int64_t        n_in = qk < 256 ? 96 : 256, n_out = 75;
        const int            n_exp = 3;
        std::vector<uint8_t> bytes;
        for (int e = 0; e < n_exp; ++e) {
            const std::vector<uint8_t> b = sane_weight(r, t, n_in, n_out);
            bytes.insert(bytes.end(), b.begin(), b.end());
        }
        dev_weight W(t, n_in, n_out, bytes, n_exp);
        // tiles (expert, first packed column, columns): expert 1 with 64 columns, expert 0 with 1, expert 2 with 33,
        // expert 0 again with 20; 118 slots, cols a permutation of the token rows
        const std::vector<int32_t> tiles   = {1, 0, 64, 0, 64, 1, 2, 65, 33, 0, 98, 20};
        const int                  n_tiles = 4, n_slots = 118;
        std::vector<int32_t>       perm((size_t) n_slots);
        for (int i = 0; i < n_slots; ++i) {
            perm[(size_t) i] = (i * 5) % n_slots;  // 5 and 118 are coprime
        }
        const int64_t         ldx = n_in + 3, ldy = n_out + 1;
        q4t::dev_buf<float>   x(q4t::normal_vec(r, (size_t) (n_slots * ldx))), y((size_t) (n_slots * ldy));
        q4t::dev_buf<int32_t> dt(tiles), dc(perm);
        q4a_mm                a = plain(W.w, x, ldx, y, ldy, n_slots);
        a.cols                  = dc.p;
        a.tiles                 = dt.p;
        a.n_tiles               = n_tiles;
        cmp_result res;
        compare(a, y, nullptr, "resident", res);
        // expert 2 not on the device (experts[2] == nullptr): its 33 slots stay unwritten by both bodies
        std::vector<const uint8_t *>  tab = {W.w.data, W.w.data + W.w.expert_stride, nullptr};
        q4t::dev_buf<const uint8_t *> td(tab);
        q4a_mm                        b = a;
        b.w.experts                     = td.p;
        compare(b, y, nullptr, "expert 2 absent", res);
        report(std::string("fast ") + tname(t) + " grouped tiles = canonical grouped GEMM", res);
    }
}

// ----------------------------------------------------------------------------------------------------------------
// the real model's shapes (A35: 256 experts, 8 slots a token; 2048 -> 512 gate / up, 512 -> 2048 down; the q and o
// projections) at T = 57 and 512, with random weights, activations and routing

std::vector<uint8_t> bench_bytes(q4t::rng & r, uint32_t t, int64_t n_in, int64_t rows) {
    std::vector<uint8_t> bytes(q4::row_bytes(t, n_in) * (uint64_t) rows);
    for (size_t i = 0; i < bytes.size(); i += 4) {
        const uint32_t u = r.u32() & 0x3bff3bffu;  // finite FP16 fields wherever they fall
        std::memcpy(bytes.data() + i, &u, std::min<size_t>(4, bytes.size() - i));
    }
    return bytes;
}

// T tokens routed to k0 of ne experts each, at random: the packed slot list (cols: the slot's row, token * k0 + j)
// and its tiles of at most 64 slots per expert in expert order, as q4k_moe_scan and q4k_moe_fill make them, then
// unused tiles (expert -1, no columns) up to q4a_moe_tile_cap; returns the experts picked at least once
int routed(q4t::rng & r, int T, int ne, int k0, std::vector<int32_t> & tiles, std::vector<int32_t> & cols) {
    std::vector<std::vector<int32_t>> by_e((size_t) ne);
    for (int tok = 0; tok < T; ++tok) {
        std::vector<int> pick;
        while ((int) pick.size() < k0) {
            const int ex = (int) r.range(0, ne - 1);
            if (std::find(pick.begin(), pick.end(), ex) == pick.end()) {
                pick.push_back(ex);
            }
        }
        for (int j = 0; j < k0; ++j) {
            by_e[(size_t) pick[(size_t) j]].push_back(tok * k0 + j);
        }
    }
    tiles.clear();
    cols.clear();
    int live = 0;
    for (int ex = 0; ex < ne; ++ex) {
        const auto & sl = by_e[(size_t) ex];
        live += !sl.empty();
        for (size_t f = 0; f < sl.size(); f += 64) {
            const int c = (int) std::min<size_t>(64, sl.size() - f);
            tiles.insert(tiles.end(), {ex, (int32_t) cols.size(), c});
            cols.insert(cols.end(), sl.begin() + (long) f, sl.begin() + (long) f + c);
        }
    }
    while ((int) tiles.size() / 3 < q4a_moe_tile_cap(T, k0, ne)) {
        tiles.insert(tiles.end(), {-1, 0, 0});
    }
    return live;
}

Q4T_CASE(shapes) {
    q4t::rng      r(0x6e3f0006);
    const int     ne = 256, k0 = 8;
    for (uint32_t t : {q4::T_Q6_K, q4::T_Q8_0}) {
        cmp_result res;
        for (int which = 0; which < 2; ++which) {  // dense and grouped, gate / up then down
            const int64_t n_in = which == 0 ? 2048 : 512, n_out = which == 0 ? 512 : 2048;
            dev_weight    W(t, n_in, n_out, bench_bytes(r, t, n_in, n_out * ne), ne);
            q4t::dev_buf<float> x(q4t::normal_vec(r, (size_t) (512 * k0 * n_in))), y((size_t) (512 * k0 * n_out));
            for (int T : {57, 512}) {
                q4a_mm dense = plain(W.w, x, n_in, y, n_out, T);
                compare(dense, y, nullptr, "dense " + std::to_string(n_in) + "x" + std::to_string(n_out) + " T " +
                                               std::to_string(T), res);
                std::vector<int32_t> tiles, cols;
                routed(r, T, ne, k0, tiles, cols);
                q4t::dev_buf<int32_t> dt(tiles), dc(cols);
                q4a_mm                a = plain(W.w, x, n_in, y, n_out, (int) cols.size());
                a.cols                  = dc.p;
                a.tiles                 = dt.p;
                a.n_tiles               = (int32_t) (tiles.size() / 3);
                compare(a, y, nullptr, "grouped " + std::to_string(n_in) + "x" + std::to_string(n_out) + " T " +
                                           std::to_string(T), res);
            }
        }
        report(std::string("fast ") + tname(t) + " = canonical GEMM at the model's shapes", res);
    }
}

// ----------------------------------------------------------------------------------------------------------------
// bench (Q4_GEMM_BENCH=1)

// microseconds per call of body `path` on launch a: a warm-up, then back-to-back calls timed to the device's completion
double time_path(int path, const q4a_mm & a) {
    run_path(path, a);
    auto t0 = std::chrono::steady_clock::now();
    run_path(path, a);
    const double one   = q4t::seconds_since(t0);
    const int    iters = one > 0.1 ? 2 : (int) std::min(200.0, 0.3 / std::max(one, 1e-6)) + 1;
    t0                 = std::chrono::steady_clock::now();
    for (int i = 0; i < iters; ++i) {
        launch_path(path, a);
    }
    sync_dev();
    return q4t::seconds_since(t0) / iters * 1e6;
}

void bench_line(const char * name, uint32_t t, int T, const q4a_mm & a, double weight_bytes) {
    const double us0 = time_path(0, a), us1 = time_path(1, a);
    const double flop = 2.0 * (double) a.w.n_in * (double) a.w.n_out * (double) a.T;
    std::printf("  %-24s %-6s %4d %10.1f %9.1f %6.1fx %7.2f %7.1f\n", name, tname(t), T, us0, us1, us0 / us1,
                flop / (us1 * 1e6), weight_bytes / (us1 * 1e3));
}

Q4T_CASE(bench) {
    const char * e = std::getenv("Q4_GEMM_BENCH");
    if (!e || std::strcmp(e, "1") != 0) {
        q4t::note("  skipped (set Q4_GEMM_BENCH=1)\n");
        return;
    }
    q4t::rng r(0x6e3f0005);
    std::printf("  %-24s %-6s %4s %10s %9s %7s %7s %7s\n", "shape", "type", "T", "canon us", "fast us", "gain",
                "TF/s", "GB/s");
    // dense: A35's q (2048 -> 8192, with its gate), o (4096 -> 2048) and the shared expert's gate (2048 -> 512)
    struct shape {
        const char * name;
        int64_t      n_in, n_out;
    };
    const shape dense[] = {{"q 2048x8192", 2048, 8192}, {"o 4096x2048", 4096, 2048}, {"shexp 2048x512", 2048, 512}};
    for (const auto & sh : dense) {
        for (uint32_t t : {q4::T_Q8_0, q4::T_Q6_K}) {
            dev_weight          W(t, sh.n_in, sh.n_out, bench_bytes(r, t, sh.n_in, sh.n_out));
            q4t::dev_buf<float> x(q4t::normal_vec(r, (size_t) (512 * sh.n_in))), y((size_t) (512 * sh.n_out));
            for (int T : {57, 512}) {
                bench_line(sh.name, t, T, plain(W.w, x, sh.n_in, y, sh.n_out, T),
                           (double) (q4::row_bytes(t, sh.n_in) * (uint64_t) sh.n_out));
            }
        }
    }
    // grouped: the routed experts (256 experts of 512 x 2048 gate / up and 2048 x 512 down, 8 slots a token, random
    // routing), tiles of at most 64 slots per expert in expert order, as q4k_moe_fill packs them
    const int ne = 256, k0 = 8;
    for (int which = 0; which < 2; ++which) {
        const int64_t       n_in = which == 0 ? 2048 : 512, n_out = which == 0 ? 512 : 2048;
        const uint32_t      t    = q4::T_Q6_K;
        dev_weight          W(t, n_in, n_out, bench_bytes(r, t, n_in, n_out * ne), ne);
        q4t::dev_buf<float> x(q4t::normal_vec(r, (size_t) (512 * k0 * n_in))), y((size_t) (512 * k0 * n_out));
        for (int T : {57, 512}) {
            std::vector<int32_t> tiles, cols;
            const int            live = routed(r, T, ne, k0, tiles, cols);
            q4t::dev_buf<int32_t> dt(tiles), dc(cols);
            q4a_mm                a = plain(W.w, x, n_in, y, n_out, (int) cols.size());
            a.cols                  = dc.p;
            a.tiles                 = dt.p;
            a.n_tiles               = (int32_t) (tiles.size() / 3);
            char name[64];
            std::snprintf(name, sizeof name, "moe %s, %d experts", which == 0 ? "gate/up" : "down", live);
            bench_line(name, t, T, a, (double) (q4::row_bytes(t, n_in) * (uint64_t) n_out) * live);
        }
    }
}

}  // namespace

int main(int argc, char ** argv) {
    return q4t::run(argc, argv, "test_gemm_fast");
}
