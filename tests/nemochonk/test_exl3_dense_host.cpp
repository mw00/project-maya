// SPDX-License-Identifier: LicenseRef-Maya-Attribution-1.0
// Project Maya - nemochonk
//
// The dense EXL3 kernels of src/nemochonk/gpu/nc_exl3_gpu.cu, run on the host (tests/nemochonk/cuda_host: the file's
// portable device code compiled as C++, a block's threads as threads) against the scalar reference of nc_exl3.cpp:
//   - exl3_gpu_launch_dense: 1 .. 8 rows, the block sizes for 1 / 2 / 4 / 8 rows, K 4 / 5 / 6 / 8, the squared ReLU,
//     a row permutation, the input split with its reduce kernel, several matrices and two K in one call;
//   - a prompt batch 8 rows a launch (the backend's path without the BF16 rows): permuted, split, strides wider
//     than the rows, every row the bits of the row launched alone;
//   - a row's result does not depend on the rows beside it (a window's token is the token path's, bit for bit);
//   - exl3_gpu_launch_dense_rows: the matrix as BF16 rows, with and without the permutation, whole and in strips;
//   - exl3_rows_part / exl3_cols_part (nc_exl3.h; a tensor-parallel card's share of a matrix): a part's product is
//     the matrix's rows bit for bit, the parts of the inputs add up to it, and what is not whole blocks is refused.
// The device rotates the input in FP16 where the reference keeps F32, so the comparison has a tolerance; what this
// test pins down is the kernels' indexing - jobs, blocks, slices, rows - which no tolerance hides.
#include "nc_exl3.h"
#include "nc_exl3_gpu.h"
#include "nc_gguf.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <numeric>
#include <random>
#include <vector>

namespace {

struct mat {
    uint32_t             type = 0;
    int                  n_in = 0, n_out = 0;
    std::vector<uint8_t> blob;
    std::vector<int32_t> perm;   // empty: none
};

uint16_t f16_bits(float f) {
    const _Float16 h = (_Float16) f;
    uint16_t       u;
    std::memcpy(&u, &h, 2);
    return u;
}

mat make_mat(std::mt19937 & rng, int K, int n_in, int n_out, bool with_perm) {
    mat m;
    m.type = nc_exl3_type(2 * K, n_in, n_out);
    m.n_in = n_in;
    m.n_out = n_out;
    m.blob.assign((size_t) (nc_exl3_row_bytes(m.type, n_in) * (uint64_t) n_out), 0);
    const size_t tb = (size_t) nc_exl3_trellis_bytes(m.type, n_in, n_out);
    for (size_t i = 0; i < tb; ++i) { m.blob[i] = (uint8_t) (rng() & 0xffu); }   // (every bit pattern is a code)
    std::uniform_real_distribution<float> sc(0.5f, 1.5f);
    auto scales = [&](size_t off, int n) {
        for (int i = 0; i < n; ++i) {
            const uint16_t u = f16_bits((rng() & 1u) ? sc(rng) : -sc(rng));
            std::memcpy(m.blob.data() + off + 2 * (size_t) i, &u, 2);
        }
    };
    scales((size_t) nc_exl3_svh_off(m.type, n_in, n_out), n_out);
    scales((size_t) nc_exl3_suh_off(m.type, n_in, n_out), n_in);
    if (with_perm) {
        m.perm.resize((size_t) n_out);
        std::iota(m.perm.begin(), m.perm.end(), 0);
        std::shuffle(m.perm.begin(), m.perm.end(), rng);
    }
    return m;
}

float relu2(float v) {
    const float t = 16.0f * std::tanh(v / 16.0f);
    const float r = std::max(t, 0.0f);
    return r * r;
}

// the reference: y[t * ys + row] for the T rows of x
std::vector<float> reference(const mat & m, const float * x, int xs, int T, bool act) {
    std::vector<float> y0((size_t) T * (size_t) m.n_out), y((size_t) T * (size_t) m.n_out);
    nc::exl3_matmul_ref(m.blob.data(), m.type, m.n_in, m.n_out, x, xs, T, y0.data(), m.n_out);
    for (int t = 0; t < T; ++t) {
        for (int o = 0; o < m.n_out; ++o) {
            const float v = y0[(size_t) t * m.n_out + o];
            y[(size_t) t * m.n_out + (m.perm.empty() ? o : m.perm[(size_t) o])] = act ? relu2(v) : v;
        }
    }
    return y;
}

int g_fail = 0;

float max_abs(const std::vector<float> & v) {
    float m = 0.0f;
    for (float f : v) { m = std::max(m, std::fabs(f)); }
    return m;
}

void compare(const char * what, const std::vector<float> & got, const std::vector<float> & ref, float tol) {
    float d = 0.0f;
    bool  finite = true;
    for (size_t i = 0; i < ref.size(); ++i) {
        finite = finite && std::isfinite(got[i]);
        d = std::max(d, std::fabs(got[i] - ref[i]));
    }
    const float scale = std::max(1e-6f, max_abs(ref));
    const bool  ok = finite && d <= tol * scale;
    std::printf("%-58s maxdiff %.3e (scale %.3e)%s\n", what, d, scale, ok ? "" : "   FAILED");
    if (!ok) { ++g_fail; }
}

struct job_spec {
    const mat * m;
    bool        act;
};

// one launch call of the jobs over the same T rows of x; each result against the reference
std::vector<std::vector<float>> run_dense(const char * what, std::mt19937 & rng, const std::vector<job_spec> & js, int T,
                                          int want_blocks, const std::vector<float> * x_given = nullptr) {
    const int n_in = js[0].m->n_in;
    const int xs = n_in + 3;   // (strides wider than the rows: the padding must stay untouched)
    std::vector<float> x((size_t) T * xs, 0.0f);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    if (x_given) { x = *x_given; }
    else { for (float & f : x) { f = nd(rng); } }
    std::vector<std::vector<float>>  ys(js.size());
    std::vector<nc::exl3_dense_job> jobs(js.size());
    std::vector<float> part((size_t) 1 << 16, 0.0f);
    for (size_t i = 0; i < js.size(); ++i) {
        const mat & m = *js[i].m;
        const int   ystr = m.n_out + 5;
        ys[i].assign((size_t) T * ystr, -777.0f);
        nc::exl3_dense_job & q = jobs[i];
        q.type = m.type;
        q.blob = m.blob.data();
        q.n_in = m.n_in;
        q.n_out = m.n_out;
        q.x = x.data();
        q.x_stride = xs;
        q.y = ys[i].data();
        q.y_stride = ystr;
        q.row_perm = m.perm.empty() ? nullptr : m.perm.data();
        q.relu2 = js[i].act;
    }
    nc::exl3_gpu_launch_dense(jobs.data(), (int) jobs.size(), T, want_blocks, part.data(), part.size(), nullptr);
    std::vector<std::vector<float>> out(js.size());
    for (size_t i = 0; i < js.size(); ++i) {
        const mat & m = *js[i].m;
        const int   ystr = m.n_out + 5;
        out[i].resize((size_t) T * m.n_out);
        bool pad_ok = true;
        for (int t = 0; t < T; ++t) {
            std::memcpy(out[i].data() + (size_t) t * m.n_out, ys[i].data() + (size_t) t * ystr,
                        (size_t) m.n_out * sizeof(float));
            for (int p = m.n_out; p < ystr; ++p) { pad_ok = pad_ok && ys[i][(size_t) t * ystr + p] == -777.0f; }
        }
        char name[160];
        std::snprintf(name, sizeof(name), "%s [job %zu: K=%d %d->%d T=%d%s%s]", what, i, nc_exl3_k2(m.type) / 2,
                      m.n_in, m.n_out, T, js[i].act ? " relu2" : "", m.perm.empty() ? "" : " perm");
        compare(name, out[i], reference(m, x.data(), xs, T, js[i].act), 1e-2f);
        if (!pad_ok) {
            std::printf("%s: wrote past a row   FAILED\n", name);
            ++g_fail;
        }
    }
    return out;
}

// A prompt batch through the decode kernels, as the backend's launch_dense_exl3_rows does it without the BF16 rows:
// T rows, 8 a launch, each launch at its rows of x and y (strides wider than the rows), the same split scratch for
// every launch - against the reference, and each row against the row launched alone, bit for bit.
void run_chunks(const char * what, std::mt19937 & rng, const mat & m, bool act, int T, int want_blocks) {
    const int xs = m.n_in + 3, ystr = m.n_out + 5;
    std::vector<float> x((size_t) T * xs), y((size_t) T * ystr, -777.0f), part((size_t) 1 << 16, 0.0f);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    for (float & f : x) { f = nd(rng); }
    auto job = [&](const float * xr, float * yr) {
        nc::exl3_dense_job q{};
        q.type = m.type;
        q.blob = m.blob.data();
        q.n_in = m.n_in;
        q.n_out = m.n_out;
        q.x = xr;
        q.x_stride = xs;
        q.y = yr;
        q.y_stride = ystr;
        q.row_perm = m.perm.empty() ? nullptr : m.perm.data();
        q.relu2 = act;
        return q;
    };
    for (int t0 = 0; t0 < T; t0 += 8) {
        const nc::exl3_dense_job q = job(x.data() + (size_t) t0 * xs, y.data() + (size_t) t0 * ystr);
        nc::exl3_gpu_launch_dense(&q, 1, std::min(8, T - t0), want_blocks, part.data(), part.size(), nullptr);
    }
    std::vector<float> got((size_t) T * m.n_out), one((size_t) ystr);
    bool pad_ok = true, alone = true;
    for (int t = 0; t < T; ++t) {
        std::memcpy(got.data() + (size_t) t * m.n_out, y.data() + (size_t) t * ystr, (size_t) m.n_out * sizeof(float));
        for (int p = m.n_out; p < ystr; ++p) { pad_ok = pad_ok && y[(size_t) t * ystr + p] == -777.0f; }
        const nc::exl3_dense_job q = job(x.data() + (size_t) t * xs, one.data());
        nc::exl3_gpu_launch_dense(&q, 1, 1, want_blocks, part.data(), part.size(), nullptr);
        alone = alone && std::memcmp(one.data(), y.data() + (size_t) t * ystr, (size_t) m.n_out * sizeof(float)) == 0;
    }
    char name[160];
    std::snprintf(name, sizeof(name), "%s [K=%d %d->%d T=%d%s%s]", what, nc_exl3_k2(m.type) / 2, m.n_in, m.n_out, T,
                  act ? " relu2" : "", m.perm.empty() ? "" : " perm");
    compare(name, got, reference(m, x.data(), xs, T, act), 1e-2f);
    if (!pad_ok) {
        std::printf("%s: wrote past a row   FAILED\n", name);
        ++g_fail;
    }
    if (!alone) {
        std::printf("%s: a row is not the bits of the row alone   FAILED\n", name);
        ++g_fail;
    }
}

// strip > 0: the matrix in strips of that many output blocks, each the rows 0 .. of a buffer of its own
void run_rows(const char * what, const mat & m, int strip = 0) {
    std::vector<uint16_t> dst((size_t) m.n_out * (size_t) m.n_in, 0);
    if (strip > 0) {
        for (int ob = 0; ob < m.n_out / 128; ob += strip) {
            const int             n = std::min(strip, m.n_out / 128 - ob);
            std::vector<uint16_t> part((size_t) n * 128 * (size_t) m.n_in, 0);
            nc::exl3_gpu_launch_dense_rows(m.type, m.blob.data(), m.n_in, m.n_out, nullptr, part.data(), nullptr, ob, n);
            std::memcpy(dst.data() + (size_t) ob * 128 * (size_t) m.n_in, part.data(), part.size() * sizeof(uint16_t));
        }
    } else {
        nc::exl3_gpu_launch_dense_rows(m.type, m.blob.data(), m.n_in, m.n_out,
                                       m.perm.empty() ? nullptr : m.perm.data(), dst.data(), nullptr);
    }
    std::vector<float> got(dst.size()), ref(dst.size());
    for (size_t i = 0; i < dst.size(); ++i) {
        const uint32_t u = (uint32_t) dst[i] << 16;
        std::memcpy(&got[i], &u, 4);
    }
    std::vector<float> suh((size_t) m.n_in), svh((size_t) m.n_out), scratch((size_t) 128 * m.n_in),
        rows((size_t) 128 * m.n_in);
    nc::exl3_scales(m.blob.data(), m.type, m.n_in, m.n_out, suh.data(), svh.data());
    for (int ob = 0; ob < m.n_out / 128; ++ob) {
        nc::exl3_block_rows(m.blob.data(), m.type, m.n_in, m.n_out, ob * 128, suh.data(), svh.data(), scratch.data(),
                            rows.data());
        for (int c = 0; c < 128; ++c) {
            const int r = m.perm.empty() ? ob * 128 + c : m.perm[(size_t) (ob * 128 + c)];
            std::memcpy(ref.data() + (size_t) r * m.n_in, rows.data() + (size_t) c * m.n_in,
                        (size_t) m.n_in * sizeof(float));
        }
    }
    compare(what, got, ref, 1e-2f);
}

// a card's rows of a matrix (ranges of the engine's rows): the part's reference product = those rows of the whole's
void check_rows_part(const char * what, std::mt19937 & rng, const mat & m, const std::vector<int64_t> & ranges, bool want) {
    nc::exl3_part part;
    const bool ok = nc::exl3_rows_part(m.blob.data(), m.type, m.n_in, m.n_out, m.perm.empty() ? nullptr : m.perm.data(),
                                       ranges.data(), (int) ranges.size() / 2, part);
    if (ok != want) {
        std::printf("%-58s %s   FAILED\n", what, ok ? "cut, but not whole blocks" : "refused");
        ++g_fail;
        return;
    }
    if (!ok) {
        std::printf("%-58s refused, as it must be\n", what);
        return;
    }
    std::vector<float> x((size_t) m.n_in);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    for (float & f : x) { f = nd(rng); }
    const std::vector<float> full = reference(m, x.data(), m.n_in, 1, false);
    mat pm;
    pm.type = part.type;
    pm.n_in = (int) part.n_in;
    pm.n_out = (int) part.n_out;
    pm.blob = part.blob;
    pm.perm = part.row_perm;
    const std::vector<float> got = reference(pm, x.data(), m.n_in, 1, false);
    std::vector<float> want_rows;
    for (size_t i = 0; i < ranges.size(); i += 2) {
        want_rows.insert(want_rows.end(), full.begin() + ranges[i], full.begin() + ranges[i] + ranges[i + 1]);
    }
    const bool same = got.size() == want_rows.size() &&
                      std::memcmp(got.data(), want_rows.data(), got.size() * sizeof(float)) == 0;
    std::printf("%-58s %zu rows%s%s\n", what, got.size(), part.row_perm.empty() ? "" : ", permuted",
                same ? "" : ": not the matrix's rows   FAILED");
    if (!same) { ++g_fail; }
}

void check_cols_part(const char * what, std::mt19937 & rng, const mat & m) {
    std::vector<float> x((size_t) m.n_in);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    for (float & f : x) { f = nd(rng); }
    const std::vector<float> full = reference(m, x.data(), m.n_in, 1, false);
    std::vector<float> sum((size_t) m.n_out, 0.0f);
    for (int64_t c0 = 0; c0 < m.n_in; c0 += 128) {
        nc::exl3_part part;
        if (!nc::exl3_cols_part(m.blob.data(), m.type, m.n_in, m.n_out, c0, 128, part)) {
            std::printf("%-58s refused   FAILED\n", what);
            ++g_fail;
            return;
        }
        mat pm;
        pm.type = part.type;
        pm.n_in = 128;
        pm.n_out = m.n_out;
        pm.blob = part.blob;
        pm.perm = m.perm;
        const std::vector<float> y = reference(pm, x.data() + c0, 128, 1, false);
        for (size_t i = 0; i < sum.size(); ++i) { sum[i] += y[i]; }
    }
    compare(what, sum, full, 1e-5f);
    nc::exl3_part bad;
    if (nc::exl3_cols_part(m.blob.data(), m.type, m.n_in, m.n_out, 64, 128, bad)) {
        std::printf("%-58s cut off a block boundary   FAILED\n", what);
        ++g_fail;
    }
}

}  // namespace

int main() {
    std::mt19937 rng(20261219u);
    const mat a5 = make_mat(rng, 5, 256, 256, false);
    const mat p5 = make_mat(rng, 5, 256, 384, true);
    const mat s6 = make_mat(rng, 6, 384, 128, false);
    const mat q6 = make_mat(rng, 6, 256, 128, true);
    const mat k4 = make_mat(rng, 4, 256, 128, false);
    const mat k8 = make_mat(rng, 8, 128, 128, false);

    if (!nc::exl3_gpu_dense_supported(a5.type, a5.n_in, a5.n_out) ||
        nc::exl3_gpu_dense_supported(nc_exl3_type(6, 256, 256), 256, 256) ||   // (K = 3: not a dense K here)
        nc::exl3_gpu_dense_supported(a5.type, 256, 200)) {                          // (not whole 128-blocks)
        std::printf("exl3_gpu_dense_supported: wrong answer   FAILED\n");
        ++g_fail;
    }

    run_dense("one row", rng, {{&a5, false}}, 1, 0);
    run_dense("three rows, permuted", rng, {{&p5, false}}, 3, 0);
    run_dense("eight rows, split in 3, relu2", rng, {{&s6, true}}, 8, 3);
    run_dense("one row, K 4 (the shuffle decode)", rng, {{&k4, false}}, 1, 0);
    run_dense("five rows, K 8", rng, {{&k8, true}}, 5, 0);
    // a mixer's group: three matrices of one input and a second K, one of them split, permuted and activated
    run_dense("two rows, four jobs, two K", rng, {{&a5, false}, {&p5, true}, {&q6, false}, {&k4, true}}, 2, 2);

    // a row among others = the row alone
    {
        const int T = 8, xs = a5.n_in + 3;
        std::vector<float> x((size_t) T * xs);
        std::normal_distribution<float> nd(0.0f, 1.0f);
        for (float & f : x) { f = nd(rng); }
        const auto all = run_dense("eight rows", rng, {{&a5, false}, {&p5, false}}, T, 0, &x);
        for (int t : {0, 5, 7}) {
            std::vector<float> x1(x.begin() + (size_t) t * xs, x.begin() + (size_t) (t + 1) * xs);
            const auto one = run_dense("  its row alone", rng, {{&a5, false}, {&p5, false}}, 1, 0, &x1);
            for (size_t j = 0; j < 2; ++j) {
                const int n_out = j == 0 ? a5.n_out : p5.n_out;
                if (std::memcmp(one[j].data(), all[j].data() + (size_t) t * n_out, (size_t) n_out * sizeof(float))) {
                    std::printf("row %d of 8, job %zu: not the bits of the row alone   FAILED\n", t, j);
                    ++g_fail;
                }
            }
        }
    }

    // a prompt batch through the decode kernels (8 rows a launch): permuted, split, activated, a last launch of 3
    run_chunks("19 rows, 8 a launch", rng, a5, false, 19, 0);
    run_chunks("19 rows, 8 a launch, split in 2", rng, p5, true, 19, 6);
    run_chunks("40 rows, 8 a launch, split in 2", rng, q6, false, 40, 2);
    run_chunks("11 rows, 8 a launch, split in 3", rng, s6, true, 11, 3);

    run_rows("the matrix as BF16 rows [K=5 256->256]", a5);
    run_rows("the matrix as BF16 rows [K=5 256->384 perm]", p5);
    run_rows("the matrix as BF16 rows [K=6 384->128]", s6);
    {
        mat q5 = p5;
        q5.perm.clear();
        run_rows("the matrix as BF16 rows, strips of 2 blocks [K=5 256->384]", q5, 2);
        run_rows("the matrix as BF16 rows, strips of 1 block [K=5 256->384]", q5, 1);
    }

    // the parts a tensor-parallel card takes
    {
        // a GDP mixer's attn_v in the release's order - [head][r][64] - against the engine's [r][head][64]: 4 heads,
        // 3 r, two cards of 2 heads each
        mat v = make_mat(rng, 5, 256, 768, false);
        v.perm.resize(768);
        for (int h = 0; h < 4; ++h) {
            for (int r = 0; r < 3; ++r) {
                for (int i = 0; i < 64; ++i) { v.perm[(size_t) ((h * 3 + r) * 64 + i)] = (r * 4 + h) * 64 + i; }
            }
        }
        check_rows_part("rows part: attn_v, heads 0-1", rng, v, {0, 128, 256, 128, 512, 128}, true);
        check_rows_part("rows part: attn_v, heads 2-3", rng, v, {128, 128, 384, 128, 640, 128}, true);
        check_rows_part("rows part: attn_v, heads 1-2", rng, v, {64, 128, 320, 128, 576, 128}, false);
        check_rows_part("rows part: plain, second half", rng, p5, {0, 128}, false);   // (p5's rows are shuffled)
        check_rows_part("rows part: plain, blocks 1-2", rng, a5, {128, 128}, true);
        check_rows_part("rows part: off a block", rng, a5, {64, 128}, false);
        check_cols_part("cols part: the inputs' blocks add up", rng, s6);
        check_cols_part("cols part: with a row permutation", rng, p5);
    }

    std::printf(g_fail ? "FAIL (%d)\n" : "PASS\n", g_fail);
    return g_fail ? 1 : 0;
}
