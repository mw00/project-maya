// src/metal/metal_q4_test.cpp - the Qwen4 Metal engine against llama.cpp's own numbers.
//
//   metal_q4_test MODEL.gguf ORACLE_DIR [--tol REL] [--greedy N]
//   metal_q4_test MODEL.gguf ORACLE_DIR --against OTHER.gguf [--against-cpu 1] [--tol REL] [--decode-tol REL]
//                 [--greedy N]
//   metal_q4_test q4tiny-full.gguf VISION_DIR --e2e 1 [--mmproj FILE] [--tol REL] [--tower-tol REL] [--ubatch N]
//
// MODEL.gguf is one of the tiny qwen4exp files tools/qwen4/make_tiny_gguf.py writes (random weights, the real
// tensor names and keys) and ORACLE_DIR its directory under tests/qwen4moe/oracle/: dumps written by libllama at
// llama.cpp c1ba741d on the CPU (tests/qwen4moe/oracle/README.md gives the format, "Q4O1", and the runs).  Both
// are test inputs only; nothing of them is compiled in.  Gates, each against the dump of the same run:
//   batch     the 40-token prompt in one slice, the logits of every dumped position
//   chunked   the prompt in slices of 5 (the state carries across forwards)
//   decode    16 tokens, then one token a forward
//   long      64 tokens in one slice (only the files whose QSA drops pools have this dump)
//   greedy    N tokens decoded greedily one a forward; the same sequence in one slice must give the same argmax at
//             every position, and on the GPU a second engine on ggml-cpu must write the same tokens
// With --against, ORACLE_DIR gives the prompt only and no dump is compared: a second engine loads OTHER.gguf (on
// ggml-cpu with --against-cpu 1) and the two are compared on the logits of all 40 positions (one slice, then one
// token a forward, gated by --decode-tol when given), on the routers' expert choices and on the greedy chain.
// MAYA_Q4_ROWS=1 prints every position.
// The use: a quantized file against a copy with the same weights dequantized to F32 (llama-quantize
// --allow-requantize ... F32), which measures the quantized kernels apart from the reference's own rounding.
// With --e2e, VISION_DIR is tests/qwen4moe/vision: e2e.q4o is libmtmd's and libllama's run (c1ba741d, CPU) of a
// prompt with a picture on q4tiny-full (text, the 72 rows of the nonsquare picture at M-RoPE positions, text, then
// 8 greedy tokens; tests/qwen4moe/vision/README.md).  Gates, each the logits against that run:
//   e2e before      the 11 tokens before the picture, the last row
//   e2e after       libmtmd's rows (forward_rows), then the 14 tokens after the picture, every row
//   e2e generated   the 8 tokens one a forward
//   e2e restore     the same after a restore point in the middle of the picture (the rotary position the text
//                   continues at is part of the point), against the run above
//   e2e tower       with --mmproj: the rows from the CPU tower (src/qwen4moe/q4_vision.cpp) on nonsquare.rgb, the
//                   logits after the picture against --tower-tol (default 1e-3: the tower's GELU table can step one
//                   F16 ulp from libmtmd's, tests/qwen4moe/vision/README.md), argmax gated where libmtmd's top-1
//                   margin is above 1e-3
// --ubatch N cuts the rows and the text into slices of N (pools then complete inside and across slices).
//
//   metal_q4_test MODEL.gguf - --qsa-picks 1
// The QSA pick read-back (Q4Options::keep_qsa_picks, the MAYA_Q4_QSA_PICKS debug log): 11 text tokens, a picture of
// 4 x 6 made-up rows, 18 text tokens in slices of 8, then 12 tokens one a forward, once with the switch off and once
// on.  Gates: the logits with it on are the same bits as with it off; every token's visible picks in every QSA layer
// are distinct pools it can see, min(pools, n_top) of them; its row pools are the pools holding one of the picture's
// cells; its row picks are no more than either; with every pool kept (n_top >= pools, q4tiny-full) the row picks
// are the row pools; the log has one line a token with the same figures.
// MAYA_Q4_CPU=1 runs the engine on ggml-cpu (the reference backend).  The numbers printed: relative L2 and largest
// absolute difference of the logits, argmax agreement, the nodes of a one-token graph and the ops that did not run on
// the GPU.
#include "q4_metal.hpp"

#include "q4_mmproj.h"   // src/qwen4moe: the projector file and the CPU vision tower (the e2e tower gate)
#include "q4_vision.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <map>
#include <string>
#include <vector>

#include <unistd.h>

namespace {

struct Record {
    uint32_t dtype = 0;   // 0 f32, 1 i32, 2 i64
    std::vector<uint64_t> dims;
    std::vector<uint8_t> data;
    size_t count() const {
        size_t n = 1;
        for (uint64_t d : dims) n *= (size_t) d;
        return n;
    }
    std::vector<float> f32() const {
        std::vector<float> v(count());
        if (dtype == 0) std::memcpy(v.data(), data.data(), v.size() * 4);
        return v;
    }
    std::vector<int32_t> i32() const {
        std::vector<int32_t> v(count());
        if (dtype == 1) std::memcpy(v.data(), data.data(), v.size() * 4);
        else if (dtype == 2)
            for (size_t i = 0; i < v.size(); ++i) {
                int64_t x;
                std::memcpy(&x, data.data() + i * 8, 8);
                v[i] = (int32_t) x;
            }
        return v;
    }
};

// a Q4O1 file: "Q4O1", u32 records, then per record u32 name length, the name, u32 dtype, u32 ndim, u64 dims, data
bool read_q4o(const std::string& path, std::map<std::string, Record>& out) {
    FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) return false;
    char magic[4];
    uint32_t n = 0;
    bool ok = std::fread(magic, 1, 4, f) == 4 && std::memcmp(magic, "Q4O1", 4) == 0 && std::fread(&n, 4, 1, f) == 1;
    for (uint32_t i = 0; ok && i < n; ++i) {
        uint32_t len = 0, ndim = 0;
        Record r;
        ok = std::fread(&len, 4, 1, f) == 1 && len < 4096;
        std::string name(len, '\0');
        ok = ok && std::fread(name.data(), 1, len, f) == len && std::fread(&r.dtype, 4, 1, f) == 1 &&
             std::fread(&ndim, 4, 1, f) == 1 && ndim <= 8 && r.dtype <= 2;
        r.dims.resize(ndim);
        ok = ok && (ndim == 0 || std::fread(r.dims.data(), 8, ndim, f) == ndim);
        if (!ok) break;
        r.data.resize(r.count() * (r.dtype == 2 ? 8 : 4));
        ok = std::fread(r.data.data(), 1, r.data.size(), f) == r.data.size();
        out[name] = std::move(r);
    }
    std::fclose(f);
    return ok;
}

struct Diff {
    double rel = 0, max_abs = 0;
    int rows = 0, argmax_same = 0;
};

int32_t argmax(const float* l, size_t V) {
    size_t best = 0;
    for (size_t v = 1; v < V; ++v)
        if (l[v] > l[best]) best = v;
    return (int32_t) best;
}

// rows of a [n, V] against rows of b [m, V]: a's row ia[i] with b's row ib[i]
Diff compare(const std::vector<float>& a, const std::vector<int>& ia, const std::vector<float>& b,
             const std::vector<int>& ib, size_t V) {
    Diff d;
    double num = 0, den = 0;
    for (size_t r = 0; r < ia.size(); ++r) {
        const float* x = a.data() + (size_t) ia[r] * V;
        const float* y = b.data() + (size_t) ib[r] * V;
        for (size_t v = 0; v < V; ++v) {
            const double e = (double) x[v] - y[v];
            num += e * e;
            den += (double) y[v] * y[v];
            d.max_abs = std::max(d.max_abs, std::fabs(e));
        }
        ++d.rows;
        d.argmax_same += argmax(x, V) == argmax(y, V);
    }
    d.rel = std::sqrt(num) / std::sqrt(den);
    return d;
}

std::vector<int> iota(int n) {
    std::vector<int> v((size_t) n);
    for (int i = 0; i < n; ++i) v[(size_t) i] = i;
    return v;
}

// --e2e: a prompt with a picture against libmtmd's run (see the top of this file)
int run_e2e(const std::string& gguf, const std::string& dir, int argc, char** argv) {
    double tol = 1e-3, tower_tol = 1e-3;
    std::string mmproj;
    int ubatch = 0;
    for (int i = 3; i + 1 < argc; i += 2) {
        if (!std::strcmp(argv[i], "--tol")) tol = std::atof(argv[i + 1]);
        else if (!std::strcmp(argv[i], "--tower-tol")) tower_tol = std::atof(argv[i + 1]);
        else if (!std::strcmp(argv[i], "--mmproj")) mmproj = argv[i + 1];
        else if (!std::strcmp(argv[i], "--ubatch")) ubatch = std::atoi(argv[i + 1]);
    }
    std::map<std::string, Record> g;
    const char* need[] = {"tokens0", "pos0", "logits0_last", "image_pos", "image_embd", "image_n_pos", "image_pos0",
                          "tokens2", "pos2", "logits2", "gen_tokens", "gen_logits"};
    bool have = read_q4o(dir + "/e2e.q4o", g);
    for (const char* k : need) have = have && g.count(k);
    if (!have) {
        std::fprintf(stderr, "metal_q4_test: cannot read %s/e2e.q4o\n", dir.c_str());
        return 2;
    }
    const std::vector<int32_t> tok0 = g["tokens0"].i32(), tok2 = g["tokens2"].i32(), gen = g["gen_tokens"].i32();
    const std::vector<int32_t> pos0 = g["pos0"].i32(), pos2 = g["pos2"].i32(), ipos = g["image_pos"].i32();
    const std::vector<float> embd = g["image_embd"].f32();
    const int64_t n_rows = (int64_t) g["image_embd"].dims[0];
    const int32_t p0 = g["image_pos0"].i32()[0], n_pos = g["image_n_pos"].i32()[0];
    // the positions are section-major (t..., y..., x..., z...); forward_rows takes (t, y, x, z) a row
    std::vector<int32_t> pos4((size_t) (4 * n_rows));
    for (int64_t i = 0; i < n_rows; ++i)
        for (int s = 0; s < 4; ++s) pos4[(size_t) (4 * i + s)] = ipos[(size_t) (s * n_rows + i)];

    maya::metal::Q4Options o;
    if (const char* v = std::getenv("MAYA_Q4_CPU"); v && *v && *v != '0') o.use_gpu = false;
    if (ubatch > 0) o.n_ubatch = ubatch;
    maya::metal::Q4Metal model;
    model.set_options(o);
    std::string err;
    if (!model.load(gguf, 256, err)) {
        std::fprintf(stderr, "metal_q4_test: %s\n", err.c_str());
        return 1;
    }
    std::fprintf(stderr, "metal_q4_test: %s\n", model.describe().c_str());
    const size_t V = (size_t) model.geometry().n_vocab;
    const int64_t E = model.geometry().n_embd;
    if (g["logits0_last"].count() != V || (int64_t) g["image_embd"].dims[1] != E) {
        std::fprintf(stderr, "metal_q4_test: e2e.q4o is not of this model (vocabulary %zu, width %lld)\n", V,
                     (long long) E);
        return 2;
    }
    int fails = 0;
    auto fail = [&](const char* what) {
        std::fprintf(stderr, "metal_q4_test: %s: %s\n", what, err.c_str());
        return 1;
    };
    auto report = [&](const char* name, const Diff& d, double limit) {
        const bool ok = d.rel < limit && d.argmax_same == d.rows;
        std::printf("%-26s %s  rel L2 %.3e  max |diff| %.3e  argmax %d/%d\n", name, ok ? "OK" : "MISMATCH", d.rel,
                    d.max_abs, d.argmax_same, d.rows);
        if (!ok) ++fails;
    };
    auto check = [&](bool ok, const char* what) {
        if (!ok) {
            std::printf("%-26s MISMATCH\n", what);
            ++fails;
        }
    };
    const std::vector<float> want0 = g["logits0_last"].f32(), want2 = g["logits2"].f32(), wantg = g["gen_logits"].f32();

    // text, rows, text, then the generated tokens; the logits after the picture (tok2 rows, then the gen rows)
    auto after = [&](const float* rows, const int32_t* p4, bool restore_mid, std::vector<float>& before,
                     std::vector<float>& out) {
        model.reset();
        std::vector<float> lg;
        if (!model.forward(tok0, lg, err)) return false;
        before = lg;
        const int64_t half = n_rows / 2 + 1;   // (an odd cut: the restore lands inside a pool)
        if (restore_mid) {
            maya::metal::Q4Snapshot snap;
            if (!model.forward_rows(rows, half, p4, nullptr, p0 + n_pos, lg, err)) return false;
            model.snapshot_save(snap);
            // move on past the point with other inputs, then come back to it
            if (!model.forward_rows(rows + half * E, n_rows - half, p4 + 4 * half, nullptr, p0 + n_pos, lg, err) ||
                !model.forward(tok2, lg, err))
                return false;
            if (!model.snapshot_restore(snap)) {
                err = "snapshot_restore refused the point";
                return false;
            }
            if (!model.forward_rows(rows + half * E, n_rows - half, p4 + 4 * half, nullptr, p0 + n_pos, lg, err))
                return false;
        } else if (!model.forward_rows(rows, n_rows, p4, nullptr, p0 + n_pos, lg, err)) {
            return false;
        }
        if (model.next_position() != pos2[0]) {
            err = "the text after the picture continues at " + std::to_string(model.next_position()) + ", mtmd's at " +
                  std::to_string(pos2[0]);
            return false;
        }
        if (!model.forward_all(tok2, out, err)) return false;
        for (const int32_t t : gen) {
            if (!model.forward({t}, lg, err)) return false;
            out.insert(out.end(), lg.begin(), lg.end());
        }
        return true;
    };

    std::vector<float> before, got;
    if (!after(embd.data(), pos4.data(), false, before, got)) return fail("e2e");
    check(pos0.size() == tok0.size() && pos0.back() == (int32_t) tok0.size() - 1 && p0 == (int32_t) tok0.size(),
          "e2e positions before");
    report("e2e before the picture", compare(before, {0}, want0, {0}, V), tol);
    const int n2 = (int) tok2.size(), ng = (int) gen.size();
    std::vector<int> r2 = iota(n2), rg((size_t) ng);
    for (int i = 0; i < ng; ++i) rg[(size_t) i] = n2 + i;
    report("e2e after (libmtmd rows)", compare(got, r2, want2, iota(n2), V), tol);
    report("e2e generated", compare(got, rg, wantg, iota(ng), V), tol);

    std::vector<float> got_r, before_r;
    if (!after(embd.data(), pos4.data(), true, before_r, got_r)) return fail("e2e restore");
    report("e2e restore mid-picture", compare(got_r, iota(n2 + ng), got, iota(n2 + ng), V), tol);

    if (!mmproj.empty()) {
        // the tower's own rows from the picture's bytes (nonsquare.rgb, the grid's size times the tower's factor)
        try {
            q4::mmproj_options mo;
            mo.n_embd_text = (uint32_t) E;
            std::unique_ptr<q4::mmproj> mp = q4::mmproj::load(mmproj, mo);
            q4::vision_tower tw(*mp);
            int32_t nx = 0, ny = 0;
            for (int64_t i = 0; i < n_rows; ++i) {
                ny = std::max(ny, pos4[(size_t) (4 * i + 1)] - p0 + 1);
                nx = std::max(nx, pos4[(size_t) (4 * i + 2)] - p0 + 1);
            }
            q4::rgb_image pic;
            pic.width = nx * tw.factor();
            pic.height = ny * tw.factor();
            FILE* f = std::fopen((dir + "/nonsquare.rgb").c_str(), "rb");
            pic.rgb.resize((size_t) pic.width * pic.height * 3);
            const bool read_ok = f && std::fread(pic.rgb.data(), 1, pic.rgb.size(), f) == pic.rgb.size();
            if (f) std::fclose(f);
            if (!read_ok) {
                std::fprintf(stderr, "metal_q4_test: cannot read %s/nonsquare.rgb (%d x %d)\n", dir.c_str(),
                             pic.width, pic.height);
                return 2;
            }
            const q4::vision_output out = tw.encode(pic, p0);
            check(out.n_rows() == n_rows && out.n_embd == E && out.pos == pos4 && out.p0 + out.n_pos == pos2[0],
                  "e2e tower grid and positions");
            std::vector<float> got_t;
            if (out.n_rows() == n_rows && !after(out.embd.data(), out.pos.data(), false, before, got_t))
                return fail("e2e tower");
            if (!got_t.empty()) {
                // argmax only where libmtmd's top-1 / top-2 margin is above 1e-3 (the vision README's top1_margin)
                std::vector<float> want(want2);
                want.insert(want.end(), wantg.begin(), wantg.end());
                std::vector<int> rows;
                for (int r = 0; r < n2 + ng; ++r) {
                    std::vector<float> row(want.begin() + (long) r * (long) V, want.begin() + (long) (r + 1) * (long) V);
                    std::partial_sort(row.begin(), row.begin() + 2, row.end(), std::greater<float>());
                    if (row[0] - row[1] > 1e-3f) rows.push_back(r);
                }
                Diff d = compare(got_t, iota(n2 + ng), want, iota(n2 + ng), V);
                const Diff da = compare(got_t, rows, want, rows, V);
                d.rows = da.rows;
                d.argmax_same = da.argmax_same;
                report("e2e tower rows", d, tower_tol);
            }
        } catch (const std::exception& x) {
            std::fprintf(stderr, "metal_q4_test: the vision tower: %s\n", x.what());
            return 1;
        }
    }
    std::printf("%s (%d gate%s failed)\n", fails ? "FAILED" : "PASSED", fails, fails == 1 ? "" : "s");
    return fails ? 1 : 0;
}

// --qsa-picks: the debug read-back of the QSA pool picks (see the top of this file)
int run_qsa_picks(const std::string& gguf) {
    maya::metal::Q4Options o;
    if (const char* v = std::getenv("MAYA_Q4_CPU"); v && *v && *v != '0') o.use_gpu = false;
    o.n_ubatch = 8;
    const char* tmp = std::getenv("TMPDIR");
    const std::string log = std::string(tmp && *tmp ? tmp : "/tmp") + "/metal_q4_qsa_picks_" +
                            std::to_string((long long) getpid()) + ".tsv";
    std::remove(log.c_str());
    maya::metal::Q4Metal off, on;
    off.set_options(o);
    o.qsa_log = log;   // (implies keep_qsa_picks)
    on.set_options(o);
    std::string err;
    if (!off.load(gguf, 256, err) || !on.load(gguf, 256, err)) {
        std::fprintf(stderr, "metal_q4_test: %s\n", err.c_str());
        return 1;
    }
    const maya::metal::Q4Geometry& g = on.geometry();
    const int64_t E = g.n_embd, kp = g.idx_kpool;
    std::vector<int> qsa;
    for (int il = 0; il < g.n_layer; ++il)
        if (!g.recurrent[(size_t) il]) qsa.push_back(il);
    const size_t A = qsa.size();
    std::fprintf(stderr, "metal_q4_test: %s; QSA layers %zu, pool %lld, top_k %d\n", on.describe().c_str(), A,
                 (long long) kp, g.idx_top_k);

    const int n0 = 11, nx = 6, ny = 4, R = nx * ny, n2 = 18, ng = 12;
    std::vector<int32_t> tok0, tok2, gen;
    for (int i = 0; i < n0; ++i) tok0.push_back((int32_t) ((17 + 31 * i) % g.n_vocab));
    for (int i = 0; i < n2; ++i) tok2.push_back((int32_t) ((5 + 13 * i) % g.n_vocab));
    for (int i = 0; i < ng; ++i) gen.push_back((int32_t) ((101 + 7 * i) % g.n_vocab));
    std::vector<float> rows((size_t) (R * E));
    for (size_t i = 0; i < rows.size(); ++i) rows[i] = 0.05f * std::sin(0.37f * (float) i + 1.0f);
    std::vector<int32_t> pos4((size_t) (4 * R));
    for (int i = 0; i < R; ++i) {   // mtmd's grid at p0 = n0
        pos4[(size_t) (4 * i)] = n0;
        pos4[(size_t) (4 * i + 1)] = n0 + i / nx;
        pos4[(size_t) (4 * i + 2)] = n0 + i % nx;
        pos4[(size_t) (4 * i + 3)] = 0;
    }
    const int64_t next_t = n0 + std::max(nx, ny);

    int fails = 0, n_tokens = 0, n_full = 0, n_row_tokens = 0;
    auto check = [&](bool ok, const std::string& what) {
        if (!ok && fails < 20) std::printf("%-40s MISMATCH\n", what.c_str());
        if (!ok) ++fails;
    };
    std::vector<std::vector<int>> want_log;   // the lines the log must hold, as figures
    // every forward runs on both engines; the picks of the one with the switch are checked after it
    auto step = [&](const std::function<bool(maya::metal::Q4Metal&, std::vector<float>&)>& f, int T) {
        const int64_t c0 = on.position();
        std::vector<float> a, b;
        if (!f(off, a) || !f(on, b)) return false;
        check(a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0,
              "logits with the switch on, cell " + std::to_string(c0));
        const maya::metal::Q4Stats& st = on.stats();
        const int nt = st.last_qsa_top;
        const bool rows_slice = on.tokens().size() >= (size_t) (c0 + T) && c0 >= n0 && c0 < n0 + R;
        check(st.last_qsa_picks.size() == A * (size_t) T * (size_t) nt && st.last_qsa_row_pools.size() == (size_t) T &&
                  st.last_qsa_row_picks.size() == (size_t) T * A,
              "pick read-back sizes, cell " + std::to_string(c0));
        if (st.last_qsa_row_picks.size() != (size_t) T * A) return true;
        for (int t = 0; t < T; ++t) {
            const int64_t p = c0 + t, nv = (p + 1) / kp;
            int want_rp = 0;   // the pools q < nv holding one of the cells n0 .. n0+R-1
            for (int64_t q = 0; q < nv; ++q) want_rp += (q * kp < n0 + R && (q + 1) * kp > n0) ? 1 : 0;
            check(st.last_qsa_row_pools[(size_t) t] == want_rp, "row pools, cell " + std::to_string(p));
            const int64_t vis = std::min<int64_t>(nv, nt);
            std::vector<int> line = {(int) p, rows_slice ? 1 : 0, (int) nv, want_rp, (int) vis};
            for (size_t l = 0; l < A; ++l) {
                const int32_t* pk = st.last_qsa_picks.data() + (l * (size_t) T + (size_t) t) * (size_t) nt;
                std::vector<int32_t> seen;
                int row_picks = 0;
                for (int j = 0; j < nt; ++j)
                    if (pk[j] >= 0) {
                        seen.push_back(pk[j]);
                        row_picks += (pk[j] * kp < n0 + R && (pk[j] + 1) * kp > n0) ? 1 : 0;
                    }
                std::sort(seen.begin(), seen.end());
                const bool distinct = std::adjacent_find(seen.begin(), seen.end()) == seen.end();
                check(distinct && (int64_t) seen.size() == vis && (seen.empty() || seen.back() < nv),
                      "visible picks, cell " + std::to_string(p) + " L" + std::to_string(qsa[l]));
                const int got = st.last_qsa_row_picks[(size_t) t * A + l];
                check(got == row_picks && got <= want_rp && got <= vis,
                      "row picks, cell " + std::to_string(p) + " L" + std::to_string(qsa[l]));
                if (nt >= nv) check(got == want_rp, "every pool kept: row picks, cell " + std::to_string(p));
                line.push_back(got);
            }
            if (nt >= nv && nv > 0) ++n_full;
            if (want_rp > 0) ++n_row_tokens;
            want_log.push_back(line);
            ++n_tokens;
        }
        return true;
    };
    auto fwd = [&](const std::vector<int32_t>& ids) {
        return step([&](maya::metal::Q4Metal& m, std::vector<float>& l) { return m.forward(ids, l, err); },
                    (int) ids.size());
    };
    bool ok = true;
    for (int at = 0; ok && at < n0; at += 8)   // the engine slices by 8 itself; one slice per forward here
        ok = fwd(std::vector<int32_t>(tok0.begin() + at, tok0.begin() + std::min(n0, at + 8)));
    for (int at = 0; ok && at < R; at += 8) {
        const int n = std::min(R - at, 8);
        ok = step([&](maya::metal::Q4Metal& m, std::vector<float>& l) {
            return m.forward_rows(rows.data() + (size_t) at * E, n, pos4.data() + 4 * at, nullptr, next_t, l, err);
        }, n);
    }
    for (int at = 0; ok && at < n2; at += 8)
        ok = fwd(std::vector<int32_t>(tok2.begin() + at, tok2.begin() + std::min(n2, at + 8)));
    for (int i = 0; ok && i < ng; ++i) ok = fwd({gen[(size_t) i]});
    if (!ok) {
        std::fprintf(stderr, "metal_q4_test: %s\n", err.c_str());
        return 1;
    }
    // the log: a "# " line and the header, then one line a token
    FILE* f = std::fopen(log.c_str(), "r");
    std::vector<std::vector<int>> got_log;
    int header = 0;
    char buf[1024];
    while (f && std::fgets(buf, sizeof buf, f)) {
        if (buf[0] == '#' || !std::strncmp(buf, "cell\t", 5)) {
            ++header;
            continue;
        }
        std::vector<int> line;
        char* s2 = buf;
        for (int col = 0; *s2 && *s2 != '\n'; ++col) {
            char* end = std::strchr(s2, '\t');
            const std::string field(s2, end ? (size_t) (end - s2) : std::strcspn(s2, "\n"));
            if (col == 1) line.push_back(field == "row" ? 1 : 0);
            else if (col != 2) line.push_back(std::atoi(field.c_str()));
            if (!end) break;
            s2 = end + 1;
        }
        got_log.push_back(line);
    }
    if (f) std::fclose(f);
    std::remove(log.c_str());
    check(header == 2 && got_log == want_log, "the log's lines");
    std::printf("qsa picks: %d tokens, %d seeing pools that hold the picture, %d with every pool kept, n_top %d\n",
                n_tokens, n_row_tokens, n_full, on.stats().last_qsa_top);
    check(n_row_tokens > 0, "some token sees the picture's pools");
    std::printf("%s (%d gate%s failed)\n", fails ? "FAILED" : "PASSED", fails, fails == 1 ? "" : "s");
    return fails ? 1 : 0;
}

}  // namespace

int main(int argc, char** argv) {
    for (int i = 3; i + 1 < argc; i += 2) {
        if (!std::strcmp(argv[i], "--e2e") && std::atoi(argv[i + 1]) != 0) return run_e2e(argv[1], argv[2], argc, argv);
        if (!std::strcmp(argv[i], "--qsa-picks") && std::atoi(argv[i + 1]) != 0) return run_qsa_picks(argv[1]);
    }
    if (argc < 3) {
        std::fprintf(stderr, "usage: metal_q4_test MODEL.gguf ORACLE_DIR [--tol REL] [--greedy N] "
                             "[--against OTHER.gguf [--against-cpu 1] [--decode-tol REL]]\n");
        return 2;
    }
    const std::string gguf = argv[1], dir = argv[2];
    double tol = 1e-3, decode_tol = -1;
    int n_greedy = 16;
    std::string against;
    bool against_cpu = false;
    for (int i = 3; i + 1 < argc; i += 2) {
        if (!std::strcmp(argv[i], "--tol")) tol = std::atof(argv[i + 1]);
        else if (!std::strcmp(argv[i], "--greedy")) n_greedy = std::atoi(argv[i + 1]);
        else if (!std::strcmp(argv[i], "--against")) against = argv[i + 1];
        else if (!std::strcmp(argv[i], "--against-cpu")) against_cpu = std::atoi(argv[i + 1]) != 0;
        else if (!std::strcmp(argv[i], "--decode-tol")) decode_tol = std::atof(argv[i + 1]);
    }
    std::map<std::string, Record> batch;
    if (!read_q4o(dir + "/batch.q4o", batch) || !batch.count("tokens") || !batch.count("logits") ||
        !batch.count("logit_positions")) {
        std::fprintf(stderr, "metal_q4_test: cannot read %s/batch.q4o\n", dir.c_str());
        return 2;
    }
    const std::vector<int32_t> prompt = batch["tokens"].i32();

    maya::metal::Q4Options o;
    if (const char* v = std::getenv("MAYA_Q4_CPU"); v && *v && *v != '0') o.use_gpu = false;
    if (const char* v = std::getenv("MAYA_Q4_KV_F16"); v && *v && *v != '0') o.kv_f16 = true;
    if (const char* v = std::getenv("MAYA_Q4_ATTN_CHUNK"); v && *v) o.attn_chunk = std::atoi(v);
    o.keep_routes = !against.empty();
    maya::metal::Q4Metal model;
    model.set_options(o);
    std::string err;
    const int64_t ctx = 256;
    if (!model.load(gguf, ctx, err)) {
        std::fprintf(stderr, "metal_q4_test: %s\n", err.c_str());
        return 1;
    }
    std::fprintf(stderr, "metal_q4_test: %s\n", model.describe().c_str());
    const size_t V = (size_t) model.geometry().n_vocab;
    int fails = 0;
    auto fail = [&](const char* what) {
        std::fprintf(stderr, "metal_q4_test: %s: %s\n", what, err.c_str());
        return 1;
    };
    auto report = [&](const char* name, const Diff& d, double limit = -1) {
        const bool ok = d.rel < (limit > 0 ? limit : tol) && d.argmax_same == d.rows;
        std::printf("%-26s %s  rel L2 %.3e  max |diff| %.3e  argmax %d/%d\n", name, ok ? "OK" : "MISMATCH", d.rel,
                    d.max_abs, d.argmax_same, d.rows);
        if (!ok) ++fails;
    };

    // a greedy chain of n_greedy tokens after the prompt, one token a forward
    auto chain = [&](maya::metal::Q4Metal& mdl, std::vector<int32_t>& out) {
        mdl.reset();
        std::vector<float> lg;
        if (!mdl.forward(prompt, lg, err)) return false;
        out.clear();
        for (int i = 0; i < n_greedy; ++i) {
            out.push_back(argmax(lg.data(), V));
            if (i + 1 < n_greedy && !mdl.forward({out.back()}, lg, err)) return false;
        }
        return true;
    };

    // gate 1: the prompt in one slice, every dumped position against llama.cpp
    std::vector<float> one_shot;
    if (!model.forward_all(prompt, one_shot, err)) return fail("batch");
    const std::string fallbacks_prompt = model.cpu_fallbacks();
    const int nodes_prompt = model.stats().last_nodes;
    const std::vector<int32_t> routes = model.stats().last_routes;
    if (!against.empty()) {
        // --against: the same prompt through a second file.  The routers' expert sets of both runs are compared per
        // layer and token: a different set is a discrete change of the forward, after which the logits of that
        // position and of the later ones differ by more than rounding.  The gate is therefore on the positions
        // before the first such change (all of them when there is none).
        maya::metal::Q4Options o2 = o;
        if (against_cpu) o2.use_gpu = false;
        maya::metal::Q4Metal other;
        other.set_options(o2);
        if (!other.load(against, ctx, err) || (size_t) other.geometry().n_vocab != V) return fail("against");
        const size_t T = prompt.size(), nu = (size_t) model.geometry().n_expert_used;
        // cells of nu expert ids; by_token: the token is the outer index (one forward a token), else the inner one
        auto route_diff = [&](const std::vector<int32_t>& ra, const std::vector<int32_t>& rb, bool by_token,
                              size_t& differ, size_t& cells) {
            differ = cells = 0;
            size_t first = T;
            if (nu == 0 || ra.size() != rb.size() || ra.size() % (nu * T) != 0) return first;
            cells = ra.size() / nu;
            const size_t L = cells / T;
            for (size_t c = 0; c < cells; ++c) {
                std::vector<int32_t> x(ra.begin() + (long) (c * nu), ra.begin() + (long) ((c + 1) * nu));
                std::vector<int32_t> y(rb.begin() + (long) (c * nu), rb.begin() + (long) ((c + 1) * nu));
                std::sort(x.begin(), x.end());
                std::sort(y.begin(), y.end());
                if (x == y) continue;
                ++differ;
                first = std::min(first, by_token ? c / L : c % T);
            }
            return first;
        };
        const char* rows_env = std::getenv("MAYA_Q4_ROWS");
        const bool all_rows = rows_env && *rows_env && *rows_env != '0';
        auto gate = [&](const char* name, const std::vector<float>& la, const std::vector<float>& lb,
                        const std::vector<int32_t>& ra, const std::vector<int32_t>& rb, bool by_token,
                        double limit) {
            size_t differ = 0, cells = 0;
            const size_t first = route_diff(ra, rb, by_token, differ, cells);
            const Diff d = compare(la, iota((int) T), lb, iota((int) T), V);
            if (all_rows)
                for (int r = 0; r < (int) T; ++r) {
                    const Diff dr = compare(la, {r}, lb, {r}, V);
                    std::printf("  row %2d token %4d  rel L2 %.3e  max |diff| %.3e\n", r, prompt[(size_t) r], dr.rel,
                                dr.max_abs);
                }
            if (differ == 0) {
                report(name, d, limit);
                std::printf("%-26s 0 of %zu (layer, token) expert sets differ\n", "  router choices", cells);
                return;
            }
            std::printf("%-26s --  rel L2 %.3e  max |diff| %.3e  argmax %d/%d (all positions, not gated)\n", name, d.rel,
                        d.max_abs, d.argmax_same, d.rows);
            std::printf("%-26s %zu of %zu (layer, token) expert sets differ, the first at position %zu\n",
                        "  router choices", differ, cells, first);
            if (first == 0) {
                std::printf("%-26s MISMATCH  no position before the first router difference\n", name);
                ++fails;
                return;
            }
            char label[64];
            std::snprintf(label, sizeof label, "  positions 0 to %zu", first - 1);
            report(label, compare(la, iota((int) first), lb, iota((int) first), V), limit);
        };

        // one slice: ggml-metal's mul_mm for the quantized products
        std::vector<float> ref;
        if (!other.forward_all(prompt, ref, err)) return fail("against");
        gate(o2.use_gpu == o.use_gpu ? "batch vs other file" : "batch vs other on ggml-cpu", one_shot, ref, routes,
             other.stats().last_routes, false, tol);

        // one token a forward: the matvec kernels
        {
            std::vector<float> la, lb, rows;
            std::vector<int32_t> ra, rb;
            model.reset();
            other.reset();
            for (size_t at = 0; at < T; ++at) {
                if (!model.forward_all({prompt[at]}, rows, err)) return fail("against, decode");
                la.insert(la.end(), rows.begin(), rows.end());
                ra.insert(ra.end(), model.stats().last_routes.begin(), model.stats().last_routes.end());
                if (!other.forward_all({prompt[at]}, rows, err)) return fail("against, decode");
                lb.insert(lb.end(), rows.begin(), rows.end());
                rb.insert(rb.end(), other.stats().last_routes.begin(), other.stats().last_routes.end());
            }
            gate(o2.use_gpu == o.use_gpu ? "decode vs other file" : "decode vs other on ggml-cpu", la, lb, ra, rb, true,
                 decode_tol > 0 ? decode_tol : tol);
        }

        std::vector<int32_t> a, b;
        if (!chain(model, a) || !chain(other, b)) return fail("greedy");
        int same = 0, first = n_greedy;
        for (int i = 0; i < n_greedy; ++i) {
            same += a[(size_t) i] == b[(size_t) i];
            if (a[(size_t) i] != b[(size_t) i] && first == n_greedy) first = i;
        }
        std::printf("%-26s %s  %d/%d tokens, equal up to token %d\n", "greedy vs other",
                    same == n_greedy ? "OK" : "MISMATCH", same, n_greedy, first);
        if (same != n_greedy) ++fails;
        std::printf("%s\n", fails == 0 ? "PASS" : "FAIL");
        return fails == 0 ? 0 : 1;
    }
    {
        const std::vector<float> ref = batch["logits"].f32();
        const std::vector<int32_t> lp = batch["logit_positions"].i32();
        report("batch vs llama.cpp", compare(one_shot, std::vector<int>(lp.begin(), lp.end()), ref, iota((int) lp.size()), V));
    }

    // gate 2: the prompt in slices of 5 against its dump, and against the one-slice run
    std::map<std::string, Record> rec;
    if (read_q4o(dir + "/chunked.q4o", rec) && rec.count("logits")) {
        model.reset();
        std::vector<float> all, rows;
        for (size_t at = 0; at < prompt.size(); at += 5) {
            const std::vector<int32_t> part(prompt.begin() + (long) at,
                                            prompt.begin() + (long) std::min(prompt.size(), at + 5));
            if (!model.forward_all(part, rows, err)) return fail("chunked");
            all.insert(all.end(), rows.begin(), rows.end());
        }
        const std::vector<int> every = iota((int) prompt.size());
        report("chunked vs llama.cpp", compare(all, every, rec["logits"].f32(), every, V));
        report("chunked vs one slice", compare(all, every, one_shot, every, V));
    }

    // gate 3: 16 tokens, then one token a forward
    rec.clear();
    int nodes_token = 0;
    std::string fallbacks_token;
    if (read_q4o(dir + "/decode.q4o", rec) && rec.count("logits")) {
        model.reset();
        std::vector<float> all, rows;
        if (!model.forward_all(std::vector<int32_t>(prompt.begin(), prompt.begin() + 16), all, err)) return fail("decode");
        for (size_t at = 16; at < prompt.size(); ++at) {
            if (!model.forward_all({prompt[at]}, rows, err)) return fail("decode");
            all.insert(all.end(), rows.begin(), rows.end());
        }
        nodes_token = model.stats().last_nodes;
        fallbacks_token = model.cpu_fallbacks();
        const std::vector<int> every = iota((int) prompt.size());
        report("decode vs llama.cpp", compare(all, every, rec["logits"].f32(), every, V));
        report("decode vs one slice", compare(all, every, one_shot, every, V));
    }

    // gate 4: the 64-token prompt, where QSA keeps fewer cells than a token sees
    rec.clear();
    if (read_q4o(dir + "/long.q4o", rec) && rec.count("logits") && rec.count("tokens")) {
        model.reset();
        const std::vector<int32_t> ids = rec["tokens"].i32();
        std::vector<float> all;
        if (!model.forward_all(ids, all, err)) return fail("long");
        const std::vector<int> every = iota((int) ids.size());
        report("long (QSA drops pools)", compare(all, every, rec["logits"].f32(), every, V));
        // the same, one token a forward from position 40: the decode path over a pruned selection
        model.reset();
        std::vector<float> step, rows;
        if (!model.forward_all(std::vector<int32_t>(ids.begin(), ids.begin() + 40), step, err)) return fail("long");
        for (size_t at = 40; at < ids.size(); ++at) {
            if (!model.forward_all({ids[at]}, rows, err)) return fail("long");
            step.insert(step.end(), rows.begin(), rows.end());
        }
        report("long, decoded from 40", compare(step, every, rec["logits"].f32(), every, V));
    }

    // gate 5: a greedy chain, one token a forward; the whole sequence in one slice gives the same argmax at every
    // position, and (on the GPU) ggml-cpu writes the same tokens
    {
        std::vector<int32_t> a;
        if (!chain(model, a)) return fail("greedy");
        model.reset();
        std::vector<int32_t> seq = prompt;
        seq.insert(seq.end(), a.begin(), a.end() - 1);
        std::vector<float> all;
        if (!model.forward_all(seq, all, err)) return fail("greedy");
        int same = 0;
        for (int i = 0; i < n_greedy; ++i)
            same += argmax(all.data() + (prompt.size() - 1 + (size_t) i) * V, V) == a[(size_t) i];
        std::printf("%-26s %s  %d/%d tokens\n", "greedy vs one slice", same == n_greedy ? "OK" : "MISMATCH", same, n_greedy);
        if (same != n_greedy) ++fails;
        if (o.use_gpu) {
            maya::metal::Q4Options oc = o;
            oc.use_gpu = false;
            maya::metal::Q4Metal ref;
            ref.set_options(oc);
            std::vector<int32_t> b;
            if (!ref.load(gguf, ctx, err) || !chain(ref, b)) return fail("greedy on ggml-cpu");
            same = 0;
            for (int i = 0; i < n_greedy; ++i) same += a[(size_t) i] == b[(size_t) i];
            std::printf("%-26s %s  %d/%d tokens\n", "greedy vs ggml-cpu", same == n_greedy ? "OK" : "MISMATCH", same,
                        n_greedy);
            if (same != n_greedy) ++fails;
        }
        std::printf("greedy tokens:");
        for (int32_t t : a) std::printf(" %d", t);
        std::printf("\n");
    }

    std::printf("graph nodes: %d for the %zu-token prompt, %d for one token\n", nodes_prompt, prompt.size(), nodes_token);
    if (o.use_gpu) {
        std::printf("ops off the GPU, one-token graph: %s", fallbacks_token.empty() ? "none\n" : "\n");
        std::printf("%s", fallbacks_token.c_str());
        if (fallbacks_prompt != fallbacks_token) {
            std::printf("ops off the GPU, prompt graph: %s", fallbacks_prompt.empty() ? "none\n" : "\n");
            std::printf("%s", fallbacks_prompt.c_str());
        }
    }
    std::printf("%s\n", fails == 0 ? "PASS" : "FAIL");
    return fails == 0 ? 0 : 1;
}
