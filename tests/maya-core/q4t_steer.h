// Project Maya - qwen4moe
//
// q4t_steer.h - the GPU backend's refusal-direction checks (q4_dev_ops::steer, q4_dev_backend.cpp set_steer /
// append_options::ablate, MAYA_ABLATE_CAPTURE), written once against q4_dev_ops and q4::backend so that the CPU
// emulation (tests/maya-core/gpu/test_steer_dev.cpp at widths 16, 32, 64), SYCL (tests/maya-core/sycl/
// test_steer_dev_sycl.cpp) and a real card (tests/maya-core/gpu_real/q4_real_steer.cpp, linked against q4_gpu) run the
// same cases:
//   kernel    q4_dev_ops::steer against its CPU twin q4t::steer_twin (q4_canon.h's q4c_dot16, then y -= (s d) dir),
//             bit for bit (class B), over row lengths around the 16-lane segments (1 .. 4096 + 32), 1 to 70 rows,
//             strides, special values; the same row gives the same bits whatever the row count; scale 0 queues
//             nothing (the rows stay as they were); against q4::steer_row (plain order): N(1e-5)
//   e2e       on a tiny model, F32 KV, --repeatable, against make_cpu_backend:
//               - off: before any table, after set_steer with the request not asking, and after clear_steer with
//                 the request asking, the prompt and decode rows are the plain rows bit for bit
//               - on: prompt and decode rows N(tol) of the CPU backend's ablated rows and not the plain rows; a
//                 prompt in steps of 5 = one step (bit for bit where the plain rows are: chunk_exact, the emulation)
//               - graphs: decode off -> on -> off gives each setting's own rows bit for bit (no stale graph), and a
//                 new table (another scale) changes the decode rows (the graphs were dropped)
//               - capture: MAYA_ABLATE_CAPTURE writes 2 * n_layer records of the prompt's last row (T = the
//                 prompt), N(tol) of the CPU backend's records, and the rows stay the plain rows; mode res too
//               - step_batch: one entry ablating and one not = each appended alone (bit for bit)
#pragma once

#include "gpu/q4a_norm.h"
#include "q4_backend.h"
#include "q4_canon.h"
#include "q4_dev.h"
#include "q4_model.h"
#include "q4_steer.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <functional>
#include <iterator>
#include <memory>
#include <string>
#include <vector>

namespace q4t {

struct steer_report {
    int checks = 0, fails = 0;

    void check(bool ok, const char * what, const std::string & detail = std::string()) {
        ++checks;
        if (!ok) {
            ++fails;
            std::fprintf(stderr, "FAIL steer: %s%s%s\n", what, detail.empty() ? "" : ": ", detail.c_str());
        }
    }
};

// The CPU twin of q4k_steer (class B): the canonical dot, then y[i] = y[i] - (scale * d) * dir[i].
inline void steer_twin(float * y, int64_t n, const float * dir, float scale) {
    if (scale == 0.0f) {
        return;
    }
    const float d = q4c_dot16(y, dir, n);
    const float k = scale * d;
    for (int64_t i = 0; i < n; ++i) {
        y[i] = y[i] - k * dir[i];
    }
}

inline uint32_t steer_rng(uint64_t & s) {
    s = s * 6364136223846793005ull + 1442695040888963407ull;
    return (uint32_t) (s >> 33);
}

inline float steer_val(uint64_t & s) {
    return ((float) (steer_rng(s) % 20001u) - 10000.0f) / 2500.0f;  // [-4, 4]
}

inline bool same_bits(const std::vector<float> & a, const std::vector<float> & b) {
    return a.size() == b.size() && (a.empty() || std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0);
}

// ||y - r|| / ||r|| over the whole vector, and the argmax agreement per row of V (where the reference's top-two
// margin is above 1e-3)
struct steer_cmp {
    double rel = 0.0;
    int    bad_argmax = 0;
};

inline steer_cmp steer_compare(const std::vector<float> & y, const std::vector<float> & r, int64_t V) {
    steer_cmp c;
    double    d2 = 0.0, r2 = 0.0;
    for (size_t i = 0; i < y.size() && i < r.size(); ++i) {
        d2 += ((double) y[i] - r[i]) * ((double) y[i] - r[i]);
        r2 += (double) r[i] * r[i];
    }
    c.rel = y.size() != r.size() ? 1e30 : std::sqrt(d2) / std::max(std::sqrt(r2), 1e-30);
    for (size_t r0 = 0; V > 0 && r0 + (size_t) V <= r.size() && r0 + (size_t) V <= y.size(); r0 += (size_t) V) {
        int64_t ay = 0, ar = 0, ar2 = -1;
        for (int64_t i = 1; i < V; ++i) {
            if (y[r0 + i] > y[r0 + ay]) {
                ay = i;
            }
            if (r[r0 + i] > r[r0 + ar]) {
                ar2 = ar;
                ar  = i;
            } else if (ar2 < 0 || r[r0 + i] > r[r0 + ar2]) {
                ar2 = i;
            }
        }
        const double margin = ar2 >= 0 ? (double) r[r0 + ar] - r[r0 + ar2] : 1.0;
        if (ay != ar && margin > 1e-3) {
            ++c.bad_argmax;
        }
    }
    return c;
}

// ---- the kernel through q4_dev_ops ----------------------------------------------------------------------------

inline void steer_kernel(q4_dev_ops & ops, steer_report & rep) {
    const q4_launch L{0, q4_queue_compute};
    struct shape {
        int rows, n, ld;
    };
    const shape shapes[] = {{1, 1, 1},    {1, 15, 15},   {2, 16, 16},  {3, 17, 20},    {5, 33, 33},     {4, 96, 128},
                            {1, 255, 255}, {7, 256, 260}, {9, 512, 512}, {1, 2048, 2048}, {4, 4096, 4096}, {70, 64, 64},
                            {2, 4128, 4128}};
    uint64_t seed = 0x5eed0001;
    double   worst_plain = 0.0;
    for (const shape & sh : shapes) {
        std::vector<float> dir((size_t) sh.n), y((size_t) sh.rows * (size_t) sh.ld);
        double             nrm = 0.0;
        for (float & v : dir) {
            v = steer_val(seed);
            nrm += (double) v * v;
        }
        for (float & v : dir) {
            v = (float) ((double) v / std::sqrt(std::max(nrm, 1e-30)));
        }
        for (float & v : y) {
            v = steer_val(seed);
        }
        // special values in a row of their own (the first), when the row is long enough
        if (sh.n >= 8 && sh.rows > 1) {
            y[0] = 0.0f;
            y[1] = -0.0f;
            y[2] = 1e-40f;   // subnormal
            y[3] = 1e30f;    // large (no overflow: the twins' NaN bits could differ)
            y[4] = -1e-38f;
        }
        const float scale = (sh.n % 3 == 0) ? 1.5f : 1.0f;
        std::vector<float> want = y;
        for (int r = 0; r < sh.rows; ++r) {
            steer_twin(want.data() + (size_t) r * (size_t) sh.ld, sh.n, dir.data(), scale);
        }
        // q4::steer_row's plain order: a tolerance apart (rows without the huge value)
        for (int r = sh.rows > 1 ? 1 : 0; r < sh.rows; ++r) {
            std::vector<float> plain(y.begin() + (size_t) r * sh.ld, y.begin() + (size_t) r * sh.ld + sh.n);
            q4::steer_row(plain.data(), sh.n, dir.data(), scale, false);
            double d2 = 0.0, r2 = 0.0;
            for (int i = 0; i < sh.n; ++i) {
                const double w = want[(size_t) r * sh.ld + (size_t) i];
                d2 += (w - plain[(size_t) i]) * (w - plain[(size_t) i]);
                r2 += w * w;
            }
            worst_plain = std::max(worst_plain, std::sqrt(d2) / std::max(std::sqrt(r2), 1e-30));
        }
        const size_t yb = y.size() * sizeof(float), db = dir.size() * sizeof(float);
        float *      dy = static_cast<float *>(ops.alloc(0, yb, q4_mem::device));
        float *      dd = static_cast<float *>(ops.alloc(0, db, q4_mem::device));
        ops.copy(L, dy, y.data(), yb);
        ops.copy(L, dd, dir.data(), db);
        q4a_steer a{};
        a.y     = dy;
        a.ldy   = sh.ld;
        a.rows  = sh.rows;
        a.n     = sh.n;
        a.dir   = dd;
        a.scale = scale;
        ops.steer(L, a);
        std::vector<float> got(y.size());
        ops.copy(L, got.data(), dy, yb);
        ops.sync(L);
        rep.check(same_bits(got, want), "kernel = q4c twin",
                  "rows " + std::to_string(sh.rows) + " n " + std::to_string(sh.n) + " ld " + std::to_string(sh.ld));
        // one row alone: the same bits as inside the batch (the dot does not depend on the row count)
        if (sh.rows > 1) {
            ops.copy(L, dy, y.data(), yb);
            a.rows = 1;
            a.y    = dy + (size_t) (sh.rows - 1) * sh.ld;
            ops.steer(L, a);
            std::vector<float> one((size_t) sh.n);
            ops.copy(L, one.data(), a.y, (size_t) sh.n * sizeof(float));
            ops.sync(L);
            rep.check(std::memcmp(one.data(), want.data() + (size_t) (sh.rows - 1) * sh.ld,
                                  (size_t) sh.n * sizeof(float)) == 0,
                      "a row alone = the same row in a batch", "n " + std::to_string(sh.n));
        }
        // scale 0: nothing queued, the rows as they were
        ops.copy(L, dy, y.data(), yb);
        a.y     = dy;
        a.rows  = sh.rows;
        a.scale = 0.0f;
        ops.steer(L, a);
        ops.copy(L, got.data(), dy, yb);
        ops.sync(L);
        rep.check(same_bits(got, y), "scale 0 leaves the rows", "n " + std::to_string(sh.n));
        ops.release(0, dy, q4_mem::device);
        ops.release(0, dd, q4_mem::device);
    }
    rep.check(worst_plain <= 1e-5, "kernel vs q4::steer_row (plain order) N(1e-5)", std::to_string(worst_plain));
    std::printf("steer kernel: %zu shapes bit for bit with the q4c twin; vs q4::steer_row rel %.3g\n",
                sizeof(shapes) / sizeof(shapes[0]), worst_plain);
    // the refusals: a bad stride, a missing direction
    bool threw = false;
    try {
        q4a_steer b{};
        b.y     = reinterpret_cast<float *>(16);
        b.ldy   = 3;
        b.rows  = 1;
        b.n     = 4;
        b.dir   = reinterpret_cast<const float *>(16);
        b.scale = 1.0f;
        ops.steer(L, b);
    } catch (const std::exception &) {
        threw = true;
    }
    rep.check(threw, "a stride below n is refused");
}

// ---- end to end over a backend -----------------------------------------------------------------------------------

struct steer_e2e_opts {
    int    n_prompt = 12;
    int    n_dec    = 3;
    double tol      = 1e-4;  // N(tol) of the CPU backend's rows (F32 KV, repeatable)
    bool   chunk_exact = true;  // the backend's own prompt steps are bit for bit one step (the emulation's promise)
};

inline std::vector<float> steer_append(q4::backend & b, int32_t seq, const std::vector<int32_t> & toks, bool ablate,
                                       int64_t chunk = 0) {
    q4::seq_input in;
    in.n      = (int64_t) toks.size();
    in.tokens = toks.data();
    q4::append_options ao;
    ao.logits = q4::logits_mode::last;
    ao.chunk  = chunk;
    ao.ablate = ablate;
    std::vector<float> l;
    ao.logits_out = &l;
    b.append(seq, in, ao);
    return l;
}

// a prompt, then n_dec greedy decode steps (T = 1: the captured-graph path): every row, prompt row first
inline std::vector<float> steer_run(q4::backend & b, const std::vector<int32_t> & prompt, int n_dec, bool ablate,
                                    int64_t chunk = 0, std::vector<int32_t> * toks_out = nullptr) {
    const int32_t      seq  = b.seq_new();
    std::vector<float> rows = steer_append(b, seq, prompt, ablate, chunk);
    std::vector<float> last = rows;
    for (int i = 0; i < n_dec; ++i) {
        const int32_t t = (int32_t) (std::max_element(last.begin(), last.end()) - last.begin());
        if (toks_out != nullptr) {
            toks_out->push_back(t);
        }
        last = steer_append(b, seq, {t}, ablate);
        rows.insert(rows.end(), last.begin(), last.end());
    }
    b.seq_free(seq);
    return rows;
}

// the same tokens fed to a backend (teacher-forced), so two backends' rows line up even where their argmax differs
inline std::vector<float> steer_forced(q4::backend & b, const std::vector<int32_t> & prompt,
                                       const std::vector<int32_t> & dec, bool ablate) {
    const int32_t      seq  = b.seq_new();
    std::vector<float> rows = steer_append(b, seq, prompt, ablate);
    for (int32_t t : dec) {
        std::vector<float> l = steer_append(b, seq, {t}, ablate);
        rows.insert(rows.end(), l.begin(), l.end());
    }
    b.seq_free(seq);
    return rows;
}

inline void steer_set_env(const char * name, const char * value) {
#if defined(_WIN32)
    _putenv_s(name, value != nullptr ? value : "");
#else
    if (value == nullptr) {
        unsetenv(name);
    } else {
        setenv(name, value, 1);
    }
#endif
}

// the records of a capture file: (T, row) pairs; false when the file is not whole records of dim values
inline bool steer_records(const std::string & path, int64_t dim, std::vector<int32_t> & Ts,
                          std::vector<std::vector<float>> & rows) {
    std::ifstream f(path, std::ios::binary);
    if (!f) {
        return false;
    }
    std::vector<char> bytes((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    size_t off = 0;
    while (off + 8 <= bytes.size()) {
        int32_t T = 0, d = 0;
        std::memcpy(&T, bytes.data() + off, 4);
        std::memcpy(&d, bytes.data() + off + 4, 4);
        off += 8;
        if (d != dim || off + (size_t) d * 4 > bytes.size()) {
            return false;
        }
        std::vector<float> r((size_t) d);
        std::memcpy(r.data(), bytes.data() + off, (size_t) d * 4);
        off += (size_t) d * 4;
        Ts.push_back(T);
        rows.push_back(std::move(r));
    }
    return off == bytes.size();
}

// A refusal direction for the model: a fixed pattern, unit length, every layer at `scale` (the shape
// q4::load_refusal_direction builds).
inline q4::steer_table steer_table_for(const q4::model & m, float scale) {
    const q4::hparams & hp = m.hp();
    q4::steer_table     t;
    t.kind   = q4::steer_kind::ablation;
    t.n_embd = (int32_t) hp.n_embd;
    t.add    = false;
    std::vector<float> d((size_t) hp.n_embd);
    double             nrm = 0.0;
    for (uint32_t j = 0; j < hp.n_embd; ++j) {
        d[j] = (float) ((int) j % 7) - 3.0f + 0.25f * (float) (j % 3);
        nrm += (double) d[j] * d[j];
    }
    for (float & v : d) {
        v = (float) ((double) v / std::sqrt(nrm));
    }
    for (uint32_t l = 0; l < hp.n_layer; ++l) {
        t.dir.insert(t.dir.end(), d.begin(), d.end());
    }
    t.scale.assign(hp.n_layer, scale);
    return t;
}

inline void steer_e2e(q4::backend & gpu, q4::backend & cpu, const q4::model & m, const std::string & tmp_dir,
                      steer_report & rep, const steer_e2e_opts & o = steer_e2e_opts()) {
    const q4::hparams & hp = m.hp();
    const int64_t       V  = (int64_t) hp.n_vocab;
    std::vector<int32_t> prompt;
    for (int i = 0; i < o.n_prompt; ++i) {
        prompt.push_back((int32_t) ((32 + 11 * i) % (int) V));
    }
    char buf[160];
    rep.check(gpu.steering(q4::steer_kind::ablation), "steering(ablation) is true");
    rep.check(!gpu.steering(q4::steer_kind::control_vector), "steering(control_vector) is false");

    // off, no table
    std::vector<int32_t>     dec_plain;
    const std::vector<float> plain = steer_run(gpu, prompt, o.n_dec, false, 0, &dec_plain);
    const std::vector<float> plain_asks = steer_run(gpu, prompt, o.n_dec, true);  // asks, none loaded: plain
    rep.check(same_bits(plain_asks, plain), "ablate=1 without a table = plain");

    const q4::steer_table abl = steer_table_for(m, 1.0f);
    gpu.set_steer(abl);
    cpu.set_steer(abl);
    rep.check(same_bits(steer_run(gpu, prompt, o.n_dec, false), plain), "table loaded, request not asking = plain");

    // on: against the CPU backend (the same tokens), not the plain rows, chunk invariant
    std::vector<int32_t>     dec_on;
    const std::vector<float> on     = steer_run(gpu, prompt, o.n_dec, true, 0, &dec_on);
    const std::vector<float> on_cpu = steer_forced(cpu, prompt, dec_on, true);
    const steer_cmp          c      = steer_compare(on, on_cpu, V);
    std::snprintf(buf, sizeof buf, "rel %.3g, %d argmax off", c.rel, c.bad_argmax);
    rep.check(c.rel <= o.tol && c.bad_argmax == 0, "ablated rows = the CPU backend's", buf);
    std::printf("steer e2e: ablated rows vs CPU %s\n", buf);
    const steer_cmp moved = steer_compare(steer_forced(gpu, prompt, dec_on, false), on, V);
    std::snprintf(buf, sizeof buf, "rel %.3g", moved.rel);
    rep.check(moved.rel > 0.0, "the direction changes the rows", buf);
    std::printf("steer e2e: the direction moves the rows by %s\n", buf);
    // a prompt in steps of 5 = one step: the projection keeps whatever the backend's plain rows keep (q4k_steer's dot
    // depends on n_embd only), so the ablated rows are held to the plain rows' own invariance
    const bool plain_chunked = same_bits(steer_run(gpu, prompt, o.n_dec, false, 5), plain);
    const bool abl_chunked   = same_bits(steer_run(gpu, prompt, o.n_dec, true, 5), on);
    std::printf("steer e2e: a prompt in steps of 5 = one step: plain %s, ablated %s\n", plain_chunked ? "yes" : "no",
                abl_chunked ? "yes" : "no");
    rep.check(abl_chunked || !plain_chunked, "a prompt in steps of 5 = one step (ablated, as plain)");
    if (o.chunk_exact) {
        rep.check(plain_chunked && abl_chunked, "a prompt in steps of 5 = one step (both, bit for bit)");
    }

    // graphs: off -> on -> off, each its own rows
    rep.check(same_bits(steer_run(gpu, prompt, o.n_dec, false), plain), "off after on = plain (no stale graph)");
    rep.check(same_bits(steer_run(gpu, prompt, o.n_dec, true), on), "on after off = on");
    // a new table drops the graphs: scale 2 changes the decode rows, and matches the CPU backend with that table
    const q4::steer_table abl2 = steer_table_for(m, 2.0f);
    gpu.set_steer(abl2);
    cpu.set_steer(abl2);
    const std::vector<float> on2 = steer_forced(gpu, prompt, dec_on, true);
    rep.check(!same_bits(std::vector<float>(on2.begin() + V, on2.end()), std::vector<float>(on.begin() + V, on.end())),
              "a new table changes the decode rows (graphs dropped)");
    const steer_cmp c2 = steer_compare(on2, steer_forced(cpu, prompt, dec_on, true), V);
    std::snprintf(buf, sizeof buf, "rel %.3g, %d argmax off", c2.rel, c2.bad_argmax);
    rep.check(c2.rel <= o.tol && c2.bad_argmax == 0, "scale 2 rows = the CPU backend's", buf);
    // clear_steer: a request that asks appends without it
    gpu.clear_steer(q4::steer_kind::ablation);
    rep.check(same_bits(steer_run(gpu, prompt, o.n_dec, true), plain), "after clear_steer, ablate=1 = plain");
    gpu.set_steer(abl);
    cpu.set_steer(abl);
    rep.check(same_bits(steer_run(gpu, prompt, o.n_dec, true), on), "set again = the first ablated rows");

    // step_batch: one entry ablating and one not, each = its own append alone
    {
        const int32_t a = gpu.seq_new(), b = gpu.seq_new();
        const std::vector<float> la = steer_append(gpu, a, prompt, true);
        const std::vector<float> lb = steer_append(gpu, b, prompt, false);
        const int32_t ta = (int32_t) (std::max_element(la.begin(), la.end()) - la.begin());
        const int32_t tb = (int32_t) (std::max_element(lb.begin(), lb.end()) - lb.begin());
        std::vector<float>           ra, rb;
        std::vector<q4::step_input>  items(2);
        items[0].seq        = a;
        items[0].token      = ta;
        items[0].logits_out = &ra;
        items[0].ablate     = true;
        items[1].seq        = b;
        items[1].token      = tb;
        items[1].logits_out = &rb;
        items[1].ablate     = false;
        gpu.step_batch(items);
        const int32_t a2 = gpu.seq_new(), b2 = gpu.seq_new();
        steer_append(gpu, a2, prompt, true);
        steer_append(gpu, b2, prompt, false);
        rep.check(same_bits(ra, steer_append(gpu, a2, {ta}, true)), "step_batch ablating entry = alone");
        rep.check(same_bits(rb, steer_append(gpu, b2, {tb}, false)), "step_batch plain entry = alone");
        for (int32_t s : {a, b, a2, b2}) {
            gpu.seq_free(s);
        }
    }

    // capture: the plain rows, 2 * n_layer records of the prompt's last row, the CPU backend's records
    for (const char * mode : {"", "res"}) {
        const std::string gp = tmp_dir + "/steer-capture-gpu" + mode + ".bin";
        const std::string cp = tmp_dir + "/steer-capture-cpu" + mode + ".bin";
        std::remove(gp.c_str());
        std::remove(cp.c_str());
        steer_set_env("MAYA_ABLATE_CAPTURE_MODE", *mode ? mode : nullptr);
        steer_set_env("MAYA_ABLATE_CAPTURE", gp.c_str());
        const std::vector<float> cap_rows = steer_run(gpu, prompt, 0, true);
        steer_set_env("MAYA_ABLATE_CAPTURE", cp.c_str());
        steer_run(cpu, prompt, 0, true);
        steer_set_env("MAYA_ABLATE_CAPTURE", nullptr);
        steer_set_env("MAYA_ABLATE_CAPTURE_MODE", nullptr);
        const std::string tag = *mode ? std::string(" (res)") : std::string(" (writes)");
        rep.check(same_bits(cap_rows, std::vector<float>(plain.begin(), plain.begin() + V)),
                  ("capture leaves the rows plain" + tag).c_str());
        std::vector<int32_t>            gT, cT;
        std::vector<std::vector<float>> gR, cR;
        const bool gok = steer_records(gp, hp.n_embd, gT, gR), cok = steer_records(cp, hp.n_embd, cT, cR);
        rep.check(gok && cok, ("capture files are whole records" + tag).c_str());
        rep.check(gR.size() == 2 * (size_t) hp.n_layer, ("2 * n_layer records" + tag).c_str(),
                  std::to_string(gR.size()) + " of " + std::to_string(2 * hp.n_layer));
        rep.check(cR.size() == gR.size(), ("as many records as the CPU backend" + tag).c_str());
        bool   t_ok = true, nonzero = false;
        double worst = 0.0;
        for (size_t i = 0; i < gR.size() && i < cR.size(); ++i) {
            t_ok = t_ok && gT[i] == (int32_t) prompt.size() && cT[i] == gT[i];
            double d2 = 0.0, r2 = 0.0;
            for (size_t j = 0; j < gR[i].size(); ++j) {
                nonzero = nonzero || gR[i][j] != 0.0f;
                d2 += ((double) gR[i][j] - cR[i][j]) * ((double) gR[i][j] - cR[i][j]);
                r2 += (double) cR[i][j] * cR[i][j];
            }
            worst = std::max(worst, std::sqrt(d2) / std::max(std::sqrt(r2), 1e-30));
        }
        std::snprintf(buf, sizeof buf, "rel %.3g", worst);
        rep.check(t_ok && nonzero, ("records hold T = the prompt and values" + tag).c_str());
        rep.check(worst <= o.tol, ("records = the CPU backend's" + tag).c_str(), buf);
        std::printf("steer e2e: capture%s %zu records, vs CPU %s\n", tag.c_str(), gR.size(), buf);
        std::remove(gp.c_str());
        std::remove(cp.c_str());
    }
    // after the capture the graphs and the projection are as before
    rep.check(same_bits(steer_run(gpu, prompt, o.n_dec, true), on), "after a capture, ablated rows as before");
    rep.check(same_bits(steer_run(gpu, prompt, o.n_dec, false), plain), "after a capture, plain rows as before");
    gpu.clear_steer(q4::steer_kind::ablation);
    cpu.clear_steer(q4::steer_kind::ablation);
}

}  // namespace q4t
