// Project Maya - qwen4moe
//
// Tests for residual steering (docs/maya-core/PARITY.md rows control-vectors and ablation): the control vector
// GGUF loader of q4_steer (llama.cpp's `controlvector` format), the row arithmetic against an independent
// double-precision computation, the CPU backend applying the tables in its forward, and the protocol's INFO
// cvec / ablate lines and GEN cvec= / ablate= keys on bench/qwen4moe/q4tiny-full.gguf
// (tools/qwen4/make_tiny_gguf.py): MAYA_ABLATE_CAPTURE's records (the writes, and MAYA_ABLATE_CAPTURE_MODE=res), and
// --parallel with one ablating and one plain conversation at once (each = its answer alone). Without that file the
// last parts are skipped.
// Usage: test_steer (from the repository root, as ctest runs it).

#include "q4_ablate_capture.h"
#include "q4_backend.h"
#include "q4_fake_backend.h"
#include "q4_model.h"
#include "q4_serve.h"
#include "q4_steer.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iterator>
#include <istream>
#include <map>
#include <memory>
#include <ostream>
#include <string>
#include <thread>
#include <utility>
#include <vector>

using q4test::pipe_in;
using q4test::pipe_out;

namespace {

int g_checks = 0;
int g_fail   = 0;

#define CHECK(cond)                                                              \
    do {                                                                         \
        ++g_checks;                                                              \
        if (!(cond)) {                                                           \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
            ++g_fail;                                                            \
        }                                                                        \
    } while (0)

#define CHECKF(cond, ...)                                                        \
    do {                                                                         \
        ++g_checks;                                                              \
        if (!(cond)) {                                                           \
            std::fprintf(stderr, "FAIL %s:%d: %s: ", __FILE__, __LINE__, #cond); \
            std::fprintf(stderr, __VA_ARGS__);                                   \
            std::fprintf(stderr, "\n");                                          \
            ++g_fail;                                                            \
        }                                                                        \
    } while (0)

// --- a control vector GGUF file, written by hand (llama.cpp's layout; no writer in the engine) ----------------

void put_u32(std::vector<uint8_t> & out, uint32_t v) {
    for (int i = 0; i < 4; ++i) {
        out.push_back((uint8_t) ((v >> (8 * i)) & 0xFF));
    }
}

void put_u64(std::vector<uint8_t> & out, uint64_t v) {
    for (int i = 0; i < 8; ++i) {
        out.push_back((uint8_t) ((v >> (8 * i)) & 0xFF));
    }
}

void put_f32(std::vector<uint8_t> & out, float v) {
    uint32_t b = 0;
    std::memcpy(&b, &v, 4);
    put_u32(out, b);
}

void put_str(std::vector<uint8_t> & out, const std::string & s) {
    put_u64(out, s.size());
    out.insert(out.end(), s.begin(), s.end());
}

struct cv_file {
    std::string                                arch = "controlvector";
    std::string                                hint;       // controlvector.model_hint ("" = none)
    bool                                       have_scale = false;
    float                                      scale      = 1.0f;  // maya.ablate.scale
    std::vector<std::pair<int, std::vector<float>>> dirs;         // (layer, values)
};

std::string write_cv(const cv_file & f, const std::string & path) {
    std::vector<uint8_t> h;
    put_u32(h, 0x46554747u);  // "GGUF"
    put_u32(h, 3);
    put_u64(h, (uint64_t) f.dirs.size());
    put_u64(h, 2 + (f.hint.empty() ? 0 : 1) + (f.have_scale ? 1 : 0));
    put_str(h, "general.architecture");
    put_u32(h, (uint32_t) q4::gv::str);
    put_str(h, f.arch);
    put_str(h, "general.name");
    put_u32(h, (uint32_t) q4::gv::str);
    put_str(h, "test vector");
    if (!f.hint.empty()) {
        put_str(h, "controlvector.model_hint");
        put_u32(h, (uint32_t) q4::gv::str);
        put_str(h, f.hint);
    }
    if (f.have_scale) {
        put_str(h, "maya.ablate.scale");
        put_u32(h, (uint32_t) q4::gv::f32);
        put_f32(h, f.scale);
    }
    uint64_t off = 0;
    std::vector<uint64_t> offsets;
    for (const auto & d : f.dirs) {
        off = (off + 31) / 32 * 32;  // every tensor starts on the file's alignment (32)
        offsets.push_back(off);
        put_str(h, "direction." + std::to_string(d.first));
        put_u32(h, 1);
        put_u64(h, d.second.size());
        put_u32(h, (uint32_t) q4::T_F32);
        put_u64(h, off);
        off += d.second.size() * 4;
    }
    while (h.size() % 32 != 0) {
        h.push_back(0);
    }
    for (size_t k = 0; k < f.dirs.size(); ++k) {
        while ((uint64_t) h.size() % 32 != 0) {
            h.push_back(0);
        }
        for (float v : f.dirs[k].second) {
            put_f32(h, v);
        }
    }
    std::ofstream o(path, std::ios::binary | std::ios::trunc);
    o.write(reinterpret_cast<const char *>(h.data()), (std::streamsize) h.size());
    return path;
}

std::string temp_path(const std::string & name) {
    const std::filesystem::path dir = std::filesystem::path("build-q4") / "test_steer";
    std::error_code             ec;
    std::filesystem::create_directories(dir, ec);
    return (dir / name).string();
}

void set_env(const char * name, const char * value) {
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

// a capture file's records: (T, dim, the row), false when the bytes are not whole records
struct cap_rec {
    int32_t            T = 0, dim = 0;
    std::vector<float> row;
};

bool read_capture(const std::string & path, std::vector<cap_rec> & out) {
    std::ifstream f(path, std::ios::binary);
    if (!f) {
        return false;
    }
    std::vector<char> b((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    size_t            off = 0;
    while (off + 8 <= b.size()) {
        cap_rec r;
        std::memcpy(&r.T, b.data() + off, 4);
        std::memcpy(&r.dim, b.data() + off + 4, 4);
        off += 8;
        if (r.dim <= 0 || off + (size_t) r.dim * 4 > b.size()) {
            return false;
        }
        r.row.resize((size_t) r.dim);
        std::memcpy(r.row.data(), b.data() + off, (size_t) r.dim * 4);
        off += (size_t) r.dim * 4;
        out.push_back(std::move(r));
    }
    return off == b.size();
}

bool throws_q4(const std::function<void()> & fn, const char * needle = nullptr) {
    try {
        fn();
    } catch (const q4::error & e) {
        return needle == nullptr || std::string(e.what()).find(needle) != std::string::npos;
    } catch (...) {
        return false;
    }
    return false;
}

// --- the arithmetic -------------------------------------------------------------------------------------------

void test_arithmetic() {
    const float dir[4] = {0.5f, 0.5f, 0.5f, 0.5f};  // unit: 4 * 0.25
    float       row[4] = {1.0f, 2.0f, 3.0f, 4.0f};
    q4::steer_row(row, 4, dir, 1.0f, false);  // d = 5, h -= 5 * 0.5
    for (int i = 0; i < 4; ++i) {
        const float want = (float) i + 1.0f - 2.5f;
        CHECKF(row[i] == want, "project %d: got %.9g want %.9g", i, (double) row[i], (double) want);
    }
    float row2[4] = {1.0f, 2.0f, 3.0f, 4.0f};
    q4::steer_row(row2, 4, dir, 0.5f, false);  // d = 5, h -= 2.5 * 0.5
    CHECK(row2[0] == 0.0f - 0.25f && row2[3] == 4.0f - 1.25f);
    float row3[4] = {1.0f, 2.0f, 3.0f, 4.0f};
    q4::steer_row(row3, 4, dir, 2.0f, true);  // add
    CHECK(row3[0] == 2.0f && row3[3] == 5.0f);

    // the independent expectation: one row of each stream, in double
    q4::steer_table t;
    t.kind   = q4::steer_kind::control_vector;
    t.n_embd = 4;
    t.add    = false;
    t.dir.assign(16, 0.0f);
    t.scale.assign(4, 0.0f);
    const float l2[4] = {0.6f, 0.8f, 0.0f, 0.0f};  // unit
    for (int j = 0; j < 4; ++j) {
        t.dir[2 * 4 + j] = l2[j];
    }
    t.scale[2] = 1.5f;
    std::vector<float> rows = {1, 2, 3, 4, 5, 6, 7, 8};  // two streams of 4
    std::vector<float> want = rows;
    for (int s = 0; s < 2; ++s) {
        double d = 0.0;
        for (int j = 0; j < 4; ++j) {
            d += (double) rows[s * 4 + j] * (double) l2[j];
        }
        for (int j = 0; j < 4; ++j) {
            want[s * 4 + j] = (float) ((double) rows[s * 4 + j] - 1.5 * d * (double) l2[j]);
        }
    }
    q4::steer_rows(t, 2, rows.data(), 1, 8);
    for (size_t i = 0; i < rows.size(); ++i) {
        // float arithmetic against the double expectation: the same expression, one rounding apart
        CHECKF(std::fabs((double) rows[i] - (double) want[i]) <= 1e-5 * (1.0 + std::fabs((double) want[i])),
               "stream row %zu: got %.9g want %.9g", i, (double) rows[i], (double) want[i]);
    }
    // a layer that is not steered, and one past the table: nothing changes
    std::vector<float> keep = {1, 2, 3, 4};
    q4::steer_rows(t, 1, keep.data(), 1, 4);
    q4::steer_rows(t, 9, keep.data(), 1, 4);
    CHECK(keep == (std::vector<float>{1, 2, 3, 4}));
    // row_len that is not a multiple of n_embd: nothing changes (a mistake, not a memory fault)
    q4::steer_rows(t, 2, keep.data(), 1, 3);
    CHECK(keep == (std::vector<float>{1, 2, 3, 4}));
}

// --- the loader -----------------------------------------------------------------------------------------------

void test_loader() {
    const int64_t L = 4, N = 3;
    cv_file       f;
    f.hint = "another-model";
    for (int l = 1; l <= 3; ++l) {
        f.dirs.push_back({l, {(float) l, (float) (2 * l), (float) (3 * l)}});
    }
    const std::string path = write_cv(f, temp_path("cv-layers.gguf"));

    // add mode, per layer: the rows as written, scale 1
    std::vector<std::string> notes;
    q4::steer_load_options   o;
    q4::steer_table          t = q4::load_control_vector({{path, 1.0f}}, o, L, N, &notes);
    CHECK(t.kind == q4::steer_kind::control_vector && t.n_embd == N && t.add);
    CHECK(t.dir.size() == (size_t) (L * N) && t.scale.size() == (size_t) L);
    CHECK(t.scale[0] == 0.0f && t.scale[1] == 1.0f && t.scale[3] == 1.0f);
    CHECK(t.dir[1 * N + 0] == 1.0f && t.dir[3 * N + 2] == 9.0f);
    CHECK(notes.size() == 1 && notes[0].find("another-model") != std::string::npos);  // the hint, as a warning

    // project mode: unit rows, the norm as the scale
    o.project = true;
    t         = q4::load_control_vector({{path, 1.0f}}, o, L, N);
    CHECK(!t.add && t.scale[1] > 0.0f);
    double nrm = 0.0;
    for (int j = 0; j < N; ++j) {
        nrm += std::pow((double) t.dir[1 * N + j], 2.0);
    }
    CHECKF(std::fabs(nrm - 1.0) < 1e-6, "unit row: |v|^2 = %.9f", nrm);
    CHECKF(std::fabs((double) t.scale[1] - std::sqrt(14.0)) < 1e-5, "scale %.6f", (double) t.scale[1]);

    // the layer range and single:L
    o             = q4::steer_load_options();
    o.first       = 2;
    o.last        = 3;
    t             = q4::load_control_vector({{path, 1.0f}}, o, L, N);
    CHECK(t.scale[1] == 0.0f && t.scale[2] == 1.0f && t.scale[3] == 1.0f);
    o         = q4::steer_load_options();
    o.project = true;
    o.single  = 3;
    t         = q4::load_control_vector({{path, 1.0f}}, o, L, N);
    CHECK(t.scale[1] == t.scale[3] && t.scale[2] == t.scale[3] && t.scale[3] > 0.0f &&
          t.dir[1 * N + 0] == t.dir[3 * N + 0] && t.dir[2 * N + 1] == t.dir[3 * N + 1]);
    // a first layer or a single:L past the model is refused, not clamped onto the last (a typo steers what it says)
    q4::steer_load_options past;
    past.first = 20;
    CHECK(throws_q4([&] { q4::load_control_vector({{path, 1.0f}}, past, L, N); }, "layer-range 20"));
    past       = q4::steer_load_options();
    past.last  = 2;
    past.first = 3;
    CHECK(throws_q4([&] { q4::load_control_vector({{path, 1.0f}}, past, L, N); }, "covers no layer"));
    q4::steer_load_options no_layer0;
    no_layer0.first = 0;
    CHECK(throws_q4([&] { q4::load_control_vector({{path, 1.0f}}, no_layer0, L, N); }, "layers 1..3"));
    no_layer0        = q4::steer_load_options();
    no_layer0.project = true;
    no_layer0.single  = 20;
    CHECK(throws_q4([&] { q4::load_control_vector({{path, 1.0f}}, no_layer0, L, N); }, "single:20"));

    // two files: the rows summed, each times its scale
    const std::string path2 = write_cv(f, temp_path("cv-layers-2.gguf"));
    t = q4::load_control_vector({{path, 1.0f}, {path2, 0.5f}}, q4::steer_load_options(), L, N);
    CHECK(t.dir[1 * N + 0] == 1.5f && t.dir[3 * N + 2] == 13.5f);

    // the refusals
    cv_file bad;
    bad.arch = "qwen4exp";
    bad.dirs.push_back({1, {1, 0, 0}});
    const std::string bad_arch = write_cv(bad, temp_path("cv-bad-arch.gguf"));
    CHECK(throws_q4([&] { q4::load_control_vector({{bad_arch, 1.0f}}, o, L, N); }, "control vector"));
    cv_file short_row;
    short_row.dirs.push_back({1, {1, 0}});
    const std::string short_path = write_cv(short_row, temp_path("cv-short.gguf"));
    CHECK(throws_q4([&] { q4::load_control_vector({{short_path, 1.0f}}, q4::steer_load_options(), L, N); }, "f32"));
    q4::steer_load_options single_add;
    single_add.single = 2;
    CHECK(throws_q4([&] { q4::load_control_vector({{path, 1.0f}}, single_add, L, N); }, "--cvec-mode project"));
    q4::steer_load_options none;
    none.first = 3;
    none.last  = 3;
    cv_file only1;
    only1.dirs.push_back({1, {1, 0, 0}});
    const std::string only1_path = write_cv(only1, temp_path("cv-l1.gguf"));
    CHECK(throws_q4([&] { q4::load_control_vector({{only1_path, 1.0f}}, none, L, N); }, "no direction"));
}

void test_ablate_loader() {
    const int64_t L = 4, N = 3;
    cv_file       f;
    f.have_scale = true;
    f.scale      = 1.5f;
    f.dirs.push_back({2, {0.0f, 3.0f, 4.0f}});  // |d| = 5
    const std::string path = write_cv(f, temp_path("ablate-1.gguf"));

    q4::steer_load_options o;
    std::vector<std::string> notes;
    q4::steer_table t = q4::load_refusal_direction(path, o, L, N, &notes);
    CHECK(t.kind == q4::steer_kind::ablation && t.n_embd == N && !t.add);
    CHECK(t.scale[0] == 1.5f);                                 // the first trunk layer's writes too
    CHECK(t.scale[1] == 1.5f && t.scale[3] == 1.5f);           // the file's maya.ablate.scale, every layer
    CHECKF(std::fabs((double) t.dir[1 * N + 1] - 0.6) < 1e-6 && std::fabs((double) t.dir[1 * N + 2] - 0.8) < 1e-6,
           "unit direction %.9g %.9g", (double) t.dir[4], (double) t.dir[5]);

    o.scale = 2.0;  // --ablate-scale wins
    t       = q4::load_refusal_direction(path, o, L, N);
    CHECK(t.scale[1] == 2.0f);
    o.scale = 0.0;
    o.layer = 3;  // a layer the file does not hold
    CHECK(throws_q4([&] { q4::load_refusal_direction(path, o, L, N); }, "direction.3"));

    cv_file two;
    two.dirs.push_back({1, {1, 0, 0}});
    two.dirs.push_back({2, {0, 1, 0}});
    const std::string two_path = write_cv(two, temp_path("ablate-2.gguf"));
    CHECK(throws_q4([&] { q4::load_refusal_direction(two_path, q4::steer_load_options(), L, N); }, "--ablate-layer"));
    q4::steer_load_options pick;
    pick.layer = 2;
    t          = q4::load_refusal_direction(two_path, pick, L, N);
    CHECK(t.dir[1 * N + 1] == 1.0f && t.scale[1] == 1.0f);  // (no maya.ablate.scale: 1)

    cv_file zero;
    zero.dirs.push_back({1, {0, 0, 0}});
    const std::string zero_path = write_cv(zero, temp_path("ablate-zero.gguf"));
    CHECK(throws_q4([&] { q4::load_refusal_direction(zero_path, q4::steer_load_options(), L, N); }, "all zeros"));
}

// One session over `be`: its INFO lines, then the T lines of one GEN (empty when the engine refused it).
std::vector<std::string> session_gen(q4::backend & be, q4::serve_options so, const std::string & gen,
                                     std::string * info = nullptr, std::string * err = nullptr) {
    pipe_in   pin;
    pipe_out  pout, plog;
    std::istream in(&pin);
    std::ostream out(&pout), log(&plog);
    q4::serve_session s(be, so, in, out, log);
    std::atomic<int>  rc{-1};
    std::thread       th([&] { rc = s.run(); });
    pipe_out::line    ln;
    while (pout.next(ln, 30.0) && ln.text.rfind("READY", 0) != 0) {
        if (info != nullptr) {
            *info += ln.text + "\n";
        }
    }
    pin.write(gen + "\n");
    std::vector<std::string> T;
    while (pout.next(ln, 60.0)) {
        if (ln.text.rfind("T ", 0) == 0) {
            T.push_back(ln.text);
        } else if (ln.text.rfind("ERR ", 0) == 0 && err != nullptr) {
            *err = ln.text;
        } else if (ln.text.rfind("DONE", 0) == 0) {
            break;
        }
    }
    pin.close();
    if (th.joinable()) {
        th.join();
    }
    return T;
}

// --- the CPU backend and the protocol -------------------------------------------------------------------------

void test_cpu() {
    const std::string model_path = "bench/qwen4moe/q4tiny-full.gguf";
    std::error_code   ec;
    if (!std::filesystem::exists(model_path, ec)) {
        std::printf("cpu backend: %s is absent (tools/qwen4/make_tiny_gguf.py writes it): skipped\n",
                    model_path.c_str());
        return;
    }
    std::unique_ptr<q4::model> m = q4::model::load(model_path);
    const q4::hparams &        hp = m->hp();
    q4::cpu_backend_options    co;
    co.n_threads = 2;
    co.n_ctx     = 512;
    co.n_seq_max = 32;
    std::unique_ptr<q4::backend> be = q4::make_cpu_backend(*m, co);
    CHECK(be->steering(q4::steer_kind::control_vector) && be->steering(q4::steer_kind::ablation));

    std::vector<int32_t> prompt;
    for (int i = 0; i < 17; ++i) {
        prompt.push_back((int32_t) (32 + (11 * i) % 400));
    }
    auto run = [&](bool cvec, bool ablate, int32_t seq) {
        q4::seq_input in;
        in.n      = (int64_t) prompt.size();
        in.tokens = prompt.data();
        q4::append_options ao;
        ao.logits     = q4::logits_mode::last;
        ao.cvec       = cvec;
        ao.ablate     = ablate;
        std::vector<float> logits;
        ao.logits_out  = &logits;
        be->append(seq, in, ao);
        return logits;
    };
    auto max_diff = [](const std::vector<float> & a, const std::vector<float> & b) {
        double worst = 0.0;
        for (size_t i = 0; i < a.size() && i < b.size(); ++i) {
            worst = std::max(worst, std::fabs((double) a[i] - (double) b[i]));
        }
        return worst;
    };

    // the table: direction.<l> = 2 * e3 for every layer, added (scale 1)
    q4::steer_table t;
    t.kind   = q4::steer_kind::control_vector;
    t.n_embd = (int32_t) hp.n_embd;
    t.add    = true;
    t.dir.assign((size_t) hp.n_layer * (size_t) hp.n_embd, 0.0f);
    t.scale.assign((size_t) hp.n_layer, 0.0f);
    for (uint32_t l = 1; l < hp.n_layer; ++l) {
        t.dir[(size_t) l * (size_t) hp.n_embd + 3] = 2.0f;
        t.scale[l]                       = 1.0f;
    }
    const std::vector<float> plain = run(false, false, be->seq_new());
    be->set_steer(t);
    const std::vector<float> steered = run(true, false, be->seq_new());
    CHECK(plain.size() == steered.size() && !plain.empty());
    CHECKF(max_diff(plain, steered) > 1e-4, "the control vector changed nothing (%.3g)", max_diff(plain, steered));
    // the switch is per call: the same backend without cvec gives the plain rows bit for bit
    const std::vector<float> again = run(false, false, be->seq_new());
    CHECK(again == plain);

    // a table of zeros: the arithmetic runs and the rows are unchanged bit for bit
    q4::steer_table zero = t;
    std::fill(zero.dir.begin(), zero.dir.end(), 0.0f);
    be->clear_steer(q4::steer_kind::control_vector);
    be->set_steer(zero);
    CHECK(run(true, false, be->seq_new()) == plain);
    be->clear_steer(q4::steer_kind::control_vector);

    // ablation: scale 0 is the stock model; a real direction changes the rows
    cv_file f;
    f.dirs.push_back({1, std::vector<float>(hp.n_embd, 0.0f)});
    for (uint32_t j = 0; j < hp.n_embd; ++j) {
        f.dirs[0].second[j] = (float) ((int) j % 7) - 3.0f;
    }
    bool nonzero = false;
    for (float v : f.dirs[0].second) {
        nonzero = nonzero || v != 0.0f;
    }
    CHECK(nonzero);
    const std::string path = write_cv(f, temp_path("cpu-ablate.gguf"));
    q4::steer_table   abl  = q4::load_refusal_direction(path, q4::steer_load_options(), hp.n_layer, hp.n_embd);
    q4::steer_table   off  = abl;
    std::fill(off.scale.begin(), off.scale.end(), 0.0f);
    be->set_steer(off);
    CHECK(run(false, true, be->seq_new()) == plain);
    be->set_steer(abl);
    const std::vector<float> ablated = run(false, true, be->seq_new());
    CHECKF(max_diff(plain, ablated) > 1e-5, "the refusal direction changed nothing (%.3g)",
           max_diff(plain, ablated));

    // MAYA_ABLATE_CAPTURE: two records a trunk layer, each the last row of the whole prompt. Capture wins over the
    // loaded direction (the fitting probe is not projected), so both an ablating and an ordinary answer stay plain.
    {
        const std::string cap_path = temp_path("cpu-ablate-capture.bin");
        std::filesystem::remove(cap_path, ec);
        set_env("MAYA_ABLATE_CAPTURE", cap_path.c_str());
        CHECK(q4::ablate_capture_on() && !q4::ablate_capture_res());
        CHECK(run(false, true, be->seq_new()) == plain);
        CHECK(run(false, false, be->seq_new()) == plain);  // no records when the request does not ask for them
        set_env("MAYA_ABLATE_CAPTURE", nullptr);
        CHECK(!q4::ablate_capture_on());
        std::vector<cap_rec> recs;
        CHECK(read_capture(cap_path, recs));
        CHECKF(recs.size() == 2 * (size_t) hp.n_layer, "%zu records for %u layers", recs.size(), hp.n_layer);
        bool shape_ok = true, nonzero = false;
        for (const cap_rec & r : recs) {
            shape_ok = shape_ok && r.T == (int32_t) prompt.size() && r.dim == (int32_t) hp.n_embd;
            for (float v : r.row) {
                nonzero = nonzero || v != 0.0f;
            }
        }
        CHECK(shape_ok && nonzero);

        // MAYA_ABLATE_CAPTURE_MODE=res: the streams' mean of the residual each mixer reads, two a layer too, none of
        // them one of the writes; a mode the engine does not know is refused, not read as the default
        const std::string res_path = temp_path("cpu-ablate-capture-res.bin");
        std::filesystem::remove(res_path, ec);
        set_env("MAYA_ABLATE_CAPTURE", res_path.c_str());
        set_env("MAYA_ABLATE_CAPTURE_MODE", "res");
        CHECK(q4::ablate_capture_res());
        CHECK(run(false, true, be->seq_new()) == plain);
        set_env("MAYA_ABLATE_CAPTURE_MODE", "bogus");
        CHECK(throws_q4([&] { q4::ablate_capture_res(); }, "MAYA_ABLATE_CAPTURE_MODE"));
        CHECK(throws_q4([&] { run(false, true, be->seq_new()); }, "MAYA_ABLATE_CAPTURE_MODE"));
        set_env("MAYA_ABLATE_CAPTURE_MODE", nullptr);
        set_env("MAYA_ABLATE_CAPTURE", nullptr);
        std::vector<cap_rec> res;
        CHECK(read_capture(res_path, res));
        CHECKF(res.size() == 2 * (size_t) hp.n_layer, "res: %zu records for %u layers", res.size(), hp.n_layer);
        bool res_ok = res.size() == recs.size();
        for (size_t i = 0; res_ok && i < res.size(); ++i) {
            res_ok = res[i].T == (int32_t) prompt.size() && res[i].dim == (int32_t) hp.n_embd && res[i].row != recs[i].row;
        }
        CHECK(res_ok);
        std::filesystem::remove(cap_path, ec);
        std::filesystem::remove(res_path, ec);
    }

    // the trunk's first layer's writes are ablated too: a table that steers only layer 0 still changes the rows
    q4::steer_table l0 = abl;
    for (uint32_t l = 1; l < hp.n_layer; ++l) {
        l0.scale[l] = 0.0f;
    }
    CHECK(l0.scale[0] > 0.0f);
    be->set_steer(l0);
    const std::vector<float> only0 = run(false, true, be->seq_new());
    CHECKF(max_diff(plain, only0) > 1e-6, "layer 0's writes were not ablated (%.3g)", max_diff(plain, only0));

    // a table of another model's size is refused
    q4::steer_table wrong = abl;
    wrong.n_embd          = (int32_t) hp.n_embd + 1;
    CHECK(throws_q4([&] { be->set_steer(wrong); }, "hidden size"));

    // the protocol: INFO cvec / ablate, the GEN keys, and the cache's key (the control vector loaded again)
    be->set_steer(t);
    pipe_in  pin;
    pipe_out pout, plog;
    std::istream     in(&pin);
    std::ostream     out(&pout), log(&plog);
    q4::serve_options so;
    so.n_ctx         = 512;
    so.cvec_loaded   = true;
    so.ablate_loaded = true;
    so.ablate_default = false;
    q4::serve_session s(*be, so, in, out, log);
    std::atomic<int> rc{-1};
    std::thread      th([&] { rc = s.run(); });
    pipe_out::line ln;
    std::string            info;
    while (pout.next(ln, 30.0) && ln.text.rfind("READY", 0) != 0) {
        info += ln.text + "\n";
    }
    CHECK(info.find(" cvec=1") != std::string::npos);
    CHECK(info.find(" ablate=1 ablate_default=0") != std::string::npos);

    auto ask = [&](const std::string & line, std::vector<std::string> & T, std::vector<std::string> & pp,
                   std::vector<std::string> & err) {
        T.clear();
        pp.clear();
        err.clear();
        pin.write(line + "\n");
        while (pout.next(ln, 60.0)) {
            std::string head;
            {
                size_t sp = ln.text.find(' ');
                head      = ln.text.substr(0, sp);
            }
            if (head == "T") {
                T.push_back(ln.text);
            } else if (head == "PP") {
                pp.push_back(ln.text);
            } else if (head == "ERR") {
                err.push_back(ln.text);
            } else if (head == "DONE") {
                return true;
            }
        }
        return false;
    };
    std::string ids;
    for (size_t i = 0; i < prompt.size(); ++i) {
        ids += (i ? "," : "") + std::to_string(prompt[i]);
    }
    std::vector<std::string> T, pp, err;
    CHECK(ask("GEN 2 cvec=0 " + ids, T, pp, err));
    CHECK(err.empty() && T.size() == 2);
    CHECK(ask("GEN 2 cvec=1 ablate=1 " + ids, T, pp, err));  // (a fresh prompt: the cache may be reused)
    CHECK(err.empty() && T.size() == 2);
    // a request with the other setting does not go on from this setting's state
    std::string ids2 = ids + ",77";
    CHECK(ask("GEN 1 cvec=0 " + ids2, T, pp, err));
    CHECK(err.empty() && !pp.empty());
    int64_t reused = -1;
    if (!pp.empty()) {
        // PP <read> <total> <ms> <tok_s> <reused>
        size_t at = pp.back().find_last_of(' ');
        reused    = std::atoll(pp.back().c_str() + at + 1);
    }
    CHECKF(reused == 0, "a request with another steering setting reused %lld tokens", (long long) reused);
    // ... and the same setting again does
    CHECK(ask("GEN 1 cvec=0 " + ids + ",78", T, pp, err));
    CHECK(err.empty() && !pp.empty());
    reused = -1;
    if (!pp.empty()) {
        size_t at = pp.back().find_last_of(' ');
        reused    = std::atoll(pp.back().c_str() + at + 1);
    }
    CHECKF(reused > 0, "the same setting did not reuse the conversation (%lld)", (long long) reused);
    // a malformed key is refused, as every GEN key is
    CHECK(ask("GEN 2 cvec=2 " + ids, T, pp, err));
    CHECK(!err.empty() && err[0].find("cvec=2") != std::string::npos);

    pin.close();
    if (th.joinable()) {
        th.join();
    }
    CHECK(rc.load() == 0);

    // --ablate-default: a request that leaves `ablate` out takes the engine's default. A strong direction (scale
    // 1e3) moves the answer, so the default's plumbing is visible in the tokens themselves.
    q4::steer_table big = abl;
    std::fill(big.scale.begin(), big.scale.end(), 1000.0f);
    be->set_steer(big);
    q4::serve_options s_on;
    s_on.n_ctx          = 512;
    s_on.ablate_loaded  = true;
    s_on.ablate_default = true;
    q4::serve_options s_off = s_on;
    s_off.ablate_default    = false;
    const std::vector<std::string> quiet_t   = session_gen(*be, s_off, "GEN 3 " + ids);
    const std::vector<std::string> default_t = session_gen(*be, s_on, "GEN 3 " + ids);
    const std::vector<std::string> keyed_t   = session_gen(*be, s_off, "GEN 3 ablate=1 " + ids);
    CHECK(quiet_t.size() == 3 && default_t.size() == 3 && keyed_t.size() == 3);
    CHECKF(default_t != quiet_t, "ablate_default=1 changed nothing in the answer");
    CHECKF(keyed_t == default_t, "ablate=1 and the default that projects gave different answers");

    // --parallel: one conversation ablating and one not, at once (prompt steps and the batched decode step mixed) =
    // each one's answer alone
    {
        q4::serve_options sp = s_off;
        sp.parallel          = 2;
        pipe_in      pin2;
        pipe_out     pout2, plog2;
        std::istream in2(&pin2);
        std::ostream out2(&pout2), log2(&plog2);
        q4::serve_session sess(*be, sp, in2, out2, log2);
        std::atomic<int>  rc2{-1};
        std::thread       th2([&] { rc2 = sess.run(); });
        pipe_out::line    l2;
        while (pout2.next(l2, 30.0) && l2.text.rfind("READY", 0) != 0) {
        }
        pin2.write("GEN 3 rid=1 ablate=1 " + ids + "\n");
        pin2.write("GEN 3 rid=2 " + ids + "\n");
        std::map<int, std::vector<std::string>> got;
        int dones = 0;
        while (dones < 2 && pout2.next(l2, 120.0)) {
            const std::string & t  = l2.text;
            const size_t        a  = t.find(' ');
            const size_t        b2 = a == std::string::npos ? a : t.find(' ', a + 1);
            if (a == std::string::npos || b2 == std::string::npos) {
                continue;
            }
            const std::string head = t.substr(0, a);
            const int         rid  = std::atoi(t.substr(a + 1, b2 - a - 1).c_str());
            if (head == "T") {
                got[rid].push_back("T " + t.substr(b2 + 1));  // the single path's form: "T <token>"
            } else if (head == "DONE") {
                ++dones;
            } else if (head == "ERR") {
                CHECKF(false, "parallel: %s", t.c_str());
            }
        }
        pin2.write("QUIT\n");
        pin2.close();
        if (th2.joinable()) {
            th2.join();
        }
        CHECK(dones == 2);
        auto toks = [](const std::vector<std::string> & v) {
            std::vector<std::string> o;
            for (const std::string & x : v) {
                const size_t sp1 = x.find(' ');
                const size_t sp2 = x.find(' ', sp1 + 1);
                o.push_back(x.substr(sp1 + 1, sp2 == std::string::npos ? std::string::npos : sp2 - sp1 - 1));
            }
            return o;
        };
        CHECKF(toks(got[1]) == toks(keyed_t), "--parallel: the ablating conversation differs from its answer alone");
        CHECKF(toks(got[2]) == toks(quiet_t), "--parallel: the plain conversation differs from its answer alone");
    }
}

}  // namespace

int main() {
    test_arithmetic();
    test_loader();
    test_ablate_loader();
    test_cpu();
    std::printf("test_steer: %d checks, %d failures\n", g_checks, g_fail);
    return g_fail == 0 ? 0 : 1;
}
