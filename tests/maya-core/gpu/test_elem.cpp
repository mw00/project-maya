// Project Maya - qwen4moe
//
// test_elem.cpp - the elementwise kernels (docs/maya-core/GPU_DESIGN.md 4.7 q4k_swiglu and the other q4_elem_* ops of
// q4_dev_ops::elem; row G5 of section 8):
//   - every op through the launcher, bit for bit (class B) against its CPU twin q4c_elem (q4c_norm.h): row lengths
//     around the work-group size (1 .. 4096 + 32), 1 to 17 rows and the body on grids with fewer work-groups along y
//     than rows (as the launcher's grid has beyond 65535 rows), strides, the merged [gate | up] layout, in place on
//     either input, and special values (zeros, subnormals, huge,
//     infinite and NaN inputs, gate arguments far beyond the sigmoid's range); the values outside the rows stay
//     untouched;
//   - against the CPU reference (q4::ref_engine dumps) on the four F32 tiny models: U(8) (the design names no bar;
//     measured 4) for the shared expert's ffn_swiglu (from ffn_gate, ffn_up) and the routed experts' ffn_moe_swiglu
//     (from ffn_moe_gate, ffn_moe_up);
//   - the launcher's refusals, the kernel checks of rule R4, and on a GPU the time per call at the A35 shapes.
//
// One source for every backend: built as the CPU emulation at widths 16, 32 and 64 (-DQ4_GPU_EMU -DQ4_EMU_WARP=W),
// included by tests/maya-core/sycl/test_elem_sycl.cpp for SYCL, and built with nvcc for a GPU. Run from the
// repository root (or set Q4_TINY_DIR); a missing tiny model fails, unless Q4_TINY_OPTIONAL=1.

#include "gpu/q4k_elem.h"  // q4_gpu.h first: q4_test_util.h's device helpers need it

#if defined(Q4_GPU_SYCL)
#    if !defined(Q4T_LINKED_LAUNCHERS)
#        include "../../../maya-core/sycl/q4s_elem.cpp"
#    endif
#elif defined(Q4_TEST_METAL)  // tests/maya-core/metal/test_elem_metal.cpp: the Metal launchers
#    include "metal/q4t_metal.h"
#else
#    include "../../../maya-core/gpu/q4g_elem.cu"
#endif

#include "q4_gguf.h"
#include "q4_model.h"
#include "q4_ref.h"
#include "q4_test_util.h"
#include "q4c_norm.h"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <memory>
#include <string>
#include <vector>

namespace {

void dev_sync() {
#if defined(Q4_GPU_SYCL)
    q4t::queue().wait_and_throw();
#else
    Q4G_CHECK(Q4G(DeviceSynchronize)());
#endif
}

void elem_queue(const q4a_elem & a) {
#if defined(Q4_GPU_SYCL)
    q4s_elem(q4t::queue(), a);
#else
    q4g_elem((q4g_stream_t) 0, a);
#endif
}

void elem_check_kernels() {
#if defined(Q4_GPU_SYCL)
    q4s_elem_check(q4t::queue());
#else
    q4g_elem_check();
#endif
}

const char * op_name(int op) {
    static const char * names[q4_elem_n_ops] = { "copy",    "scale",   "add",    "mul",
                                                 "silu",    "sigmoid", "swiglu", "mul_sigmoid" };
    return names[op];
}

constexpr float k_sentinel = 3.0e38f;  // the output's initial value: what is outside the rows stays so

// One problem on a host buffer: a and b are views into `buf` (offsets and strides), y a view into buf too (in place)
// or into its own buffer.
struct elem_case {
    int                op = q4_elem_copy, rows = 1, n = 1;
    std::vector<float> buf;          // the inputs (and the output, in place)
    int64_t            off_a = 0, off_b = 0;
    int                lda = 0, ldb = 0, ldy = 0;
    int                in_place = 0;  // 0: own output; 1: y = a; 2: y = b
    float              alpha = 1.0f;
};

size_t y_size(const elem_case & c) {
    return (size_t) c.rows * (size_t) c.ldy;
}

q4a_elem make_args(const elem_case & c, float * base, float * y) {
    q4a_elem a;
    a.op    = c.op;
    a.a     = base + c.off_a;
    a.lda   = c.lda;
    a.b     = q4k_elem_has_b(c.op) ? base + c.off_b : nullptr;
    a.ldb   = c.ldb;
    a.y     = c.in_place == 1 ? base + c.off_a : c.in_place == 2 ? base + c.off_b : y;
    a.ldy   = c.ldy;
    a.rows  = c.rows;
    a.n     = c.n;
    a.alpha = c.alpha;
    return a;
}

std::vector<float> elem_dev(const elem_case & c) {
    q4t::dev_buf<float> buf(c.buf);
    q4t::dev_buf<float> y(c.in_place ? (size_t) 1 : y_size(c));
    if (!c.in_place) {
        y.upload(std::vector<float>(y_size(c), k_sentinel));
    }
    elem_queue(make_args(c, buf.p, y.p));
    dev_sync();
    return c.in_place ? buf.download() : y.download();
}

std::vector<float> elem_cpu(const elem_case & c) {
    std::vector<float> buf = c.buf;
    std::vector<float> y   = c.in_place ? std::vector<float>() : std::vector<float>(y_size(c), k_sentinel);
    q4c_elem(make_args(c, buf.data(), y.data()));
    return c.in_place ? buf : y;
}

// a case of `rows` x `n` with inputs of magnitude around `scale`; layout 0: a and b apart, 1: merged [a | b] rows
// (the [gate | up] layout), 2: padded strides
elem_case make_case(q4t::rng & r, int op, int rows, int n, int layout, int in_place) {
    elem_case c;
    c.op       = op;
    c.rows     = rows;
    c.n        = n;
    c.in_place = in_place;
    c.alpha    = r.uniform(-3.0f, 3.0f);
    if (layout == 1) {
        c.lda   = 2 * n;
        c.ldb   = 2 * n;
        c.off_a = 0;
        c.off_b = n;
        c.buf   = q4t::normal_vec(r, (size_t) rows * 2 * n, 4.0f);
    } else {
        const int pad = layout == 2 ? 5 : 0;
        c.lda         = n + pad;
        c.ldb         = n + 2 * pad;
        c.off_a       = 0;
        c.off_b       = (int64_t) rows * c.lda;
        c.buf         = q4t::normal_vec(r, (size_t) rows * (c.lda + c.ldb), 4.0f);
    }
    c.ldy = in_place == 1 ? c.lda : in_place == 2 ? c.ldb : n + (layout == 2 ? 3 : 0);
    return c;
}

bool run_bits(const std::string & what, const elem_case & c) {
    return q4t::check_bits(what, elem_dev(c), elem_cpu(c));
}

bool tiny_optional() {
    const char * e = std::getenv("Q4_TINY_OPTIONAL");
    return e && std::strcmp(e, "1") == 0;
}

std::unique_ptr<q4::model> load_model(const std::string & variant) {
    const std::string path = q4t::tiny_dir() + "/q4tiny-" + variant + ".gguf";
    if (!std::ifstream(path).good()) {
        if (tiny_optional()) {
            q4t::note("  skipped (Q4_TINY_OPTIONAL=1): no %s\n", path.c_str());
        } else {
            Q4T_CHECK(false, "q4tiny-%s: no %s (generate the tiny models, or set Q4_TINY_OPTIONAL=1)", variant.c_str(),
                      path.c_str());
        }
        return nullptr;
    }
    return q4::model::load(path);
}

// swiglu of two dumps on the device (contiguous, the same shape)
std::vector<float> swiglu_dev(const std::vector<float> & g, const std::vector<float> & u) {
    q4t::dev_buf<float> dg(g), du(u), dy(g.size());
    q4a_elem            a;
    a.op   = q4_elem_swiglu;
    a.a    = dg.p;
    a.lda  = (int) g.size();
    a.b    = du.p;
    a.ldb  = (int) g.size();
    a.y    = dy.p;
    a.ldy  = (int) g.size();
    a.rows = 1;
    a.n    = (int) g.size();
    elem_queue(a);
    dev_sync();
    return dy.download();
}

}  // namespace

Q4T_CASE(canonical) {
    q4t::rng               r(11);
    const std::vector<int> ns    = { 1, 2, 15, 16, 17, 63, 64, 65, 255, 256, 257, 512, 1000, 4096 + 32 };
    const std::vector<int> rowss = { 1, 3, 16, 17 };
    int                    k     = 0;
    for (int op = 0; op < q4_elem_n_ops; ++op) {
        for (int n : ns) {
            const int rows   = n > 1000 ? 3 : rowss[(size_t) (k % (int) rowss.size())];
            const int layout = k % 3;
            const int inpl   = (k / 3) % 3 == 2 ? (q4k_elem_has_b(op) && k % 2 ? 2 : 1) : 0;
            ++k;
            const elem_case c = make_case(r, op, rows, n, layout, inpl);
            run_bits(std::string("elem ") + op_name(op) + " n " + std::to_string(n) + " rows " + std::to_string(rows) +
                         " layout " + std::to_string(layout) + (inpl ? " in place" : ""),
                     c);
        }
    }
}

// the body on a grid whose y is smaller than the rows (the launcher's grid has min(rows, 65535)): the work-groups of
// one y walk the rows by, by + nby, ...
struct elem_small_grid {
    q4a_elem a;

    Q4_DEV void operator()(const q4_item & it, unsigned char * lds) const {
        q4k_elem<q4k_elem_nt, q4_elem_swiglu>(it, lds, a);
    }
};

Q4T_CASE(many_rows) {
    q4t::rng  r(12);
    elem_case c = make_case(r, q4_elem_swiglu, 70, 300, 1, 0);
    for (unsigned gy : { 1u, 3u, 69u }) {
        q4t::dev_buf<float> buf(c.buf);
        q4t::dev_buf<float> y(y_size(c));
        y.upload(std::vector<float>(y_size(c), k_sentinel));
        elem_small_grid f{ make_args(c, buf.p, y.p) };
#if defined(Q4_TEST_METAL)
        (void) f;
        q4t::note("elem small grid: a test kernel, not run on Metal");
        break;
#endif
        if (q4t::launch_ok("elem small grid", f, q4a_elem_groups_x(f.a), gy, 1, q4k_elem_nt)) {
            q4t::check_bits("elem swiglu rows 70 on " + std::to_string(gy) + " work-groups along y", y.download(),
                            elem_cpu(c));
        }
    }
}

Q4T_CASE(special_values) {
#if defined(Q4_TEST_METAL)
    // Apple GPUs flush FP32 subnormals, inputs, intermediates and results, to zero (docs/qwen4moe/GPU_DESIGN.md 5.7):
    // the canonical bits hold wherever no value of the computation is subnormal, which these cases plant on purpose
    q4t::note("special values: subnormal inputs and intermediates are flushed on Metal; not run");
    return;
#endif
    const std::vector<float> sv = { 0.0f,      -0.0f,     1e-45f,    -1e-45f,  1e-38f,   1.0f,     -1.0f,
                                    20.0f,     -20.0f,    88.7f,     -88.7f,   89.0f,    -104.0f,  -103.9f,
                                    200.0f,    -200.0f,   3.4e38f,   -3.4e38f, INFINITY, -INFINITY, NAN };
    const std::vector<float> & svx = sv;
    const int n = (int) svx.size();
    for (int op = 0; op < q4_elem_n_ops; ++op) {
        elem_case c;
        c.op    = op;
        c.rows  = n;  // every pair (a, b) of special values
        c.n     = n;
        c.lda   = n;
        c.ldb   = n;
        c.ldy   = n;
        c.off_a = 0;
        c.off_b = (int64_t) n * n;
        c.alpha = 0.5f;
        c.buf.resize((size_t) 2 * n * n);
        for (int i = 0; i < n; ++i) {
            for (int j = 0; j < n; ++j) {
                c.buf[(size_t) i * n + j]         = svx[(size_t) j];
                c.buf[(size_t) (n + i) * n + j]   = svx[(size_t) i];
            }
        }
        run_bits(std::string("elem ") + op_name(op) + " special values", c);
        c.alpha = INFINITY;
        if (op == q4_elem_scale) {
            run_bits("elem scale by infinity", c);
        }
    }
}

Q4T_CASE(launcher) {
    float dummy[4] = { 0, 0, 0, 0 };
    auto  refused  = [](const q4a_elem & a) {
        try {
            elem_queue(a);
        } catch (const q4::error &) {
            return true;
        }
        return false;
    };
    q4a_elem a;
    a.op   = q4_elem_add;
    a.a    = dummy;
    a.lda  = 2;
    a.b    = dummy + 2;
    a.ldb  = 2;
    a.y    = dummy + 2;
    a.ldy  = 2;
    a.rows = 1;
    a.n    = 2;
    q4a_elem b = a;
    b.op       = q4_elem_n_ops;
    Q4T_CHECK(refused(b), "an unknown op must be refused");
    b   = a;
    b.b = nullptr;
    Q4T_CHECK(refused(b), "a missing b must be refused for add");
    b     = a;
    b.lda = 1;
    Q4T_CHECK(refused(b), "lda < n must be refused");
    b     = a;
    b.ldy = 3;
    Q4T_CHECK(refused(b), "y == b with another stride must be refused");
    b      = a;
    b.rows = 0;
    b.a    = nullptr;
    Q4T_CHECK(!refused(b), "zero rows queue nothing and are not refused");
    bool ok = true;
    try {
        elem_check_kernels();
    } catch (const std::exception & e) {
        ok = false;
        q4t::note("  %s\n", e.what());
    }
    Q4T_CHECK(ok, "the elementwise kernels must pass the work-group check");
}

Q4T_CASE(tiny_models) {
    for (const char * variant : { "full", "split", "sparse", "wide" }) {
        auto m = load_model(variant);
        if (!m) {
            continue;
        }
        q4t::dump_capture cap;
        {
            q4::ref_options opt;
            opt.n_threads = 8;
            q4::ref_engine e(*m, opt);
            cap.attach(e);
            const int32_t        seq = e.seq_new();
            q4t::rng             r(4242);
            std::vector<int32_t> toks(41);
            for (auto & t : toks) {
                t = 1 + (int32_t) (r.next() % 500);
            }
            (void) e.forward_tokens(seq, toks);
            (void) e.forward_tokens(seq, { 7 });
            q4t::dump_capture::detach(e);
        }
        std::vector<float> sh_got, sh_ref, moe_got, moe_ref;
        for (int il = 0; il < (int) m->hp().n_layer; ++il) {
            const auto g  = cap.all("ffn_gate", il);
            const auto u  = cap.all("ffn_up", il);
            const auto s  = cap.all("ffn_swiglu", il);
            const auto mg = cap.all("ffn_moe_gate", il);
            const auto mu = cap.all("ffn_moe_up", il);
            const auto ms = cap.all("ffn_moe_swiglu", il);
            Q4T_CHECK(g.size() == s.size() && u.size() == s.size() && mg.size() == ms.size() && mu.size() == ms.size(),
                      "%s layer %d: swiglu dumps do not pair up", variant, il);
            for (size_t v = 0; v < s.size() && v < g.size() && v < u.size(); ++v) {
                const auto y = swiglu_dev(g[v]->data, u[v]->data);
                sh_got.insert(sh_got.end(), y.begin(), y.end());
                sh_ref.insert(sh_ref.end(), s[v]->data.begin(), s[v]->data.end());
            }
            for (size_t v = 0; v < ms.size() && v < mg.size() && v < mu.size(); ++v) {
                const auto y = swiglu_dev(mg[v]->data, mu[v]->data);
                moe_got.insert(moe_got.end(), y.begin(), y.end());
                moe_ref.insert(moe_ref.end(), ms[v]->data.begin(), ms[v]->data.end());
            }
        }
        const std::string p = std::string("q4tiny-") + variant + " ";
        Q4T_CHECK(!sh_ref.empty() && !moe_ref.empty(), "%s: no swiglu dumps", variant);
        q4t::check_U(p + "ffn_swiglu", sh_got.data(), sh_ref.data(), sh_ref.size(), 8);
        q4t::check_U(p + "ffn_moe_swiglu", moe_got.data(), moe_ref.data(), moe_ref.size(), 8);
    }
}

Q4T_CASE(bench) {
#if defined(Q4_GPU_EMU) || defined(Q4_GPU_SYCL)
    q4t::note("  (no timing under the emulation or SYCL on the CPU)\n");
#else
    struct shape {
        const char * name;
        int          rows, n;
    };
    const std::vector<shape> shapes = {
        { "swiglu T=1 (1 x 512, merged)", 1, 512 },
        { "swiglu T=512 (512 x 512, merged)", 512, 512 },
        { "swiglu 512 x 8192 (merged)", 512, 8192 },
    };
    q4t::rng r(6);
    for (const shape & s : shapes) {
        q4t::dev_buf<float> gu(q4t::normal_vec(r, (size_t) s.rows * 2 * s.n, 1.0f));
        q4t::dev_buf<float> y((size_t) s.rows * s.n);
        q4a_elem            a;
        a.op   = q4_elem_swiglu;
        a.a    = gu.p;
        a.lda  = 2 * s.n;
        a.b    = gu.p + s.n;
        a.ldb  = 2 * s.n;
        a.y    = y.p;
        a.ldy  = s.n;
        a.rows = s.rows;
        a.n    = s.n;
        for (int i = 0; i < 20; ++i) {
            elem_queue(a);
        }
        dev_sync();
        const int  iters = 500;
        const auto t0    = std::chrono::steady_clock::now();
        for (int i = 0; i < iters; ++i) {
            elem_queue(a);
        }
        dev_sync();
        const double us    = q4t::seconds_since(t0) * 1e6 / iters;
        const double bytes = (double) s.rows * s.n * 4.0 * 3.0;
        std::printf("  bench %-36s %8.2f us/call  %7.1f GB/s (gate, up, y once)\n", s.name, us, bytes / us * 1e-3);
    }
#endif
}

int main(int argc, char ** argv) {
    return q4t::run(argc, argv, "test_elem");
}
