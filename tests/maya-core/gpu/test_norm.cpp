// Project Maya - qwen4moe
//
// test_norm.cpp - RMSNorm and its variants and the RoPE rotation on the device (docs/maya-core/GPU_DESIGN.md 4.4, 4.5;
// row G5 of section 8):
//   - q4k_norm through the launcher, bit for bit (class B) against its CPU twin q4c_norm (q4c_norm.h, built on
//     q4_canon.h): row lengths around every segment length of the canonical dot (1 .. 4096 + 32), 1 to 600 rows,
//     each variant (weight, grouped weight, post scale, sigmoid gate, RoPE with several n_rot and rows per RoPE row,
//     strides, in place, everything together) and special values (zero, subnormal, huge, infinite and NaN rows,
//     eps = 0); the values outside the rows stay untouched;
//   - q4k_rope (the rotation alone) bit for bit against q4c_rope, whose rotation is G1's q4_rope_rotate;
//   - against the CPU reference (q4::ref_engine dumps) on the four F32 tiny models, a prompt step and a decode step:
//     U(8) for hc_norm (both mixes of every layer), Qcur_normed and Kcur_normed (k_norm_ulps), U(4) for the GDN
//     output norm, q_conv_predelta and k_conv_predelta (the L2 norm of q_conv / k_conv); the device rotation of
//     Qcur_normed / Kcur_normed with the host's rows (q4_rope_row) equal to the dumps Qcur / Kcur bit for bit; and,
//     measured, the fused norm + RoPE against Qcur / Kcur and the gated norm against final_output;
//   - against llama.cpp's own dumps (tests/maya-core/oracle): hc_norm U(8), q_conv_predelta, k_conv_predelta U(4),
//     final_output U(8) and the fused K norm + IMRoPE (Kcur#0 -> Kcur#1, the host's rows at positions 0, 17, 39)
//     N(1e-6) at the probe rows of batch_probe.q4o; with the every-position dumps of an oracle run also Qcur_normed and
//     Kcur_normed U(8) (a missing file fails when Q4_ORACLE_FULL names its place);
//   - the bar at the A35 widths (2048, 256, 128) on random rows against the reference's arithmetic: U(8), widened from
//     the design's U(4) as 4.0 asks (measured worst 5 at 2048 and 256, 4 at 128 with a weight, 3 without: the FP32
//     canonical sum of squares against the reference's double sum);
//   - the launcher's refusals, the kernel checks of rule R4, and on a GPU the time per call at the A35 shapes.
//
// One source for every backend: built as the CPU emulation at widths 16, 32 and 64 (-DQ4_GPU_EMU -DQ4_EMU_WARP=W),
// included by tests/maya-core/sycl/test_norm_sycl.cpp for SYCL, and built with nvcc for a GPU. Run from the
// repository root (or set Q4_TINY_DIR); a missing tiny model fails, unless Q4_TINY_OPTIONAL=1.

#include "gpu/q4k_norm.h"  // q4_gpu.h first: q4_test_util.h's device helpers need it

#if defined(Q4_GPU_SYCL)
#    if !defined(Q4T_LINKED_LAUNCHERS)
#        include "../../../maya-core/sycl/q4s_norm.cpp"
#    endif
#elif defined(Q4_TEST_METAL)  // tests/maya-core/metal/test_norm_metal.cpp: the Metal launchers
#    include "metal/q4t_metal.h"
#else
#    include "../../../maya-core/gpu/q4g_norm.cu"
#endif

#include "q4_dev_step.h"
#include "q4_gguf.h"
#include "q4_model.h"
#include "q4_quant.h"
#include "q4_ref.h"
#include "q4_test_util.h"
#include "q4c_norm.h"
#include "q4o.h"

#include <algorithm>
#include <chrono>
#include <cinttypes>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <memory>
#include <string>
#include <vector>

// q4k_norm with the barrier-free sum (tile = nullptr), the form a fused kernel may call from code where the work-group
// cannot meet at a barrier: grid (ceil(rows / 16)) of 256 threads, no group-local memory
struct norm_direct {
    q4a_norm a;

    Q4_DEV void operator()(const q4_item & it, unsigned char *) const {
        const int     r    = it.bx() * 16 + q4_group16(it);
        const bool    live = r < a.rows;
        const int64_t rr   = live ? r : 0;
        const float * w    = a.w != nullptr ? a.w + (int64_t) (r % a.w_groups) * a.n : nullptr;
        const float * z    = a.z != nullptr ? a.z + rr * a.ldz : nullptr;
        const float * rope = a.rope != nullptr ? a.rope + (int64_t) (r / a.rope_rows_per) * a.rope_ld : nullptr;
        q4k_norm_row(it, live, a.x + rr * a.ldx, a.n, a.eps, w, a.post, z, rope, a.n_rot,
                     q4k_store_f32{ a.y + rr * a.ldy }, nullptr);
    }
};

namespace {

// ----------------------------------------------------------------------------------------------------------------
// the backend: one launcher call, synchronous

void dev_sync() {
#if defined(Q4_GPU_SYCL)
    q4t::queue().wait_and_throw();
#else
    Q4G_CHECK(Q4G(DeviceSynchronize)());
#endif
}

void norm_queue(const q4a_norm & a) {
#if defined(Q4_GPU_SYCL)
    q4s_norm(q4t::queue(), a);
#else
    q4g_norm((q4g_stream_t) 0, a);
#endif
}

void rope_queue(const q4a_rope & a) {
#if defined(Q4_GPU_SYCL)
    q4s_rope(q4t::queue(), a);
#else
    q4g_rope((q4g_stream_t) 0, a);
#endif
}

void norm_check_kernels() {
#if defined(Q4_GPU_SYCL)
    q4s_norm_check(q4t::queue());
#else
    q4g_norm_check();
#endif
}

// ----------------------------------------------------------------------------------------------------------------
// one norm problem on host vectors, run on the device and on the CPU twin

struct norm_case {
    int                rows = 1, n = 1, ldx = 0, ldy = 0;
    float              eps  = 1e-6f;
    std::vector<float> x;                   // rows * ldx
    std::vector<float> w;                   // w_groups * n, or empty
    int                w_groups = 1;
    float              post     = 1.0f;
    std::vector<float> z;                   // rows * ldz, or empty
    int                ldz = 0;
    std::vector<float> rope;                // ceil(rows / rope_rows_per) * rope_ld, or empty
    int                rope_ld = 0, rope_rows_per = 1, n_rot = 0;
    bool               in_place = false;    // y = x (then ldy = ldx)
};

constexpr float k_sentinel = 3.0e38f;  // the output's initial value: what is outside the rows stays so

size_t y_size(const norm_case & c) {
    return (size_t) c.rows * (size_t) (c.in_place ? c.ldx : c.ldy);
}

std::vector<float> norm_dev(const norm_case & c, bool direct = false) {
    q4t::dev_buf<float> x(c.x);
    q4t::dev_buf<float> y(c.in_place ? (size_t) 0 : y_size(c));
    if (!c.in_place) {
        y.upload(std::vector<float>(y_size(c), k_sentinel));
    }
    q4t::dev_buf<float> w(c.w.empty() ? std::vector<float>{ 0.0f } : c.w);
    q4t::dev_buf<float> z(c.z.empty() ? std::vector<float>{ 0.0f } : c.z);
    q4t::dev_buf<float> rope(c.rope.empty() ? std::vector<float>{ 0.0f } : c.rope);
    q4a_norm            a;
    a.x             = x.p;
    a.ldx           = c.ldx;
    a.y             = c.in_place ? x.p : y.p;
    a.ldy           = c.in_place ? c.ldx : c.ldy;
    a.rows          = c.rows;
    a.n             = c.n;
    a.eps           = c.eps;
    a.w             = c.w.empty() ? nullptr : w.p;
    a.w_groups      = c.w_groups;
    a.post          = c.post;
    a.z             = c.z.empty() ? nullptr : z.p;
    a.ldz           = c.ldz;
    a.rope          = c.rope.empty() ? nullptr : rope.p;
    a.rope_ld       = c.rope_ld;
    a.rope_rows_per = c.rope_rows_per;
    a.n_rot         = c.n_rot;
#if defined(Q4_TEST_METAL)
    direct = false;  // a test kernel does not run on Metal: the launcher's entry point instead
#endif
    if (direct) {
        q4t::launch_ok("norm direct", norm_direct{ a }, (unsigned) ((c.rows + 15) / 16), 1, 1, 256, 0);
    } else {
        norm_queue(a);
        dev_sync();
    }
    return c.in_place ? x.download() : y.download();
}

std::vector<float> norm_cpu(const norm_case & c) {
    std::vector<float> x = c.x;
    std::vector<float> y = c.in_place ? std::vector<float>() : std::vector<float>(y_size(c), k_sentinel);
    q4a_norm           a;
    a.x             = x.data();
    a.ldx           = c.ldx;
    a.y             = c.in_place ? x.data() : y.data();
    a.ldy           = c.in_place ? c.ldx : c.ldy;
    a.rows          = c.rows;
    a.n             = c.n;
    a.eps           = c.eps;
    a.w             = c.w.empty() ? nullptr : c.w.data();
    a.w_groups      = c.w_groups;
    a.post          = c.post;
    a.z             = c.z.empty() ? nullptr : c.z.data();
    a.ldz           = c.ldz;
    a.rope          = c.rope.empty() ? nullptr : c.rope.data();
    a.rope_ld       = c.rope_ld;
    a.rope_rows_per = c.rope_rows_per;
    a.n_rot         = c.n_rot;
    q4c_norm(a);
    return c.in_place ? x : y;
}

// RoPE rows of n_rot floats: random (cos, sin)-like pairs. Any values work for the bit comparison; no libm call, so
// the inputs, and the hashes of the expected values, are the same whatever compiler built the test.
std::vector<float> random_rope(q4t::rng & r, int n_rows, int ld, int n_rot) {
    std::vector<float> v((size_t) n_rows * (size_t) ld, 0.0f);
    for (int i = 0; i < n_rows; ++i) {
        for (int p = 0; p < n_rot / 2; ++p) {
            v[(size_t) i * ld + 2 * p]     = r.uniform(-1.5f, 1.5f);
            v[(size_t) i * ld + 2 * p + 1] = r.uniform(-1.5f, 1.5f);
        }
    }
    return v;
}

// variants of the canonical cases
enum variant { v_plain, v_w, v_wgroups, v_post, v_gated, v_rope, v_rope_per, v_stride, v_inplace, v_all, v_count };

const char * variant_name(int v) {
    static const char * names[v_count] = { "plain", "w", "w_groups", "post", "gated", "rope", "rope_per", "stride",
                                           "in_place", "all" };
    return names[v];
}

norm_case make_case(q4t::rng & r, int v, int rows, int n) {
    norm_case c;
    c.rows = rows;
    c.n    = n;
    c.ldx  = n;
    c.ldy  = n;
    c.eps  = 1e-6f;
    if (v == v_stride || v == v_all) {
        c.ldx = n + 3;
        c.ldy = n + 5;
    }
    c.in_place = v == v_inplace || v == v_all;
    if (c.in_place) {
        c.ldy = c.ldx;
    }
    c.x = q4t::normal_vec(r, (size_t) rows * (size_t) c.ldx, r.log_uniform(-3, 3));
    if (v == v_w || v == v_gated || v == v_rope || v == v_all) {
        c.w = q4t::normal_vec(r, (size_t) n, 1.0f);
    }
    if (v == v_wgroups || v == v_all) {
        c.w_groups = v == v_all ? 2 : 4;
        c.w        = q4t::normal_vec(r, (size_t) c.w_groups * (size_t) n, 1.0f);
    }
    if (v == v_post || v == v_all) {
        c.eps  = 1e-6f / (float) n;
        c.post = 1.0f / std::sqrt((float) n);
    }
    if (v == v_gated || v == v_all) {
        c.ldz = n + (v == v_all ? 7 : 0);
        c.z   = q4t::normal_vec(r, (size_t) rows * (size_t) c.ldz, 3.0f);
    }
    if (v == v_rope || v == v_rope_per || v == v_all) {
        int n_rot = n - n % 2;
        if (v == v_rope_per) {
            n_rot = (n / 4) * 2;  // half of the values rotated, the rest copied
        } else if (v == v_all) {
            n_rot = n >= 16 ? 16 : n - n % 2;
        }
        c.n_rot         = n_rot;
        c.rope_rows_per = v == v_rope ? 1 : 3;
        c.rope_ld       = n_rot + (v == v_all ? 2 : 0);
        const int nr    = (rows + c.rope_rows_per - 1) / c.rope_rows_per;
        c.rope          = random_rope(r, nr, c.rope_ld < 1 ? 1 : c.rope_ld, n_rot);
    }
    return c;
}

bool run_bits(const std::string & what, const norm_case & c) {
    const std::vector<float> got  = norm_dev(c);
    const std::vector<float> want = norm_cpu(c);
    return q4t::check_bits(what, got, want);
}

// ----------------------------------------------------------------------------------------------------------------
// the tiny models: a prompt step and a decode step of the reference with its dumps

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

// every value of a (small) tensor as FP32
std::vector<float> tensor_values(const q4::gguf_tensor * t) {
    std::vector<float> v;
    if (t == nullptr) {
        return v;
    }
    const int64_t  n0 = t->ne[0];
    const int64_t  nr = t->nrows();
    const uint64_t rb = q4::row_bytes(t->type, n0);
    v.resize((size_t) (n0 * nr));
    for (int64_t r = 0; r < nr; ++r) {
        q4::dequantize_row(t->type, t->data + (uint64_t) r * rb, v.data() + r * n0, n0);
    }
    return v;
}

constexpr int k_prompt = 41;  // the prompt step's tokens (one micro-batch); then one decode step

// the bar of the weighted RMSNorms at E and hd widths (hc_norm, Qcur_normed, Kcur_normed) against a reference that
// sums the squares in double: U(8), the design's U(4) widened by the measurement at the A35 widths (case a35_widths:
// worst 5 at E 2048 and at hd 256); the tiny models' dumps reach 4. The 128-wide norms (L2, GDN output) keep U(4).
constexpr double k_norm_ulps = 8;

// runs the reference over the prompt and one more token, capturing every dump
void run_reference(const q4::model & m, q4t::dump_capture & cap) {
    q4::ref_options opt;
    opt.n_threads = 8;
    q4::ref_engine e(m, opt);
    cap.attach(e);
    const int32_t        seq = e.seq_new();
    q4t::rng             r(4242);
    std::vector<int32_t> toks((size_t) k_prompt);
    for (auto & t : toks) {
        t = 1 + (int32_t) (r.next() % 500);
    }
    (void) e.forward_tokens(seq, toks);
    (void) e.forward_tokens(seq, { 7 });
    q4t::dump_capture::detach(e);
}

// a dump's values on the device, normed by a q4a_norm whose x, y, z are filled in here (rows of n contiguous values)
std::vector<float> norm_dump_dev(const std::vector<float> & x, q4a_norm a, const std::vector<float> & w,
                                 const std::vector<float> * z, const std::vector<float> * rope) {
    q4t::dev_buf<float> dx(x);
    q4t::dev_buf<float> dy(x.size());
    q4t::dev_buf<float> dw(w.empty() ? std::vector<float>{ 0.0f } : w);
    q4t::dev_buf<float> dz(z ? *z : std::vector<float>{ 0.0f });
    q4t::dev_buf<float> dr(rope ? *rope : std::vector<float>{ 0.0f });
    a.x    = dx.p;
    a.ldx  = a.n;
    a.y    = dy.p;
    a.ldy  = a.n;
    a.w    = w.empty() ? nullptr : dw.p;
    a.z    = z ? dz.p : nullptr;
    a.ldz  = z ? a.n : 0;
    a.rope = rope ? dr.p : nullptr;
    norm_queue(a);
    dev_sync();
    return dy.download();
}

std::vector<float> rope_dump_dev(const std::vector<float> & x, int n, int rows_per, const std::vector<float> & rope,
                                 int n_rot) {
    q4t::dev_buf<float> dx(x);
    q4t::dev_buf<float> dy(x.size());
    q4t::dev_buf<float> dr(rope);
    q4a_rope            a;
    a.x             = dx.p;
    a.ldx           = n;
    a.y             = dy.p;
    a.ldy           = n;
    a.rows          = (int) (x.size() / (size_t) n);
    a.n             = n;
    a.rope          = dr.p;
    a.rope_ld       = n_rot;
    a.rope_rows_per = rows_per;
    a.n_rot         = n_rot;
    rope_queue(a);
    dev_sync();
    return dy.download();
}

// collects (device, reference) pairs of one comparison over many layers and steps
struct pairs {
    std::vector<float> got, ref;

    void add(const std::vector<float> & g, const std::vector<float> & r) {
        got.insert(got.end(), g.begin(), g.end());
        ref.insert(ref.end(), r.begin(), r.end());
    }
};

const std::vector<float> & dump_at(const q4t::dump_capture & cap, const char * name, int layer, size_t i) {
    const auto all = cap.all(name, layer);
    if (i >= all.size()) {
        throw std::runtime_error(std::string("no dump ") + name + " layer " + std::to_string(layer) + " #" +
                                 std::to_string(i));
    }
    return all[i]->data;
}

int64_t dump_ne(const q4t::dump_capture & cap, const char * name, int layer, size_t i, int d) {
    return cap.all(name, layer).at(i)->ne[d];
}

}  // namespace

// ----------------------------------------------------------------------------------------------------------------
// class B against the CPU twins

Q4T_CASE(canonical) {
    q4t::rng                r(17);
    const std::vector<int>  ns    = { 1, 2, 3, 15, 16, 17, 31, 32, 33, 64, 96, 128, 255, 256, 512, 2048, 4096 + 32 };
    const std::vector<int>  rowss = { 1, 16, 17, 33, 7 };
    int                     k     = 0;
    for (int v = 0; v < v_count; ++v) {
        for (int n : ns) {
            const int rows = n >= 2048 ? 17 : rowss[(size_t) (k++ % (int) rowss.size())];
            if (v == v_wgroups && rows < 4) {
                continue;
            }
            const norm_case c = make_case(r, v, rows, n);
            run_bits(std::string("norm ") + variant_name(v) + " n " + std::to_string(n) + " rows " +
                         std::to_string(rows),
                     c);
        }
    }
    // many rows: grids of several work-groups, the last one partly empty
    for (int v : { (int) v_plain, (int) v_all }) {
        const norm_case c = make_case(r, v, 600, 64);
        run_bits(std::string("norm ") + variant_name(v) + " n 64 rows 600", c);
    }
    // the barrier-free form of the sum (q4k_norm_row with tile = nullptr): the same bits
    for (int n : { 1, 17, 33, 96, 256, 600, 2048 }) {
        for (int v : { (int) v_plain, (int) v_all }) {
            const norm_case c = make_case(r, v, 17, n);
            q4t::check_bits(std::string("norm direct ") + variant_name(v) + " n " + std::to_string(n) + " rows 17",
                            norm_dev(c, true), norm_cpu(c));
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
    q4t::rng  r(23);
    const int n = 48, rows = 10;
    norm_case c;
    c.rows = rows;
    c.n    = n;
    c.ldx  = n;
    c.ldy  = n;
    c.w    = q4t::normal_vec(r, (size_t) n, 1.0f);
    c.x    = q4t::normal_vec(r, (size_t) rows * n, 1.0f);
    float * x = c.x.data();
    for (int i = 0; i < n; ++i) {
        x[0 * n + i] = 0.0f;                                  // zero row: scale = 1/sqrt(eps)
        x[1 * n + i] = (i % 2 ? -1.0f : 1.0f) * 1e-41f;       // subnormal squares underflow
        x[2 * n + i] = 3e19f;                                 // the squares sum to infinity: scale 0
        x[5 * n + i] = 1e-20f * (float) (i + 1);              // tiny but normal
    }
    x[3 * n + 7]  = INFINITY;                                 // an infinity: NaN where inf * 0
    x[4 * n + 11] = NAN;                                      // a NaN row
    x[6 * n + 0]  = -0.0f;
    x[7 * n + 3]  = 3.4e38f;                                  // one huge value
    run_bits("norm special values eps 1e-6", c);
    c.eps = 0.0f;                                             // eps 0 on the zero row: 0 * inf = NaN
    run_bits("norm special values eps 0", c);
    c.z = q4t::normal_vec(r, (size_t) rows * n, 30.0f);       // gate arguments far beyond the sigmoid's range
    c.ldz = n;
    c.z[5]  = INFINITY;
    c.z[6]  = -INFINITY;
    c.z[7]  = NAN;
    c.z[8]  = 200.0f;
    c.z[9]  = -200.0f;
    c.eps   = 1e-6f;
    run_bits("norm special values gated", c);
}

Q4T_CASE(rope) {
    q4t::rng r(31);
    struct shape {
        int rows, n, n_rot, rows_per, ldx_pad, ldy_pad;
        bool in_place;
    };
    const std::vector<shape> shapes = {
        { 1, 2, 2, 1, 0, 0, false },      { 7, 16, 16, 1, 0, 0, false },  { 17, 32, 16, 4, 1, 3, false },
        { 33, 256, 64, 16, 256, 0, false }, { 64, 256, 64, 2, 0, 0, true }, { 5, 9, 0, 1, 0, 0, false },
        { 600, 128, 128, 3, 0, 0, true }, { 3, 4096 + 32, 64, 1, 0, 0, false },
    };
    for (const shape & s : shapes) {
        const int          ldx = s.n + s.ldx_pad, ldy = s.in_place ? ldx : s.n + s.ldy_pad;
        const int          nr  = (s.rows + s.rows_per - 1) / s.rows_per;
        std::vector<float> x   = q4t::normal_vec(r, (size_t) s.rows * ldx, 2.0f);
        std::vector<float> rp  = random_rope(r, nr, s.n_rot > 0 ? s.n_rot : 1, s.n_rot);
        // device
        q4t::dev_buf<float> dx(x), dy(s.in_place ? (size_t) 1 : (size_t) s.rows * ldy), dr(rp);
        if (!s.in_place) {
            dy.upload(std::vector<float>((size_t) s.rows * ldy, k_sentinel));
        }
        q4a_rope a;
        a.x             = dx.p;
        a.ldx           = ldx;
        a.y             = s.in_place ? dx.p : dy.p;
        a.ldy           = ldy;
        a.rows          = s.rows;
        a.n             = s.n;
        a.rope          = dr.p;
        a.rope_ld       = s.n_rot > 0 ? s.n_rot : 1;
        a.rope_rows_per = s.rows_per;
        a.n_rot         = s.n_rot;
        rope_queue(a);
        dev_sync();
        const std::vector<float> got = s.in_place ? dx.download() : dy.download();
        // CPU twin
        std::vector<float> hx = x, hy = s.in_place ? std::vector<float>() : std::vector<float>((size_t) s.rows * ldy,
                                                                                                k_sentinel);
        q4a_rope h = a;
        h.x        = hx.data();
        h.y        = s.in_place ? hx.data() : hy.data();
        h.rope     = rp.data();
        q4c_rope(h);
        q4t::check_bits("rope rows " + std::to_string(s.rows) + " n " + std::to_string(s.n) + " n_rot " +
                            std::to_string(s.n_rot) + (s.in_place ? " in place" : ""),
                        got, s.in_place ? hx : hy);
    }
}

// the rotation's body on a grid whose y is smaller than the rows (the launcher's grid has min(rows, 65535))
struct rope_small_grid {
    q4a_rope a;

    Q4_DEV void operator()(const q4_item & it, unsigned char * lds) const { q4k_rope<q4k_norm_nt>(it, lds, a); }
};

Q4T_CASE(rope_rows_walk) {
    q4t::rng                 r(37);
    const int                rows = 70, n = 48, n_rot = 32, per = 2;
    const std::vector<float> x    = q4t::normal_vec(r, (size_t) rows * n, 1.0f);
    const std::vector<float> rp   = random_rope(r, rows / per, n_rot, n_rot);
    std::vector<float>       hx   = x, hy((size_t) rows * n, k_sentinel);
    q4a_rope                 h;
    h.x             = hx.data();
    h.ldx           = n;
    h.y             = hy.data();
    h.ldy           = n;
    h.rows          = rows;
    h.n             = n;
    h.rope          = rp.data();
    h.rope_ld       = n_rot;
    h.rope_rows_per = per;
    h.n_rot         = n_rot;
    q4c_rope(h);
    for (unsigned gy : { 1u, 3u, 69u }) {
        q4t::dev_buf<float> dx(x), dy(hy.size()), dr(rp);
        dy.upload(std::vector<float>(hy.size(), k_sentinel));
        rope_small_grid f{ h };
        f.a.x    = dx.p;
        f.a.y    = dy.p;
        f.a.rope = dr.p;
#if defined(Q4_TEST_METAL)
        (void) f;
        q4t::note("rope small grid: a test kernel, not run on Metal");
        break;
#endif
        if (q4t::launch_ok("rope small grid", f, q4a_rope_groups_x(f.a), gy, 1, q4k_norm_nt)) {
            q4t::check_bits("rope rows 70 on " + std::to_string(gy) + " work-groups along y", dy.download(), hy);
        }
    }
}

Q4T_CASE(launcher) {
    // refusals before anything is queued
    float     dummy[4] = { 0, 0, 0, 0 };
    auto      refused  = [](const q4a_norm & a) {
        try {
            norm_queue(a);
        } catch (const q4::error &) {
            return true;
        }
        return false;
    };
    q4a_norm a;
    a.x    = dummy;
    a.y    = dummy + 2;
    a.ldx  = 2;
    a.ldy  = 2;
    a.rows = 1;
    a.n    = 2;
    q4a_norm b = a;
    b.n        = 0;
    Q4T_CHECK(refused(b), "n = 0 must be refused");
    b     = a;
    b.ldx = 1;
    Q4T_CHECK(refused(b), "ldx < n must be refused");
    b      = a;
    b.rope = dummy;
    b.n_rot = 3;
    Q4T_CHECK(refused(b), "odd n_rot must be refused");
    b       = a;
    b.rope  = dummy;
    b.n_rot = 2;
    b.rope_rows_per = 0;
    Q4T_CHECK(refused(b), "rope_rows_per 0 must be refused");
    b          = a;
    b.w        = dummy;
    b.w_groups = 0;
    Q4T_CHECK(refused(b), "w_groups 0 must be refused");
    b     = a;
    b.y   = dummy;
    b.ldy = 3;
    b.ldx = 2;
    Q4T_CHECK(refused(b), "in place with another stride must be refused");
    b      = a;
    b.rows = 0;
    b.x    = nullptr;
    Q4T_CHECK(!refused(b), "zero rows queue nothing and are not refused");
    q4a_rope ra;
    ra.x    = dummy;
    ra.y    = dummy;
    ra.ldx  = 2;
    ra.ldy  = 2;
    ra.rows = 1;
    ra.n    = 2;
    ra.n_rot = 2;
    bool rope_refused = false;
    try {
        rope_queue(ra);  // no rope rows
    } catch (const q4::error &) {
        rope_refused = true;
    }
    Q4T_CHECK(rope_refused, "a rotation without rows must be refused");
    // the kernel checks of rule R4 pass on this device
    bool ok = true;
    try {
        norm_check_kernels();
    } catch (const std::exception & e) {
        ok = false;
        q4t::note("  %s\n", e.what());
    }
    Q4T_CHECK(ok, "the norm kernels must pass the work-group check");
}

// ----------------------------------------------------------------------------------------------------------------
// against the reference's dumps on the tiny models

// Under AddressSanitizer the emulation runs every GPU thread as an OS thread, so the hundreds of small launches of
// the dump comparisons take minutes: there, one model (and only the committed llama.cpp dumps) keep the kernels'
// memory checked, and the numbers are checked by the plain builds.
#if defined(__SANITIZE_ADDRESS__)
constexpr bool k_sanitized = true;
#else
constexpr bool k_sanitized = false;
#endif

Q4T_CASE(tiny_models) {
    for (const char * variant : { "full", "split", "sparse", "wide" }) {
        if (k_sanitized && std::strcmp(variant, "full") != 0) {
            continue;
        }
        auto m = load_model(variant);
        if (!m) {
            continue;
        }
        const q4::hparams & hp  = m->hp();
        const float         eps = hp.f_norm_rms_eps;
        q4t::dump_capture   cap;
        run_reference(*m, cap);
        const q4_rope_params rp = q4_rope_params_of(*m);

        pairs hc_norm, q_normed, k_normed, gdn_norm, q_pre, k_pre, final_out, q_fused, k_fused;
        pairs q_rot, k_rot;
        const int n_embd = (int) hp.n_embd;
        for (int il = 0; il < (int) hp.n_layer; ++il) {
            const q4::layer_tensors & lt     = m->w().layers[(size_t) il];
            const int                 visits = cap.visits(il);
            int                       n0     = 0;  // position of the visit's first token
            for (int v = 0; v < visits; ++v) {
                // hyper-connection norms: the attention mix reads the residual entering the layer (hc_init or the
                // previous layer's l_last; a PLE layer changes it first without a dump: skipped), the FFN mix reads
                // the attention's hc_combine
                const auto  hcw_a = tensor_values(lt.hc_attn_norm);
                const auto  hcw_f = tensor_values(lt.hc_ffn_norm);
                for (int mix = 0; mix < 2; ++mix) {
                    const std::vector<float> * in = nullptr;
                    if (mix == 1) {
                        in = &dump_at(cap, "hc_combine", il, (size_t) v);
                    } else if (!hp.is_ple[(size_t) il]) {
                        in = il == 0 ? &dump_at(cap, "hc_init", -1, (size_t) v) : &dump_at(cap, "l_last", il - 1, (size_t) v);
                    }
                    if (in == nullptr) {
                        continue;
                    }
                    const auto & w   = mix == 0 ? hcw_a : hcw_f;
                    q4a_norm     a;
                    a.rows     = (int) (in->size() / (size_t) n_embd);
                    a.n        = n_embd;
                    a.eps      = eps;
                    a.w_groups = (int) (w.size() / (size_t) n_embd);
                    hc_norm.add(norm_dump_dev(*in, a, w, nullptr, nullptr),
                                dump_at(cap, "hc_norm", il, (size_t) (2 * v + mix)));
                }
                const int T = (int) dump_ne(cap, "hc_combine", il, (size_t) v, 2);
                if (!hp.is_recr[(size_t) il]) {
                    // attention: q and k per-head norms, the rotation, and the two fused
                    const int  hd  = (int) dump_ne(cap, "Qcur_reshaped", il, (size_t) v, 0);
                    const int  nh  = (int) dump_ne(cap, "Qcur_reshaped", il, (size_t) v, 1);
                    const int  nkv = (int) dump_ne(cap, "Kcur_normed", il, (size_t) v, 1);
                    const auto qw  = tensor_values(lt.attn_q_norm);
                    const auto kw  = tensor_values(lt.attn_k_norm);
                    std::vector<float> rows((size_t) T * (size_t) rp.n_rot);
                    for (int t = 0; t < T; ++t) {
                        const int32_t p     = n0 + t;
                        int32_t       pin[4] = { p, p, p, 0 }, pr[4];
                        q4_input_pos(rp, false, pin, pr);
                        q4_rope_row(rp, pr, rows.data() + (size_t) t * rp.n_rot);
                    }
                    q4a_norm a;
                    a.rows = nh * T;
                    a.n    = hd;
                    a.eps  = eps;
                    q_normed.add(norm_dump_dev(dump_at(cap, "Qcur_reshaped", il, (size_t) v), a, qw, nullptr, nullptr),
                                 dump_at(cap, "Qcur_normed", il, (size_t) v));
                    q4a_norm ar      = a;
                    ar.rope_ld       = rp.n_rot;
                    ar.rope_rows_per = nh;
                    ar.n_rot         = rp.n_rot;
                    q_fused.add(norm_dump_dev(dump_at(cap, "Qcur_reshaped", il, (size_t) v), ar, qw, nullptr, &rows),
                                dump_at(cap, "Qcur", il, (size_t) v));
                    q_rot.add(rope_dump_dev(dump_at(cap, "Qcur_normed", il, (size_t) v), hd, nh, rows, rp.n_rot),
                              dump_at(cap, "Qcur", il, (size_t) v));
                    a.rows = nkv * T;
                    k_normed.add(norm_dump_dev(dump_at(cap, "Kcur", il, (size_t) (2 * v)), a, kw, nullptr, nullptr),
                                 dump_at(cap, "Kcur_normed", il, (size_t) v));
                    ar.rows          = nkv * T;
                    ar.rope_rows_per = nkv;
                    k_fused.add(norm_dump_dev(dump_at(cap, "Kcur", il, (size_t) (2 * v)), ar, kw, nullptr, &rows),
                                dump_at(cap, "Kcur", il, (size_t) (2 * v + 1)));
                    k_rot.add(rope_dump_dev(dump_at(cap, "Kcur_normed", il, (size_t) v), hd, nkv, rows, rp.n_rot),
                              dump_at(cap, "Kcur", il, (size_t) (2 * v + 1)));
                } else {
                    // GDN: the L2 norms of q and k (eps / S, then * 1/sqrt(S)) and the gated output norm
                    const int S  = (int) dump_ne(cap, "q_conv", il, (size_t) v, 0);
                    const int Hv = (int) dump_ne(cap, "attn_output", il, (size_t) v, 1);
                    q4a_norm  l2;
                    l2.n    = S;
                    l2.eps  = eps / (float) S;
                    l2.post = 1.0f / std::sqrt((float) S);
                    const auto & qc = dump_at(cap, "q_conv", il, (size_t) v);
                    const auto & kc = dump_at(cap, "k_conv", il, (size_t) v);
                    l2.rows         = (int) (qc.size() / (size_t) S);
                    q_pre.add(norm_dump_dev(qc, l2, {}, nullptr, nullptr),
                              dump_at(cap, "q_conv_predelta", il, (size_t) v));
                    l2.rows = (int) (kc.size() / (size_t) S);
                    k_pre.add(norm_dump_dev(kc, l2, {}, nullptr, nullptr),
                              dump_at(cap, "k_conv_predelta", il, (size_t) v));
                    const auto & o    = dump_at(cap, "attn_output", il, (size_t) v);
                    const auto   gdn  = cap.all("norm", il);
                    Q4T_CHECK(gdn.size() == (size_t) visits && gdn[(size_t) v]->ne[0] == S && gdn[(size_t) v]->ne[1] == Hv,
                              "%s layer %d: the GDN layer's norm dumps are not one [S][Hv][T] per step", variant, il);
                    q4a_norm g;
                    g.rows = Hv * T;
                    g.n    = S;
                    g.eps  = eps;
                    gdn_norm.add(norm_dump_dev(o, g, {}, nullptr, nullptr), gdn[(size_t) v]->data);
                    const auto sw = tensor_values(lt.ssm_norm);
                    final_out.add(norm_dump_dev(o, g, sw, &dump_at(cap, "z", il, (size_t) v), nullptr),
                                  dump_at(cap, "final_output", il, (size_t) v));
                }
                n0 += T;
            }
        }
        const std::string p = std::string("q4tiny-") + variant + " ";
        Q4T_CHECK(!hc_norm.ref.empty() && !q_normed.ref.empty() && !gdn_norm.ref.empty() && !q_pre.ref.empty(),
                  "%s: a dump kind was not found", variant);
        q4t::check_U(p + "hc_norm", hc_norm.got.data(), hc_norm.ref.data(), hc_norm.ref.size(), k_norm_ulps);
        q4t::check_U(p + "Qcur_normed", q_normed.got.data(), q_normed.ref.data(), q_normed.ref.size(), k_norm_ulps);
        q4t::check_U(p + "Kcur_normed", k_normed.got.data(), k_normed.ref.data(), k_normed.ref.size(), k_norm_ulps);
        q4t::check_U(p + "GDN output norm", gdn_norm.got.data(), gdn_norm.ref.data(), gdn_norm.ref.size(), 4);
        q4t::check_U(p + "q_conv_predelta", q_pre.got.data(), q_pre.ref.data(), q_pre.ref.size(), 4);
        q4t::check_U(p + "k_conv_predelta", k_pre.got.data(), k_pre.ref.data(), k_pre.ref.size(), 4);
        q4t::check_bits(p + "Qcur (rotation of Qcur_normed)", q_rot.got, q_rot.ref);
        q4t::check_bits(p + "Kcur (rotation of Kcur_normed)", k_rot.got, k_rot.ref);
        q4t::check_N(p + "Qcur (norm + RoPE fused)", q_fused.got.data(), q_fused.ref.data(), q_fused.ref.size(), 1e-6);
        q4t::check_N(p + "Kcur (norm + RoPE fused)", k_fused.got.data(), k_fused.ref.data(), k_fused.ref.size(), 1e-6);
        q4t::check_U(p + "final_output (gated norm)", final_out.got.data(), final_out.ref.data(), final_out.ref.size(),
                     8);
    }
}

// ----------------------------------------------------------------------------------------------------------------
// against llama.cpp's own dumps (tests/maya-core/oracle, written by tools/qwen4/oracle from libllama): the committed
// batch_probe.q4o of full and sparse (3 probe rows: hc_norm and its inputs, conv_output_silu and the L2 norms of its
// q / k channels, the GDN core output, z and final_output), and, when present, the run's every-position dumps
// (bench/qwen4moe/oracle/q4tiny-<v>/batch.q4o, outside git; or $Q4_ORACLE_FULL/q4tiny-<v>/batch.q4o), which also
// hold Qcur_reshaped -> Qcur_normed and Kcur#0 -> Kcur_normed. llama.cpp's CPU backend fuses RMS_NORM with the
// following MUL; the bars are the same as against the CPU reference.

namespace {

struct oracle_pairs {
    pairs hc_norm, q_pre, k_pre, final_out, q_normed, k_normed, k_fused;
};

void oracle_compare(const q4::model & m, const q4o::file & f, oracle_pairs & out) {
    const q4::hparams & hp     = m.hp();
    const float         eps    = hp.f_norm_rms_eps;
    const int           n_embd = (int) hp.n_embd;
    // the host's RoPE rows (q4_rope_row, the real sections) at the file's positions: the probe rows or every row
    const q4_rope_params rp  = q4_rope_params_of(m);
    const q4o::record *  pos = f.find("probe_positions") != nullptr ? f.find("probe_positions") : f.find("positions");
    std::vector<float>   rope_rows;
    if (pos != nullptr) {
        const std::vector<int32_t> ps = pos->i32();
        rope_rows.resize(ps.size() * (size_t) rp.n_rot);
        for (size_t t = 0; t < ps.size(); ++t) {
            int32_t pin[4] = { ps[t], ps[t], ps[t], 0 }, pr[4];
            q4_input_pos(rp, false, pin, pr);
            q4_rope_row(rp, pr, rope_rows.data() + t * (size_t) rp.n_rot);
        }
    }
    for (int il = 0; il < (int) hp.n_layer; ++il) {
        const q4::layer_tensors & lt = m.w().layers[(size_t) il];
        const std::string         L  = "-" + std::to_string(il);
        for (int mix = 0; mix < 2; ++mix) {
            const q4o::record * in = nullptr;
            if (mix == 1) {
                in = f.find("hc_combine" + L);
            } else if (!hp.is_ple[(size_t) il]) {
                in = il == 0 ? f.find("hc_init") : f.find("l_last-" + std::to_string(il - 1));
            }
            const q4o::record * want = f.find("hc_norm" + L + "#" + std::to_string(mix));
            if (in == nullptr || want == nullptr) {
                continue;
            }
            const auto w = tensor_values(mix == 0 ? lt.hc_attn_norm : lt.hc_ffn_norm);
            const auto x = in->f32();
            q4a_norm   a;
            a.rows     = (int) (x.size() / (size_t) n_embd);
            a.n        = n_embd;
            a.eps      = eps;
            a.w_groups = (int) (w.size() / (size_t) n_embd);
            out.hc_norm.add(norm_dump_dev(x, a, w, nullptr, nullptr), want->f32());
        }
        const q4o::record * conv = f.find("conv_output_silu" + L);
        const q4o::record * qpd  = f.find("q_conv_predelta" + L);
        const q4o::record * kpd  = f.find("k_conv_predelta" + L);
        if (conv != nullptr && qpd != nullptr && kpd != nullptr && qpd->ndim() == 3) {
            const int  T  = (int) conv->dims[0];
            const int  cd = (int) conv->dims[1];
            const int  Hk = (int) qpd->dims[1];
            const int  S  = (int) qpd->dims[2];
            const auto c  = conv->f32();
            for (int which = 0; which < 2; ++which) {  // q: channels 0 .. kd - 1, k: kd .. 2 kd - 1
                std::vector<float> x((size_t) T * Hk * S);
                for (int t = 0; t < T; ++t) {
                    std::copy(c.begin() + (size_t) t * cd + (size_t) which * Hk * S,
                              c.begin() + (size_t) t * cd + (size_t) (which + 1) * Hk * S, x.begin() + (size_t) t * Hk * S);
                }
                q4a_norm l2;
                l2.rows = T * Hk;
                l2.n    = S;
                l2.eps  = eps / (float) S;
                l2.post = 1.0f / std::sqrt((float) S);
                (which == 0 ? out.q_pre : out.k_pre)
                    .add(norm_dump_dev(x, l2, {}, nullptr, nullptr), (which == 0 ? qpd : kpd)->f32());
            }
        }
        const q4o::record * o  = f.find("attn_output" + L);
        const q4o::record * z  = f.find("z" + L);
        const q4o::record * fo = f.find("final_output" + L);
        if (hp.is_recr[(size_t) il] && o != nullptr && z != nullptr && fo != nullptr && o->ndim() == 3) {
            q4a_norm g;
            g.n         = (int) o->dims[2];
            g.rows      = (int) (o->numel() / (uint64_t) g.n);
            g.eps       = eps;
            const auto zv = z->f32();
            out.final_out.add(norm_dump_dev(o->f32(), g, tensor_values(lt.ssm_norm), &zv, nullptr), fo->f32());
        }
        const q4o::record * qr = f.find("Qcur_reshaped" + L);
        const q4o::record * qn = f.find("Qcur_normed" + L);
        const q4o::record * kr = f.find("Kcur" + L + "#0");
        const q4o::record * kn = f.find("Kcur_normed" + L);
        if (qr != nullptr && qn != nullptr && kr != nullptr && kn != nullptr && qn->ndim() == 3) {
            q4a_norm a;
            a.n    = (int) qn->dims[2];
            a.eps  = eps;
            a.rows = (int) (qn->numel() / (uint64_t) a.n);
            out.q_normed.add(norm_dump_dev(qr->f32(), a, tensor_values(lt.attn_q_norm), nullptr, nullptr), qn->f32());
            a.rows = (int) (kn->numel() / (uint64_t) a.n);
            out.k_normed.add(norm_dump_dev(kr->f32(), a, tensor_values(lt.attn_k_norm), nullptr, nullptr), kn->f32());
        }
        // the fused K norm + IMRoPE: the wk product Kcur#0 [T, H_kv*D] against llama.cpp's keys Kcur#1 [T, H_kv, D]
        const q4o::record * k1 = f.find("Kcur" + L + "#1");
        if (kr != nullptr && k1 != nullptr && k1->ndim() == 3 && !rope_rows.empty() &&
            (uint64_t) k1->dims[0] * (uint64_t) rp.n_rot == (uint64_t) rope_rows.size()) {
            q4a_norm a;
            a.n             = (int) k1->dims[2];
            a.eps           = eps;
            a.rows          = (int) (k1->numel() / (uint64_t) a.n);
            a.rope_ld       = rp.n_rot;
            a.rope_rows_per = (int) k1->dims[1];
            a.n_rot         = rp.n_rot;
            out.k_fused.add(norm_dump_dev(kr->f32(), a, tensor_values(lt.attn_k_norm), nullptr, &rope_rows), k1->f32());
        }
    }
}

}  // namespace

Q4T_CASE(oracle) {
    const char *      fe   = std::getenv("Q4_ORACLE_FULL");
    const std::string full = fe && *fe ? std::string(fe) : std::string("bench/qwen4moe/oracle");
    for (const char * variant : { "full", "sparse" }) {
        auto m = load_model(variant);
        if (!m) {
            continue;
        }
        const std::string p     = std::string("llama.cpp q4tiny-") + variant + " ";
        const std::string probe = "tests/maya-core/oracle/q4tiny-" + std::string(variant) + "/batch_probe.q4o";
        Q4T_CHECK(std::ifstream(probe).good(), "no %s (run from the repository root)", probe.c_str());
        if (std::ifstream(probe).good()) {
            oracle_pairs o;
            oracle_compare(*m, q4o::read(probe), o);
            Q4T_CHECK(!o.hc_norm.ref.empty() && !o.q_pre.ref.empty() && !o.final_out.ref.empty() &&
                          !o.k_fused.ref.empty(),
                      "%s: records missing", probe.c_str());
            q4t::check_U(p + "probe hc_norm", o.hc_norm.got.data(), o.hc_norm.ref.data(), o.hc_norm.ref.size(),
                         k_norm_ulps);
            q4t::check_N(p + "probe Kcur (K norm + RoPE fused, Kcur#0 -> Kcur#1)", o.k_fused.got.data(),
                         o.k_fused.ref.data(), o.k_fused.ref.size(), 1e-6);
            q4t::check_U(p + "probe q_conv_predelta", o.q_pre.got.data(), o.q_pre.ref.data(), o.q_pre.ref.size(), 4);
            q4t::check_U(p + "probe k_conv_predelta", o.k_pre.got.data(), o.k_pre.ref.data(), o.k_pre.ref.size(), 4);
            q4t::check_U(p + "probe final_output (gated norm)", o.final_out.got.data(), o.final_out.ref.data(),
                         o.final_out.ref.size(), 8);
        }
        const std::string all = full + "/q4tiny-" + variant + "/batch.q4o";
        if (k_sanitized) {
            q4t::note("  (sanitizer build: the every-position comparison is left to the plain builds)\n");
            continue;
        }
        if (!std::ifstream(all).good()) {
            // asked for by name: a missing file fails; the default place outside git may be empty
            Q4T_CHECK(!(fe && *fe), "Q4_ORACLE_FULL is set but %s is missing", all.c_str());
            q4t::note("  (no %s: the every-position comparison is skipped)\n", all.c_str());
            continue;
        }
        oracle_pairs o;
        oracle_compare(*m, q4o::read(all), o);
        if (o.q_normed.ref.empty()) {
            q4t::note("  (%s has no Qcur_normed: not an every-position dump; skipped)\n", all.c_str());
            continue;
        }
        q4t::check_U(p + "hc_norm", o.hc_norm.got.data(), o.hc_norm.ref.data(), o.hc_norm.ref.size(), k_norm_ulps);
        q4t::check_U(p + "Qcur_normed", o.q_normed.got.data(), o.q_normed.ref.data(), o.q_normed.ref.size(),
                     k_norm_ulps);
        q4t::check_U(p + "Kcur_normed", o.k_normed.got.data(), o.k_normed.ref.data(), o.k_normed.ref.size(),
                     k_norm_ulps);
        if (!o.k_fused.ref.empty()) {
            q4t::check_N(p + "Kcur (K norm + RoPE fused)", o.k_fused.got.data(), o.k_fused.ref.data(),
                         o.k_fused.ref.size(), 1e-6);
        }
        q4t::check_U(p + "q_conv_predelta", o.q_pre.got.data(), o.q_pre.ref.data(), o.q_pre.ref.size(), 4);
        q4t::check_U(p + "k_conv_predelta", o.k_pre.got.data(), o.k_pre.ref.data(), o.k_pre.ref.size(), 4);
        q4t::check_U(p + "final_output (gated norm)", o.final_out.got.data(), o.final_out.ref.data(),
                     o.final_out.ref.size(), 8);
    }
}

// ----------------------------------------------------------------------------------------------------------------
// the bars at the A35 widths (design 4.0: before a package freezes its bars): random rows of the real model's norm
// widths against the reference's arithmetic (q4_ref.cpp rms_norm_row: the squares summed in double): U(8), the
// design's U(4) widened by the measurement (worst 5 at E 2048 and hd 256, 4 at 128 with a weight, 3 without)

namespace {

void ref_norm_row(const float * x, int n, float eps, const float * w, float * y) {
    double sum = 0.0;
    for (int i = 0; i < n; ++i) {
        sum += (double) (x[i] * x[i]);
    }
    const float mean  = (float) (sum / (double) n);
    const float scale = 1.0f / std::sqrt(mean + eps);
    for (int i = 0; i < n; ++i) {
        y[i] = x[i] * scale;
        if (w != nullptr) {
            y[i] = y[i] * w[i];
        }
    }
}

}  // namespace

Q4T_CASE(a35_widths) {
    q4t::rng r(99);
    struct width {
        const char * name;
        int          n, rows;
        bool         w;
    };
    for (const width & s : { width{ "E 2048 (hc, PLE, MTP norms)", 2048, 512, true },
                             width{ "hd 256 (q, k norms)", 256, 2048, true },
                             width{ "idim 128 (indexer), S 128 (GDN)", 128, 4096, true },
                             width{ "S 128 without a weight (GDN output norm)", 128, 4096, false } }) {
        std::vector<float> x = q4t::normal_vec(r, (size_t) s.rows * s.n, 1.0f);
        for (int i = 0; i < s.rows; ++i) {  // rows of different magnitudes, some with a few large values
            const float sc = std::ldexp(1.0f, (int) (r.next() % 41) - 20);  // exact powers of two: no libm rounding
            for (int e = 0; e < s.n; ++e) {
                x[(size_t) i * s.n + e] *= sc * (e % 97 == 0 && i % 3 == 0 ? 30.0f : 1.0f);
            }
        }
        const std::vector<float> w = q4t::normal_vec(r, (size_t) s.n, 1.0f);
        std::vector<float>       want(x.size());
        for (int i = 0; i < s.rows; ++i) {
            ref_norm_row(x.data() + (size_t) i * s.n, s.n, 1e-6f, s.w ? w.data() : nullptr, want.data() + (size_t) i * s.n);
        }
        q4a_norm a;
        a.rows = s.rows;
        a.n    = s.n;
        a.eps  = 1e-6f;
        const auto got = norm_dump_dev(x, a, s.w ? w : std::vector<float>(), nullptr, nullptr);
        q4t::check_U(std::string("A35 ") + s.name, got.data(), want.data(), want.size(), 8);
    }
}

// ----------------------------------------------------------------------------------------------------------------
// time per call at the A35 shapes (design 2.3), on a GPU only

Q4T_CASE(bench) {
#if defined(Q4_GPU_EMU) || defined(Q4_GPU_SYCL)
    q4t::note("  (no timing under the emulation or SYCL on the CPU)\n");
#else
    struct shape {
        const char * name;
        int          rows, n, ldx, w_groups, n_rot, rows_per;
        bool         w, post, z;
    };
    const std::vector<shape> shapes = {
        { "hc_norm T=1 (4 x 2048, w[4])", 4, 2048, 2048, 4, 0, 1, true, false, false },
        { "hc_norm T=512 (2048 x 2048, w[4])", 2048, 2048, 2048, 4, 0, 1, true, false, false },
        { "q norm+rope T=1 (16 x 256, n_rot 64)", 16, 256, 512, 1, 64, 16, true, false, false },
        { "q norm+rope T=512 (8192 x 256, n_rot 64)", 8192, 256, 512, 1, 64, 16, true, false, false },
        { "GDN L2 T=512 (8192 x 128)", 8192, 128, 128, 1, 0, 1, false, true, false },
        { "GDN gated T=1 (32 x 128)", 32, 128, 128, 1, 0, 1, true, false, true },
        { "GDN gated T=512 (16384 x 128)", 16384, 128, 128, 1, 0, 1, true, false, true },
    };
    q4t::rng r(5);
    for (const shape & s : shapes) {
        q4t::dev_buf<float> x(q4t::normal_vec(r, (size_t) s.rows * s.ldx, 1.0f));
        q4t::dev_buf<float> y((size_t) s.rows * s.n);
        q4t::dev_buf<float> w(q4t::normal_vec(r, (size_t) s.w_groups * s.n, 1.0f));
        q4t::dev_buf<float> z(q4t::normal_vec(r, (size_t) s.rows * s.n, 1.0f));
        q4t::dev_buf<float> rope(random_rope(r, (s.rows + s.rows_per - 1) / s.rows_per, s.n_rot > 0 ? s.n_rot : 1,
                                             s.n_rot));
        q4a_norm a;
        a.x             = x.p;
        a.ldx           = s.ldx;
        a.y             = y.p;
        a.ldy           = s.n;
        a.rows          = s.rows;
        a.n             = s.n;
        a.eps           = 1e-6f;
        a.w             = s.w ? w.p : nullptr;
        a.w_groups      = s.w_groups;
        a.post          = s.post ? 0.0884f : 1.0f;
        a.z             = s.z ? z.p : nullptr;
        a.ldz           = s.n;
        a.rope          = s.n_rot ? rope.p : nullptr;
        a.rope_ld       = s.n_rot;
        a.rope_rows_per = s.rows_per;
        a.n_rot         = s.n_rot;
        for (int i = 0; i < 20; ++i) {
            norm_queue(a);
        }
        dev_sync();
        const int  iters = 500;
        const auto t0    = std::chrono::steady_clock::now();
        for (int i = 0; i < iters; ++i) {
            norm_queue(a);
        }
        dev_sync();
        const double us    = q4t::seconds_since(t0) * 1e6 / iters;
        const double bytes = (double) s.rows * s.n * 4.0 * (2.0 + (s.z ? 1.0 : 0.0));
        std::printf("  bench %-44s %8.2f us/call  %7.1f GB/s (x, y%s once)\n", s.name, us, bytes / us * 1e-3,
                    s.z ? ", z" : "");
    }
#endif
}

int main(int argc, char ** argv) {
    return q4t::run(argc, argv, "test_norm");
}
