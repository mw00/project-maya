// Project Maya - qwen4moe
//
// test_ple.cpp - the PLE kernels of the GPU backend (maya-core/gpu/q4k_ple.h; docs/maya-core/GPU_DESIGN.md 4.10;
// row G10 of section 8):
//   - q4k_ple_gate and q4k_ple_conv bit for bit (class B) against their CPU twins (q4c_ple.h) over random layers of
//     the tiny and the A35 shapes and the edges of 7.3 (n_embd 1 .. 4128; hc 1 .. 4; T 1 .. 600; kern 4, ngram 2
//     and 3), at T_cap > T (the graph path: rows past the step's T store nothing), and the refusals of a bad launch;
//   - history across steps: one step of T inputs = T steps of one (class B for the conv, the residual and the
//     history), restore = fresh and copy = original (7.3; class B), the history at a nonzero offset of its slot with
//     every other byte of the state block untouched, and the history carried in the state block between steps
//     against the reference's own conv_state_at dumps (N(1e-6));
//   - against the reference on q4tiny-full and q4tiny-wide (a dump capture; the PLE rows from ple_embd, the residual
//     from hc_init or the previous layer's l_last): ple_gate U(8), ple_gated_value U(8), ple_conv_out N(1e-6), in one
//     micro-batch and token by token;
//   - the EOS cut and embedding rows: the same checks on a run whose window is cut by the EOS token and on a run of
//     embedding rows (the picture token), plus a proof that the cut is the reference's and the engine's host rows':
//     the row after the EOS equals the first row of a sequence started at that token. Only an n-gram of 3 or more
//     (q4tiny-full) can show a cut; there the uncut window must take other table rows, so a no-op cut fails.
//
//   - bench (CUDA / HIP only): times per call of both kernels at the real model's shape, T 1 and 512.
//
// One source for every backend: built as the CPU emulation at widths 16, 32 and 64 (-DQ4_GPU_EMU -DQ4_EMU_WARP=W),
// CUDA / HIP (nvcc -x cu), and included by tests/maya-core/sycl/test_ple_sycl.cpp for SYCL. Run from the repository
// root (or set Q4_TINY_DIR); a missing tiny model fails, unless Q4_TINY_OPTIONAL=1.
//
// Measured (emulation at 16, 32 and 64, ASan at 32, SYCL at sub-groups 16 and 32, and a V100, sm_70: every B check
// bitwise, worst 0): on the tiny models ple_gate 4 ulp (bar 8), ple_gated_value 5 ulp (bar 8), ple_conv_out 1.4e-7
// (bar 1e-6), the history between steps 7.1e-8 (bar 1e-6). The V100 prints the emulation's check lines (hashes and
// worst values) exactly. At the A35 shape (case a35_bars: E 2048, hc 4, two 512-input
// steps) the gate's canonical dot differs from the reference's double sum by up to 72 ulp and the gated value by 73
// ulp - U(8) is a tiny-model bar and does not generalise, so that case carries its own bar at four times the
// measurement - while ple_conv_out stays at 8.7e-8, the residual at 9.3e-8 and the history at 7.1e-8 (bar 1e-6):
// the grouped norm's scale cancels the gate's per-row factor.
// The B hashes of the random-shape cases are the same in all five builds. The ones of the reference-dump cases are
// comparable within one link environment only: the icpx link statically links Intel's math library (it defines expf,
// log1pf and sqrtf in the binary) and the reference engine calls the platform's exp (design 5.3), so the reference's
// own floats move by about 1 ulp between the g++ and the icpx builds; the kernels equal their twins bit for bit in
// either, and every U and N bar is met in both.

#include "gpu/q4k_ple.h"  // q4_gpu.h first: q4_test_util.h's device helpers need it

#if defined(Q4_GPU_SYCL)
#    if !defined(Q4T_LINKED_LAUNCHERS)
#        include "../../../maya-core/sycl/q4s_ple.cpp"
#    endif
#elif defined(Q4_TEST_METAL)  // tests/maya-core/metal/test_ple_metal.cpp: the Metal launchers
#    include "metal/q4t_metal.h"
#else
#    include "../../../maya-core/gpu/q4g_ple.cu"
#endif

#include "q4c_ple.h"
#include "q4_dev_step.h"  // q4_ple_params_of, q4_ple_window, q4_ple_hash: the engine's host rows
#include "q4_model.h"
#include "q4_quant.h"
#include "q4_test_util.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

namespace {

// ----------------------------------------------------------------------------------------------------------------
// the launchers: one call, synchronous

void ple_gate_launch(const q4a_ple & a) {
#if defined(Q4_GPU_SYCL)
    q4s_ple_gate(q4t::queue(), a);
    q4t::queue().wait_and_throw();
#else
    q4g_ple_gate((q4g_stream_t) 0, a);
    Q4G_CHECK(Q4G(DeviceSynchronize)());
#endif
}

void ple_conv_launch(const q4a_ple & a) {
#if defined(Q4_GPU_SYCL)
    q4s_ple_conv(q4t::queue(), a);
    q4t::queue().wait_and_throw();
#else
    q4g_ple_conv((q4g_stream_t) 0, a);
    Q4G_CHECK(Q4G(DeviceSynchronize)());
#endif
}

void ple_check_dev() {
#if defined(Q4_GPU_SYCL)
    q4s_ple_check(q4t::queue());
#else
    q4g_ple_check();
#endif
}

// ----------------------------------------------------------------------------------------------------------------
// the step record and the launches the cases share

q4_step make_step(int32_t T, int32_t slot) {
    q4_step s;
    s.T    = T;
    s.slot = slot;
    return s;
}

struct gate_out {
    std::vector<float> gate, gated, normalized;
};

// q4k_ple_gate over host vectors; T_cap sizes the grid (rows past T must keep the 0xff fill)
gate_out run_gate(const std::vector<float> & keyn, const std::vector<float> & query, const std::vector<float> & value,
                  const std::vector<float> & w, int32_t T, int32_t E, int32_t hc, int32_t T_cap, float eps = 1e-6f) {
    q4t::dev_buf<float>   dk(keyn), dq(query), dv(value), dw(w);
    q4t::dev_buf<float>   dgate((size_t) T_cap * hc), dgated(keyn.size()), dnorm(keyn.size());
    q4t::dev_buf<q4_step> step(std::vector<q4_step>{ make_step(T, 0) });
    dgate.fill_bytes(0xff);
    q4a_ple a;
    a.seq.step   = step.p;
    a.seq.rec    = nullptr;
    a.seq.T_cap  = T_cap;
    a.keyn       = dk.p;
    a.query      = dq.p;
    a.value      = dv.p;
    a.norm_w     = dw.p;
    a.gate       = dgate.p;
    a.gated      = dgated.p;
    a.normalized = dnorm.p;
    a.n_embd     = E;
    a.hc         = hc;
    a.eps        = eps;
    ple_gate_launch(a);
    return { dgate.download(), dgated.download(), dnorm.download() };
}

struct conv_out {
    std::vector<float> conv, res, hist;
};

// The state block of the conv cases. As in the engine (q4_plan_state puts the PLE history behind the GDN parts), the
// history lives at a nonzero offset of its slot; the bytes before and after it in the slot are another layer's.
constexpr size_t conv_pre = 24, conv_post = 8;  // floats before the history in a slot (st.off) and after it

size_t conv_slot_floats(int32_t E, int32_t hc, int32_t kern, int32_t ngram) {
    return conv_pre + (size_t) hc * E * (size_t) ((kern - 1) * ngram) + conv_post;
}

// one q4k_ple_conv launch over host vectors on the device state block `st`, the history in slot `slot`: conv and res
conv_out conv_on(const q4a_state & st, int32_t slot, const std::vector<float> & normalized,
                 const std::vector<float> & gated, const std::vector<float> & w, const std::vector<float> & res_in,
                 int32_t T, int32_t E, int32_t hc, int32_t kern, int32_t ngram) {
    q4t::dev_buf<float>   dnorm(normalized), dgated(gated), dw(w), dconv(normalized.size()), dres(res_in);
    q4t::dev_buf<q4_step> step(std::vector<q4_step>{ make_step(T, slot) });
    q4a_ple               a;
    a.seq.step   = step.p;
    a.seq.rec    = nullptr;
    a.seq.T_cap  = T;
    a.st         = st;
    a.normalized = dnorm.p;
    a.gated      = dgated.p;
    a.conv_w     = dw.p;
    a.conv       = dconv.p;
    a.res        = dres.p;
    a.n_embd     = E;
    a.hc         = hc;
    a.kern       = kern;
    a.ngram      = ngram;
    a.hist       = (kern - 1) * ngram;
    ple_conv_launch(a);
    return { dconv.download(), dres.download(), {} };
}

// q4k_ple_conv over host vectors: the history lives in slot `slot` of a state block of `slot` + 2 slots; every other
// byte of the block (the bytes before and after it in its slot, the other slots) is 0xff and must stay so
conv_out run_conv(const std::vector<float> & normalized, const std::vector<float> & gated, const std::vector<float> & w,
                  const std::vector<float> & res_in, const std::vector<float> & hist_in, int32_t T, int32_t E,
                  int32_t hc, int32_t kern, int32_t ngram, int32_t slot = 0) {
    const size_t       part   = (size_t) hc * E * (size_t) ((kern - 1) * ngram);
    const size_t       slot_f = conv_slot_floats(E, hc, kern, ngram);
    const size_t       at     = (size_t) slot * slot_f + conv_pre;
    std::vector<float> state((size_t) (slot + 2) * slot_f);
    std::memset(state.data(), 0xff, state.size() * sizeof(float));
    std::copy(hist_in.begin(), hist_in.end(), state.begin() + (std::ptrdiff_t) at);

    q4t::dev_buf<float> dstate(state);
    q4a_state           st;
    st.base         = reinterpret_cast<uint8_t *>(dstate.p);
    st.slot_bytes   = (uint64_t) slot_f * 4u;
    st.off          = (uint64_t) conv_pre * 4u;  // this layer's part of a slot: the history of every channel
    conv_out out    = conv_on(st, slot, normalized, gated, w, res_in, T, E, hc, kern, ngram);
    const std::vector<float> got = dstate.download();
    Q4T_CHECK(std::memcmp(got.data(), state.data(), at * sizeof(float)) == 0 &&
                  std::memcmp(got.data() + at + part, state.data() + at + part,
                              (state.size() - at - part) * sizeof(float)) == 0,
              "conv: a byte of the state block outside slot %d's history changed (E %d hc %d T %d)", (int) slot,
              (int) E, (int) hc, (int) T);
    out.hist.assign(got.begin() + (std::ptrdiff_t) at, got.begin() + (std::ptrdiff_t) (at + part));
    return out;
}

template <class F> bool throws_error(F && f) {
    try {
        f();
    } catch (const q4::error &) {
        return true;
    }
    return false;
}

// ----------------------------------------------------------------------------------------------------------------
// random shapes

struct shape {
    int32_t E, hc, T;
};

// the tiny models' PLE geometries, the real model's, and shapes that exercise every segment length q4_seg_len gives
// a dot (Lr = 32 at E = 2048, 16 at 256, 8 at 128, 4 at 64 .. 100, 2, 1) and lanes with no segment at all
const shape gate_shapes[] = {
    { 16, 1, 1 },   { 16, 3, 2 },   { 64, 4, 1 },   { 64, 4, 3 },   { 100, 2, 4 }, { 128, 3, 5 },
    { 256, 2, 7 },  { 256, 1, 17 }, { 512, 4, 9 }, { 2048, 4, 1 }, { 2048, 4, 17 }, { 2048, 2, 3 }, { 1, 1, 1 },   { 2, 1, 2 },
    // the edges of 7.3: k 15, 17, 33, 96, 4096 + 32; T 8, 9, 63, 64, 65, 600
    { 15, 1, 8 },   { 17, 2, 9 },   { 33, 3, 63 },  { 96, 4, 64 },  { 4128, 1, 2 }, { 64, 4, 65 }, { 64, 4, 600 },
};

void test_gate_twin() {
    q4t::rng r(0x51ce17u);
    for (const shape & s : gate_shapes) {
        const size_t             rows  = (size_t) s.T * s.hc;
        const std::vector<float> keyn  = q4t::normal_vec(r, rows * s.E);
        const std::vector<float> query = q4t::normal_vec(r, rows * s.E);
        const std::vector<float> value = q4t::normal_vec(r, (size_t) s.T * s.E);
        const std::vector<float> w     = q4t::uniform_vec(r, (size_t) s.hc * s.E, 0.5f, 1.5f);

        std::vector<float> gate(rows), gated(rows * s.E), normalized(rows * s.E);
        q4c_ple_gate(keyn.data(), query.data(), value.data(), w.data(), gate.data(), gated.data(), normalized.data(),
                     s.T, s.E, s.hc, 1e-6f);
        const gate_out got = run_gate(keyn, query, value, w, s.T, s.E, s.hc, s.T + 3);

        char what[160];
        std::snprintf(what, sizeof what, "gate twin E %d hc %d T %d", (int) s.E, (int) s.hc, (int) s.T);
        q4t::check_bits(what, got.gate.data(), gate.data(), gate.size());
        std::snprintf(what, sizeof what, "gated twin E %d hc %d T %d", (int) s.E, (int) s.hc, (int) s.T);
        q4t::check_bits(what, got.gated, gated);
        std::snprintf(what, sizeof what, "normalized twin E %d hc %d T %d", (int) s.E, (int) s.hc, (int) s.T);
        q4t::check_bits(what, got.normalized, normalized);

        // the rows past the step's T are untouched (0xff: a NaN no computation of these cases makes)
        bool clean = true;
        for (size_t i = rows; i < got.gate.size() && clean; ++i) {
            clean = std::isnan(got.gate[i]);
        }
        Q4T_CHECK(clean, "gate E %d hc %d T %d: a row past T was written", (int) s.E, (int) s.hc, (int) s.T);
    }
}

// ----------------------------------------------------------------------------------------------------------------
// the bars at the A35 shape (4.0: "before a package freezes its bars it runs its layer tests once on random layers
// of A35 shape ... and widens, with the measured value recorded, any bar the measurement exceeds")

// the reference's dot product: the float products summed in double (q4_ref.cpp:1037-1046)
double ref_dot(const float * a, const float * b, int32_t n) {
    double s = 0.0;
    for (int32_t i = 0; i < n; ++i) {
        s += (double) (a[i] * b[i]);
    }
    return s;
}

// the reference's grouped RMS norm (q4_ref.cpp:60-70 and :1032-1042): the sum of squares in double, then x * scale * w
void ref_grouped_norm(const float * x, const float * w, float * y, int32_t rows, int32_t n, int32_t hc, float eps) {
    for (int32_t r = 0; r < rows; ++r) {
        const float * xr = x + (int64_t) r * n;
        float *       yr = y + (int64_t) r * n;
        double        ss = 0.0;
        for (int32_t i = 0; i < n; ++i) {
            ss += (double) (xr[i] * xr[i]);
        }
        const float   mean  = (float) (ss / (double) n);
        const float   scale = 1.0f / std::sqrt(mean + eps);
        const float * wr    = w + (int64_t) (r % hc) * n;
        for (int32_t i = 0; i < n; ++i) {
            yr[i] = (xr[i] * scale) * wr[i];
        }
    }
}

// One PLE layer of the real model's geometry (E 2048, hc 4, four taps and a 3-gram: the history is D * 9 floats, the
// A35 line of 2.5) over two A35 steps of 512 inputs, the whole chain (the two input norms, the gate, the gated value,
// its norm, the convolution, the residual) against the reference's own rules instead of a twin. The canonical dot of
// 4.10 orders and rounds the gate's products another way than the reference's double sum, so at this width the gate
// leaves the U(8) the tiny models meet: the bars here are the measured values times four (the convention 4.0 gives for
// a measured bar), recorded in the header.
void test_a35_bars() {
    const int32_t E = 2048, hc = 4, T = 512, kern = 4, ngram = 3;
    const int32_t hl = (kern - 1) * ngram, D = hc * E;
    const int32_t rows = T * hc;
    const float   eps  = 1e-6f;
    // the bars of this case (measured below; 4.0: widened where the measurement exceeds the tiny-model bar)
    const double bar_gate = 288.0, bar_gated = 288.0, bar_conv = 1e-6;

    q4t::rng r(0xa35ba25u);
    for (int seed = 0; seed < 2; ++seed) {
        const std::vector<float> key    = q4t::normal_vec(r, (size_t) T * D);  // the ple_key matmul's output
        const std::vector<float> res_in = q4t::normal_vec(r, (size_t) T * D);  // the layer's residual in
        const std::vector<float> value  = q4t::normal_vec(r, (size_t) T * E);
        const std::vector<float> w_key  = q4t::uniform_vec(r, (size_t) hc * E, 0.5f, 1.5f);
        const std::vector<float> w_conv = q4t::uniform_vec(r, (size_t) hc * E, 0.5f, 1.5f);
        const std::vector<float> conv_w = q4t::normal_vec(r, (size_t) D * kern);
        const std::vector<float> hist_in = q4t::normal_vec(r, (size_t) D * hl);

        // the inputs both chains read: the norms of the key and of the residual (the norm family's canonical rows)
        std::vector<float> keyn((size_t) rows * E), query((size_t) rows * E);
        q4c_ple_grouped_norm(key.data(), w_key.data(), keyn.data(), rows, E, hc, eps);
        q4c_ple_grouped_norm(res_in.data(), w_key.data(), query.data(), rows, E, hc, eps);

        // the reference chain, its own rules throughout
        std::vector<float> keyn_ref((size_t) rows * E), query_ref((size_t) rows * E);
        ref_grouped_norm(key.data(), w_key.data(), keyn_ref.data(), rows, E, hc, eps);
        ref_grouped_norm(res_in.data(), w_key.data(), query_ref.data(), rows, E, hc, eps);
        std::vector<float> gate_ref((size_t) rows), gated_ref((size_t) T * D), norm_ref((size_t) T * D);
        const float        inv_sqrt_e = 1.0f / std::sqrt((float) E);
        for (int32_t i = 0; i < rows; ++i) {
            const float sc = (float) ref_dot(&keyn_ref[(size_t) i * E], &query_ref[(size_t) i * E], E) * inv_sqrt_e;
            const float mg = std::sqrt(std::max(std::fabs(sc), 1e-6f));  // q4_ref.cpp:1045
            gate_ref[(size_t) i] = q4x_sigmoid((sc > 0.0f ? 1.0f : (sc < 0.0f ? -1.0f : 0.0f)) * mg);
            const float * vl = value.data() + (int64_t) (i / hc) * E;
            float *       gd = gated_ref.data() + (int64_t) i * E;
            for (int32_t k = 0; k < E; ++k) {
                gd[k] = vl[k] * gate_ref[(size_t) i];
            }
        }
        ref_grouped_norm(gated_ref.data(), w_conv.data(), norm_ref.data(), rows, E, hc, eps);
        std::vector<float> conv_ref((size_t) T * D), res_ref = res_in, hist_ref = hist_in;
        q4c_ple_conv(norm_ref.data(), gated_ref.data(), conv_w.data(), conv_ref.data(), res_ref.data(), hist_ref.data(),
                     T, E, hc, kern, ngram);  // hist_ref: the history after the step

        // the kernels
        const gate_out g = run_gate(keyn, query, value, w_conv, T, E, hc, T);
        const conv_out c = run_conv(g.normalized, g.gated, conv_w, res_in, hist_in, T, E, hc, kern, ngram);

        char what[96];
        std::snprintf(what, sizeof what, "a35 seed %d ple_gate", seed);
        q4t::check_U(what, g.gate.data(), gate_ref.data(), gate_ref.size(), bar_gate);
        std::snprintf(what, sizeof what, "a35 seed %d ple_gated_value", seed);
        q4t::check_U(what, g.gated.data(), gated_ref.data(), gated_ref.size(), bar_gated);
        std::snprintf(what, sizeof what, "a35 seed %d ple_conv_out", seed);
        q4t::check_N(what, c.conv.data(), conv_ref.data(), conv_ref.size(), bar_conv);
        std::snprintf(what, sizeof what, "a35 seed %d ple_res", seed);
        q4t::check_N(what, c.res.data(), res_ref.data(), res_ref.size(), bar_conv);
        std::snprintf(what, sizeof what, "a35 seed %d history after the step", seed);
        q4t::check_N(what, c.hist.data(), hist_ref.data(), hist_ref.size(), bar_conv);
    }
}

const shape conv_shapes[] = {
    { 64, 4, 8 },  { 256, 2, 5 },  { 2048, 4, 9 }, { 64, 4, 1 }, { 64, 4, 2 },
    { 100, 3, 6 }, { 256, 1, 17 }, { 16, 1, 4 },   { 128, 2, 3 },
    { 15, 1, 9 },  { 17, 2, 63 },  { 64, 4, 64 },  { 33, 1, 65 }, { 64, 4, 600 },  // the T edges of 7.3
};

void test_conv_twin() {
    q4t::rng r(0xc0ffeeu);
    for (const shape & s : conv_shapes) {
        const int32_t            kern  = 4;
        const int32_t            ngram = (s.E == 256 || s.E == 16) ? 2 : 3;
        const int32_t            hl    = (kern - 1) * ngram;
        const int32_t            D     = s.hc * s.E;
        const std::vector<float> normalized = q4t::normal_vec(r, (size_t) s.T * D);
        const std::vector<float> gated      = q4t::normal_vec(r, (size_t) s.T * D);
        const std::vector<float> res_in     = q4t::normal_vec(r, (size_t) s.T * D);
        const std::vector<float> w          = q4t::normal_vec(r, (size_t) D * kern);
        const std::vector<float> hist_in    = q4t::normal_vec(r, (size_t) D * hl);

        std::vector<float> conv(normalized.size()), res = res_in, hist = hist_in;
        q4c_ple_conv(normalized.data(), gated.data(), w.data(), conv.data(), res.data(), hist.data(), s.T, s.E, s.hc,
                     kern, ngram);
        const conv_out got = run_conv(normalized, gated, w, res_in, hist_in, s.T, s.E, s.hc, kern, ngram, 1);

        char what[176];
        std::snprintf(what, sizeof what, "conv twin E %d hc %d T %d", (int) s.E, (int) s.hc, (int) s.T);
        q4t::check_bits(what, got.conv, conv);
        std::snprintf(what, sizeof what, "conv res twin E %d hc %d T %d", (int) s.E, (int) s.hc, (int) s.T);
        q4t::check_bits(what, got.res, res);
        std::snprintf(what, sizeof what, "conv history twin E %d hc %d T %d", (int) s.E, (int) s.hc, (int) s.T);
        q4t::check_bits(what, got.hist, hist);
    }
}

// one step of T inputs = T steps of one: the conv, the residual and the history (class B)
void test_conv_steps() {
    q4t::rng                 r(0x57e95u);
    const int32_t            E = 64, hc = 4, kern = 4, ngram = 3, T = 11;
    const int32_t            D  = hc * E;
    const int32_t            hl = (kern - 1) * ngram;
    const std::vector<float> normalized = q4t::normal_vec(r, (size_t) T * D);
    const std::vector<float> gated      = q4t::normal_vec(r, (size_t) T * D);
    const std::vector<float> res_in     = q4t::normal_vec(r, (size_t) T * D);
    const std::vector<float> w          = q4t::normal_vec(r, (size_t) D * kern);
    const std::vector<float> hist0      = q4t::normal_vec(r, (size_t) D * hl);

    const conv_out once = run_conv(normalized, gated, w, res_in, hist0, T, E, hc, kern, ngram);

    std::vector<float> conv((size_t) T * D);
    std::vector<float> res = res_in, hist = hist0;
    for (int32_t t = 0; t < T; ++t) {
        const size_t     o  = (size_t) t * D;
        const conv_out   one = run_conv(std::vector<float>(normalized.begin() + o, normalized.begin() + o + D),
                                        std::vector<float>(gated.begin() + o, gated.begin() + o + D), w,
                                        std::vector<float>(res.begin() + o, res.begin() + o + D), hist, 1, E, hc, kern,
                                        ngram);
        std::copy(one.conv.begin(), one.conv.end(), conv.begin() + o);
        std::copy(one.res.begin(), one.res.end(), res.begin() + o);
        hist = one.hist;
    }
    q4t::check_bits("conv one step = steps of one, conv", once.conv, conv);
    q4t::check_bits("conv one step = steps of one, res", once.res, res);
    q4t::check_bits("conv one step = steps of one, history", once.hist, hist);

    // the history lives in the sequence's slot of the state block: the outputs agree, and run_conv checks that every
    // other byte of the block (slot 0, slot 2, the bytes around the history in slot 1) is untouched
    const conv_out slot1 = run_conv(normalized, gated, w, res_in, hist0, T, E, hc, kern, ngram, 1);
    q4t::check_bits("conv slot 0 and slot 1 agree", slot1.conv, once.conv);
    q4t::check_bits("conv slot 1 history", slot1.hist, once.hist);
}

// restore = fresh, copy = original (7.3): a restore point is a copy of the slot's bytes (rp_take / seq_restore). A
// step run again after the sequence moved on and was restored gives the first run's outputs and history bit for bit,
// and so does the step run on the copy itself (class B)
void test_conv_restore() {
    q4t::rng                 r(0x7e5704eu);
    const int32_t            E = 64, hc = 4, kern = 4, ngram = 3, T = 5;
    const int32_t            D = hc * E, hl = (kern - 1) * ngram;
    const size_t             n = (size_t) T * D, part = (size_t) D * hl;
    const std::vector<float> norm_a = q4t::normal_vec(r, n), gated_a = q4t::normal_vec(r, n);
    const std::vector<float> res_a = q4t::normal_vec(r, n), norm_b = q4t::normal_vec(r, n);
    const std::vector<float> gated_b = q4t::normal_vec(r, n), res_b = q4t::normal_vec(r, n);
    const std::vector<float> w = q4t::normal_vec(r, (size_t) D * kern), hist0 = q4t::normal_vec(r, part);

    const size_t       slot_f = conv_slot_floats(E, hc, kern, ngram);
    std::vector<float> state(2 * slot_f);  // slot 0: the sequence, slot 1: its restore point
    std::memset(state.data(), 0xff, state.size() * sizeof(float));
    std::copy(hist0.begin(), hist0.end(), state.begin() + (std::ptrdiff_t) conv_pre);
    q4t::dev_buf<float> dstate(state);
    q4a_state           st;
    st.base       = reinterpret_cast<uint8_t *>(dstate.p);
    st.slot_bytes = (uint64_t) slot_f * 4u;
    st.off        = (uint64_t) conv_pre * 4u;
    auto hist_of  = [&](int32_t slot) {
        const std::vector<float> s = dstate.download();
        const size_t             o = (size_t) slot * slot_f + conv_pre;
        return std::vector<float>(s.begin() + (std::ptrdiff_t) o, s.begin() + (std::ptrdiff_t) (o + part));
    };

    q4t::dev_copy(st.base + st.slot_bytes, st.base, st.slot_bytes);  // take: slot 0 -> slot 1
    conv_out first = conv_on(st, 0, norm_a, gated_a, w, res_a, T, E, hc, kern, ngram);
    first.hist     = hist_of(0);
    conv_on(st, 0, norm_b, gated_b, w, res_b, T, E, hc, kern, ngram);  // the sequence moves on
    const std::vector<float> moved = hist_of(0);
    Q4T_CHECK(std::memcmp(moved.data(), first.hist.data(), part * sizeof(float)) != 0,
              "conv restore: the second step left the history as it was, the case proves nothing");
    q4t::dev_copy(st.base, st.base + st.slot_bytes, st.slot_bytes);  // restore: slot 1 -> slot 0

    conv_out again = conv_on(st, 0, norm_a, gated_a, w, res_a, T, E, hc, kern, ngram);
    again.hist     = hist_of(0);
    q4t::check_bits("conv restore = fresh, conv", again.conv, first.conv);
    q4t::check_bits("conv restore = fresh, res", again.res, first.res);
    q4t::check_bits("conv restore = fresh, history", again.hist, first.hist);

    conv_out on_copy = conv_on(st, 1, norm_a, gated_a, w, res_a, T, E, hc, kern, ngram);
    on_copy.hist     = hist_of(1);
    q4t::check_bits("conv copy = original, conv", on_copy.conv, first.conv);
    q4t::check_bits("conv copy = original, res", on_copy.res, first.res);
    q4t::check_bits("conv copy = original, history", on_copy.hist, first.hist);
}

// the refusals of a bad launch: a shape the kernels cannot read, refused before anything is queued
void test_refusals() {
    q4t::rng                   r(0xbad5eedu);
    const int32_t              E = 64, hc = 4, kern = 4, ngram = 3, hl = (kern - 1) * ngram, D = hc * E;
    const std::vector<float>   x  = q4t::normal_vec(r, (size_t) 2 * D);
    const std::vector<float>   w  = q4t::normal_vec(r, (size_t) D * kern);
    const std::vector<float>   st = q4t::normal_vec(r, (size_t) D * hl);
    // the inputs may share a buffer (they are only read); every output has its own, so the well-shaped launches race
    // with nothing under the threaded emulation
    q4t::dev_buf<float>        d(x), dw(w), dc(x.size()), dstate(st), dgate(x.size()), dgated(x.size()), dres(x);
    q4t::dev_buf<q4_step>      step(std::vector<q4_step>{ make_step(2, 0) });

    q4a_ple a;
    a.seq.step = step.p;
    a.seq.T_cap = 2;
    a.keyn = d.p;
    a.query = d.p;
    a.value = d.p;
    a.norm_w = dw.p;
    a.gate = dgate.p;
    a.gated = dgated.p;
    a.normalized = dc.p;
    a.n_embd = E;
    a.hc = hc;
    Q4T_CHECK(!throws_error([&] { ple_gate_launch(a); }), "a well-shaped gate launch was refused");
    {
        q4a_ple b   = a;
        b.seq.T_cap = 0;
        Q4T_CHECK(throws_error([&] { ple_gate_launch(b); }), "T_cap 0 was not refused");
    }
    {
        q4a_ple b     = a;
        b.normalized = nullptr;
        Q4T_CHECK(throws_error([&] { ple_gate_launch(b); }), "a missing output was not refused");
    }

    q4a_ple c;
    c.seq.step      = step.p;
    c.seq.T_cap     = 2;
    c.st.base       = reinterpret_cast<uint8_t *>(dstate.p);
    c.st.slot_bytes = (uint64_t) D * hl * 4u;
    c.st.off        = 0;
    c.normalized = d.p;
    c.gated = d.p;
    c.conv_w = dw.p;
    c.conv = dc.p;
    c.res = dres.p;
    c.n_embd = E;
    c.hc = hc;
    c.kern = kern;
    c.ngram = ngram;
    c.hist = hl;
    Q4T_CHECK(!throws_error([&] { ple_conv_launch(c); }), "a well-shaped conv launch was refused");
    {
        q4a_ple b = c;
        b.hist    = hl + 1;
        Q4T_CHECK(throws_error([&] { ple_conv_launch(b); }),
                  "a history length that is not (kern - 1) * ngram was not refused");
    }
    {
        q4a_ple b       = c;
        b.st.slot_bytes = (uint64_t) E;  // smaller than the history of one channel
        Q4T_CHECK(throws_error([&] { ple_conv_launch(b); }), "a state part too small for the history was not refused");
    }
    // one struct for both kernels: each launcher checks the parts its kernel reads
    Q4T_CHECK(throws_error([&] { ple_conv_launch(a); }), "the conv launched with only the gate's part was not refused");
    Q4T_CHECK(throws_error([&] { ple_gate_launch(c); }), "the gate launched with only the conv's part was not refused");
}

// ----------------------------------------------------------------------------------------------------------------
// the reference: q4tiny-full (PLE at layer 0, E 64, hc 4, ngram 3) and q4tiny-wide (layer 1, E 256, hc 2, ngram 2)

struct tiny_ple {
    const q4::model *       m   = nullptr;
    int                     il  = -1;  // the PLE layer
    int32_t                 E = 0, D = 0, hc = 0, kern = 0, ngram = 0, hist = 0;
    float                   eps = 1e-6f;
    const q4::gguf_tensor * key = nullptr, * value = nullptr;  // ple_key, ple_value
    std::vector<float>      norm_key, norm_query, norm_conv, conv1d;
};

// every value of a tensor as FP32, row by row (the reference's load_vec, q4_ref.cpp:123)
std::vector<float> dequant_whole(const q4::gguf_tensor * t) {
    const int64_t      n0 = t->ne[0], nr = t->nrows();
    std::vector<float> v((size_t) (n0 * nr));
    for (int64_t r = 0; r < nr; ++r) {
        q4::dequantize_row(t->type, t->data + (uint64_t) r * q4::row_bytes(t->type, n0), v.data() + r * n0, n0);
    }
    return v;
}

// The tiny models are part of the test (G10's acceptance): a missing one fails the case unless Q4_TINY_OPTIONAL=1
bool load_tiny_ple(const std::string & variant, std::unique_ptr<q4::model> & keep, tiny_ple & p) {
    const char * opt = std::getenv("Q4_TINY_OPTIONAL");
    keep             = q4t::load_tiny(variant);
    if (!keep) {
        Q4T_CHECK(opt && std::strcmp(opt, "1") == 0, "q4tiny-%s: missing (generate the tiny models, or set "
                  "Q4_TINY_OPTIONAL=1)", variant.c_str());
        return false;
    }
    const q4::hparams & hp = keep->hp();
    Q4T_CHECK(hp.has_ple(), "q4tiny-%s has no PLE layer", variant.c_str());
    if (!hp.has_ple()) {
        return false;
    }
    int il = -1;
    for (uint32_t l = 0; l < hp.n_layer; ++l) {
        if (hp.is_ple[l]) {
            il = (int) l;
        }
    }
    Q4T_CHECK(il >= 0, "%s: PLE heads but no PLE layer", variant.c_str());
    const q4::layer_tensors & lt = keep->w().layers[(size_t) il];
    p.m          = keep.get();
    p.il         = il;
    p.E          = (int32_t) hp.n_embd;
    p.D          = (int32_t) hp.hc_dim();
    p.hc         = (int32_t) hp.hc_mult;
    p.kern       = (int32_t) hp.ple_conv_kernel;
    p.ngram      = (int32_t) hp.ple_ngram_size;
    p.hist       = (int32_t) hp.ple_hist();
    p.eps        = hp.f_norm_rms_eps;
    p.key        = lt.ple_key;
    p.value      = lt.ple_value;
    p.norm_key   = dequant_whole(lt.ple_norm_key);
    p.norm_query = dequant_whole(lt.ple_norm_query);
    p.norm_conv  = dequant_whole(lt.ple_norm_conv);
    p.conv1d     = dequant_whole(lt.ple_conv1d);
    return true;
}

// The reference's dot product of one weight row with x (q4_ref.cpp:43): eight partial sums, a multiply and an add
// each. The two matmuls before the gate are the GEMV family's, and the reference does not dump them, so the test
// feeds the rows the reference itself sees (its own order, a bar on the kernels here, not on the GEMV); keyn and
// query are then the canonical norms of 4.4 (q4c_ple_grouped_norm), which is what the engine's norm family gives.
float ref_row_dot(const float * a, const float * b, int64_t n) {
    float   acc[8] = { 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f };
    int64_t i      = 0;
    for (; i + 8 <= n; i += 8) {
        for (int k = 0; k < 8; ++k) {
            acc[k] += a[i + k] * b[i + k];
        }
    }
    float s = ((acc[0] + acc[1]) + (acc[2] + acc[3])) + ((acc[4] + acc[5]) + (acc[6] + acc[7]));
    for (; i < n; ++i) {
        s += a[i] * b[i];
    }
    return s;
}

float ref_gemv_row(uint32_t type, const void * row, const float * x, int64_t k) {
    thread_local std::vector<float> w;
    if ((int64_t) w.size() < k) {
        w.resize((size_t) k);
    }
    q4::dequantize_row(type, row, w.data(), k);
    return ref_row_dot(w.data(), x, k);
}

void ple_inputs(const tiny_ple & p, const float * emb, const float * res, int32_t T, std::vector<float> & keyn,
                std::vector<float> & query, std::vector<float> & value) {
    Q4T_CHECK(p.key != nullptr && p.value != nullptr, "the model has no ple_key or ple_value");
    Q4T_CHECK(p.key->ne[0] == p.E && p.key->ne[1] == p.D, "ple_key is not [n_embd, hc_dim]");
    Q4T_CHECK(p.value->ne[0] == p.E && p.value->ne[1] == p.E, "ple_value is not [n_embd, n_embd]");
    std::vector<float> key((size_t) T * p.D);
    value.resize((size_t) T * p.E);
    const uint64_t rb_key = q4::row_bytes(p.key->type, p.key->ne[0]);
    const uint64_t rb_val = q4::row_bytes(p.value->type, p.value->ne[0]);
    for (int32_t t = 0; t < T; ++t) {
        const int64_t o = (int64_t) t * p.E;
        for (int32_t r = 0; r < p.D; ++r) {
            key[(int64_t) t * p.D + r] =
                ref_gemv_row(p.key->type, p.key->data + (uint64_t) r * rb_key, emb + o, p.E);
        }
        for (int32_t r = 0; r < p.E; ++r) {
            value[o + r] = ref_gemv_row(p.value->type, p.value->data + (uint64_t) r * rb_val, emb + o, p.E);
        }
    }
    keyn.resize((size_t) T * p.D);
    query.resize((size_t) T * p.D);
    q4c_ple_grouped_norm(key.data(), p.norm_key.data(), keyn.data(), T * p.hc, p.E, p.hc, p.eps);
    q4c_ple_grouped_norm(res, p.norm_query.data(), query.data(), T * p.hc, p.E, p.hc, p.eps);
}

// one micro-batch: the kernels from the dumped inputs, against the dumped outputs (and the twins)
void check_micro_batch(const tiny_ple & p, const q4t::dump_tensor & gate_ref, const q4t::dump_tensor & gated_ref,
                       const q4t::dump_tensor & conv_ref, const q4t::dump_tensor & hist_ref,
                       const q4t::dump_tensor & emb, const q4t::dump_tensor & res, const char * label,
                       std::vector<float> & hist) {
    const int32_t T = (int32_t) gate_ref.ne[2];
    Q4T_CHECK(emb.ne[0] == p.E && emb.ne[1] == T, "%s: ple_embd is not [n_embd, T]", label);
    Q4T_CHECK(res.ne[0] == p.E && res.ne[1] == p.hc && res.ne[2] == T, "%s: the residual is not [n_embd, hc, T]",
              label);
    Q4T_CHECK(hist_ref.size() == (int64_t) p.D * p.hist, "%s: conv_state_at is not [hc_dim][ple_hist]", label);

    // the history the reference had at the start of this micro-batch: after step k - 1 it is the step k - 1's own
    q4t::check_N(std::string(label) + " history at the start of the step", hist.data(), hist_ref.data.data(),
                 hist.size(), 1e-6);

    std::vector<float> keyn, query, value;
    ple_inputs(p, emb.data.data(), res.data.data(), T, keyn, query, value);

    const gate_out     g = run_gate(keyn, query, value, p.norm_conv, T, p.E, p.hc, T);
    std::vector<float> gate((size_t) T * p.hc), gated((size_t) T * p.D), normalized((size_t) T * p.D);
    q4c_ple_gate(keyn.data(), query.data(), value.data(), p.norm_conv.data(), gate.data(), gated.data(),
                 normalized.data(), T, p.E, p.hc, p.eps);
    q4t::check_bits(std::string(label) + " gate against the twin", g.gate, gate);
    q4t::check_bits(std::string(label) + " gated against the twin", g.gated, gated);
    q4t::check_bits(std::string(label) + " normalized against the twin", g.normalized, normalized);
    q4t::check_U(std::string(label) + " ple_gate", g.gate.data(), gate_ref.data.data(), gate_ref.size(), 8.0);
    q4t::check_U(std::string(label) + " ple_gated_value", g.gated.data(), gated_ref.data.data(), gated_ref.size(), 8.0);

    const std::vector<float> res_in(res.data.data(), res.data.data() + res.size());
    const conv_out           c = run_conv(g.normalized, g.gated, p.conv1d, res_in, hist, T, p.E, p.hc, p.kern, p.ngram);
    q4t::check_N(std::string(label) + " ple_conv_out", c.conv.data(), conv_ref.data.data(), conv_ref.size(), 1e-6);

    std::vector<float> conv_t((size_t) T * p.D), res_t = res_in, hist_t = hist;
    q4c_ple_conv(g.normalized.data(), g.gated.data(), p.conv1d.data(), conv_t.data(), res_t.data(), hist_t.data(), T,
                 p.E, p.hc, p.kern, p.ngram);
    q4t::check_bits(std::string(label) + " conv against the twin", c.conv, conv_t);
    q4t::check_bits(std::string(label) + " res against the twin", c.res, res_t);
    hist = c.hist;
}

const q4t::dump_tensor & pick(const std::vector<const q4t::dump_tensor *> & v, size_t i, const char * label) {
    if (i >= v.size()) {
        throw std::runtime_error(std::string(label) + ": the reference dumped fewer tensors than expected");
    }
    return *v[i];
}

// a run of the reference with a micro-batch per visit; the kernels follow it step by step
void check_run(const tiny_ple & p, std::vector<q4::ref_span> spans, int32_t n_ubatch, const char * label) {
    q4::ref_options  opt;
    opt.n_ubatch = n_ubatch;
    q4::ref_engine   eng(*p.m, opt);
    const int32_t    seq = eng.seq_new();  // a fresh sequence: the ids start at 0, its history at zero
    for (auto & sp : spans) {
        sp.seq = seq;
    }
    q4t::dump_capture d;
    d.attach(eng);
    eng.forward(spans);
    q4t::dump_capture::detach(eng);

    const auto gates  = d.all("ple_gate", p.il);
    const auto gateds = d.all("ple_gated_value", p.il);
    const auto convs  = d.all("ple_conv_out", p.il);
    const auto embs   = d.all("ple_embd", -1);
    const auto ress   = p.il == 0 ? d.all("hc_init", -1) : d.all("l_last", p.il - 1);
    const int  n      = (int) gates.size();
    std::vector<const q4t::dump_tensor *> hists;
    for (int v = 0; v < n; ++v) {  // occ 0: the PLE layer runs before the block, whose GDN layer dumps one too
        hists.push_back(&d.at("conv_state_at", p.il, 0, v));
    }
    Q4T_CHECK(n > 0, "%s: the reference dumped no ple_gate", label);
    Q4T_CHECK((int) embs.size() == n && (int) ress.size() == n && (int) gateds.size() == n && (int) convs.size() == n &&
                  (int) hists.size() == n,
              "%s: %d ple_gate, %zu ple_embd, %zu residual, %zu gated, %zu conv", label, n, embs.size(),
              ress.size(), gateds.size(), convs.size());

    std::vector<float> hist((size_t) p.D * p.hist, 0.0f);  // a fresh sequence starts with a zero history
    for (int v = 0; v < n; ++v) {
        char sub[240];
        std::snprintf(sub, sizeof sub, "%s step %d", label, v);
        check_micro_batch(p, pick(gates, (size_t) v, label), pick(gateds, (size_t) v, label),
                          pick(convs, (size_t) v, label), pick(hists, (size_t) v, label), pick(embs, (size_t) v, label),
                          pick(ress, (size_t) v, label), sub, hist);
    }
}

std::vector<int32_t> token_list(const q4::model & m, uint32_t seed, int n, uint32_t skip) {
    q4t::rng r(seed);
    std::vector<int32_t> t;
    while ((int) t.size() < n) {
        const int32_t v = (int32_t) r.range(0, (int64_t) m.hp().n_vocab - 1);
        if ((uint32_t) v != skip) {
            t.push_back(v);
        }
    }
    return t;
}

q4::ref_span token_span(int32_t seq, const std::vector<int32_t> & tok) {
    q4::ref_span s;
    s.seq    = seq;
    s.n      = (int64_t) tok.size();
    s.tokens = tok.data();
    s.pos    = nullptr;  // each after the last
    s.logits = q4::ref_logits::none;
    return s;
}

void test_tiny(const char * variant, int32_t n_ubatch, const char * label) {
    std::unique_ptr<q4::model> keep;
    tiny_ple                  p;
    if (!load_tiny_ple(variant, keep, p)) {
        return;
    }
    const std::vector<int32_t>      tok = token_list(*p.m, 0x7410u + (uint32_t) p.E, 12, p.m->hp().ple_eos_token_id);
    const std::vector<q4::ref_span> spans{ token_span(0, tok) };
    check_run(p, spans, n_ubatch, label);
}

void test_tiny_eos(const char * variant) {
    std::unique_ptr<q4::model> keep;
    tiny_ple                  p;
    if (!load_tiny_ple(variant, keep, p)) {
        return;
    }
    const uint32_t       eos  = p.m->hp().ple_eos_token_id;
    std::vector<int32_t> cut  = token_list(*p.m, 0xe0505u + (uint32_t) p.E, 8, eos);
    cut[3]                    = (int32_t) eos;  // an EOS in the window of the tokens after it
    const std::string v       = variant;
    // the cut has to change the rows the kernels consume. A missing predecessor cuts like an EOS (q4_ref.cpp:863-883),
    // so the cut run's rows 4 and 5 must equal, bit for bit, rows 0 and 1 of a sequence that starts with t4. Only an
    // n-gram of 3 or more can show the cut, and only at position 4: there the window is (t4, EOS, EOS) after the cut
    // and (t4, EOS, t2) without it. With ngram 2 (q4tiny-wide) position 4's window is (t4, EOS) either way, and
    // position 5's window (t5, t4, EOS) or (t5, t4) holds the EOS last either way; those checks pass without a cut and
    // only show that an EOS reads as a missing predecessor. Comparing with a run that merely replaces the EOS at 3 by
    // another token would prove nothing: those rows differ anyway.
    {
        // the engine's host rows (q4_dev_step.h, the rows the step record carries) take the same windows, and on an
        // n-gram of 3 or more the uncut window of position 4 takes other table rows, so the cut is visible
        const q4_ple_params pp      = q4_ple_params_of(*p.m);
        auto                rows_at = [&](const std::vector<int32_t> & tok, int32_t i, bool with_cut) {
            std::vector<int64_t> ctx((size_t) pp.ngram);
            if (with_cut) {
                q4_ple_window(pp, tok[(size_t) i], [&](int32_t s) { return i - s >= 0 ? tok[(size_t) (i - s)] : -1; },
                              ctx.data());
            } else {  // a no-op cut: the predecessors as they are, EOS only for a missing one
                for (int32_t s = 0; s < pp.ngram; ++s) {
                    ctx[(size_t) s] = i - s >= 0 ? tok[(size_t) (i - s)] : pp.eos;
                }
            }
            std::vector<uint32_t> rows((size_t) pp.n_heads);
            q4_ple_hash(pp, ctx.data(), rows.data());
            return rows;
        };
        const std::vector<int32_t> solo{ cut[4], cut[5] };
        Q4T_CHECK(rows_at(cut, 4, true) == rows_at(solo, 0, true) && rows_at(cut, 5, true) == rows_at(solo, 1, true),
                  "eos (%s): the engine's host rows after the EOS differ from a sequence started at that token",
                  variant);
        if (pp.ngram >= 3) {
            Q4T_CHECK(rows_at(cut, 4, false) != rows_at(cut, 4, true),
                      "eos (%s): the uncut window (t4, EOS, t2) takes the cut window's rows; the case cannot see a cut",
                      variant);
        }
    }
    {
        auto rows_of = [&](const std::vector<int32_t> & tok) {
            q4::ref_options opt;
            opt.n_ubatch = 1;
            q4::ref_engine eng(*p.m, opt);
            q4t::dump_capture d;
            d.attach(eng);
            std::vector<q4::ref_span> sp{ token_span(eng.seq_new(), tok) };
            eng.forward(sp);
            q4t::dump_capture::detach(eng);
            const auto                      t = d.all("ple_embd", -1);
            std::vector<std::vector<float>> out;
            for (const q4t::dump_tensor * x : t) {
                out.push_back(x->data);
            }
            return out;
        };
        const std::vector<std::vector<float>> cut_rows  = rows_of(cut);
        const std::vector<std::vector<float>> solo_rows = rows_of(std::vector<int32_t>{ cut[4], cut[5] });
        Q4T_CHECK(cut_rows.size() == 8 && solo_rows.size() == 2, "eos: 8 and 2 micro-batches expected, got %zu and %zu",
                  cut_rows.size(), solo_rows.size());
        const std::string l4 =
            v + (p.ngram >= 3 ? " eos: the row after the cut reads as a sequence started at that token"
                              : " eos (ngram 2: no cut to see): position 4 reads as a sequence start");
        const std::string l5 = v + " eos: an EOS in the window reads as a missing predecessor";
        q4t::check_bits(l4.c_str(), cut_rows[4], solo_rows[0]);
        q4t::check_bits(l5.c_str(), cut_rows[5], solo_rows[1]);
    }
    const std::string label = v + (p.ngram >= 3 ? " EOS cut" : " EOS in the window (ngram 2: no cut to see)");
    check_run(p, std::vector<q4::ref_span>{ token_span(0, cut) }, 1, label.c_str());
}

void test_tiny_embd(const char * variant) {
    std::unique_ptr<q4::model> keep;
    tiny_ple                  p;
    if (!load_tiny_ple(variant, keep, p)) {
        return;
    }
    // a picture: embedding rows of n_embd values, each with its own four M-RoPE components (q4_ref.h, ref_span)
    const int32_t        n = 5;
    std::vector<float>   rows((size_t) n * p.E);
    std::vector<int32_t> pos((size_t) n * 4);
    q4t::rng             r(0xe3bd0u + (uint32_t) p.E);
    for (int32_t i = 0; i < n; ++i) {
        const std::vector<float> row = q4t::normal_vec(r, (size_t) p.E);
        std::copy(row.begin(), row.end(), rows.begin() + (size_t) i * p.E);
        pos[(size_t) i * 4 + 0] = i;      // t
        pos[(size_t) i * 4 + 1] = i / 2;  // y
        pos[(size_t) i * 4 + 2] = i % 2;  // x
        pos[(size_t) i * 4 + 3] = 0;      // z
    }
    q4::ref_span span;
    span.seq    = 0;
    span.n      = n;
    span.embd   = rows.data();
    span.pos    = pos.data();
    span.logits = q4::ref_logits::none;
    const std::string label = std::string(variant) + " embedding rows";
    check_run(p, std::vector<q4::ref_span>{ span }, 1, label.c_str());
}

// bench: times per call at the real model's PLE shape (E 2048, hc 4, four taps, a 3-gram), the bytes each kernel
// must move (its inputs and outputs once) per microsecond
void test_bench() {
#if defined(Q4_GPU_EMU) || defined(Q4_GPU_SYCL)
    q4t::note("  (no timing under the emulation or SYCL on the CPU)\n");
#else
    const int32_t E = 2048, hc = 4, kern = 4, ngram = 3, hl = (kern - 1) * ngram, D = hc * E;
    q4t::rng      r(0xbe7c4u);
    for (const int32_t T : { 1, 512, 2048 }) {
        const size_t          td = (size_t) T * D;
        q4t::dev_buf<float>   keyn(q4t::normal_vec(r, td)), query(q4t::normal_vec(r, td)), res(q4t::normal_vec(r, td));
        q4t::dev_buf<float>   value(q4t::normal_vec(r, (size_t) T * E));
        q4t::dev_buf<float>   wn(q4t::uniform_vec(r, (size_t) D, 0.5f, 1.5f));
        q4t::dev_buf<float>   wc(q4t::normal_vec(r, (size_t) D * kern)), state(q4t::normal_vec(r, (size_t) D * hl));
        q4t::dev_buf<float>   gate((size_t) T * hc), gated(td), normalized(td), conv(td);
        q4t::dev_buf<q4_step> step(std::vector<q4_step>{ make_step(T, 0) });
        q4a_ple               a;
        a.seq.step   = step.p;
        a.seq.rec    = nullptr;
        a.seq.T_cap  = T;
        a.keyn       = keyn.p;
        a.query      = query.p;
        a.value      = value.p;
        a.norm_w     = wn.p;
        a.gate       = gate.p;
        a.gated      = gated.p;
        a.normalized = normalized.p;
        a.n_embd     = E;
        a.hc         = hc;
        q4a_ple      c;
        c.seq           = a.seq;
        c.st.base       = reinterpret_cast<uint8_t *>(state.p);
        c.st.slot_bytes = (uint64_t) D * hl * 4u;
        c.st.off        = 0;
        c.normalized    = normalized.p;
        c.gated         = gated.p;
        c.conv_w        = wc.p;
        c.conv          = conv.p;
        c.res           = res.p;
        c.n_embd        = E;
        c.hc            = hc;
        c.kern          = kern;
        c.ngram         = ngram;
        c.hist          = hl;
        const double bytes_gate = ((double) T * D * 4.0 + (double) T * E + (double) D) * 4.0;
        const double bytes_conv = ((double) T * D * 5.0 + (double) D * hl * 2.0 + (double) D * kern) * 4.0;
        const int    iters      = T == 1 ? 500 : 50;
        for (int k = 0; k < 2; ++k) {
            for (int i = 0; i < 5; ++i) {
                k == 0 ? q4g_ple_gate((q4g_stream_t) 0, a) : q4g_ple_conv((q4g_stream_t) 0, c);
            }
            Q4G_CHECK(Q4G(DeviceSynchronize)());
            const auto t0 = std::chrono::steady_clock::now();
            for (int i = 0; i < iters; ++i) {
                k == 0 ? q4g_ple_gate((q4g_stream_t) 0, a) : q4g_ple_conv((q4g_stream_t) 0, c);
            }
            Q4G_CHECK(Q4G(DeviceSynchronize)());
            const double us    = q4t::seconds_since(t0) * 1e6 / iters;
            const double bytes = k == 0 ? bytes_gate : bytes_conv;
            std::printf("  bench %-9s T %3d  %8.2f us/call  %7.1f GB/s (inputs and outputs once)\n",
                        k == 0 ? "ple_gate" : "ple_conv", (int) T, us, bytes / us * 1e-3);
        }
    }
#endif
}

}  // namespace

Q4T_CASE(gate_twin) { test_gate_twin(); }
Q4T_CASE(a35_bars) { test_a35_bars(); }
Q4T_CASE(conv_twin) { test_conv_twin(); }
Q4T_CASE(conv_steps) { test_conv_steps(); }
Q4T_CASE(conv_restore) { test_conv_restore(); }
Q4T_CASE(refusals) { test_refusals(); }
Q4T_CASE(check) { ple_check_dev(); }
Q4T_CASE(tiny_full_one_batch) { test_tiny("full", 64, "q4tiny-full one batch"); }
Q4T_CASE(tiny_full_steps) { test_tiny("full", 1, "q4tiny-full one token per step"); }
Q4T_CASE(tiny_full_eos) { test_tiny_eos("full"); }
Q4T_CASE(tiny_full_embd) { test_tiny_embd("full"); }
Q4T_CASE(tiny_wide_one_batch) { test_tiny("wide", 64, "q4tiny-wide one batch"); }
Q4T_CASE(tiny_wide_steps) { test_tiny("wide", 1, "q4tiny-wide one token per step"); }
Q4T_CASE(tiny_wide_eos) { test_tiny_eos("wide"); }
Q4T_CASE(tiny_wide_embd) { test_tiny_embd("wide"); }
Q4T_CASE(bench) { test_bench(); }

int main(int argc, char ** argv) {
    q4t::note("test_ple: backend %s, device %s, sub-group %d\n", Q4_GPU_BACKEND, q4t::device_name().c_str(),
              q4t::device_warp());
    return q4t::run(argc, argv, "test_ple");
}
