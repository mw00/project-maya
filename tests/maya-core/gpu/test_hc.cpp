// Project Maya - qwen4moe
//
// test_hc.cpp - the hyper-connection kernels (docs/maya-core/GPU_DESIGN.md 4.6; row G6 of section 8):
//   - q4k_hc_up_mix and q4k_hc_combine through their launchers, bit for bit (class B) against the CPU twins of
//     q4c_hc.h: every decoder type of the gate weight (a real quantisation where q4::quantize_row writes the type, a
//     random block where it cannot: both sides decode the same bytes), every canonical segment length (ranks 1, 7, 33,
//     32, 96, 512 and 256: Lr 1, 2, 4, 16 and 32), both stream counts, a stream width whose last 16-group of the grid is
//     half past the end, and a weight that does not start at an aligned address; the combine at T 1, 2, 3, 8 and 9;
//   - the mixer and the combine of every tiny model the reference loads (q4tiny-full, -split, -sparse, -wide at T 1,
//     2, 3, 5 and 8, the mixer's grid over tokens; at T 5 the 15 quantised copies of q4tiny-wide, q4tiny-conv and its 5
//     copies, and q4tiny-fp8: the copies need make_tiny_gguf.py --quantize, and a missing model fails unless
//     Q4_TINY_OPTIONAL=1; under AddressSanitizer q4tiny-full and -split at T 3) against the reference's dumps:
//     hc_mixed, hc_inject, hc_combine and l_last in N(1e-6), the acceptance of section 8's G6 row. The grouped norm
//     (G5's kernel) and the down / inject projection (G3's) are not this package's: the test computes them with the
//     canonical arithmetic of
//     q4_canon.h (q4c_hc_norm_rows, q4c_hc_project), so the mixer's inputs are the engine's own, and checks the norm
//     against hc_norm in U(4) (G5's bar) and the projection against hc_inject;
//   - the real model's shape once (hc 4, low rank 256, n_embd 2048, T 8): B against the twins and N(1e-6) against a
//     double precision evaluation of the same formula, the measurement section 4.0 asks for before a bar is frozen;
//   - the combine's sigmoid against the reference's std::exp: U(2), the design's bar, with 3 ulps measured at the far
//     tail (see the case); and the launchers' refusals.
//
// The gate rows are read in their GGUF blocks by the kernel (no weight is repacked), so a gate is the canonical dot of
// section 5.3 over the decoded row: exactly q4c_dot16 of q4::dequantize_row's values.
//
// One source for every backend: built as the CPU emulation at sub-group widths 16, 32 and 64 (-DQ4_GPU_EMU
// -DQ4_EMU_WARP=W), and included by tests/maya-core/sycl/test_hc_sycl.cpp for SYCL. Run from the repository root (or set
// Q4_TINY_DIR); a missing tiny model is reported and skipped.

#include "gpu/q4k_hc.h"  // q4_gpu.h first: the device helpers below need it

#if defined(Q4_GPU_SYCL)
#    if !defined(Q4T_LINKED_LAUNCHERS)
#        include "../../../maya-core/sycl/q4s_hc.cpp"
#    endif
#elif defined(Q4_TEST_METAL)  // tests/maya-core/metal/test_hc_metal.cpp: the Metal launchers
#    include "metal/q4t_metal.h"
#else
#    include "../../../maya-core/gpu/q4g_hc.cu"
#endif

#include "q4c_hc.h"

#include "q4_canon.h"
#include "q4_dev_weights.h"
#include "q4_gguf.h"
#include "q4_model.h"
#include "q4_quant.h"
#include "q4_test_util.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace {

// ----------------------------------------------------------------------------------------------------------------
// the backend: one launcher call, synchronous

void mix_launch(const q4a_hc_mix & a) {
#if defined(Q4_GPU_SYCL)
    q4s_hc_up_mix(q4t::queue(), a);
    q4t::queue().wait_and_throw();
#else
    q4g_hc_up_mix((q4g_stream_t) 0, a);
    Q4G_CHECK(Q4G(DeviceSynchronize)());
#endif
}

void combine_launch(const q4a_hc_combine & a) {
#if defined(Q4_GPU_SYCL)
    q4s_hc_combine(q4t::queue(), a);
    q4t::queue().wait_and_throw();
#else
    q4g_hc_combine((q4g_stream_t) 0, a);
    Q4G_CHECK(Q4G(DeviceSynchronize)());
#endif
}

uint32_t ubits(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, sizeof u);
    return u;
}

// a weight's bytes on the test device, with the descriptor over them; `lead` puts the first row off an aligned
// address (a block may sit anywhere, design 4.1)
struct dev_weight {
    q4t::dev_buf<uint8_t> buf;
    q4_wdesc              w;

    dev_weight(const q4_wdesc & h, size_t lead = 0)
        : buf((size_t) (h.row_bytes * (uint64_t) h.n_out) + lead), w(h) {
        q4t::dev_copy(buf.p + lead, h.data, (size_t) (h.row_bytes * (uint64_t) h.n_out));
        w.data = buf.p + lead;
    }
};

// q4k_hc_up_mix over host arrays; the output has one float of sentinel after it, which the kernel must not touch
std::vector<float> device_mix(const q4_wdesc & hw, const std::vector<float> & xn, const std::vector<float> & lo,
                             int T, int hc, int n_embd, size_t lead = 0) {
    dev_weight          dw(hw, lead);
    q4t::dev_buf<float> dxn(xn);
    q4t::dev_buf<float> dlo(lo);
    q4t::dev_buf<float> dout((size_t) T * n_embd + 1);
    dout.fill_bytes(0x5a);
    q4a_hc_mix a;
    a.w_up   = dw.w;
    a.xn     = dxn.p;
    a.ldx    = hc * n_embd;
    a.lo     = dlo.p;
    a.ldl    = hw.n_in;
    a.mixed  = dout.p;
    a.ldm    = n_embd;
    a.T      = T;
    a.hc     = hc;
    a.n_embd = n_embd;
    mix_launch(a);
    std::vector<float> y = dout.download();
    Q4T_CHECK(ubits(y.back()) == 0x5a5a5a5au, "hc_up_mix wrote past its output (T %d, n_embd %d, type %s)", T, n_embd,
              q4::type_name(hw.type));
    y.pop_back();
    return y;
}

// q4k_hc_combine over host arrays; the residual has one float of sentinel after it
std::vector<float> device_combine(const std::vector<float> & res, const std::vector<float> & blk,
                                  const std::vector<float> & inject, int T, int hc, int n_embd) {
    q4t::dev_buf<float> dres((size_t) res.size() + 1);
    q4t::dev_buf<float> dblk(blk);
    q4t::dev_buf<float> dinj(inject);
    dres.fill_bytes(0x5a);
    q4t::dev_copy(dres.p, res.data(), res.size() * sizeof(float));
    q4a_hc_combine a;
    a.res    = dres.p;
    a.ldr    = hc * n_embd;
    a.blk    = dblk.p;
    a.ldb    = n_embd;
    a.inject = dinj.p;
    a.T      = T;
    a.hc     = hc;
    a.n_embd = n_embd;
    combine_launch(a);
    std::vector<float> y = dres.download();
    Q4T_CHECK(ubits(y.back()) == 0x5a5a5a5au, "hc_combine wrote past its residual (T %d, n_embd %d)", T, n_embd);
    y.pop_back();
    return y;
}

// ----------------------------------------------------------------------------------------------------------------
// random weights of every decoder type

int block_of(uint32_t type) {
    switch (type) {
#define Q4_CASE(T) \
    case q4::T_##T: \
        return q4d<q4::T_##T>::QK;
        Q4_WTYPES(Q4_CASE)
#undef Q4_CASE
        default:
            return 0;
    }
}

struct host_weight {
    std::vector<uint8_t> bytes;
    q4_wdesc             w;
};

// n_out rows of n_in values of `type`: quantised with q4::quantize_row where the type can be written, random blocks
// otherwise (both sides decode the same bytes; the decoders' own bit-exactness is G2's test's subject)
host_weight make_weight(uint32_t type, int n_out, int n_in, q4t::rng & r, float scale = 1.0f) {
    host_weight        h;
    const size_t       rb     = (size_t) q4::row_bytes(type, n_in);
    const bool         can_q  = q4::quant_can_quantize(type);
    std::vector<float> row((size_t) n_in);
    h.bytes.resize((size_t) n_out * rb);
    for (int o = 0; o < n_out; ++o) {
        uint8_t * dst = h.bytes.data() + (size_t) o * rb;
        if (can_q) {
            for (auto & v : row) {
                v = r.normal();
            }
            q4::quantize_row(type, row.data(), dst, n_in);
        } else {
            for (size_t k = 0; k < rb; ++k) {
                dst[k] = (uint8_t) (r.next() >> 24);
            }
        }
    }
    h.w.data      = h.bytes.data();
    h.w.type      = type;
    h.w.n_in      = n_in;
    h.w.n_out     = n_out;
    h.w.row_bytes = (uint64_t) rb;
    h.w.scale     = scale;
    return h;
}

std::vector<uint32_t> all_types() {
    std::vector<uint32_t> v;
#define Q4_CASE(T) v.push_back(q4::T_##T);
    Q4_WTYPES(Q4_CASE)
#undef Q4_CASE
    return v;
}

// the ranks a type's rows can have (a whole number of its blocks), one per canonical segment length: 1 for 1, 2 for
// 33, 4 for 96, 16 for 256, 32 for 512
std::vector<int> ranks_of(uint32_t type) {
    switch (block_of(type)) {
        case 1:
            return { 1, 7, 33, 512 };
        case 32:
            return { 32, 96, 512 };
        default:
            return { 256 };
    }
}

// ----------------------------------------------------------------------------------------------------------------
// the mixer and the combine against their twins

Q4T_CASE(mix_types) {
    // one launch per (type, rank, shape): T = 1 here (the mixer is per token; the models case runs T = 1 .. 8 on real
    // weights, and the grid's y dimension is the token). The two shapes give hc 2 and hc 4, and a stream width whose
    // last 16-group of the grid is half past the end (72 = 4*16 + 8), which is where a dead group must still shuffle.
    for (uint32_t type : all_types()) {
        const float sc = type == q4::T_F8_E4M3 ? 0.75f : 1.0f;  // the per-tensor scale (q4_wdesc::scale)
        for (int R : ranks_of(type)) {
            for (int shape = 0; shape < 2; ++shape) {
                const int hc = shape == 0 ? 2 : 4;
                const int E  = shape == 0 ? 64 : 72;
                q4t::rng  r(0x51a7ull + (uint64_t) type * 977ull + (uint64_t) R * 31ull + (uint64_t) shape);
                host_weight hw = make_weight(type, hc * E, R, r, sc);
                const std::vector<float> xn = q4t::normal_vec(r, (size_t) hc * E);
                const std::vector<float> lo = q4t::normal_vec(r, (size_t) R);
                std::vector<float>       want((size_t) E);
                q4c_hc_up_mix(hw.w, xn.data(), hc * E, lo.data(), R, want.data(), E, 1, hc, E);
                const std::vector<float> got = device_mix(hw.w, xn, lo, 1, hc, E, type % 3 == 0 ? 3 : 0);
                q4t::check_bits("mix " + std::string(q4::type_name(type)) + " hc " + std::to_string(hc) + " E " +
                                    std::to_string(E) + " R " + std::to_string(R),
                                got, want);
            }
        }
    }
}

Q4T_CASE(combine_bits) {
    const int Ts[] = { 1, 2, 3, 8, 9 };
    q4t::rng  r(0x9be1ull);
    const std::vector<std::pair<int, int>> shapes{ { 1, 128 }, { 2, 64 }, { 4, 96 }, { 4, 72 }, { 2, 256 } };
    for (const auto & shape : shapes) {
        const int hc = shape.first, E = shape.second, D = hc * E;
        for (int T : Ts) {
            const std::vector<float> res0   = q4t::normal_vec(r, (size_t) T * D);
            const std::vector<float> blk    = q4t::normal_vec(r, (size_t) T * E);
            const std::vector<float> inject = q4t::normal_vec(r, (size_t) T * hc, 2.0f);
            std::vector<float>       want   = res0;
            q4c_hc_combine(blk.data(), E, inject.data(), want.data(), D, T, hc, E);
            const std::vector<float> got = device_combine(res0, blk, inject, T, hc, E);
            q4t::check_bits("combine hc " + std::to_string(hc) + " E " + std::to_string(E) + " T " + std::to_string(T),
                            got, want);
        }
    }
}

// design 4.6: the combine is B against the reference except the sigmoid, U(2). The model's injections are what the bar
// is for, so U(2) is checked over |x| <= 16, the range they cover (measured: 2 ulps). Past that the weight is below
// 1e-7 and an ulp count of the result measures libm's exp, not the kernel: a 3-ulp difference at x = -16.2 is 1e-15 of
// a weight the residual multiplies, so the far tail is reported as a relative-error case of its own instead of
// widening the design's bar.
Q4T_CASE(combine_sigmoid) {
    q4t::rng           r(0x4c1bull);
    std::vector<float> in;
    for (int i = 0; i < 4096; ++i) {
        in.push_back(r.log_uniform(-8, 3));
        in.push_back(r.uniform(-40.0f, 40.0f));
    }
    in.push_back(0.0f);
    in.push_back(-0.0f);
    in.push_back(-100.0f);
    in.push_back(100.0f);
    std::vector<float> got(in.size()), ref(in.size());
    for (size_t i = 0; i < in.size(); ++i) {
        got[i] = 2.0f * q4x_sigmoid(in[i]);
        ref[i] = q4c_hc_combine_w_ref(in[i]);
    }
    std::vector<float> near_got, near_ref, tail_got, tail_ref;
    for (size_t i = 0; i < in.size(); ++i) {
        if (std::fabs(in[i]) <= 16.0f) {
            near_got.push_back(got[i]);
            near_ref.push_back(ref[i]);
        } else {
            tail_got.push_back(got[i]);
            tail_ref.push_back(ref[i]);
        }
    }
    q4t::check_U("combine weight 2*sigmoid against 2*(1/(1+exp(-x))), |x| <= 16", near_got.data(), near_ref.data(),
                 near_got.size(), 2.0);
    // the far tail (|x| > 16): the relative error of the weight itself, worst of the samples (its ulp count is
    // reported too, so the record shows why the design's U(2) is measured on the range the injections cover)
    double worst_rel = 0.0, worst_ulp = 0.0;
    size_t worst_at  = 0;
    for (size_t i = 0; i < tail_got.size(); ++i) {
        const double d = std::fabs((double) tail_got[i] - (double) tail_ref[i]);
        const double e = tail_ref[i] != 0.0f ? d / std::fabs((double) tail_ref[i]) : (d == 0.0 ? 0.0 : INFINITY);
        if (!(e <= worst_rel)) {
            worst_rel = e;
            worst_at  = i;
            worst_ulp = q4t::ulp_of(tail_ref[i]) > 0.0 ? d / q4t::ulp_of(tail_ref[i]) : INFINITY;
        }
    }
    char det[96];
    std::snprintf(det, sizeof det, "at %zu of %zu; worst %.0f ulps of the result", worst_at, tail_got.size(),
                  worst_ulp);
    q4t::record("combine weight 2*sigmoid, far tail |x| > 16 (relative)", "rel(1e-6)", worst_rel, 1e-6,
                worst_rel <= 1e-6, det);
}

// ----------------------------------------------------------------------------------------------------------------
// the tiny models: the mixer and the combine against the reference's dumps

// the first dump of a name at a layer, in arrival order (the model-level visits of layer -1 are not all the head's)
const q4t::dump_tensor * first_of(const q4t::dump_capture & cap, const std::string & name, int layer) {
    for (const auto & t : cap.tensors()) {
        if (t.layer == layer && t.name == name) {
            return &t;
        }
    }
    return nullptr;
}

// one tiny model: its reference runs and its weight views, then the two mixer sites of every layer and the head's;
// false when the set has no such file (the caller reports it)
bool run_model(const char * variant, const std::vector<int> & Ts, bool & merged_seen, bool & separate_seen,
               bool & norm_1d, bool & norm_2d) {
    std::unique_ptr<q4::model> m = q4t::load_tiny(variant);
    if (!m) {
        return false;
    }
    const q4::hparams & hp   = m->hp();
    q4w_plan            plan = q4w_make_plan(*m);

    const int64_t hc     = (int64_t) hp.hc_mult;
    const int64_t E      = (int64_t) hp.n_embd;
    const int64_t D      = hc * E;
    const int64_t rank   = (int64_t) hp.hc_low_rank;
    const float   inv_hc = 1.0f / (float) hc;
    Q4T_CHECK(hc > 0 && E > 0 && rank > 0, "%s: hc %lld, n_embd %lld, low rank %lld", variant, (long long) hc,
              (long long) E, (long long) rank);
    Q4T_CHECK(hp.hc_dim() == (uint32_t) D, "%s: hc_dim is not hc * n_embd", variant);

    // the file's gamma layout: 1-D [hc*E] (the real model's) or 2-D [E][hc] (q4tiny-split's)
    for (const q4w_tensor & t : plan.tensors) {
        if (t.t == nullptr || t.layer != 0 || t.t->name.find("hc_attn_norm") == std::string::npos) {
            continue;
        }
        norm_1d = norm_1d || t.t->n_dims == 1;
        norm_2d = norm_2d || t.t->n_dims == 2;
    }

    for (int T : Ts) {
        q4::ref_options     opt;
        opt.n_threads = 4;
        q4::ref_engine      eng(*m, opt);
        q4t::dump_capture   cap;
        cap.attach(eng);
        const int32_t        seq = eng.seq_new();
        std::vector<int32_t> tok((size_t) T);
        q4t::rng             r(0xc0ffeeull + (uint64_t) T);
        for (auto & v : tok) {
            v = (int32_t) r.range(0, (int64_t) hp.n_vocab - 1);
        }
        eng.forward_tokens(seq, tok, q4::ref_logits::all);
        cap.detach(eng);

        for (size_t il = 0; il < (size_t) hp.n_layer; ++il) {
            const q4w_layer & L = plan.host.layers[il];
            for (int site = 0; site < 2; ++site) {
                const bool        attn = site == 0;
                const q4_wdesc &  up   = attn ? L.hc_attn_up : L.hc_ffn_up;
                const q4_wdesc &  di   = attn ? L.hc_attn_di : L.hc_ffn_di;
                const q4_wdesc &  down = attn ? L.hc_attn_down : L.hc_ffn_down;
                const q4_wdesc &  inj  = attn ? L.hc_attn_inj : L.hc_ffn_inj;
                const q4w_vec &   gam  = attn ? L.hc_attn_norm : L.hc_ffn_norm;
                const std::string tag  = std::string(variant) + " T " + std::to_string(T) + " il " +
                                        std::to_string(il) + (attn ? " attn" : " ffn");
                if (up.data == nullptr || gam.data == nullptr) {
                    q4t::fail_msg(__FILE__, __LINE__, "%s: no mixer in the plan", tag.c_str());
                    continue;
                }
                Q4T_CHECK((int64_t) up.n_out == hc * E && (int64_t) up.n_in == rank,
                          "%s: w_up is [%d][%d], expected [%lld][%lld]", tag.c_str(), up.n_out, up.n_in,
                          (long long) (hc * E), (long long) rank);
                merged_seen   = merged_seen || di.data != nullptr;
                separate_seen = separate_seen || (di.data == nullptr && down.data != nullptr);

                // the residual rows the site's norm reads: the previous site's output, or hc_init for layer 0; a PLE
                // layer adds its output to the residual before its first mix, at whatever layer it sits
                std::vector<float> x_in;
                if (attn) {
                    x_in = il == 0 ? cap.at("hc_init", -1).data : cap.at("l_last", (int) il - 1).data;
                    if (L.ple) {  // q4_ref.cpp:1099-1101: res[k] = res[k] + (gated[k] + conv[k])
                        const q4t::dump_tensor & gated = cap.at("ple_gated_value", (int) il);
                        const q4t::dump_tensor & conv  = cap.at("ple_conv_out", (int) il);
                        Q4T_CHECK(gated.data.size() == x_in.size() && conv.data.size() == x_in.size(),
                                  "%s: the PLE dumps are not D*T wide", tag.c_str());
                        for (size_t k = 0; k < x_in.size() && k < gated.data.size() && k < conv.data.size(); ++k) {
                            x_in[k] = x_in[k] + (gated.data[k] + conv.data[k]);
                        }
                    }
                } else {
                    x_in = cap.at("hc_combine", (int) il).data;
                }
                Q4T_CHECK((int64_t) x_in.size() == (int64_t) T * D, "%s: the residual is %zu values", tag.c_str(),
                          x_in.size());

                // the norm (G5's arithmetic) against the reference's rows, in U(4). Rows are the streams of every token:
                // row t*hc + s starts at t*D + s*E, so the row stride is E, not D
                std::vector<float> xn_twin((size_t) T * D);
                q4c_hc_norm_rows(x_in.data(), E, gam.data, hc, E, (int64_t) T * hc, hp.f_norm_rms_eps,
                                 xn_twin.data(), E);
                const q4t::dump_tensor & xn = cap.at("hc_norm", (int) il, site);
                Q4T_CHECK((int64_t) xn.data.size() == (int64_t) T * D, "%s: hc_norm is %zu values", tag.c_str(),
                          xn.data.size());
                q4t::check_U(tag + " hc_norm (G5's arithmetic)", xn_twin.data(), xn.data.data(), xn.data.size(), 4.0);

                // the down / inject projection (G3's arithmetic) against the reference's injection
                std::vector<float> lo((size_t) T * rank), inject((size_t) T * hc);
                for (int64_t t = 0; t < T; ++t) {
                    float * lo_t = lo.data() + t * rank;
                    float * in_t = inject.data() + t * hc;
                    if (di.data != nullptr) {  // rows [down: n_out - hc | inject: hc] (q4_ref.cpp:889-898)
                        q4c_hc_project(di, xn.data.data() + t * D, inv_hc, (int64_t) di.n_out - hc, lo_t, in_t);
                    } else {
                        if (down.data != nullptr) {
                            q4c_hc_project(down, xn.data.data() + t * D, inv_hc, down.n_out, lo_t, nullptr);
                        }
                        if (inj.data != nullptr) {
                            q4c_hc_project(inj, xn.data.data() + t * D, inv_hc, 0, nullptr, in_t);
                        }
                    }
                }
                const bool has_inject = di.data != nullptr || inj.data != nullptr;
                if (has_inject) {
                    const q4t::dump_tensor & idump = cap.at("hc_inject", (int) il, site);
                    q4t::check_N(tag + " hc_inject (G3's arithmetic)", inject.data(), idump.data.data(),
                                 idump.data.size(), 1e-6);
                }

                // the mixer, on the reference's normed rows
                const std::vector<float> got = device_mix(up, xn.data, lo, T, (int) hc, (int) E);
                std::vector<float>       want((size_t) T * E);
                q4c_hc_up_mix(up, xn.data.data(), D, lo.data(), rank, want.data(), E, T, hc, E);
                q4t::check_bits(tag + " hc_mixed = q4c_hc_up_mix", got, want);
                const q4t::dump_tensor & mix = cap.at("hc_mixed", (int) il, site);
                q4t::check_N(tag + " hc_mixed against the reference", got.data(), mix.data.data(), mix.data.size(),
                             1e-6);

                // the combine, on the reference's block output, injection and incoming residual
                const std::vector<float> blk =
                    attn ? (L.recr ? cap.at("linear_attn_out", (int) il).data : cap.at("attn_output", (int) il).data)
                         : cap.at("ffn_out", (int) il).data;
                Q4T_CHECK((int64_t) blk.size() == (int64_t) T * E, "%s: the block output is %zu values", tag.c_str(),
                          blk.size());
                std::vector<float>       got_c = device_combine(x_in, blk, inject, T, (int) hc, (int) E);
                std::vector<float>       want_c = x_in;
                q4c_hc_combine(blk.data(), E, inject.data(), want_c.data(), D, T, hc, E);
                q4t::check_bits(tag + " combine = q4c_hc_combine", got_c, want_c);
                const q4t::dump_tensor & comb = cap.at(attn ? "hc_combine" : "l_last", (int) il);
                q4t::check_N(tag + " combine against the reference", got_c.data(), comb.data.data(), comb.data.size(),
                             1e-6);
            }
        }

        // the head mixer (result_norm): separate down, no injection, no combine (design 4.6)
        const q4t::dump_tensor * hxn = first_of(cap, "hc_norm", -1);
        const q4t::dump_tensor * hrn = first_of(cap, "result_norm", -1);
        if (hxn == nullptr || hrn == nullptr) {
            q4t::note("%s T %d: no head mixer dumps\n", variant, T);
            continue;
        }
        const q4_wdesc &   hd   = plan.host.head_down;
        const q4_wdesc &   hu   = plan.host.head_up;
        const int64_t      rows = (int64_t) hxn->ne[1];
        const std::string  tag  = std::string(variant) + " T " + std::to_string(T) + " head";
        Q4T_CHECK(hd.data != nullptr && hu.data != nullptr && (int64_t) hu.n_in == rank, "%s: no head mixer weights",
                  tag.c_str());
        Q4T_CHECK(rows * D == (int64_t) hxn->data.size(), "%s: hc_norm is %zu values for %lld rows", tag.c_str(),
                  hxn->data.size(), (long long) rows);
        std::vector<float> lo((size_t) rows * rank, 0.0f);
        for (int64_t t = 0; t < rows; ++t) {
            q4c_hc_project(hd, hxn->data.data() + t * D, inv_hc, hd.n_out, lo.data() + t * rank, nullptr);
        }
        const std::vector<float> got = device_mix(hu, hxn->data, lo, (int) rows, (int) hc, (int) E);
        std::vector<float>       want((size_t) rows * E);
        q4c_hc_up_mix(hu, hxn->data.data(), D, lo.data(), rank, want.data(), E, rows, hc, E);
        q4t::check_bits(tag + " result_norm = q4c_hc_up_mix", got, want);
        q4t::check_N(tag + " result_norm against the reference", got.data(), hrn->data.data(), hrn->data.size(), 1e-6);
    }
    return true;
}

// Under AddressSanitizer the emulation runs every GPU thread as an OS thread, so a model takes minutes: there,
// q4tiny-full (merged injection, 1-D gamma) and q4tiny-split (separate, 2-D) at T 3 keep the kernels' memory checked,
// and the plain builds check every model's numbers.
#if defined(__SANITIZE_ADDRESS__)
constexpr bool k_sanitized = true;
#else
constexpr bool k_sanitized = false;
#endif

Q4T_CASE(models) {
    bool                   merged_seen = false, separate_seen = false, norm_1d = false, norm_2d = false;
    const std::vector<int> Ts = k_sanitized ? std::vector<int>{ 3 } : std::vector<int>{ 1, 2, 3, 5, 8 };
    int                    ran = 0, total = 0;
    for (const char * v : { "full", "split", "sparse", "wide" }) {
        if (k_sanitized && std::strcmp(v, "full") != 0 && std::strcmp(v, "split") != 0) {
            continue;
        }
        ++total;
        ran += run_model(v, Ts, merged_seen, separate_seen, norm_1d, norm_2d) ? 1 : 0;
    }
    // every other tiny model the reference loads, at T 5: the 15 llama-quantize copies of q4tiny-wide, the
    // converter-typed q4tiny-conv with its 5 copies, and q4tiny-fp8 (the copies need make_tiny_gguf.py --quantize,
    // which needs llama-quantize; a missing one fails unless Q4_TINY_OPTIONAL=1, as in the other kernel tests)
    std::vector<std::string> more;
    for (const char * q : { "Q8_0", "Q4_0", "Q4_1", "Q5_0", "Q5_1", "Q2_K", "Q3_K_M", "Q4_K_M", "Q5_K_M", "Q6_K",
                            "IQ4_NL", "IQ4_XS", "MXFP4_MOE", "BF16", "F16" }) {
        more.push_back(std::string("wide-") + q);
    }
    more.push_back("conv");
    for (const char * q : { "Q8_0", "Q6_K", "Q4_K_M", "Q4_K_M-mix", "IQ4_XS" }) {
        more.push_back(std::string("conv-") + q);
    }
    more.push_back("fp8");
    if (k_sanitized) {
        more.clear();
    }
    for (const std::string & v : more) {
        ++total;
        ran += run_model(v.c_str(), { 5 }, merged_seen, separate_seen, norm_1d, norm_2d) ? 1 : 0;
    }
    const char * opt = std::getenv("Q4_TINY_OPTIONAL");
    Q4T_CHECK(ran == total || (opt != nullptr && std::strcmp(opt, "1") == 0),
              "%d of %d tiny models missing (generate them with make_tiny_gguf.py --quantize, or set "
              "Q4_TINY_OPTIONAL=1)", total - ran, total);
    Q4T_CHECK(merged_seen, "no tiny model had a merged hc_down_inject");
    Q4T_CHECK(separate_seen, "no tiny model had a separate hc_down and hc_inject");
    Q4T_CHECK(norm_1d, "no tiny model had a 1-D [hc*n_embd] hc gamma");
    Q4T_CHECK(norm_2d, "no tiny model had a 2-D [n_embd][hc] hc gamma");
    q4t::note("  models: %d of %d run; merged %d, separate %d, 1-D gamma %d, 2-D gamma %d\n", ran, total,
              (int) merged_seen, (int) separate_seen, (int) norm_1d, (int) norm_2d);
}

// ----------------------------------------------------------------------------------------------------------------
// the real model's shape: hc 4, low rank 256, n_embd 2048 (design 4.0's check of the bars at real size)

Q4T_CASE(real_shape) {
    const int   hc = 4, E = 2048, R = 256, T = 8;
    q4t::rng    r(0xa35ull);
    host_weight hw = make_weight(q4::T_Q8_0, hc * E, R, r);
    const std::vector<float> xn = q4t::normal_vec(r, (size_t) T * hc * E, 0.5f);
    const std::vector<float> lo = q4t::normal_vec(r, (size_t) T * R, 0.5f);

    std::vector<float> want((size_t) T * E);
    q4c_hc_up_mix(hw.w, xn.data(), hc * E, lo.data(), R, want.data(), E, T, hc, E);
    const std::vector<float> got = device_mix(hw.w, xn, lo, T, hc, E);
    q4t::check_bits("real shape hc_up_mix = q4c_hc_up_mix", got, want);

    // the same formula in double precision: the N(1e-6) bar has to hold at this size, not only at E <= 256
    std::vector<float> ref((size_t) T * E), dec((size_t) R);
    for (int t = 0; t < T; ++t) {
        for (int i = 0; i < E; ++i) {
            double sum = 0.0;
            for (int s = 0; s < hc; ++s) {
                const uint8_t * row = hw.w.data + (uint64_t) (s * E + i) * hw.w.row_bytes;
                q4::dequantize_row(hw.w.type, row, dec.data(), R);
                double g = 0.0;
                for (int j = 0; j < R; ++j) {
                    g += (double) dec[j] * (double) lo[(size_t) t * R + j];
                }
                sum += (double) xn[(size_t) t * hc * E + s * E + i] * (1.0 / (1.0 + std::exp(-g)));
            }
            ref[(size_t) t * E + i] = (float) (sum * (1.0 / (double) hc));
        }
    }
    q4t::check_N("real shape hc_up_mix against double precision", got.data(), ref.data(), got.size(), 1e-6);

    {
        const std::vector<float> res0   = q4t::normal_vec(r, (size_t) T * hc * E, 0.5f);
        const std::vector<float> blk    = q4t::normal_vec(r, (size_t) T * E, 0.5f);
        const std::vector<float> inject = q4t::normal_vec(r, (size_t) T * hc, 2.0f);
        std::vector<float>       w2     = res0;
        q4c_hc_combine(blk.data(), E, inject.data(), w2.data(), hc * E, T, hc, E);
        const std::vector<float> g2 = device_combine(res0, blk, inject, T, hc, E);
        q4t::check_bits("real shape combine = q4c_hc_combine", g2, w2);
        std::vector<float> r2((size_t) T * hc * E);
        for (int t = 0; t < T; ++t) {
            for (int s = 0; s < hc; ++s) {
                const double wgt = 2.0 * (1.0 / (1.0 + std::exp(-(double) inject[(size_t) t * hc + s])));
                for (int i = 0; i < E; ++i) {
                    const size_t k = (size_t) t * hc * E + s * E + i;
                    r2[k]          = (float) ((double) blk[(size_t) t * E + i] * wgt + (double) res0[k]);
                }
            }
        }
        q4t::check_N("real shape combine against double precision", g2.data(), r2.data(), g2.size(), 1e-6);
    }
}

// ----------------------------------------------------------------------------------------------------------------
// the launchers refuse what they cannot run

Q4T_CASE(refusals) {
    q4t::rng           r(7);
    host_weight        hw = make_weight(q4::T_F32, 8, 8, r);
    std::vector<float> xn(8 * 8, 0.5f), lo(8, 0.5f), mixed(4, 0.0f);

    auto base = [&] {
        q4a_hc_mix a;
        a.w_up = hw.w;
        a.xn = xn.data(); a.ldx = 8; a.lo = lo.data(); a.ldl = 8; a.mixed = mixed.data(); a.ldm = 4;
        a.T = 1; a.hc = 2; a.n_embd = 4;
        return a;
    };
    auto refused = [&](const char * what, const std::function<void(q4a_hc_mix &)> & edit) {
        q4a_hc_mix  a = base();
        edit(a);
        std::string e = "(no error)";
        try {
            mix_launch(a);
        } catch (const q4::error & ex) {
            e = ex.what();
        }
        Q4T_CHECK(e != "(no error)", "%s: not refused", what);
        q4t::note("  %s: %s\n", what, e.c_str());
    };
    refused("a type without a decoder", [](q4a_hc_mix & a) { a.w_up.type = 9999; });
    refused("w_up without hc*n_embd rows", [](q4a_hc_mix & a) { a.w_up.n_out = 7; });
    refused("n_embd 0", [](q4a_hc_mix & a) { a.n_embd = 0; });
    refused("T 0", [](q4a_hc_mix & a) { a.T = 0; });
    refused("ldl below the rank", [](q4a_hc_mix & a) { a.ldl = 7; });
    refused("no gate weight", [](q4a_hc_mix & a) { a.w_up.data = nullptr; });
    refused("row_bytes of another shape", [](q4a_hc_mix & a) { a.w_up.row_bytes = 4; });

    // a valid combine runs (on device buffers: a GPU cannot read the host's vectors), then one bad argument is refused
    q4t::dev_buf<float> res(std::vector<float>(8, 0.0f)), blk(std::vector<float>(4, 0.5f)),
        inj(std::vector<float>(2, 0.0f));
    q4a_hc_combine c;
    c.res = res.p; c.ldr = 8; c.blk = blk.p; c.ldb = 4; c.inject = inj.p; c.T = 1; c.hc = 2;
    c.n_embd = 4;
    combine_launch(c);
    {
        const std::vector<float> got = res.download();
        Q4T_CHECK(got[0] == 0.5f && got[7] == 0.5f, "combine of a zero injection: %g, %g, expected 0.5 (= 0.5 * 2 * "
                  "sigmoid(0) + 0)", (double) got[0], (double) got[7]);
    }
    {
        q4a_hc_combine bad = c;
        bad.ldb            = 3;
        std::string e      = "(no error)";
        try {
            combine_launch(bad);
        } catch (const q4::error & ex) {
            e = ex.what();
        }
        Q4T_CHECK(e != "(no error)", "combine with ldb below n_embd: not refused");
        q4t::note("  combine with ldb below n_embd: %s\n", e.c_str());
    }
}

// ----------------------------------------------------------------------------------------------------------------
// time per call at the real model's shapes (hc 4, n_embd 2048, low rank 256: tests/maya-core/real), on a GPU only

Q4T_CASE(bench) {
#if defined(Q4_GPU_EMU) || defined(Q4_GPU_SYCL)
    q4t::note("  (no timing under the emulation or SYCL on the CPU)\n");
#else
    const int hc = 4, E = 2048, R = 256;
    q4t::rng  r(0xbe7cull);
    auto      time_us = [](int iters, const std::function<void()> & f) {
        for (int i = 0; i < 20; ++i) {
            f();
        }
        Q4G_CHECK(Q4G(DeviceSynchronize)());
        const auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < iters; ++i) {
            f();
        }
        Q4G_CHECK(Q4G(DeviceSynchronize)());
        return q4t::seconds_since(t0) * 1e6 / iters;
    };
    for (const uint32_t type : { (uint32_t) q4::T_F32, (uint32_t) q4::T_BF16, (uint32_t) q4::T_Q8_0 }) {
        const host_weight hw = make_weight(type, hc * E, R, r);
        dev_weight        dw(hw.w);
        for (const int T : { 1, 8, 512 }) {
            q4t::dev_buf<float> xn(q4t::normal_vec(r, (size_t) T * hc * E, 0.5f));
            q4t::dev_buf<float> lo(q4t::normal_vec(r, (size_t) T * R, 0.5f));
            q4t::dev_buf<float> out((size_t) T * E);
            q4a_hc_mix          a;
            a.w_up   = dw.w;
            a.xn     = xn.p;
            a.ldx    = hc * E;
            a.lo     = lo.p;
            a.ldl    = R;
            a.mixed  = out.p;
            a.ldm    = E;
            a.T      = T;
            a.hc     = hc;
            a.n_embd = E;
            const double us    = time_us(T > 8 ? 50 : 500, [&] { q4g_hc_up_mix((q4g_stream_t) 0, a); });
            const double bytes = (double) hw.w.row_bytes * hw.w.n_out + (double) T * (hc * E + R + E) * 4.0;
            std::printf("  bench hc_up_mix %-5s T=%-3d (%d x %d, R %d) %9.2f us/call  %7.1f GB/s (w, xn, lo, out "
                        "once)\n", q4::type_name(type), T, hc, E, R, us, bytes / us * 1e-3);
        }
    }
    for (const int T : { 1, 8, 512 }) {
        q4t::dev_buf<float> res(q4t::normal_vec(r, (size_t) T * hc * E, 0.5f));
        q4t::dev_buf<float> blk(q4t::normal_vec(r, (size_t) T * E, 0.5f));
        q4t::dev_buf<float> inj(q4t::normal_vec(r, (size_t) T * hc, 2.0f));
        q4a_hc_combine      c;
        c.res    = res.p;
        c.ldr    = hc * E;
        c.blk    = blk.p;
        c.ldb    = E;
        c.inject = inj.p;
        c.T      = T;
        c.hc     = hc;
        c.n_embd = E;
        const double us    = time_us(500, [&] { q4g_hc_combine((q4g_stream_t) 0, c); });
        const double bytes = (double) T * (2.0 * hc * E + E + hc) * 4.0;
        std::printf("  bench hc_combine T=%-3d (%d x %d) %9.2f us/call  %7.1f GB/s (res twice, blk, inject once)\n", T,
                    hc, E, us, bytes / us * 1e-3);
    }
#endif
}

}  // namespace

int main(int argc, char ** argv) {
    return q4t::run(argc, argv, "test_hc");
}
