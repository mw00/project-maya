// Project Maya - qwen4moe
//
// test_head.cpp - G11, the output head's hand-off and the MTP block on the device (docs/maya-core/GPU_DESIGN.md 4.11,
// 6.4; row G11 of section 8):
//   - embed: the step's token rows decoded from the embedding table, and the hc identical copies that start the
//     residual, bit for bit (class B) against q4::dequantize_row; the record's own rows (a table kept on the host, a
//     host-decoded token row); the work-groups past the live T write nothing; the refusals of q4a_check_embed;
//   - mtp_in: hn, en and the eh_proj input rows (cat) bit for bit against the CPU twin (q4c_head.h), and within
//     U(4) of the reference's mtp_hnorm / mtp_enorm dumps for one MTP step of q4tiny-full;
//   - head_logits: the head of 4.11 as it is composed - the output norm (G5) over the streams, the low-rank down
//     projection (G3, silu'd), the head mixer (G6) and the output projection (G3) - on the reference's own
//     h_nextn rows of q4tiny-full: the logits of every output row N(1e-5) against the reference's result_output,
//     and its result_norm (the mixer's rows) N(1e-6); once at A35 shape (E 2048, hc 4, R 64, V 248320, with
//     Q4_HEAD_A35=1) the same composition bit for bit against the CPU canonical code (q4c_norm, q4c_hc_project,
//     q4c_hc_up_mix, q4c_gemv_row) and N(1e-5) against the reference's own arithmetic (8-accumulator dots, the norm
//     in double), which is 4.0's real-size measurement of the bar (measured 4.6e-7). The F16 and Q8_0 KV halves of
//     the row belong to the runs that hold a cache: G8's (stored K, V, indexer keys, attention) and G12's end-to-end
//     oracle runs (logits at each cache type); no kernel of this package reads K, V or the indexer keys;
//   - draft_pick: the top-k selection, the drafted id, p_top and the stop flag bit for bit against the CPU twin on
//     planted rows (ties, near-ties, a NaN, vocabularies 1 to 248320, the real width included), and against
//     ref_engine::mtp_draft on q4tiny-full: the tokens of a draft (class S: equal where the top-1/top-2 margin is
//     above 1e-4), p_top U(16), and the stop decision of a p_min that cuts the draft after 0, some and none of the
//     iterations;
//   - build_draft (q4_step_builder, design 6.4): the record of one draft iteration - its header, token, position,
//     RoPE row, the RoPE rows of the pools it completes and the zeroed areas it does not use - with its refusals.
//
// One source for every backend: built as the CPU emulation at widths 16, 32 and 64 (-DQ4_GPU_EMU -DQ4_EMU_WARP=W),
// and included by tests/maya-core/sycl/test_head_sycl.cpp for SYCL. Run from the repository root (or set Q4_TINY_DIR).
// The head itself (design 4.11) is the output norm and mixer (G5, G6) followed by the output projection (G3); this
// test composes those kernels over the head's own weights and judges the logits N(1e-5) against the reference's
// result_output, and once at A35 shape (E 2048, V 248320) bit for bit against the CPU canonical code and N(1e-5)
// against the reference's arithmetic.

#include "gpu/q4k_head.h"

#if defined(Q4_GPU_SYCL)
#    if !defined(Q4T_LINKED_LAUNCHERS)
#        include "../../../maya-core/sycl/q4s_gemv.cpp"
#        include "../../../maya-core/sycl/q4s_hc.cpp"
#        include "../../../maya-core/sycl/q4s_head.cpp"
#        include "../../../maya-core/sycl/q4s_norm.cpp"
#    else
#        include "gpu/q4k_gemv.h"
#        include "gpu/q4k_hc.h"
#        include "gpu/q4k_norm.h"
#    endif
#elif defined(Q4_TEST_METAL)  // tests/maya-core/metal/test_head_metal.cpp: the Metal launchers
#    include "metal/q4t_metal.h"
#else
#    include "../../../maya-core/gpu/q4g_gemv.cu"
#    include "../../../maya-core/gpu/q4g_hc.cu"
#    include "../../../maya-core/gpu/q4g_head.cu"
#    include "../../../maya-core/gpu/q4g_norm.cu"
#endif

#include "gpu/q4a_hc.h"    // the head mixer's arguments (G6)
#include "gpu/q4a_norm.h"  // the output norm's arguments (G5)
#include "q4_dev_step.h"
#include "q4_gguf.h"
#include "q4_model.h"
#include "q4_quant.h"
#include "q4_test_util.h"
#include "q4c_hc.h"    // the CPU twins of the mixer's steps
#include "q4c_norm.h"  // and of the norm
#include "q4c_head.h"  // and of this package's kernels

// The reference engine (q4_ref.o) is in every build of this test: q4_ref.o names the CPU lane's entry points
// (q4::cpu::lane_for_reference, the lane's matmul and MoE entries) whether or not the lane is used, so both cores
// carry the lane's generic kernels - the CMake targets build maya-core/cpu into q4_core, and
// tools/qwen4/gpu_emu_tests.sh compiles cpu/q4_cpu.cpp for it. These cases never take the lane (ref_options::cpu_lane
// is off), so the comparisons against the reference's dumps and against ref_engine::mtp_draft run in every build.

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

namespace {

// ----------------------------------------------------------------------------------------------------------------
// the backend: one launch call, synchronous

void embed_launch(const q4a_head & a) {
#if defined(Q4_GPU_SYCL)
    q4s_embed(q4t::queue(), a);
    q4t::queue().wait_and_throw();
#else
    q4g_embed((q4g_stream_t) 0, a);
    Q4G_CHECK(Q4G(DeviceSynchronize)());
#endif
}

void mtp_in_launch(const q4a_head & a) {
#if defined(Q4_GPU_SYCL)
    q4s_mtp_in(q4t::queue(), a);
    q4t::queue().wait_and_throw();
#else
    q4g_mtp_in((q4g_stream_t) 0, a);
    Q4G_CHECK(Q4G(DeviceSynchronize)());
#endif
}

void draft_launch(const q4a_head & a) {
#if defined(Q4_GPU_SYCL)
    q4s_draft_pick(q4t::queue(), a);
    q4t::queue().wait_and_throw();
#else
    q4g_draft_pick((q4g_stream_t) 0, a);
    Q4G_CHECK(Q4G(DeviceSynchronize)());
#endif
}

void head_check() {
#if defined(Q4_GPU_SYCL)
    q4s_head_check(q4t::queue());
#else
    q4g_head_check();
#endif
}

// ----------------------------------------------------------------------------------------------------------------
// a step record: the host bytes the builder writes and their device copy

struct step_buf {
    std::vector<uint8_t>  host;
    uint8_t *             rec = nullptr;
    q4t::dev_buf<uint8_t> dev;

    explicit step_buf(size_t bytes) : host(bytes + 16), dev(bytes) {
        rec = host.data();
        while (reinterpret_cast<uintptr_t>(rec) % 16 != 0) {
            ++rec;
        }
    }

    void upload(size_t bytes) { q4t::dev_copy(dev.p, rec, bytes); }

    // the record as the kernels read it: the header at the start of the device bytes
    q4a_seq seq(int32_t T_cap) const {
        q4a_seq s;
        s.step  = reinterpret_cast<const q4_step *>(dev.p);
        s.rec   = dev.p;
        s.T_cap = T_cap;
        return s;
    }
};

// ----------------------------------------------------------------------------------------------------------------
// host helpers

std::vector<float> tensor_floats(const q4::gguf_tensor * t) {
    const int64_t      n = t->ne[0] * t->ne[1] * t->ne[2] * t->ne[3];
    std::vector<float> v((size_t) n);
    q4::dequantize_row(t->type, t->data, v.data(), n);
    return v;
}

// every 4-byte word in [from, to) is exactly `bits` (used to see that a kernel wrote nothing)
template <class T>
bool all_bits(const T * v, size_t from, size_t to, uint32_t bits) {
    for (size_t i = from; i < to; ++i) {
        uint32_t u;
        std::memcpy(&u, v + i, sizeof u);
        if (u != bits) {
            return false;
        }
    }
    return true;
}

// B for integer outputs (the drafted ids)
bool check_i32(const std::string & what, const int32_t * got, const int32_t * want, size_t n) {
    size_t      bad = 0;
    std::string ex;
    for (size_t i = 0; i < n; ++i) {
        if (got[i] != want[i]) {
            if (bad < 4) {
                char b[96];
                std::snprintf(b, sizeof b, "%s[%zu] got %d want %d", bad ? "; " : "", i, got[i], want[i]);
                ex += b;
            }
            ++bad;
        }
    }
    char d[64];
    std::snprintf(d, sizeof d, "%zu of %zu differ", bad, n);
    return q4t::record(what, "B", (double) bad, 0.0, bad == 0, bad ? std::string(d) + ": " + ex : std::string(d));
}

// the two best logits of a row by the draft pick's order (for the S class's margin)
void top2(const std::vector<float> & lg, float & l0, float & l1) {
    l0 = -INFINITY;
    l1 = -INFINITY;
    for (float v : lg) {
        if (v != v) {
            continue;
        }
        if (v > l0) {
            l1 = l0;
            l0 = v;
        } else if (v > l1) {
            l1 = v;
        }
    }
}

// ----------------------------------------------------------------------------------------------------------------
// embed: the token rows and the hc copies of the residual

Q4T_CASE(embed_rows) {
    head_check();
    const std::unique_ptr<q4::model> m = q4t::load_tiny("full");
    if (!m) {
        return;
    }
    const q4::hparams &      hp = m->hp();
    const int32_t            E  = (int32_t) hp.n_embd;
    const int32_t            hc = (int32_t) hp.hc_mult;
    const int32_t            V  = (int32_t) hp.n_vocab;
    const q4::gguf_tensor *  te = m->w().tok_embd;
    Q4T_CHECK(te != nullptr && te->data != nullptr, "q4tiny-full has no token embedding");
    if (te == nullptr || te->data == nullptr) {
        return;
    }
    const uint64_t rb = q4::row_bytes(te->type, (int64_t) E);
    q4t::dev_buf<uint8_t> dw((size_t) (rb * (uint64_t) V));
    q4t::dev_copy(dw.p, te->data, (size_t) (rb * (uint64_t) V));

    const int32_t toks[4] = { 3, 1, V - 1, 0 };
    std::vector<float> want_rows((size_t) 4 * E), row((size_t) E);
    std::vector<float> rnd((size_t) 4 * E);
    for (int t = 0; t < 4; ++t) {
        q4::dequantize_row(te->type, te->data + (uint64_t) toks[t] * rb, row.data(), (int64_t) E);
        std::copy(row.begin(), row.end(), want_rows.begin() + (int64_t) t * E);
    }
    {
        q4t::rng r(0x9e3779b9u);
        for (float & v : rnd) {
            v = r.uniform(-1.0f, 1.0f);
        }
    }
    const int32_t pos4[16] = { 0, 0, 0, 0, 1, 1, 1, 0, 2, 2, 2, 0, 3, 3, 3, 0 };  // T x (t, y, x, z)
    for (int src = 0; src < 3; ++src) {  // 0: the table on the device, 1: host token rows, 2: embedding rows
        q4_step_options opt;
        opt.tok_rows     = src == 1;
        q4_step_builder b(*m, 6, false, opt, nullptr);
        step_buf        sb(b.layout().bytes);
        q4_cells        cells;
        q4_step_input   in;
        in.T     = 4;
        in.n_out = 0;
        if (src == 2) {
            in.embd = rnd.data();
            in.pos  = pos4;
        } else {
            in.tokens = toks;
        }
        const q4_step h = b.build(cells, in, sb.rec);
        Q4T_CHECK(h.T == 4 && h.n0 == 0, "%s: the record is not four inputs from an empty sequence", "embed");
        sb.upload(b.layout().bytes);

        q4t::dev_buf<float> dres((size_t) 6 * hc * E), drows((size_t) 6 * E);
        dres.fill_bytes(0x7f);
        drows.fill_bytes(0x7f);
        q4a_head a;
        a.seq    = sb.seq(6);
        a.embd.data       = src == 0 ? dw.p : nullptr;
        a.embd.row_bytes  = rb;
        a.embd.type       = te->type;
        a.embd.n_in       = E;
        a.embd.n_out      = V;
        a.hc              = hc;
        a.n_embd          = E;
        a.res             = dres.p;
        a.rows            = drows.p;
        embed_launch(a);

        const std::vector<float> got_rows = drows.download();
        const std::vector<float> got_res  = dres.download();
        const std::vector<float> & want   = src == 2 ? rnd : want_rows;
        std::vector<float> want_res((size_t) 4 * hc * E);
        for (int t = 0; t < 4; ++t) {
            for (int s = 0; s < hc; ++s) {
                std::copy(want.begin() + (int64_t) t * E, want.begin() + (int64_t) (t + 1) * E,
                          want_res.begin() + (int64_t) (t * hc + s) * E);
            }
        }
        const std::string which = src == 0 ? "table on the device" : src == 1 ? "host token rows" : "embedding rows";
        q4t::check_bits("embed rows, " + which, got_rows.data(), want.data(), (size_t) 4 * E);
        q4t::check_bits("embed residual hc copies, " + which, got_res.data(), want_res.data(), (size_t) 4 * hc * E);
        Q4T_CHECK(all_bits(got_rows.data(), (size_t) 4 * E, (size_t) 6 * E, 0x7f7f7f7fu),
                  "embed rows, %s: a work-group past the live T wrote input 4 or 5", which.c_str());
        Q4T_CHECK(all_bits(got_res.data(), (size_t) 4 * hc * E, (size_t) 6 * hc * E, 0x7f7f7f7fu),
                  "embed residual, %s: a work-group past the live T wrote input 4 or 5", which.c_str());
    }
    // the refusals
    auto refused = [](q4a_head a) {
        try {
            q4a_check_embed(a);
        } catch (const q4::error &) {
            return true;
        }
        return false;
    };
    q4a_head base;
    base.seq.step    = reinterpret_cast<const q4_step *>(1);
    base.seq.rec     = reinterpret_cast<const uint8_t *>(1);
    base.seq.T_cap   = 1;
    base.hc          = hc;
    base.n_embd      = E;
    base.res         = reinterpret_cast<float *>(1);
    base.embd.data   = reinterpret_cast<const uint8_t *>(1);
    base.embd.type   = te->type;
    base.embd.n_in   = E;
    base.embd.n_out  = V;
    base.embd.row_bytes = rb;
    Q4T_CHECK(!refused(base), "embed: a good launch was refused");
    {
        q4a_head a = base;
        a.embd.row_bytes = rb + 1;
        Q4T_CHECK(refused(a), "embed: a wrong row_bytes was accepted");
        a           = base;
        a.embd.type = 12345u;  // no decoder
        Q4T_CHECK(refused(a), "embed: a type without a decoder was accepted");
        a       = base;
        a.res   = nullptr;
        Q4T_CHECK(refused(a), "embed: a launch with no output was accepted");
        a       = base;
        a.n_embd = 0;
        Q4T_CHECK(refused(a), "embed: n_embd 0 was accepted");
        a      = base;
        a.seg  = 3;
        Q4T_CHECK(refused(a), "embed: segment length 3 was accepted");
        a          = base;
        a.seq.step = nullptr;
        Q4T_CHECK(refused(a), "embed: a launch without a record was accepted");
    }
}

// ----------------------------------------------------------------------------------------------------------------
// mtp_in: the norms, the gates and the eh_proj input rows

Q4T_CASE(mtp_in_rows) {
    head_check();
    const std::unique_ptr<q4::model> m = q4t::load_tiny("full");
    if (!m) {
        return;
    }
    if (!m->has_mtp()) {
        q4t::note("  (skipped: q4tiny-full has no MTP block)\n");
        return;
    }
    const q4::hparams &       hp  = m->hp();
    const int32_t             E   = (int32_t) hp.n_embd;
    const int32_t             hc  = (int32_t) hp.hc_mult;
    const int32_t             il  = (int32_t) hp.n_layer;  // the MTP block
    const q4::layer_tensors & L   = m->w().layers[(size_t) il];
    Q4T_CHECK(L.nextn_hnorm != nullptr && L.nextn_enorm != nullptr, "the MTP block has no hnorm / enorm");
    if (L.nextn_hnorm == nullptr || L.nextn_enorm == nullptr) {
        return;
    }
    const std::vector<float> hnf = tensor_floats(L.nextn_hnorm);  // [hc][E]
    const std::vector<float> enf = tensor_floats(L.nextn_enorm);  // [E]
    Q4T_CHECK((int64_t) hnf.size() == (int64_t) hc * E && (int64_t) enf.size() == E,
              "hnorm / enorm of the wrong size: %zu, %zu", hnf.size(), enf.size());
    if ((int64_t) hnf.size() != (int64_t) hc * E || (int64_t) enf.size() != E) {
        return;
    }
    const q4::gguf_tensor * mte = m->w().mtp_tok_embd != nullptr ? m->w().mtp_tok_embd : m->w().tok_embd;
    Q4T_CHECK(mte != nullptr && mte->data != nullptr, "the MTP block has no token embedding");
    if (mte == nullptr || mte->data == nullptr) {
        return;
    }
    q4t::dev_buf<float> dhn(hnf.size()), den(enf.size());
    dhn.upload(hnf);
    den.upload(enf);
    q4_step_options opt;
    q4a_head        a;
    a.hnorm  = dhn.p;
    a.enorm  = den.p;
    a.eps    = hp.f_norm_rms_eps;
    a.hc     = hc;
    a.n_embd = E;

    // the reference: one MTP step of a prompt, and the rows it derives
    q4::ref_options            ro;
    ro.mtp                     = true;
    q4::ref_engine             e(*m, ro);
    const int32_t              s = e.seq_new();
    const std::vector<int32_t> prompt = { 1, 2, 3, 4, 5, 6, 7, 8 };
    e.forward_tokens(s, prompt);
    const std::vector<float> h = e.last_hidden(s);
    Q4T_CHECK((int64_t) h.size() == (int64_t) hc * E, "last_hidden is %zu floats, expected %lld", h.size(),
              (long long) (int64_t) hc * E);

    const int32_t      tok = 5;
    const int32_t      pos = (int32_t) prompt.size();
    std::vector<float> erow((size_t) E);
    q4::dequantize_row(mte->type, mte->data + (size_t) tok * q4::row_bytes(mte->type, (int64_t) E), erow.data(),
                       (int64_t) E);

    q4t::dump_capture        cap;
    cap.attach(e);
    std::vector<float>       lg((size_t) hp.n_vocab), ho((size_t) hc * E);
    e.mtp_step(s, tok, pos, h.data(), lg.data(), ho.data());
    cap.detach(e);
    const q4t::dump_tensor & want_hn = cap.at("mtp_hnorm", il);  // [E, hc, 1]
    const q4t::dump_tensor & want_en = cap.at("mtp_enorm", il);  // [E, hc, 1] (en repeated over the streams)
    Q4T_CHECK(want_hn.size() == (int64_t) hc * E && want_en.size() == (int64_t) hc * E,
              "the dumps are %lld and %lld floats, expected %lld", (long long) want_hn.size(),
              (long long) want_en.size(), (long long) (int64_t) hc * E);

    // the device: the record of one input, h and e uploaded, hn and cat back
    q4_step_builder b(*m, 1, true, opt, nullptr);
    step_buf        sb(b.layout().bytes);
    q4_cells        cells;
    q4_step_input   in;
    in.T      = 1;
    in.tokens = &tok;
    in.n_out  = 1;
    in.pos    = &pos;
    b.build(cells, in, sb.rec);
    sb.upload(b.layout().bytes);

    q4t::dev_buf<float> dh(h.size()), de(erow.size());
    dh.upload(h);
    de.upload(erow);
    q4t::dev_buf<float> dhnout((size_t) hc * E), dcat((size_t) hc * 2 * E);
    dhnout.fill_bytes(0x7f);
    dcat.fill_bytes(0x7f);
    q4a_head a1 = a;
    a1.seq      = sb.seq(1);
    a1.h        = dh.p;
    a1.e        = de.p;
    a1.hn       = dhnout.p;
    a1.cat      = dcat.p;
    mtp_in_launch(a1);
    const std::vector<float> got_hn  = dhnout.download();
    const std::vector<float> got_cat = dcat.download();

    // against the reference's dumps: the reference sums the norms in double, so these rows are class U
    q4t::check_U("mtp_in hn against mtp_hnorm", got_hn.data(), want_hn.data.data(), got_hn.size(), 4.0);
    {
        std::vector<float> got_en((size_t) hc * E);
        for (int32_t st = 0; st < hc; ++st) {
            std::copy(got_cat.begin() + (int64_t) st * 2 * E, got_cat.begin() + (int64_t) st * 2 * E + E,
                      got_en.begin() + (int64_t) st * E);
        }
        q4t::check_U("mtp_in en against mtp_enorm", got_en.data(), want_en.data.data(), got_en.size(), 4.0);
    }

    // bit for bit against the CPU twin over three tokens (a step of three inputs, one stream each)
    {
        const int32_t   T3 = 3;
        q4_step_builder b3(*m, T3, true, opt, nullptr);
        step_buf        sb3(b3.layout().bytes);
        q4_cells        c3;
        q4_step_input   in3;
        const int32_t   t3[3] = { 1, 2, 3 };
        in3.T                 = T3;
        in3.tokens            = t3;
        in3.n_out             = 0;
        b3.build(c3, in3, sb3.rec);
        sb3.upload(b3.layout().bytes);
        std::vector<float> h3((size_t) T3 * hc * E), e3((size_t) T3 * E);
        for (int32_t t = 0; t < T3; ++t) {
            for (int32_t i = 0; i < hc * E; ++i) {
                h3[(int64_t) t * hc * E + i] = std::sin(0.017f * (float) ((t + 1) * (i + 3)));
            }
            q4::dequantize_row(mte->type, mte->data + (size_t) (t + 1) * q4::row_bytes(mte->type, (int64_t) E),
                               e3.data() + (int64_t) t * E, (int64_t) E);
        }
        q4t::dev_buf<float> dh3(h3.size()), de3(e3.size()), dhn3((size_t) T3 * hc * E), dcat3((size_t) T3 * hc * 2 * E);
        dh3.upload(h3);
        de3.upload(e3);
        q4a_head a3 = a;
        a3.seq      = sb3.seq(T3);
        a3.h        = dh3.p;
        a3.e        = de3.p;
        a3.hn       = dhn3.p;
        a3.cat      = dcat3.p;
        mtp_in_launch(a3);
        std::vector<float> twin_hn_out((size_t) T3 * hc * E), twin_cat((size_t) T3 * hc * 2 * E);
        q4c_head_mtp_in(h3.data(), e3.data(), hnf.data(), enf.data(), hp.f_norm_rms_eps, hc, E, T3, 128,
                        twin_hn_out.data(), twin_cat.data());
        q4t::check_bits("mtp_in hn against the CPU twin", dhn3.download(), twin_hn_out);
        q4t::check_bits("mtp_in cat against the CPU twin", dcat3.download(), twin_cat);

        // the refusals
        auto refused = [](q4a_head x) {
            try {
                q4a_check_mtp_in(x);
            } catch (const q4::error &) {
                return true;
            }
            return false;
        };
        Q4T_CHECK(!refused(a3), "mtp_in: a good launch was refused");
        q4a_head bad = a3;
        bad.cat      = nullptr;
        Q4T_CHECK(refused(bad), "mtp_in: a launch with no cat was accepted");
        bad        = a3;
        bad.hnorm  = nullptr;
        Q4T_CHECK(refused(bad), "mtp_in: a launch with no hnorm was accepted");
        bad        = a3;
        bad.enorm  = nullptr;
        Q4T_CHECK(refused(bad), "mtp_in: a launch with no enorm was accepted");
        bad        = a3;
        bad.e      = nullptr;
        Q4T_CHECK(refused(bad), "mtp_in: a launch with no embedding rows was accepted");
        bad            = a3;
        bad.seq.step   = nullptr;
        Q4T_CHECK(refused(bad), "mtp_in: a launch without a record was accepted");
    }
}

// ----------------------------------------------------------------------------------------------------------------
// the head of 4.11: the output norm, the low-rank down projection, the mixer and the output projection

void norm_launch(const q4a_norm & a) {
#if defined(Q4_GPU_SYCL)
    q4s_norm(q4t::queue(), a);
    q4t::queue().wait_and_throw();
#else
    q4g_norm((q4g_stream_t) 0, a);
    Q4G_CHECK(Q4G(DeviceSynchronize)());
#endif
}

void gemv_launch(const q4a_mm & a) {
#if defined(Q4_GPU_SYCL)
    q4s_gemv(q4t::queue(), a);
    q4t::queue().wait_and_throw();
#else
    q4g_gemv((q4g_stream_t) 0, a);
    Q4G_CHECK(Q4G(DeviceSynchronize)());
#endif
}

void mix_launch(const q4a_hc_mix & a) {
#if defined(Q4_GPU_SYCL)
    q4s_hc_up_mix(q4t::queue(), a);
    q4t::queue().wait_and_throw();
#else
    q4g_hc_up_mix((q4g_stream_t) 0, a);
    Q4G_CHECK(Q4G(DeviceSynchronize)());
#endif
}

// a head matrix on the device: its host bytes (the GGUF blocks of the file, or rows quantised by the test) uploaded
// unchanged, as design 3.3 keeps them
struct head_matrix {
    std::vector<uint8_t>  bytes;
    q4t::dev_buf<uint8_t> buf;
    q4_wdesc              w;      // the rows on the device (the kernels' view)
    q4_wdesc              host;   // and in the test's own memory (the CPU twins' view)

    head_matrix(uint32_t type, int32_t n_in, int32_t n_out, std::vector<uint8_t> b)
        : bytes(std::move(b)), buf(bytes.size() ? bytes.size() : 1) {
        if (!bytes.empty()) {
            buf.upload(bytes);
        }
        w.type      = host.type      = type;
        w.n_in      = host.n_in      = n_in;
        w.n_out     = host.n_out     = n_out;
        w.row_bytes = host.row_bytes = q4::row_bytes(type, n_in);
        w.data      = buf.p;
        host.data   = bytes.data();
    }
};

// the rows of a 2-D weight in the file, unchanged
std::vector<uint8_t> weight_bytes(const q4::gguf_tensor * t) {
    const size_t rb = (size_t) q4::row_bytes(t->type, t->ne[0]);
    const size_t n  = rb * (size_t) t->ne[1] * (size_t) t->ne[2] * (size_t) t->ne[3];
    return std::vector<uint8_t>(t->data, t->data + n);
}

// the head of 4.11 on the device: h [T][hc][E] -> logits [T][V], as the step's schedule composes it -
//   xn    = the grouped norm of the hc streams of every row, gated by the head norm (G5, 4.4)
//   lo    = silu(mm(head_down, xn) / hc) (G3, the q4_epi_scale_silu_lo epilogue)
//   mixed = the mixer's sigmoid-gated stream mean (G6, 4.6), the rows llama.cpp names result_norm
//   logits= mm(output, mixed) (G3)
// xn_out, lo_out and mixed_out (when given) receive the intermediate rows.
std::vector<float> head_forward(const std::vector<float> & h, int32_t T, int32_t hc, int32_t E, int32_t R, int32_t V,
                                const std::vector<float> & norm_w, float eps, const q4_wdesc & down,
                                const q4_wdesc & up, const q4_wdesc & out, std::vector<float> * xn_out,
                                std::vector<float> * lo_out, std::vector<float> * mixed_out) {
    const int32_t       D = hc * E;
    q4t::dev_buf<float> dh(h), dnorm(norm_w);
    q4t::dev_buf<float> dxn((size_t) T * D), dlo((size_t) T * R), dmix((size_t) T * E), dlog((size_t) T * V);
    q4a_norm            an;
    an.x        = dh.p;
    an.ldx      = E;  // one row per stream: [T][hc][E] contiguous
    an.y        = dxn.p;
    an.ldy      = E;  // the streams of one row are contiguous: [T][hc][E]
    an.rows     = T * hc;
    an.n        = E;
    an.eps      = eps;
    an.w        = dnorm.p;
    an.w_groups = hc;
    norm_launch(an);
    q4a_mm ad;
    ad.w     = down;
    ad.x     = dxn.p;
    ad.ldx   = D;
    ad.y     = dlo.p;
    ad.ldy   = R;
    ad.T     = T;
    ad.alpha = 1.0f / (float) hc;
    ad.epi   = q4_epi_scale_silu_lo;
    ad.n_lo  = R;
    gemv_launch(ad);
    q4a_hc_mix am;
    am.w_up   = up;
    am.xn     = dxn.p;
    am.ldx    = D;
    am.lo     = dlo.p;
    am.ldl    = R;
    am.mixed  = dmix.p;
    am.ldm    = E;
    am.T      = T;
    am.hc     = hc;
    am.n_embd = E;
    mix_launch(am);
    q4a_mm ao;
    ao.w   = out;
    ao.x   = dmix.p;
    ao.ldx = E;
    ao.y   = dlog.p;
    ao.ldy = V;
    ao.T   = T;
    gemv_launch(ao);
    if (xn_out) {
        *xn_out = dxn.download();
    }
    if (lo_out) {
        *lo_out = dlo.download();
    }
    if (mixed_out) {
        *mixed_out = dmix.download();
    }
    return dlog.download();
}

// ----------------------------------------------------------------------------------------------------------------
// head_logits: the head on the reference's h_nextn rows of q4tiny-full, the logits against result_output
//
// With F32 KV, as 4.0 states the bar: the reference keeps its cache in FP32 (it has no KV type), and the head reads
// the trunk's hc-wide residual, which is FP32 whatever the cache type is - no kernel of this composition touches K,
// V or the indexer keys, so every case here is exact (class B) at every KV type alike. The F16 and Q8_0 halves of
// G11's row are the cache-type bars of 4.0, and 4.0 gives them to runs that have a cache: G8's oracle runs carry the
// stored K, V and indexer keys and the attention and selection bars at each KV type, and G12's end-to-end oracle runs
// (same cache type on both sides, flash attention off, no rotation) carry the logits with F16 and Q8_0 KV - the only
// way the cache type can reach this head is through the trunk's h_nextn rows, which are G12's run, not this one.

Q4T_CASE(head_logits) {
    head_check();
    const std::unique_ptr<q4::model> m = q4t::load_tiny("full");
    if (!m) {
        return;
    }
    const q4::hparams &       hp = m->hp();
    const q4::model_tensors & mt = m->w();
    const int32_t             E  = (int32_t) hp.n_embd;
    const int32_t             hc = (int32_t) hp.hc_mult;
    const int32_t             V  = (int32_t) hp.n_vocab;
    const int32_t             D  = hc * E;
    Q4T_CHECK(mt.hc_head_norm != nullptr && mt.hc_head_down != nullptr && mt.hc_head_up != nullptr &&
                  mt.output != nullptr,
              "q4tiny-full has no head weights");
    if (mt.hc_head_norm == nullptr || mt.hc_head_down == nullptr || mt.hc_head_up == nullptr ||
        mt.output == nullptr) {
        return;
    }
    const int32_t      R = (int32_t) mt.hc_head_down->ne[1];
    Q4T_CHECK(mt.hc_head_norm->nelements() == (int64_t) hc * E && (int32_t) mt.hc_head_down->ne[0] == D && R > 0 &&
                  (int32_t) mt.hc_head_up->ne[0] == R && (int32_t) mt.hc_head_up->ne[1] == D &&
                  (int32_t) mt.output->ne[0] == E && (int32_t) mt.output->ne[1] == V,
              "the head weights do not have the head's shapes (E %d, hc %d, R %d, V %d)", E, hc, R, V);
    if (!((int32_t) mt.hc_head_down->ne[0] == D && (int32_t) mt.hc_head_up->ne[0] == R &&
          (int32_t) mt.output->ne[0] == E)) {
        return;
    }
    const std::vector<float> nw = tensor_floats(mt.hc_head_norm);  // [hc][E]
    Q4T_CHECK((int64_t) nw.size() == (int64_t) hc * E, "the head norm is %zu floats, expected %lld", nw.size(),
              (long long) (int64_t) hc * E);
    head_matrix down(mt.hc_head_down->type, D, R, weight_bytes(mt.hc_head_down));
    head_matrix up(mt.hc_head_up->type, R, D, weight_bytes(mt.hc_head_up));
    head_matrix out(mt.output->type, E, V, weight_bytes(mt.output));

    // the CPU twin of the same composition (every step of it is class B against these)
    auto twin = [&](const std::vector<float> & h, int32_t T, std::vector<float> & xn, std::vector<float> & lo,
                    std::vector<float> & mixed, std::vector<float> & lg) {
        xn.resize((size_t) T * D);
        lo.resize((size_t) T * R);
        mixed.resize((size_t) T * E);
        lg.resize((size_t) T * V);
        q4a_norm an;
        an.x        = h.data();
        an.ldx      = E;
        an.y        = xn.data();
        an.ldy      = E;  // the streams of one row are contiguous: [T][hc][E]
        an.rows     = T * hc;
        an.n        = E;
        an.eps      = hp.f_norm_rms_eps;
        an.w        = nw.data();
        an.w_groups = hc;
        q4c_norm(an);
        for (int32_t t = 0; t < T; ++t) {
            q4c_hc_project(down.host, xn.data() + (int64_t) t * D, 1.0f / (float) hc, R,
                           lo.data() + (int64_t) t * R, nullptr);
        }
        q4c_hc_up_mix(up.host, xn.data(), D, lo.data(), R, mixed.data(), E, T, hc, E);
        for (int32_t t = 0; t < T; ++t) {
            for (int32_t r = 0; r < V; ++r) {
                lg[(int64_t) t * V + r] = q4c_hc_dot_row(out.host, r, mixed.data() + (int64_t) t * E);
            }
        }
    };

    // the reference's own head: its h_nextn rows in, its result_norm and result_output out
    q4::ref_options            ro;
    q4::ref_engine             e(*m, ro);
    const int32_t              s      = e.seq_new();
    const std::vector<int32_t> prompt = { 1, 2, 3, 4, 5, 6, 7, 8 };
    const int32_t              T      = (int32_t) prompt.size();
    q4t::dump_capture          cap;
    cap.attach(e);
    e.forward_tokens(s, prompt, q4::ref_logits::all);
    cap.detach(e);
    // the model-level dumps: the head runs after the trunk's layers, so its rows are the last visit of layer -1
    auto model_dump = [&](const char * name) -> const q4t::dump_tensor & {
        const q4t::dump_tensor * best = nullptr;
        for (const auto & t : cap.tensors()) {
            if (t.layer == -1 && t.name == name && (best == nullptr || t.visit > best->visit)) {
                best = &t;
            }
        }
        if (best == nullptr) {
            throw std::runtime_error(std::string("no dump ") + name + " of layer -1");
        }
        return *best;
    };
    const q4t::dump_tensor & want_hn   = model_dump("h_nextn");        // [D, T]
    const q4t::dump_tensor & want_norm = model_dump("result_norm");    // [E, T]
    const q4t::dump_tensor & want_lg   = model_dump("result_output");  // [V, T]
    Q4T_CHECK(want_hn.size() == (int64_t) T * D && want_norm.size() == (int64_t) T * E &&
                  want_lg.size() == (int64_t) T * V,
              "the dumps are %lld, %lld and %lld floats, expected %lld, %lld and %lld",
              (long long) want_hn.size(), (long long) want_norm.size(), (long long) want_lg.size(),
              (long long) (int64_t) T * D, (long long) (int64_t) T * E, (long long) (int64_t) T * V);
    if (want_hn.size() != (int64_t) T * D || want_norm.size() != (int64_t) T * E ||
        want_lg.size() != (int64_t) T * V) {
        return;
    }
    std::vector<float> xn, lo, mixed;
    const std::vector<float> got =
        head_forward(want_hn.data, T, hc, E, R, V, nw, hp.f_norm_rms_eps, down.w, up.w, out.w, &xn, &lo, &mixed);
    // the mixer's rows are named result_norm; the reference sums its norm in double, so this is not bit for bit
    q4t::check_N("head result_norm against the reference (q4tiny-full)", mixed.data(), want_norm.data.data(),
                 mixed.size(), 1e-6);
    for (int32_t t = 0; t < T; ++t) {
        // the logits of one output row, as the backend returns them (4.11's bar)
        q4t::check_N("head logits row " + std::to_string(t) + " against result_output",
                     got.data() + (int64_t) t * V, want_lg.data.data() + (int64_t) t * V, (size_t) V, 1e-5);
    }

    // bit for bit against the CPU twin of the composition over three rows (the same kernels, one input)
    {
        const int32_t      T3 = 3;
        std::vector<float> h3((size_t) T3 * D);
        q4t::rng           r3(0x4b11ull);
        for (auto & v : h3) {
            v = 0.5f * r3.normal();
        }
        std::vector<float> xn, lo, mixed, lg;
        twin(h3, T3, xn, lo, mixed, lg);
        std::vector<float> gxn, glo, gmixed;
        const std::vector<float> gl = head_forward(h3, T3, hc, E, R, V, nw, hp.f_norm_rms_eps, down.w, up.w, out.w,
                                                   &gxn, &glo, &gmixed);
        q4t::check_bits("head xn against q4c_norm", gxn, xn);
        q4t::check_bits("head lo against q4c_hc_project", glo, lo);
        q4t::check_bits("head result_norm against q4c_hc_up_mix", gmixed, mixed);
        q4t::check_bits("head logits against the CPU composition", gl, lg);
    }
}

// ----------------------------------------------------------------------------------------------------------------
// head_real_shape: the same composition once at A35 shape (4.0: E 2048, hc 4, R 64, V 248320), bit for bit
// against the CPU canonical code, and N(1e-5) against the same composition in the reference's own arithmetic.
// Off by default: the emulation spends about 95 s on the 248,320-row GEMV (four million emulated threads) and some
// 60 s more on the two CPU evaluations, so it is the run 4.0 asks for once before a bar is frozen (Q4_HEAD_A35=1).
// Measured at width 32: the device's logits are the twin's bits, and N 4.6e-7 against the reference's arithmetic -
// inside the bar, so no bar widens.

// The reference's arithmetic, as q4_ref.cpp computes it: the dot product over eight partial sums in ascending order
// (:43-58), the RMS norm's mean square summed in double (:71-82), op_silu and op_sigmoid (:47-49). The canonical
// code (q4c_*, q4_canon.h) runs the same products over 16 lanes with fused multiply-adds, so at this width the two
// disagree in the last bits; 4.0 asks for the bar to be measured against the reference at real size, not only
// against the twin.
float ref_dot8(const float * a, const float * b, int64_t n) {
    float   acc[8] = { 0, 0, 0, 0, 0, 0, 0, 0 };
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

float ref_silu(float x) { return x / (1.0f + std::exp(-x)); }
float ref_sigmoid(float x) { return 1.0f / (1.0f + std::exp(-x)); }

// The same composition as head_forward, in the reference's arithmetic: the grouped norm over the hc streams (its
// mean square in double, then x * scale * gamma), silu(mm(head_down, xn) / hc), the mixer's sigmoid-gated stream
// mean and mm(output, mixed) - every row decoded and then ref_dot8'd, as q4_ref.cpp's matmul does it.
void ref_head_forward(const std::vector<float> & h, int32_t T, int32_t hc, int32_t E, int32_t R, int32_t V,
                      const std::vector<float> & norm_w, float eps, const q4_wdesc & down, const q4_wdesc & up,
                      const q4_wdesc & out, std::vector<float> & lg) {
    const int32_t      D      = hc * E;
    const float        inv_hc = 1.0f / (float) hc;
    std::vector<float> xn((size_t) T * D);
    for (int32_t row = 0; row < T * hc; ++row) {
        const float * xr = h.data() + (int64_t) row * E;
        double        ss = 0.0;
        for (int32_t i = 0; i < E; ++i) {
            ss += (double) (xr[i] * xr[i]);
        }
        const float   mean  = (float) (ss / (double) E);
        const float   scale = 1.0f / std::sqrt(mean + eps);
        const float * g     = norm_w.data() + (int64_t) (row % hc) * E;
        float *       yr    = xn.data() + (int64_t) row * E;
        for (int32_t i = 0; i < E; ++i) {
            yr[i] = (xr[i] * scale) * g[i];  // the norm's scale, then the gamma: two roundings, as hc_mix does
        }
    }
    std::vector<float> rowf;
    auto row_floats = [&](const q4_wdesc & w, int64_t row) -> const float * {
        rowf.resize((size_t) w.n_in);
        q4::dequantize_row(w.type, w.data + (uint64_t) row * w.row_bytes, rowf.data(), w.n_in);
        return rowf.data();
    };
    std::vector<float> lo((size_t) T * R);
    for (int32_t t = 0; t < T; ++t) {
        const float * xt = xn.data() + (int64_t) t * D;
        for (int32_t r = 0; r < R; ++r) {
            lo[(int64_t) t * R + r] = ref_silu(ref_dot8(row_floats(down, r), xt, D) * inv_hc);
        }
    }
    std::vector<float> mixed((size_t) T * E, 0.0f);
    for (int32_t s = 0; s < hc; ++s) {  // the stream sum in ascending order, as q4_ref.cpp's hc_mix
        for (int32_t i = 0; i < E; ++i) {
            const float * gr = row_floats(up, (int64_t) s * E + i);
            for (int32_t t = 0; t < T; ++t) {
                const float gate = ref_dot8(gr, lo.data() + (int64_t) t * R, R);
                mixed[(int64_t) t * E + i] += xn[(int64_t) t * D + (int64_t) s * E + i] * ref_sigmoid(gate);
            }
        }
    }
    for (auto & v : mixed) {
        v = v * inv_hc;
    }
    lg.assign((size_t) T * V, 0.0f);
    for (int32_t r0 = 0; r0 < V; ++r0) {
        const float * wr = row_floats(out, r0);
        for (int32_t t = 0; t < T; ++t) {
            lg[(int64_t) t * V + r0] = ref_dot8(wr, mixed.data() + (int64_t) t * E, E);
        }
    }
}

Q4T_CASE(head_real_shape) {
    const char * env = std::getenv("Q4_HEAD_A35");
    if (env == nullptr || std::string(env) != "1") {
        q4t::note("  skipped (set Q4_HEAD_A35=1: the A35-shape run of 4.0, about 95 s under the emulation)\n");
        return;
    }
    const int32_t E = 2048, hc = 4, R = 64, V = 248320, T = 2, D = hc * E;
    q4t::rng      r(0x41e5ull);
    // the head's matrices: the mixer's in Q4_0 and the output in Q8_0 - the quantised types this build can write
    // (q4::quantize_row has no Q4_K / Q6_K encoder; A35's file keeps the mixer's at Q4_K and the output at Q6_K, and
    // the decoders of every type are G2's and G3's subject). The shape is what this case adds.
    auto make = [&](uint32_t type, int32_t n_in, int32_t n_out, float sd) {
        const size_t         rb = (size_t) q4::row_bytes(type, n_in);
        std::vector<uint8_t> b(rb * (size_t) n_out);
        std::vector<float>   row((size_t) n_in);
        for (int32_t o = 0; o < n_out; ++o) {
            for (auto & v : row) {
                v = sd * r.normal();
            }
            q4::quantize_row(type, row.data(), b.data() + (size_t) o * rb, n_in);
        }
        return head_matrix(type, n_in, n_out, std::move(b));
    };
    head_matrix down = make(q4::T_Q4_0, D, R, 0.05f);
    head_matrix up   = make(q4::T_Q4_0, R, D, 0.2f);
    head_matrix out  = make(q4::T_Q8_0, E, V, 0.02f);
    std::vector<float> nw((size_t) hc * E);
    for (auto & v : nw) {
        v = 1.0f + 0.1f * r.uniform();
    }
    std::vector<float> h((size_t) T * D);
    for (auto & v : h) {
        v = r.normal();
    }
    const std::vector<float> got =
        head_forward(h, T, hc, E, R, V, nw, 1e-6f, down.w, up.w, out.w, nullptr, nullptr, nullptr);
    std::vector<float> xn((size_t) T * D), lo((size_t) T * R), mixed((size_t) T * E), lg((size_t) T * V);
    q4a_norm an;
    an.x        = h.data();
    an.ldx      = E;
    an.y        = xn.data();
    an.ldy      = E;  // the streams of one row are contiguous: [T][hc][E]
    an.rows     = T * hc;
    an.n        = E;
    an.eps      = 1e-6f;
    an.w        = nw.data();
    an.w_groups = hc;
    q4c_norm(an);
    for (int32_t t = 0; t < T; ++t) {
        q4c_hc_project(down.host, xn.data() + (int64_t) t * D, 1.0f / (float) hc, R, lo.data() + (int64_t) t * R,
                       nullptr);
    }
    q4c_hc_up_mix(up.host, xn.data(), D, lo.data(), R, mixed.data(), E, T, hc, E);
    for (int32_t t = 0; t < T; ++t) {
        for (int32_t r0 = 0; r0 < V; ++r0) {
            lg[(int64_t) t * V + r0] = q4c_hc_dot_row(out.host, r0, mixed.data() + (int64_t) t * E);
        }
    }
    q4t::check_bits("head logits at A35 shape against the CPU composition", got, lg);
    // and the device's rows against the same composition in the reference's arithmetic, which is the comparison the
    // N(1e-5) bar of 4.11 is measured in (4.0: at real size, with the measured value recorded). The device and the
    // twin are the same bits, so this is one measurement of the order-and-fma distance at D = 8192 / V = 248320.
    std::vector<float> lg_ref;
    ref_head_forward(h, T, hc, E, R, V, nw, 1e-6f, down.host, up.host, out.host, lg_ref);
    q4t::check_N("head logits at A35 shape against the reference's arithmetic", got.data(), lg_ref.data(),
                 got.size(), 1e-5);
}

// ----------------------------------------------------------------------------------------------------------------
// draft_pick: the top-k, the drafted id, p_top and the stop flag against the CPU twin (planted rows, the real width)

Q4T_CASE(draft_pick_rows) {
    head_check();
    // 248320 is the real vocabulary's width; the emulation is slow there (512 threads per row), so it gets one row
    // and one k, and the vocabularies above 37 two patterns: the rest run every pattern, k = 1 and k = 10
    const int32_t vocabs[] = { 1, 9, 10, 11, 37, 512, 1024, 248320 };
    for (int32_t V : vocabs) {
        const bool small = V <= 37;
        for (int pi = 0; pi < (small ? 4 : 2); ++pi) {
            const int         pat = small ? pi : (pi == 0 ? 0 : 2);  // random, then planted ties
            std::vector<float> lg((size_t) V);
            q4t::rng          r(0x5eedu + (uint64_t) V * 131u + (uint64_t) pat);
            switch (pat) {
                case 0:  // random
                    for (float & v : lg) {
                        v = r.uniform(-30.0f, 30.0f);
                    }
                    break;
                case 1:  // every entry equal: the id breaks every tie
                    for (float & v : lg) {
                        v = 0.0f;
                    }
                    break;
                case 2:  // planted ties at every rank, and two that differ in the last bit
                    for (int32_t i = 0; i < V; ++i) {
                        lg[(size_t) i] = (float) (i % 12);
                    }
                    if (V > 3) {
                        lg[1] = std::nextafter(lg[0], 100.0f);
                    }
                    break;
                default:  // a NaN logit (it ranks after every number)
                    for (float & v : lg) {
                        v = r.uniform(-30.0f, 30.0f);
                    }
                    if (V > 3) {
                        lg[(size_t) (V / 3)] = NAN;
                    }
                    break;
            }
            for (int k = small ? 1 : Q4A_DRAFT_K; k <= Q4A_DRAFT_K; k += 9) {  // 1 and 10, or 10 only
                const int n_max = 2;
                q4t::dev_buf<float>   dl(lg.size()), dp((size_t) n_max);
                q4t::dev_buf<int32_t> dtok((size_t) n_max), dstop(1);
                dl.upload(lg);
                dp.fill_bytes(0x7f);
                dtok.fill_bytes(0x7f);
                dstop.fill_bytes(0);
                q4a_head a;
                a.logits  = dl.p;
                a.n_vocab = V;
                a.k       = k;
                a.p_min   = 0.0f;
                a.i       = 0;
                a.n_max   = n_max;
                a.stop    = dstop.p;
                a.tokens  = dtok.p;
                a.p_top   = dp.p;
                draft_launch(a);
                const q4c_draft            want     = q4c_head_draft_pick(lg.data(), V, k, 0.0f);
                const std::vector<int32_t> got_tok  = dtok.download();
                const std::vector<float>   got_p    = dp.download();
                const std::vector<int32_t> got_stop = dstop.download();
                char                       what[128];
                std::snprintf(what, sizeof what, "draft_pick V=%d pattern %d k=%d", V, pat, k);
                Q4T_CHECK(got_stop[0] == (want.stop ? 1 : 0), "%s: stop %d, expected %d", what, got_stop[0],
                          want.stop ? 1 : 0);
                Q4T_CHECK(want.stop || got_tok[0] == want.tok, "%s: token %d, expected %d", what, got_tok[0],
                          want.tok);
                if (!want.stop) {
                    q4t::check_bits(std::string(what) + ": p_top", got_p.data(), &want.p_top, 1);
                }
                // the same row again in the second slot must not disturb the first; a set stop writes nothing
                dstop.upload(std::vector<int32_t>{ 1 });
                dtok.fill_bytes(0x7f);
                a.i = 1;
                draft_launch(a);
                Q4T_CHECK(all_bits(dtok.download().data(), 0, (size_t) n_max, 0x7f7f7f7fu),
                          "%s: an iteration after a stop wrote a token", what);
                dstop.fill_bytes(0);
            }
        }
    }
    // a p_min above every top probability stops at the first iteration (all entries equal: p_top = 1 / k)
    {
        std::vector<float>   lg((size_t) 64, 0.0f);
        q4t::dev_buf<float>  dl(lg.size()), dp(1);
        q4t::dev_buf<int32_t> dtok(1), dstop(1);
        dl.upload(lg);
        dstop.fill_bytes(0);
        q4a_head a;
        a.logits  = dl.p;
        a.n_vocab = 64;
        a.k       = Q4A_DRAFT_K;
        a.p_min   = 0.5f;  // p_top is 0.1
        a.i       = 0;
        a.n_max   = 1;
        a.stop    = dstop.p;
        a.tokens  = dtok.p;
        a.p_top   = dp.p;
        draft_launch(a);
        Q4T_CHECK(dstop.download()[0] == 1,
                  "draft_pick: p_min 0.5 above a p_top of 0.1 stopped at %d, expected 1 (iteration 0 + 1)",
                  dstop.download()[0]);
        // the refusals
        auto refused = [](q4a_head x) {
            try {
                q4a_check_draft_pick(x);
            } catch (const q4::error &) {
                return true;
            }
            return false;
        };
        Q4T_CHECK(!refused(a), "draft_pick: a good launch was refused");
        q4a_head bad = a;
        bad.k        = Q4A_DRAFT_K + 1;
        Q4T_CHECK(refused(bad), "draft_pick: k 11 was accepted");
        bad      = a;
        bad.i    = 1;
        Q4T_CHECK(refused(bad), "draft_pick: an iteration past n_max was accepted");
        bad      = a;
        bad.stop = nullptr;
        Q4T_CHECK(refused(bad), "draft_pick: a launch with no stop flag was accepted");
        bad        = a;
        bad.logits = nullptr;
        Q4T_CHECK(refused(bad), "draft_pick: a launch with no logits was accepted");
        bad         = a;
        bad.n_vocab = 0;
        Q4T_CHECK(refused(bad), "draft_pick: an empty row was accepted");
    }
}

// ----------------------------------------------------------------------------------------------------------------
// draft_pick against ref_engine::mtp_draft: the draft tokens and p_top, and the stop a p_min makes

Q4T_CASE(draft_pick_reference) {
    head_check();
    const std::unique_ptr<q4::model> m = q4t::load_tiny("full");
    if (!m) {
        return;
    }
    if (!m->has_mtp()) {
        q4t::note("  (skipped: q4tiny-full has no MTP block)\n");
        return;
    }
    const q4::hparams & hp = m->hp();
    const int32_t       V  = (int32_t) hp.n_vocab;
    q4::ref_options     ro;
    ro.mtp                  = true;
    q4::ref_engine            e(*m, ro);
    const int32_t             s = e.seq_new();
    const std::vector<int32_t> prompt = { 1, 2, 3, 4, 5, 6, 7, 8, 9, 10 };
    const std::vector<float>   last   = e.forward_tokens(s, prompt);
    const int32_t              id_last = (int32_t) (std::max_element(last.begin(), last.end()) - last.begin());
    const int                  N       = 8;
    const q4::ref_draft        d0      = e.mtp_draft(s, id_last, N, 0.0f, true);
    Q4T_CHECK((int) d0.tokens.size() == N, "mtp_draft gave %zu tokens for %d steps", d0.tokens.size(), N);
    Q4T_CHECK((int) d0.p_top.size() == N && (int) d0.logits.size() == N,
              "mtp_draft kept %zu probabilities and %zu logits for %d steps", d0.p_top.size(), d0.logits.size(), N);
    if ((int) d0.tokens.size() != N || (int) d0.p_top.size() != N || (int) d0.logits.size() != N) {
        return;
    }

    // the kernel, one iteration per row, fed the reference's own logits
    q4t::dev_buf<float>   dl((size_t) V), dp((size_t) N);
    q4t::dev_buf<int32_t> dtok((size_t) N), dstop(1);
    dp.fill_bytes(0x7f);
    dtok.fill_bytes(0x7f);
    dstop.fill_bytes(0);
    q4a_head a;
    a.logits  = dl.p;
    a.n_vocab = V;
    a.k       = Q4A_DRAFT_K;
    a.p_min   = 0.0f;
    a.n_max   = N;
    a.stop    = dstop.p;
    a.tokens  = dtok.p;
    a.p_top   = dp.p;
    int    n_strict = 0, n_tied = 0, n_bad = 0;
    double worst_p = 0.0;
    std::vector<float> got_p((size_t) N, 0.0f);
    for (int i = 0; i < N; ++i) {
        dl.upload(d0.logits[(size_t) i]);
        a.i = i;
        draft_launch(a);
        const std::vector<int32_t> got_tok = dtok.download();
        const std::vector<float>   p       = dp.download();
        got_p[(size_t) i]                  = p[(size_t) i];
        float l0 = 0.0f, l1 = 0.0f;
        top2(d0.logits[(size_t) i], l0, l1);
        const bool wide = l0 - l1 > 1e-4f;
        if (got_tok[(size_t) i] == d0.tokens[(size_t) i]) {
            if (wide) {
                ++n_strict;
                const double rel = d0.p_top[(size_t) i] > 0.0f
                                       ? std::fabs((double) p[(size_t) i] - (double) d0.p_top[(size_t) i]) /
                                             (double) d0.p_top[(size_t) i]
                                       : 0.0;
                worst_p = std::max(worst_p, rel);
            } else {
                ++n_tied;
            }
        } else if (wide) {
            ++n_bad;
        } else {
            ++n_tied;
        }
    }
    Q4T_CHECK(dstop.download()[0] == 0, "draft_pick: a p_min of 0 stopped the draft");
    char detail[128];
    std::snprintf(detail, sizeof detail, "%d steps with a wide margin, %d flagged as near-ties", n_strict, n_tied);
    q4t::record("draft tokens against mtp_draft (q4tiny-full)", "S", (double) n_bad, 0.0, n_bad == 0, detail);
    Q4T_CHECK(n_strict > 0, "no draft step had a top-1/top-2 margin above 1e-4: nothing judged");
    {
        // p_top where the margins are wide (elsewhere the reference's own row is not the kernel's)
        std::vector<float> gp, rp;
        for (int i = 0; i < N; ++i) {
            float l0 = 0.0f, l1 = 0.0f;
            top2(d0.logits[(size_t) i], l0, l1);
            if (l0 - l1 > 1e-4f) {
                gp.push_back(got_p[(size_t) i]);
                rp.push_back(d0.p_top[(size_t) i]);
            }
        }
        if (!gp.empty()) {
            q4t::check_U("draft p_top against mtp_draft", gp.data(), rp.data(), gp.size(), 16.0);
        }
        q4t::note("  draft p_top: worst relative difference %.3g over %zu wide-margin steps\n", worst_p, gp.size());
    }

    // the stop decision: p_min values that cut the draft after none, some and all of the iterations
    std::vector<float> ps = d0.p_top;
    std::sort(ps.begin(), ps.end(), std::greater<float>());
    std::vector<float> cand;
    if (ps[0] < 1.0f) {
        cand.push_back(0.5f * (ps[0] + 1.0f));  // stops at step 0
    }
    for (int j = 0; j + 1 < (int) ps.size(); ++j) {
        if (ps[(size_t) j] > ps[(size_t) j + 1]) {
            cand.push_back(0.5f * (ps[(size_t) j] + ps[(size_t) j + 1]));  // stops at step j + 1
        }
    }
    if (ps.back() > 0.0f) {
        cand.push_back(ps.back() * 0.5f);  // stops after the last step: every token is drafted
    }
    int n_stop_checked = 0;
    for (float p : cand) {
        bool near = false;
        for (float q : d0.p_top) {
            near = near || std::fabs(q - p) < 2e-5f * q;
        }
        if (near) {
            continue;  // within the p_top bar of a boundary: the stop could flip either way
        }
        const q4::ref_draft dp_ref = e.mtp_draft(s, id_last, N, p, false);
        dstop.fill_bytes(0);
        dtok.fill_bytes(0x7f);
        int mine = 0;
        for (int i = 0; i < N; ++i) {
            dl.upload(d0.logits[(size_t) i]);
            a.i     = i;
            a.p_min = p;
            draft_launch(a);
            if (dstop.download()[0] != 0) {
                break;
            }
            ++mine;
        }
        const std::vector<int32_t> got_tok = dtok.download();
        Q4T_CHECK(mine == (int) dp_ref.tokens.size(), "p_min %.6g: %d drafts, mtp_draft %zu", (double) p, mine,
                  dp_ref.tokens.size());
        // the stop flag doubles as the count: 0 when nothing stopped, else the stopping iteration + 1
        const int last = (int) dstop.download()[0];
        Q4T_CHECK(last == (mine < N ? mine + 1 : 0), "p_min %.6g: the stop flag is %d for %d drafts of %d",
                  (double) p, last, mine, N);
        if (mine == (int) dp_ref.tokens.size()) {
            check_i32("draft tokens at p_min " + std::to_string((double) p), got_tok.data(), dp_ref.tokens.data(),
                      (size_t) mine);
            ++n_stop_checked;
        }
    }
    Q4T_CHECK(n_stop_checked > 0, "no p_min value could be checked away from a boundary");
    q4t::note("  draft stop: %d p_min values cut the draft where mtp_draft cuts it\n", n_stop_checked);
}

// ----------------------------------------------------------------------------------------------------------------
// build_draft: the record of one draft iteration (the RoPE rows of its position and of the pools it completes)

Q4T_CASE(draft_record) {
    const std::unique_ptr<q4::model> m = q4t::load_tiny("sparse");  // QSA layers: pools, and the MTP block
    if (!m) {
        return;
    }
    if (!m->has_mtp()) {
        q4t::note("  (skipped: q4tiny-sparse has no MTP block)\n");
        return;
    }
    const q4::hparams & hp    = m->hp();
    const int32_t       kpool = (int32_t) hp.kpool;
    Q4T_CHECK(kpool > 1, "q4tiny-sparse has no QSA pool to fill (kpool %d)", kpool);
    if (kpool <= 1) {
        return;
    }
    q4_step_options       opt;
    opt.n_slots = 4;
    q4_step_builder bd(*m, 1, true, opt, nullptr);  // a decode step's capacity
    q4_step_builder bt(*m, kpool, false, opt, nullptr);
    step_buf        sb(bd.layout().bytes);
    step_buf        st(bt.layout().bytes);
    q4_cells        mtp;
    q4_cells        trunk;
    {
        std::vector<int32_t> toks((size_t) kpool - 1);
        for (int32_t i = 0; i < kpool - 1; ++i) {
            toks[(size_t) i] = 1 + i % 5;
        }
        q4_step_input in;
        in.T      = kpool - 1;
        in.tokens = toks.data();
        in.n_out  = 0;
        bt.build(trunk, in, st.rec);
        st.upload(bt.layout().bytes);
    }
    mtp = trunk;  // the MTP block's memory mirrors the trunk's cells before a draft
    const int32_t pos = trunk.pos_max() + 1;  // == kpool - 1
    const int32_t tok = 7;
    const q4_step hd  = bd.build_draft(mtp, tok, pos, 0, 0, sb.rec);
    Q4T_CHECK(hd.T == 1 && hd.n0 == kpool - 1 && hd.n_out == 1, "draft record: T %d n0 %d n_out %d", hd.T, hd.n0,
              hd.n_out);
    Q4T_CHECK(hd.n_pools == 1 && hd.pool0 == 0, "draft record: pools %d .. %d (one pool completes)", hd.pool0,
              hd.n_pools);
    Q4T_CHECK((int64_t) mtp.size() == (int64_t) kpool, "draft record: the memory has %lld cells, expected %d",
              (long long) mtp.size(), kpool);
    Q4T_CHECK(mtp[kpool - 1].tok == tok && mtp[kpool - 1].t == pos, "draft record: the appended cell is not the token");

    // what the kernels read, through the record's own accessors
    q4a_seq cast;
    cast.step  = reinterpret_cast<const q4_step *>(sb.rec);
    cast.rec   = sb.rec;
    cast.T_cap = 1;
    const int32_t n_rot = bd.rope().n_rot;
    {
        const int32_t * tk = q4a_tok(cast);
        const int32_t * pn = q4a_pin(cast);
        const int32_t * ot = q4a_out(cast);
        Q4T_CHECK(tk[0] == tok, "draft record: token %d, expected %d", tk[0], tok);
        Q4T_CHECK(pn[0] == pos && pn[1] == pos && pn[2] == pos && pn[3] == 0,
                  "draft record: position %d %d %d %d", pn[0], pn[1], pn[2], pn[3]);
        Q4T_CHECK(ot[0] == 0, "draft record: the logits row is input %d", ot[0]);
        std::vector<float> want_rope((size_t) n_rot);
        const int32_t      p[4] = { pos, pos, pos, 0 };
        q4_rope_row(bd.rope(), p, want_rope.data());
        q4t::check_bits("draft record: the RoPE row of the draft position", q4a_rope_rows(cast), want_rope.data(),
                        (size_t) n_rot);
        // the pool the token completes: its RoPE row is taken at [t, y, x, t] of the pool's first cell
        std::vector<float> want_pool((size_t) n_rot);
        const q4_cell &    c0 = mtp[0];
        const int32_t      pp[4] = { c0.t, c0.y, c0.x, c0.t };
        q4_rope_row(bd.rope(), pp, want_pool.data());
        q4t::check_bits("draft record: the RoPE row of the completed pool", q4a_rope_pool_rows(cast), want_pool.data(),
                        (size_t) n_rot);
        // the areas a draft step does not use are zeroed
        bool zero = true;
        for (int64_t i = 0; i < (int64_t) bd.layout().dims.T_cap * bd.layout().dims.n_embd; ++i) {
            zero = zero && q4x_u32(q4a_embd(cast)[i]) == 0u;
        }
        Q4T_CHECK(zero, "draft record: the embedding rows are not zeroed");
        zero = true;
        for (int64_t i = 0; i < (int64_t) bd.layout().dims.hc_dim; ++i) {
            zero = zero && q4x_u32(q4a_mtp_h(cast)[i]) == 0u;
        }
        Q4T_CHECK(zero, "draft record: the MTP input is not zeroed");
        if (bd.layout().dims.ple) {
            zero = true;
            for (int64_t i = 0; i < (int64_t) bd.layout().dims.T_cap * bd.layout().dims.n_embd; ++i) {
                zero = zero && q4x_u32(q4a_ple_rows(cast)[i]) == 0u;
            }
            Q4T_CHECK(zero, "draft record: the PLE rows are not zeroed");
        }
    }
    // a second iteration: the memory now has kpool cells, no pool completes, and the position moves on
    {
        const q4_step hd2 = bd.build_draft(mtp, 3, pos + 1, 0, q4_step_repeatable, sb.rec);
        Q4T_CHECK(hd2.n0 == kpool && hd2.n_pools == hd2.pool0,
                  "draft record: the second iteration completes pool %d in %d", hd2.pool0, hd2.n_pools);
        Q4T_CHECK((hd2.flags & q4_step_repeatable) != 0 && (hd2.flags & ~(q4_step_mtp | q4_step_repeatable)) == 0,
                  "draft record: flags 0x%x", (unsigned) hd2.flags);
        cast.rec  = sb.rec;
        cast.step = reinterpret_cast<const q4_step *>(sb.rec);
        Q4T_CHECK(q4a_tok(cast)[0] == 3 && q4a_pin(cast)[0] == pos + 1,
                  "draft record: the second iteration is token %d at %d", q4a_tok(cast)[0], q4a_pin(cast)[0]);
        std::vector<float> want_rope((size_t) n_rot);
        const int32_t      p2[4] = { pos + 1, pos + 1, pos + 1, 0 };
        q4_rope_row(bd.rope(), p2, want_rope.data());
        q4t::check_bits("draft record: the second iteration's RoPE row", q4a_rope_rows(cast), want_rope.data(),
                        (size_t) n_rot);
        Q4T_CHECK((int64_t) mtp.size() == (int64_t) kpool + 1, "draft record: the memory has %lld cells after two",
                  (long long) mtp.size());
    }
    // the draft record drives embed: the MTP block's token embedding row, from the table on the device and from the
    // record (a table kept on the host, which is what q4_step_options::tok_rows asks the builder for)
    {
        const q4::gguf_tensor * mte = m->w().mtp_tok_embd != nullptr ? m->w().mtp_tok_embd : m->w().tok_embd;
        Q4T_CHECK(mte != nullptr && mte->data != nullptr, "q4tiny-sparse has no token embedding");
        if (mte != nullptr && mte->data != nullptr) {
            const int32_t      E   = (int32_t) hp.n_embd;
            const int32_t      V   = (int32_t) hp.n_vocab;
            const uint64_t     rb  = q4::row_bytes(mte->type, (int64_t) E);
            const int32_t      tk  = 7;
            std::vector<float> want((size_t) E);
            q4::dequantize_row(mte->type, mte->data + (uint64_t) tk * rb, want.data(), (int64_t) E);
            {
                q4_cells mc = trunk;
                bd.build_draft(mc, tk, pos, 0, 0, sb.rec);
                sb.upload(bd.layout().bytes);
                q4t::dev_buf<uint8_t> dw((size_t) (rb * (uint64_t) V));
                q4t::dev_copy(dw.p, mte->data, (size_t) (rb * (uint64_t) V));
                q4t::dev_buf<float> drows((size_t) E);
                q4a_head            a;
                a.seq             = sb.seq(1);
                a.embd.data       = dw.p;
                a.embd.row_bytes  = rb;
                a.embd.type       = mte->type;
                a.embd.n_in       = E;
                a.embd.n_out      = V;
                a.hc              = 1;
                a.n_embd          = E;
                a.rows            = drows.p;
                embed_launch(a);
                q4t::check_bits("draft record: embed of the draft token, table on the device", drows.download(), want);
            }
            {
                q4_step_options ho = opt;
                ho.tok_rows        = true;
                q4_step_builder bt2(*m, 1, true, ho, nullptr);
                step_buf        sb2(bt2.layout().bytes);
                q4_cells        mc = trunk;
                const q4_step   h2 = bt2.build_draft(mc, tk, pos, 0, 0, sb2.rec);
                Q4T_CHECK((h2.flags & q4_step_tok_rows) != 0, "draft record: host token rows set no flag (0x%x)",
                          (unsigned) h2.flags);
                sb2.upload(bt2.layout().bytes);
                q4t::dev_buf<float> drows((size_t) E);
                q4a_head            a;
                a.seq    = sb2.seq(1);
                a.hc     = 1;
                a.n_embd = E;
                a.rows   = drows.p;  // no table: the record carries the row
                embed_launch(a);
                q4t::check_bits("draft record: embed of the draft token, host rows", drows.download(), want);
            }
        }
    }

    // the refusals
    {
        q4_step_builder nq(*m, 1, false, opt, nullptr);  // no MTP block
        step_buf        sn(nq.layout().bytes);
        q4_cells        cm = trunk;
        bool            thrown = false;
        try {
            nq.build_draft(cm, tok, pos, 0, 0, sn.rec);
        } catch (const q4::error &) {
            thrown = true;
        }
        Q4T_CHECK(thrown, "draft record: a builder without MTP accepted a draft step");
        thrown = false;
        q4_cells c2 = trunk;
        try {
            bd.build_draft(c2, (int32_t) hp.n_vocab, pos, 0, 0, sb.rec);
        } catch (const q4::error &) {
            thrown = true;
        }
        Q4T_CHECK(thrown, "draft record: a token outside the vocabulary was accepted");
        thrown = false;
        c2     = trunk;
        try {
            bd.build_draft(c2, tok, trunk.pos_max(), 0, 0, sb.rec);
        } catch (const q4::error &) {
            thrown = true;
        }
        Q4T_CHECK(thrown, "draft record: a position inside the memory was accepted");
        Q4T_CHECK((int64_t) c2.size() == trunk.size(), "draft record: a refused step changed the cells");
        thrown = false;
        c2     = trunk;
        try {
            bd.build_draft(c2, tok, pos, 9, 0, sb.rec);  // slot 9 of 4
        } catch (const q4::error &) {
            thrown = true;
        }
        Q4T_CHECK(thrown, "draft record: a slot outside the state block was accepted");
        thrown = false;
        c2     = trunk;
        try {
            bd.build_draft(c2, tok, pos, 0, 0, sb.rec + 4);  // misaligned
        } catch (const q4::error &) {
            thrown = true;
        }
        Q4T_CHECK(thrown, "draft record: a misaligned record was accepted");
        Q4T_CHECK((int64_t) c2.size() == trunk.size(), "draft record: a refused step changed the cells");
    }
}

}  // namespace

int main(int argc, char ** argv) {
    return q4t::run(argc, argv, "test_head");
}
