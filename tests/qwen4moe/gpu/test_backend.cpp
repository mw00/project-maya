// Project Maya - qwen4moe
//
// Tests for the GPU backend (src/qwen4moe/q4_dev_backend.cpp, q4_dev_forward.cpp, gpu/q4g_backend.cu; row G12 of
// docs/qwen4moe/GPU_DESIGN.md section 8) under the CPU emulation at warp widths 16, 32 and 64: it includes the CUDA
// sources of the context and of every landed kernel family, so it links q4_core only. On the tiny models of
// bench/qwen4moe, with F32 KV and repeatable (canonical) paths, against make_cpu_backend:
//   logits   prompt rows (logits all) and greedy decode rows: N(1e-5) per row (||y - r|| <= 1e-5 ||r|| and
//            max |y - r| <= 1e-4 max |r|); argmax equal wherever the reference's top-two margin is above 1e-3
//   chunked  the same prompt in steps of 5 inputs = one step (bit for bit)
//   prefill  the batched prompt path of the MoE (grouped experts, design 4.7) = the per-slot path (bit for bit)
//   restore  a restore point taken inside the prompt, restored, the rest appended again = the first run (bit for bit)
//   copy     seq_copy, then the same token on both = the same row (bit for bit)
//   taps     the tap rows of a prompt and two inputs against the reference's: N(1e-5)
//   graphs   steps of up to 8 inputs replay a captured graph (the emulation records and replays it as CUDA does), so
//            the chunked check (steps of 5 against one eager step) also holds graphs to eager runs, bit for bit
//   draft    with the model's MTP block on both: before each decode step draft_p (3 drafts, p_min 0) gives the
//            reference's tokens and probabilities (within 1e-4), and leaves the sequence as it was (the decode rows
//            after it still match); after a restore the drafts equal those of the first run (bit for bit)
//   f16      the same run with F16 KV stays within N(1e-1) of the reference (a smoke bar: the reference keeps FP32 K/V
//            and the tiny models' random weights amplify the rounding; 4.0 sets the real target against the oracle);
//   budget   (the first model; emulation only) room for everything but 16 KiB: refused with the backend's own
//            message, nothing left allocated; 16 KiB to spare: made (the plan counts state, KV, record and scratch)
//   state    the state as bytes (docs/qwen4moe/STATE.md): saving a sequence, reading it into another and continuing
//            gives the bits of never saving; on F32 KV a record written by the reference continues here and this
//            record continues there with the same tokens (the reference stores FP32 K/V only); a restore point's
//            record is the reference's bytes both ways; a point inside a block that is already pooled, written and
//            read back, continues with the bits of never saving and without a cut (the block is re-pooled from the
//            raw keys the record holds); cut records, records with bytes past their end, another model's and another
//            K/V type's are refused and leave a sequence that holds state of its own as it was
//   kept     a whole conversation set aside, written to its file and read back by the next start (q4_convo, the serve
//            contract's test_32 without the protocol): the next prompt continues it with the reference's token
//   ep       expert parallel (gpu_backend_options::devices {0, 1}: the routed experts spread over two devices, half
//            of each layer's on the second), then with tp 2 (the attention and gated DeltaNet heads split over the
//            two, each with its heads' K/V and state, and the output head's rows): the prompt rows and greedy decode
//            rows bit for bit those of one device (the same kernels on the same rows), and with tp 2 the sequence
//            state written, read, copied and restored the same bytes; the emulation runs it with two devices
//            (Q4_EMU_DEVICES, set to 2 here unless given), a GPU build when the machine has two
//   The first model of the run gets every check; the others (the emulation is slow) the F32 prompt and decode rows
//   and the drafts (Q4T_FULL=all: every check on every model). Q4T_N: the prompt's length (default 10).
// Built by the generic rule of cmake/qwen4moe.cmake (q4_gpu_test_backend_w<W>; through
// tests/qwen4moe/sycl/test_backend_sycl.cpp the same checks on the SYCL backend, q4_sycl_test_backend_sg<SG>). Usage: run
// from the repository root.

#if defined(SYCL_LANGUAGE_VERSION)  // tests/qwen4moe/sycl/test_backend_sycl.cpp: the SYCL twins
#    include "sycl/q4s_ctx.cpp"
#    include "sycl/q4s_attn.cpp"
#    include "sycl/q4s_decode.cpp"
#    include "sycl/q4s_elem.cpp"
#    include "sycl/q4s_gdn.cpp"
#    include "sycl/q4s_gemm.cpp"
#    include "sycl/q4s_gemv.cpp"
#    include "sycl/q4s_gemvf.cpp"
#    include "sycl/q4s_hc.cpp"
#    include "sycl/q4s_head.cpp"
#    include "sycl/q4s_moe.cpp"
#    include "sycl/q4s_norm.cpp"
#    include "sycl/q4s_pfil.cpp"
#    include "sycl/q4s_ple.cpp"
#    include "sycl/q4s_qsa.cpp"
#    include "sycl/q4s_selftest.cpp"
#    include "sycl/q4s_backend.cpp"
#else
#    include "gpu/q4g_ctx.cu"  // first: it defines the probe kernel of q4_gpu.h
#    include "gpu/q4g_attn.cu"
#    include "gpu/q4g_attn_fast.cu"
#    include "gpu/q4g_decode.cu"
#    include "gpu/q4g_elem.cu"
#    include "gpu/q4g_exl3.cu"
#    include "gpu/q4g_fitq.cu"
#    include "gpu/q4g_gdn.cu"
#    include "gpu/q4g_gdn_fast.cu"
#    include "gpu/q4g_gemm_tc.cu"
#    include "gpu/q4g_pf_tc.cu"
#    include "gpu/q4g_attn_pf.cu"
#    include "gpu/q4g_gemm.cu"
#    include "gpu/q4g_gemvf.cu"
#    include "gpu/q4g_gemvp.cu"
#    include "gpu/q4g_gemv.cu"
#    include "gpu/q4g_gemvx.cu"
#    include "gpu/q4g_dec_mm.cu"
#    include "gpu/q4g_hc.cu"
#    include "gpu/q4g_head.cu"
#    include "gpu/q4g_hcfast.cu"
#    include "gpu/q4g_moe.cu"
#    include "gpu/q4g_moefast.cu"
#    include "gpu/q4g_norm.cu"
#    include "gpu/q4g_ple.cu"
#    include "gpu/q4g_qsa.cu"
#    include "gpu/q4g_selftest.cu"
#    include "gpu/q4g_pfil.cu"
#    include "gpu/q4g_backend.cu"
#endif

#include "q4_convo.h"
#include "q4_model.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <unistd.h>
#include <vector>

namespace {

int g_fail = 0;

#define CHECK(c, ...)                                             \
    do {                                                          \
        if (!(c)) {                                               \
            std::fprintf(stderr, "FAIL %s:%d: ", __FILE__, __LINE__); \
            std::fprintf(stderr, __VA_ARGS__);                    \
            std::fputc('\n', stderr);                             \
            ++g_fail;                                             \
        }                                                         \
    } while (0)

struct row_cmp {
    double rel = 0, maxr = 0;
    int    bad_argmax = 0;
    bool   same = true;
};

row_cmp compare(const std::vector<float> & y, const std::vector<float> & r, int64_t V) {
    row_cmp c;
    for (size_t r0 = 0; r0 + (size_t) V <= r.size(); r0 += (size_t) V) {
        double d2 = 0, r2 = 0, dmax = 0, rmax = 0;
        int    ay = 0, ar = 0, ar2 = -1;
        for (int64_t i = 0; i < V; ++i) {
            const double a = y[r0 + i], b = r[r0 + i];
            d2 += (a - b) * (a - b);
            r2 += b * b;
            dmax = std::max(dmax, std::fabs(a - b));
            rmax = std::max(rmax, std::fabs(b));
            c.same = c.same && y[r0 + i] == r[r0 + i];
            if (y[r0 + i] > y[r0 + ay]) {
                ay = (int) i;
            }
            if (r[r0 + i] > r[r0 + ar]) {
                ar2 = ar;
                ar  = (int) i;
            } else if (i != ar && (ar2 < 0 || r[r0 + i] > r[r0 + ar2])) {  // never the best itself
                ar2 = (int) i;
            }
        }
        c.rel  = std::max(c.rel, std::sqrt(d2) / std::max(std::sqrt(r2), 1e-30));
        c.maxr = std::max(c.maxr, dmax / std::max(rmax, 1e-30));
        const double margin = ar2 >= 0 ? (double) r[r0 + ar] - r[r0 + ar2] : 1.0;
        if (ay != ar && margin > 1e-3) {
            ++c.bad_argmax;
        }
    }
    return c;
}

std::vector<int32_t> tokens(int n, uint32_t vocab, uint32_t seed) {
    std::vector<int32_t> t((size_t) n);
    uint64_t             s = seed * 2654435761ull + 12345;
    for (int i = 0; i < n; ++i) {
        s                = s * 6364136223846793005ull + 1442695040888963407ull;
        t[(size_t) i]    = (int32_t) ((s >> 33) % vocab);
    }
    return t;
}

std::vector<float> append(q4::backend & b, int32_t seq, const std::vector<int32_t> & tok, q4::logits_mode mode,
                          int64_t chunk = 0, std::vector<int64_t> snaps = {}, q4::append_result * res = nullptr) {
    q4::seq_input in;
    in.n      = (int64_t) tok.size();
    in.tokens = tok.data();
    q4::append_options o;
    o.logits     = mode;
    std::vector<float> out;
    o.logits_out = &out;
    o.chunk      = chunk;
    o.snap_at    = std::move(snaps);
    q4::append_result r = b.append(seq, in, o);
    if (res) {
        *res = r;
    }
    return out;
}

void check_n(const char * what, const row_cmp & c, double eps) {
    CHECK(c.rel <= eps && c.maxr <= 10 * eps, "%s: N(%.0e) fails: rel %.3e, max %.3e", what, eps, c.rel, c.maxr);
    CHECK(c.bad_argmax == 0, "%s: %d rows with another argmax above the 1e-3 margin", what, c.bad_argmax);
    std::printf("  %-28s rel %.3e  max %.3e\n", what, c.rel, c.maxr);
}

int32_t greedy(const std::vector<float> & rows, int64_t V) {  // the last row's token
    CHECK(rows.size() >= (size_t) V, "a row of %lld logits is missing", (long long) V);
    const size_t  r0 = rows.size() - (size_t) V;
    int32_t       b  = 0;
    for (int64_t k = 1; k < V; ++k) {
        b = rows[r0 + (size_t) k] > rows[r0 + (size_t) b] ? (int32_t) k : b;
    }
    return b;
}

template <class F> bool refused(F && f, std::string & why) {
    why.clear();
    try {
        f();
    } catch (const std::exception & e) {
        why = e.what();
        return true;
    }
    return false;
}

// The state as bytes (docs/qwen4moe/STATE.md, the reference's record): a sequence saved on a device and read back on
// it continues with the bits of never saving; on F32 KV, the record the reference writes continues here and this
// record continues there with the same tokens (the reference keeps FP32 K/V, so a record of another type is another
// file); a restore point's record is the reference's bytes both ways; and records that are cut, longer than their
// end or another model's are refused, the sequence staying as it was.
void run_state(const std::string & name, q4::model & m, q4::backend & cpu, q4::backend & gpu,
               const std::vector<int32_t> & p, bool f32, bool first) {
    const int64_t V = m.hp().n_vocab;
    // a prefix that leaves a block of the QSA pool unfinished (the state holds its raw keys)
    const int64_t              n0 = (int64_t) p.size() - 3;
    const std::vector<int32_t> head(p.begin(), p.begin() + n0);
    const std::vector<int32_t> tail(p.begin() + n0, p.end());
    const int32_t              sc = cpu.seq_new();
    const int32_t              sg = gpu.seq_new();
    append(cpu, sc, head, q4::logits_mode::none);
    append(gpu, sg, head, q4::logits_mode::none);

    // save -> read -> save is the same record, and continuing both gives the same bits
    std::vector<uint8_t> b1, b2;
    gpu.seq_write(sg, b1);
    const int32_t sg2 = gpu.seq_new();
    gpu.seq_read(sg2, b1.data(), b1.size());
    CHECK(gpu.seq_len(sg2) == n0, "%s: the state read back holds %lld inputs, %lld were saved", name.c_str(),
          (long long) gpu.seq_len(sg2), (long long) n0);
    gpu.seq_write(sg2, b2);
    CHECK(b1 == b2, "%s: save -> read -> save is another record (%zu and %zu bytes)", name.c_str(), b1.size(),
          b2.size());
    const std::vector<float> r1 = append(gpu, sg, tail, q4::logits_mode::all);
    const std::vector<float> r2 = append(gpu, sg2, tail, q4::logits_mode::all);
    CHECK(r2.size() == r1.size() && compare(r2, r1, V).same,
          "%s: a sequence read back continues with other rows than one that never saved", name.c_str());
    std::printf("  %-28s %zu bytes, %zu rows\n", (name + " " + (f32 ? "f32" : "f16") + " state").c_str(), b1.size(),
                r1.size() / (size_t) V);

    // a restore point's record, and the refused records (nothing of a refused one is used)
    {
        const int32_t          sr = gpu.seq_new();
        gpu.seq_read(sr, b1.data(), b1.size());
        const q4::restore_point rg = gpu.rp_take(sr);
        std::vector<uint8_t>    rg_b, rg_b2;
        gpu.rp_write(rg.id, rg_b);
        const q4::restore_point rg2 = gpu.rp_read(rg_b.data(), rg_b.size());
        gpu.rp_write(rg2.id, rg_b2);
        CHECK(rg_b == rg_b2 && rg2.pos == rg.pos, "%s: a restore point does not read and write back the same",
              name.c_str());
        gpu.rp_free(rg.id);
        gpu.rp_free(rg2.id);

        // the refused records: a sequence that holds state of its own is left exactly as it was
        const int32_t        sx = gpu.seq_new();
        std::string          why;
        gpu.seq_read(sx, b1.data(), b1.size());
        append(gpu, sx, tail, q4::logits_mode::none);
        std::vector<uint8_t> before;
        gpu.seq_write(sx, before);
        const int64_t len_before = gpu.seq_len(sx);
        std::vector<uint8_t> cut(b1.begin(), b1.end() - 1);
        CHECK(refused([&] { gpu.seq_read(sx, cut.data(), cut.size()); }, why), "%s: a cut record was read",
              name.c_str());
        std::vector<uint8_t> longer = b1;  // (a record carries no checksum: a changed value byte is a value)
        longer.resize(b1.size() + 8, 0);
        CHECK(refused([&] { gpu.seq_read(sx, longer.data(), longer.size()); }, why),
              "%s: a record with bytes past its end was read", name.c_str());
        std::vector<uint8_t> other = b1;
        other[8] ^= 0x01;  // the first geometry number (n_embd)
        CHECK(refused([&] { gpu.seq_read(sx, other.data(), other.size()); }, why),
              "%s: a record of another model was read", name.c_str());
        std::vector<uint8_t> magic = b1;
        magic[0] ^= 0xff;
        CHECK(refused([&] { gpu.seq_read(sx, magic.data(), magic.size()); }, why), "%s: a record of nothing was read",
              name.c_str());
        std::vector<uint8_t> after;
        gpu.seq_write(sx, after);
        CHECK(gpu.seq_len(sx) == len_before && before == after,
              "%s: a refused record changed the sequence (%lld inputs became %lld, %zu bytes became %zu)", name.c_str(),
              (long long) len_before, (long long) gpu.seq_len(sx), before.size(), after.size());
        std::vector<uint8_t> rp_cut(rg_b.begin(), rg_b.end() - 4);
        CHECK(refused([&] { const q4::restore_point x = gpu.rp_read(rp_cut.data(), rp_cut.size()); gpu.rp_free(x.id); },
                      why),
              "%s: a cut restore point was read", name.c_str());
        gpu.seq_free(sx);
        gpu.seq_free(sr);
    }
    if (!f32) {
        return;
    }

    // the reference's record continues here, and this record continues there
    std::vector<uint8_t> cb;
    cpu.seq_write(sc, cb);
    const int32_t      sg3 = gpu.seq_new();
    gpu.seq_read(sg3, cb.data(), cb.size());
    const std::vector<float> rc = append(cpu, sc, tail, q4::logits_mode::all);
    const std::vector<float> rg = append(gpu, sg3, tail, q4::logits_mode::all);
    check_n((name + " cpu->device rows").c_str(), compare(rg, rc, V), 1e-5);
    CHECK(greedy(rg, V) == greedy(rc, V), "%s: the device continued the reference's record with another token",
          name.c_str());
    const int32_t      sc2 = cpu.seq_new();
    cpu.seq_read(sc2, b1.data(), b1.size());
    CHECK(cpu.seq_len(sc2) == n0, "%s: the reference read %lld inputs of the device's record", name.c_str(),
          (long long) cpu.seq_len(sc2));
    const std::vector<float> rc2 = append(cpu, sc2, tail, q4::logits_mode::all);
    check_n((name + " device->cpu rows").c_str(), compare(rc2, rc, V), 1e-5);
    CHECK(greedy(rc2, V) == greedy(rc, V), "%s: the reference continued the device's record with another token",
          name.c_str());

    // the reference's restore point reads here, writes back the same bytes, and continues with its own values
    {
        const int32_t          sc0 = cpu.seq_new();
        std::vector<uint8_t>   rb, rb2;
        append(cpu, sc0, head, q4::logits_mode::none);
        const q4::restore_point rp_c = cpu.rp_take(sc0);
        cpu.rp_write(rp_c.id, rb);
        const q4::restore_point rp_g = gpu.rp_read(rb.data(), rb.size());
        gpu.rp_write(rp_g.id, rb2);
        CHECK(rb == rb2, "%s: the reference's restore point does not read and write back the same", name.c_str());
        CHECK(rp_g.pos == rp_c.pos, "%s: a restore point at %lld is read at %lld", name.c_str(),
              (long long) rp_c.pos, (long long) rp_g.pos);
        const int32_t sr = gpu.seq_new();
        gpu.seq_read(sr, b1.data(), b1.size());
        gpu.seq_restore(sr, rp_g.id);
        const std::vector<float> r3 = append(gpu, sr, tail, q4::logits_mode::all);
        check_n((name + " cpu point rows").c_str(), compare(r3, r1, V), 1e-5);
        CHECK(greedy(r3, V) == greedy(r1, V), "%s: the reference's restore point continues with another token",
              name.c_str());
        cpu.rp_free(rp_c.id);
        gpu.rp_free(rp_g.id);
        cpu.seq_free(sc0);
        gpu.seq_free(sr);
    }

    // another K/V type is another file, and a record that does not fit the context is refused
    if (first && n0 > 1) {
        q4::gpu_backend_options o16;
        o16.n_ctx      = 512;
        o16.n_seq_max  = 1;
        o16.n_ubatch   = 64;
        o16.kv_type    = "f16";
        o16.repeatable = true;
        o16.mtp        = m.has_mtp();
        auto        g16 = q4::make_gpu_backend(m, o16);
        const int32_t s16 = g16->seq_new();
        std::string why;
        CHECK(refused([&] { g16->seq_read(s16, b1.data(), b1.size()); }, why),
              "%s: an FP32 record was read with an F16 K/V", name.c_str());
        std::printf("  %-28s %s\n", "f16 K/V refuses f32", why.c_str());
        q4::gpu_backend_options oc = o16;
        oc.kv_type                 = "f32";
        oc.n_ctx                   = n0 - 1;
        auto        gc            = q4::make_gpu_backend(m, oc);
        const int32_t scx         = gc->seq_new();
        CHECK(refused([&] { gc->seq_read(scx, b1.data(), b1.size()); }, why),
              "%s: a record of %lld inputs was read under a context of %lld", name.c_str(), (long long) n0,
              (long long) oc.n_ctx);
        std::printf("  %-28s %s\n", "small context refuses", why.c_str());
    }
    gpu.seq_free(sg);
    gpu.seq_free(sg2);
    if (f32) {
        gpu.seq_free(sg3);
        cpu.seq_free(sc);
        cpu.seq_free(sc2);
    }
}

// A conversation set aside, written at QUIT and read before the next start (q4_convo: PROTOCOL.md 7.3), on the
// device: the state and the restore points go through the file, and the next prompt continues it with the reference's
// token. This is the engine half of serve/test_qwen4moe_contract.py test_32, without the protocol loop.
void run_kept(const std::string & name, q4::model & m, const q4::gpu_backend_options & go,
              const std::vector<int32_t> & a, const std::vector<int32_t> & other) {
    const int64_t     V    = m.hp().n_vocab;
    const char *      tmp  = std::getenv("TMPDIR");
    const std::string file = std::string(tmp != nullptr && *tmp != '\0' ? tmp : "/tmp") + "/q4-kept-" +
                             std::to_string((unsigned long) ::getpid()) + ".q4slots";
    std::remove(file.c_str());
    q4::convo_options o;
    o.points_max = 4;
    o.keep_max   = 1;
    o.keep_min   = 1;
    o.file       = file;
    o.key        = "qwen4moe: the device's kept conversations";
    const auto quiet = [](const std::string &) {};
    {
        auto                 be = q4::make_gpu_backend(m, go);
        q4::convo            cv(*be, o, quiet);
        q4::convo_marks      mk;
        std::vector<int64_t> snaps;
        cv.load();
        CHECK(cv.prepare(a, mk, snaps, false) == 0, "%s: a conversation was found before any was written",
              name.c_str());
        q4::append_result ar;
        append(*be, cv.seq(), a, q4::logits_mode::last, 0, snaps, &ar);
        cv.read(a, 0, ar.n_done, ar.snaps);
        std::vector<int64_t> snaps2;
        CHECK(cv.prepare(other, mk, snaps2, false) == 0, "%s: another prompt reused what shares nothing",
              name.c_str());
        CHECK(cv.kept() == 1, "%s: the conversation was not set aside", name.c_str());
        cv.save();
    }
    // the next start: a new backend, the file read before the first prompt
    auto                 be = q4::make_gpu_backend(m, go);
    q4::convo            cv(*be, o, quiet);
    q4::convo_marks      mk;
    std::vector<int64_t> snaps;
    cv.load();
    CHECK(cv.kept() == 1, "%s: the file did not hold the conversation set aside", name.c_str());
    const uint64_t kept_b = cv.kept_bytes();
    const int64_t reused = cv.prepare(a, mk, snaps, false);
    CHECK(reused > 0, "%s: the kept conversation was not taken back", name.c_str());
    const std::vector<int32_t> rest(a.begin() + (ptrdiff_t) reused, a.end());
    const std::vector<float>   r = append(*be, cv.seq(), rest, q4::logits_mode::last, 0, snaps);
    cv.read(a, reused, (int64_t) rest.size(), {});
    q4::cpu_backend_options co;
    co.n_ctx     = go.n_ctx;
    co.n_seq_max = 1;
    co.n_threads = 4;
    co.mtp       = go.mtp;
    auto                     cbe = q4::make_cpu_backend(m, co);
    const int32_t            cs  = cbe->seq_new();
    const std::vector<float> ref = append(*cbe, cs, a, q4::logits_mode::last);
    check_n((name + " kept rows").c_str(), compare(r, ref, V), 1e-5);
    CHECK(greedy(r, V) == greedy(ref, V), "%s: the taken-back conversation wrote another token", name.c_str());
    std::printf("  %-28s reused %lld of %zu inputs, %llu bytes read from the file\n", (name + " kept").c_str(),
                (long long) reused, a.size(), (unsigned long long) kept_b);
    std::remove(file.c_str());
}

// A restore point taken inside a block that is already pooled: STATE.md section 3's record has no unfinished pool, so
// the block is re-pooled from the state record's raw indexer keys of its cells (the reference does the same,
// q4_ref.cpp truncate_mem). Then a cut continued from the point must give the bits of a sequence that was never
// saved and never cut: on the device that re-pools from the rows it keeps per cell, and on the reference that reads
// the device's own record. Both sides are checked when the record crosses (F32 K/V). Nothing is checked when the
// indexer selects every pool of three blocks: a wrong pooled key could not change a token there (the check would
// pass without proving anything).
void run_cut(const std::string & name, q4::model & m, q4::backend & cpu, q4::backend & gpu, bool f32) {
    const q4::hparams & hp    = m.hp();
    const int64_t       V     = hp.n_vocab;
    const int64_t       kp    = (int64_t) hp.kpool;
    const int64_t       picks = kp > 0 ? (int64_t) hp.indexer_top_k / kp : 0;
    if (kp < 2 || picks >= 3) {
        return;
    }
    const int64_t              n   = 3 * kp;       // the record: three complete pools
    const int64_t              pos = kp + kp / 2;  // the point: inside the second, already pooled, block
    const std::vector<int32_t> all = tokens((int) (n + kp), (uint32_t) V, 13);
    const std::vector<int32_t> head(all.begin(), all.begin() + (ptrdiff_t) pos);
    const std::vector<int32_t> body(all.begin(), all.begin() + (ptrdiff_t) n);
    const std::vector<int32_t> rest(all.begin() + (ptrdiff_t) pos, all.end());

    // the point at pos, taken on each backend and written out (a record with no pool, STATE.md section 3) and read
    // back: on the device the point of the device's own state, so a continuation after it can be required to be the
    // bits of one that never saved
    std::vector<uint8_t> pb_g, pb_c;
    {
        const int32_t          sg_h = gpu.seq_new();
        append(gpu, sg_h, head, q4::logits_mode::none);
        const q4::restore_point ph = gpu.rp_take(sg_h);
        gpu.rp_write(ph.id, pb_g);
        gpu.rp_free(ph.id);
        gpu.seq_free(sg_h);
        const int32_t          scp = cpu.seq_new();
        append(cpu, scp, head, q4::logits_mode::none);
        const q4::restore_point pc = cpu.rp_take(scp);
        cpu.rp_write(pc.id, pb_c);
        cpu.rp_free(pc.id);
        cpu.seq_free(scp);
    }

    // never saved, never cut
    const int32_t            sg_ref = gpu.seq_new();
    append(gpu, sg_ref, head, q4::logits_mode::none);
    const std::vector<float> g_ref = append(gpu, sg_ref, rest, q4::logits_mode::all);
    gpu.seq_free(sg_ref);

    // the device's own record of n cells, cut at pos and continued
    const int32_t        sg_rec = gpu.seq_new();
    append(gpu, sg_rec, body, q4::logits_mode::none);
    std::vector<uint8_t> b;
    gpu.seq_write(sg_rec, b);
    gpu.seq_free(sg_rec);
    const int32_t          sg_cut = gpu.seq_new();
    gpu.seq_read(sg_cut, b.data(), b.size());
    const q4::restore_point pg = gpu.rp_read(pb_g.data(), pb_g.size());
    gpu.seq_restore(sg_cut, pg.id);
    CHECK(gpu.seq_len(sg_cut) == pos, "%s: the cut holds %lld inputs, %lld were asked for", name.c_str(),
          (long long) gpu.seq_len(sg_cut), (long long) pos);
    const std::vector<float> g_cut = append(gpu, sg_cut, rest, q4::logits_mode::all);
    const row_cmp            cg    = compare(g_cut, g_ref, V);
    CHECK(cg.same, "%s: a cut at %lld inside a pooled block continues with other rows (rel %.3e, max %.3e)",
          name.c_str(), (long long) pos, cg.rel, cg.maxr);
    gpu.rp_free(pg.id);
    gpu.seq_free(sg_cut);
    std::printf("  %-28s cut at %lld of %lld (kp %lld, %lld picks), %zu rows\n", (name + " cut").c_str(),
                (long long) pos, (long long) n, (long long) kp, (long long) picks, g_cut.size() / (size_t) V);

    // the reference reads the device's record, cuts inside the same pooled block and continues: the record's raw
    // indexer keys are the reference's (a device that wrote zeros there would re-pool the block from zeros, which
    // moves the rows far beyond this bar: the reviewer measured 8.4e-2). The rows are the reference's own K/V
    // rounded by the device's GEMV, so this cross check takes the usual N(1e-5) and the same token, not its bits.
    if (f32) {
        const int32_t            sc_ref = cpu.seq_new();
        append(cpu, sc_ref, head, q4::logits_mode::none);
        const std::vector<float> c_ref = append(cpu, sc_ref, rest, q4::logits_mode::all);
        cpu.seq_free(sc_ref);
        const int32_t       sc_cut = cpu.seq_new();
        cpu.seq_read(sc_cut, b.data(), b.size());
        const q4::restore_point pc2 = cpu.rp_read(pb_c.data(), pb_c.size());
        cpu.seq_restore(sc_cut, pc2.id);
        const std::vector<float> c_cut = append(cpu, sc_cut, rest, q4::logits_mode::all);
        check_n((name + " cut on the reference").c_str(), compare(c_cut, c_ref, V), 1e-5);
        CHECK(greedy(c_cut, V) == greedy(c_ref, V),
              "%s: the reference cut a device record inside a pooled block and continued with another token",
              name.c_str());
        cpu.rp_free(pc2.id);
        cpu.seq_free(sc_cut);
    }
}

void run_model(const std::string & name, int n_prompt, int n_dec, bool full) {
    const std::string path = "bench/qwen4moe/" + name + ".gguf";
    std::unique_ptr<q4::model> m;
    try {
        m = q4::model::load(path);
    } catch (const std::exception & e) {
        CHECK(false, "%s: %s", name.c_str(), e.what());
        return;
    }
    const int64_t V = m->hp().n_vocab;
    std::printf("%s (vocab %lld)\n", name.c_str(), (long long) V);
    q4::cpu_backend_options co;
    co.n_ctx     = 512;
    co.n_seq_max = 4;
    co.n_threads = 4;
    co.mtp       = m->has_mtp();
    auto cpu     = q4::make_cpu_backend(*m, co);
    const bool mtp = co.mtp;
    const int32_t sc = cpu->seq_new();
    for (const char * kv : {"f32", "f16"}) {
        if (!full && std::string(kv) == "f16") {
            continue;
        }
        q4::gpu_backend_options go;
        go.n_ctx      = 512;
        go.n_seq_max  = 6;
        go.n_ubatch   = 64;
        go.kv_type    = kv;
        go.repeatable = true;
        go.mtp        = mtp;
        auto gpu      = q4::make_gpu_backend(*m, go);
        std::printf("  %s KV: backend made%s\n", kv, mtp ? " (MTP)" : "");
        const bool f32 = std::string(kv) == "f32";
        const double eps = f32 ? 1e-5 : 1e-1;
        CHECK(gpu->info().mtp == mtp, "%s: info().mtp", name.c_str());
        const std::vector<int32_t> p = tokens(n_prompt, (uint32_t) V, 7);
        std::vector<int32_t>       other = tokens(n_prompt, (uint32_t) V, 99);  // (shares nothing with p)
        if (!other.empty() && other[0] == p[0]) {
            other[0] = (int32_t) ((other[0] + 1) % (int64_t) V);
        }
        cpu->seq_clear(sc);
        const int32_t      sg   = gpu->seq_new();
        std::vector<float> rc   = append(*cpu, sc, p, q4::logits_mode::all);
        std::printf("  cpu prompt done\n");
        std::vector<float> rg   = append(*gpu, sg, p, q4::logits_mode::all);
        CHECK(rg.size() == rc.size() && rc.size() == p.size() * (size_t) V, "%s: prompt rows %zu, cpu %zu",
              name.c_str(), rg.size() / (size_t) V, rc.size() / (size_t) V);
        check_n((std::string(kv) + " prompt rows").c_str(), compare(rg, rc, V), eps);
        // greedy decode from the reference's tokens
        std::vector<float> lc(rc.end() - V, rc.end()), lg;
        std::vector<int32_t> dec;
        row_cmp worst;
        int     n_drafts = 0, bad_drafts = 0;
        double  dp_max   = 0;
        for (int i = 0; i < n_dec; ++i) {
            int32_t best = 0;
            for (int64_t k = 1; k < V; ++k) {
                best = lc[(size_t) k] > lc[(size_t) best] ? (int32_t) k : best;
            }
            dec.push_back(best);
            if (mtp) {
                std::vector<int32_t> dc, dg;
                std::vector<float>   pc, pg;
                cpu->draft_p(sc, best, 3, 0.0f, dc, pc);
                gpu->draft_p(sg, best, 3, 0.0f, dg, pg);
                n_drafts += (int) dc.size();
                if (dc != dg || pc.size() != pg.size()) {
                    ++bad_drafts;
                } else {
                    for (size_t k = 0; k < pc.size(); ++k) {
                        dp_max = std::max(dp_max, (double) std::fabs(pc[k] - pg[k]));
                    }
                }
            }
            lc = append(*cpu, sc, {best}, q4::logits_mode::last);
            lg = append(*gpu, sg, {best}, q4::logits_mode::last);
            const row_cmp c = compare(lg, lc, V);
            worst.rel  = std::max(worst.rel, c.rel);
            worst.maxr = std::max(worst.maxr, c.maxr);
            worst.bad_argmax += c.bad_argmax;
        }
        check_n((std::string(kv) + " decode rows").c_str(), worst, eps);
        if (mtp) {
            if (f32) {
                CHECK(bad_drafts == 0 && n_drafts == 3 * n_dec && dp_max <= 1e-4,
                      "%s: drafts differ from the reference (%d of %d rounds; %d drafts; p diff %.3e)", name.c_str(),
                      bad_drafts, n_dec, n_drafts, dp_max);
            }
            std::printf("  %-28s %d drafts, %d rounds differ, p diff %.3e\n", (std::string(kv) + " drafts").c_str(),
                        n_drafts, bad_drafts, dp_max);
        }
        // the state as bytes (docs/qwen4moe/STATE.md): save, read back, continue; the reference's records both ways
        run_state(name, *m, *cpu, *gpu, p, f32, full && f32);
        // a point inside a block that is already pooled, written and read back (where the indexer picks fewer pools)
        run_cut(name, *m, *cpu, *gpu, f32);
        // and a whole kept conversation through its file (q4_convo), as the serve contract's test_32 does
        if (f32 && full) {
            run_kept(name, *m, go, p, other);
        }
        if (!f32 || !full) {
            continue;
        }
        // chunked = one-shot
        const int32_t s2 = gpu->seq_new();
        std::vector<float> rk = append(*gpu, s2, p, q4::logits_mode::all, 5);
        CHECK(compare(rk, rg, V).same, "%s: steps of 5 differ from one step", name.c_str());
        // prefill: the batched prompt path (the slots grouped by expert, one grouped GEMM over each expert's slots,
        // the down rows in the lane buffer, the slots summed in slot order) = the per-slot path, bit for bit: both
        // run the canonical bodies, only the order the slots are computed in changes
        {
            q4::gpu_backend_options gp = go;
            gp.prefill                 = 1;
            auto               gpu2    = q4::make_gpu_backend(*m, gp);
            const int32_t      s5      = gpu2->seq_new();
            std::vector<float> rp      = append(*gpu2, s5, p, q4::logits_mode::all);
            CHECK(compare(rp, rg, V).same, "%s: the batched prompt path differs from the per-slot one", name.c_str());
            std::printf("  %-28s %s\n", "prefill = per-slot",
                        compare(rp, rg, V).same ? "bit for bit" : "DIFFERS");
        }
        // copy: s2 becomes sg's copy; the same token on both gives the same row
        gpu->seq_copy(sg, s2);
        CHECK(gpu->seq_len(s2) == gpu->seq_len(sg), "%s: seq_copy length", name.c_str());
        std::vector<float> c1 = append(*gpu, sg, {3}, q4::logits_mode::last);
        std::vector<float> c2 = append(*gpu, s2, {3}, q4::logits_mode::last);
        CHECK(compare(c2, c1, V).same, "%s: a copy's next row differs", name.c_str());
        // restore = fresh
        const int32_t       s3 = gpu->seq_new();
        const int           n1 = n_prompt / 2 + 1;
        q4::append_result   ar;
        std::vector<int32_t> rest(p.begin() + n1, p.end());
        append(*gpu, s3, std::vector<int32_t>(p.begin(), p.begin() + n1), q4::logits_mode::none, 0,
               {(int64_t) n1 - 2}, &ar);
        CHECK(ar.snaps.size() == 1 && ar.snaps[0].pos == n1 - 2, "%s: snap_at", name.c_str());
        std::vector<float> f1 = append(*gpu, s3, rest, q4::logits_mode::all);
        std::vector<int32_t> d1, d2;
        std::vector<float>   q1, q2;
        gpu->draft_p(s3, 11, 4, 0.0f, d1, q1);
        gpu->seq_restore(s3, ar.snaps[0].id);
        CHECK(gpu->seq_len(s3) == n1 - 2, "%s: restore length", name.c_str());
        std::vector<float> f2 =
            append(*gpu, s3, std::vector<int32_t>(p.begin() + n1 - 2, p.end()), q4::logits_mode::all);
        CHECK(f2.size() == f1.size() + 2 * (size_t) V &&
                  std::equal(f1.begin(), f1.end(), f2.begin() + 2 * V),
              "%s: restore differs from the first run", name.c_str());
        CHECK(compare(std::vector<float>(f1.end() - V, f1.end()), std::vector<float>(rg.end() - V, rg.end()), V).same,
              "%s: the restored sequence's last row differs from one step", name.c_str());
        gpu->draft_p(s3, 11, 4, 0.0f, d2, q2);
        CHECK(d1 == d2 && q1 == q2 && (int) d1.size() == (mtp ? 4 : 0), "%s: drafts after a restore differ",
              name.c_str());
        gpu->rp_free(ar.snaps[0].id);
        // verify window: multi-round window appends cut back to 1..4 kept inputs match fresh runs bit for bit
        {
            CHECK(gpu->info().verify_window >= 4, "%s: verify_window %d < 4", name.c_str(),
                  gpu->info().verify_window);
            const int32_t sw  = gpu->seq_new();
            const int32_t ref = gpu->seq_new();
            append(*gpu, sw, p, q4::logits_mode::none);
            append(*gpu, ref, p, q4::logits_mode::none);
            std::vector<int32_t> stream = tokens(60, (uint32_t) V, 313);
            size_t               pos    = 0;
            for (int round = 0; round < 5 && pos + 5 < stream.size(); ++round) {
                const int wlen = 2 + (round % 4);  // 2..5
                const int keep = 1 + (round % wlen);
                std::vector<int32_t> win_in(stream.begin() + (ptrdiff_t) pos,
                                            stream.begin() + (ptrdiff_t) (pos + (size_t) wlen));
                std::vector<int32_t> kept_in(win_in.begin(), win_in.begin() + keep);
                std::vector<float>   rw, rr;
                q4::seq_input        si;
                si.n      = (int64_t) win_in.size();
                si.tokens = win_in.data();
                q4::append_options ao;
                ao.logits        = q4::logits_mode::all;
                ao.logits_out    = &rw;
                ao.verify_window = true;
                gpu->append(sw, si, ao);
                gpu->window_keep(sw, gpu->seq_len(sw) - (int64_t) (wlen - keep));
                CHECK(gpu->seq_len(sw) == gpu->seq_len(ref) + keep, "%s: window_keep length round %d",
                      name.c_str(), round);
                rr = append(*gpu, ref, kept_in, q4::logits_mode::all);
                CHECK(rw.size() == (size_t) wlen * (size_t) V &&
                          std::equal(rr.begin(), rr.end(), rw.begin()),
                      "%s: window rows differ from kept prefix (round %d, keep %d/%d)",
                      name.c_str(), round, keep, wlen);
                std::vector<int32_t> dw, dr;
                std::vector<float>   pw, pr;
                gpu->draft_p(sw, stream[pos + (size_t) keep], 3, 0.0f, dw, pw);
                gpu->draft_p(ref, stream[pos + (size_t) keep], 3, 0.0f, dr, pr);
                CHECK(dw == dr && pw == pr, "%s: drafts after window_keep differ (round %d)",
                      name.c_str(), round);
                pos += (size_t) keep;
            }
            const std::vector<int32_t> nxt = {stream[pos]};
            const std::vector<float>   nw  = append(*gpu, sw, nxt, q4::logits_mode::last);
            const std::vector<float>   nr  = append(*gpu, ref, nxt, q4::logits_mode::last);
            CHECK(compare(nw, nr, V).same, "%s: next row after 5 verify-window rounds differs", name.c_str());
            // contract refusals: calling window_keep without an active window, or out-of-range length
            std::string why;
            CHECK(refused([&] { gpu->window_keep(sw, gpu->seq_len(sw)); }, why),
                  "%s: window_keep without active window was accepted", name.c_str());
            {
                q4::seq_input      si;
                int32_t            two[2] = {1, 2};
                si.n                      = 2;
                si.tokens                 = two;
                q4::append_options ao;
                ao.logits        = q4::logits_mode::none;
                ao.verify_window = true;
                gpu->append(sw, si, ao);
                const int64_t cur = gpu->seq_len(sw);
                CHECK(refused([&] { gpu->window_keep(sw, cur - 2); }, why),
                      "%s: window_keep below window start was accepted", name.c_str());
                CHECK(refused([&] { gpu->window_keep(sw, cur + 1); }, why),
                      "%s: window_keep past window end was accepted", name.c_str());
                gpu->window_keep(sw, cur - 1);
            }
            gpu->seq_free(sw);
            gpu->seq_free(ref);
            std::printf("  %-28s bit for bit (5 rounds + refusals)\n", "verify window");
        }
        // taps: one row per input of the last append, per layer
        CHECK(gpu->tap_layers({0, 1}), "%s: tap_layers", name.c_str());
        append(*gpu, s3, {5, 6}, q4::logits_mode::none);
        std::vector<float> tr;
        CHECK(gpu->tap_read(s3, tr) && tr.size() == (size_t) (2 * 2 * m->hp().n_embd), "%s: tap_read", name.c_str());
        // the tap rows against the reference's: the prompt, then two inputs, on a fresh sequence of each
        gpu->seq_free(s2);
        const int32_t s4 = gpu->seq_new();
        CHECK(cpu->tap_layers({0, 1}), "%s: the reference's tap_layers", name.c_str());
        cpu->seq_clear(sc);
        append(*cpu, sc, p, q4::logits_mode::none);
        append(*gpu, s4, p, q4::logits_mode::none);
        append(*cpu, sc, {5, 6}, q4::logits_mode::none);
        append(*gpu, s4, {5, 6}, q4::logits_mode::none);
        std::vector<float> tc, tg;
        CHECK(cpu->tap_read(sc, tc) && gpu->tap_read(s4, tg) && tc.size() == tg.size() &&
                  tg.size() == (size_t) (2 * 2 * m->hp().n_embd),
              "%s: tap rows %zu, reference %zu", name.c_str(), tg.size(), tc.size());
        if (tc.size() == tg.size() && !tc.empty()) {
            check_n("f32 tap rows", compare(tg, tc, m->hp().n_embd), eps);
        }
        cpu->tap_layers({});
    }
}

// budget: the weights get the device's free memory less the reserve, the state, the KV pages, the record and the
// scratch. With room for everything but 16 KiB the backend refuses with its own message before any upload (not an
// out-of-memory error part way); with 16 KiB to spare it is made. Emulation only: a real device's free memory moves
// with other processes (an APU's with the host's too).
#if defined(Q4_GPU_EMU)
size_t emu_free() {
    size_t fr = 0, tot = 0;
    CHECK(hipMemGetInfo(&fr, &tot) == hipSuccess, "budget: hipMemGetInfo");
    return fr;
}

void test_budget(const std::string & name) {
    std::unique_ptr<q4::model> m = q4::model::load("bench/qwen4moe/" + name + ".gguf");
    q4::gpu_backend_options    go;
    go.n_ctx        = 4096;
    go.n_seq_max    = 2;
    go.n_ubatch     = 64;
    go.kv_type      = "f32";
    go.repeatable   = true;
    go.mtp          = m->has_mtp();
    go.vram_reserve = 0;
    const size_t fr0 = emu_free();
    size_t       fr1 = 0;
    {
        auto gpu = q4::make_gpu_backend(*m, go);
        fr1      = emu_free();
    }
    const uint64_t used = fr0 - fr1, margin = 16 << 10;
    // 16 KiB short: the routed experts that do not fit stay in RAM (expert tiers), never a refusal
    go.vram_reserve = fr0 - used + margin;
    try {
        auto gpu = q4::make_gpu_backend(*m, go);
        CHECK(gpu->info().experts_ram > 0, "budget: 16 KiB short, no routed expert went to RAM (%s)",
              gpu->info().description.c_str());
    } catch (const std::exception & e) {
        CHECK(false, "budget: 16 KiB short: refused instead of keeping experts in RAM: %s", e.what());
    }
    const size_t fr2 = emu_free();
    CHECK(fr2 == fr0, "budget: the short backend left %zu bytes allocated", fr0 - fr2);
    go.vram_reserve = fr0 - used - margin;
    try {
        auto gpu = q4::make_gpu_backend(*m, go);
    } catch (const std::exception & e) {
        CHECK(false, "budget: with %llu bytes to spare: %s", (unsigned long long) margin, e.what());
    }
    std::printf("%s: budget (%.1f MiB on the device) experts in RAM 16 KiB short, all in VRAM with 16 KiB to spare\n",
                name.c_str(), used / 1048576.0);
}
#endif

}  // namespace

// Expert parallel on two devices (and with tp 2, tensor parallel too) against one device: the same bits (the header).
void run_ep(const std::string & name, int n_prompt, int n_dec, int tp) {
    int n_dev = 0;
    Q4G_CHECK(Q4G(GetDeviceCount)(&n_dev));
    if (n_dev < 2) {
        std::printf("expert parallel: skipped (one device; the emulation runs it with Q4_EMU_DEVICES=2)\n");
        return;
    }
    std::unique_ptr<q4::model> m = q4::model::load("bench/qwen4moe/" + name + ".gguf");
    const int64_t              V = m->hp().n_vocab;
    q4::gpu_backend_options    go;
    go.n_ctx      = 512;
    go.n_seq_max  = 2;
    go.n_ubatch   = 64;
    go.kv_type    = "f32";
    go.repeatable = true;
    auto one      = q4::make_gpu_backend(*m, go);
    go.devices    = {0, 1};
    go.tp         = tp;
    auto two      = q4::make_gpu_backend(*m, go);
    std::printf("expert parallel%s (%s): %s\n", tp > 1 ? " and tensor parallel" : "", name.c_str(),
                two->info().description.c_str());
    CHECK(two->info().description.find("expert parallel") != std::string::npos,
          "%s: two devices given, no expert parallel in the description", name.c_str());
    CHECK(tp <= 1 || two->info().description.find("tensor parallel") != std::string::npos,
          "%s: --tp 2 given, no tensor parallel in the description", name.c_str());
    const std::vector<int32_t> p  = tokens(n_prompt, (uint32_t) V, 11);
    const int32_t              s1 = one->seq_new(), s2 = two->seq_new();
    std::vector<float>         r1 = append(*one, s1, p, q4::logits_mode::all);
    std::vector<float>         r2 = append(*two, s2, p, q4::logits_mode::all);
    CHECK(r1.size() == r2.size() && std::memcmp(r1.data(), r2.data(), r1.size() * sizeof(float)) == 0,
          "%s: expert parallel's prompt rows differ from one device's", name.c_str());
    for (int i = 0; i < n_dec; ++i) {
        const int32_t t = greedy(r1, V);
        r1              = append(*one, s1, {t}, q4::logits_mode::last);
        r2              = append(*two, s2, {t}, q4::logits_mode::last);
        CHECK(r1.size() == r2.size() && std::memcmp(r1.data(), r2.data(), r1.size() * sizeof(float)) == 0,
              "%s: expert parallel's decode row %d differs from one device's", name.c_str(), i);
    }
    std::printf("  %-28s %d prompt rows, %d decode rows: the same bits\n", tp > 1 ? "tensor parallel" : "expert parallel",
                n_prompt, n_dec);
    if (tp < 2) {
        return;
    }
    // the heads split: the state the devices hold together is one device's, byte for byte (written, read, copied,
    // a restore point taken and put back)
    std::vector<uint8_t> b1, b2;
    one->seq_write(s1, b1);
    two->seq_write(s2, b2);
    CHECK(b1 == b2, "%s: tensor parallel's sequence state (%zu bytes) differs from one device's (%zu)", name.c_str(),
          b2.size(), b1.size());
    const q4::restore_point rp1 = one->rp_take(s1), rp2 = two->rp_take(s2);
    const int32_t           t2  = greedy(r1, V);
    const int32_t           c2  = two->seq_new();
    two->seq_copy(s2, c2);
    r1                       = append(*one, s1, {t2, 5}, q4::logits_mode::all);
    std::vector<float> rc    = append(*two, c2, {t2, 5}, q4::logits_mode::all);
    CHECK(r1 == rc, "%s: tensor parallel's copied sequence differs from one device's", name.c_str());
    r2 = append(*two, s2, {7, 3, 1}, q4::logits_mode::all);  // (another way: the point puts it back)
    two->seq_restore(s2, rp2.id);
    one->seq_restore(s1, rp1.id);
    r1 = append(*one, s1, {t2}, q4::logits_mode::last);
    r2 = append(*two, s2, {t2}, q4::logits_mode::last);
    CHECK(r1 == r2, "%s: tensor parallel's restored sequence differs from one device's", name.c_str());
    two->seq_read(c2, b1.data(), b1.size());  // one device's state into the split one
    r1 = append(*one, s1, {9}, q4::logits_mode::last);
    rc = append(*two, c2, {t2, 9}, q4::logits_mode::last);
    CHECK(r1 == rc, "%s: tensor parallel, one device's state read in, differs", name.c_str());
    // more restore points than device slots (two a sequence; the points above still hold theirs): the oldest move
    // to the host, each heads' share gathered; every one restored in turn gives one device's rows. (s1 and c2 hold
    // the same inputs now)
    {
        std::vector<q4::restore_point> p1, p2;
        for (int i = 0; i < 5; ++i) {
            p1.push_back(one->rp_take(s1));
            p2.push_back(two->rp_take(c2));
            r1 = append(*one, s1, {11 + i}, q4::logits_mode::last);
            r2 = append(*two, c2, {11 + i}, q4::logits_mode::last);
        }
        for (int i = 4; i >= 0; --i) {
            one->seq_restore(s1, p1[(size_t) i].id);
            two->seq_restore(c2, p2[(size_t) i].id);
            r1 = append(*one, s1, {40 + i}, q4::logits_mode::last);
            r2 = append(*two, c2, {40 + i}, q4::logits_mode::last);
            CHECK(r1 == r2, "%s: restore point %d of 5 (device slots and the host) differs", name.c_str(), i);
        }
        for (size_t i = 0; i < p1.size(); ++i) {
            one->rp_free(p1[i].id);
            two->rp_free(p2[i].id);
        }
    }
    std::printf("  %-28s state written, read, copied and restored: the same bits\n", "tensor parallel (heads)");
}

// Pictures (embedding rows with M-RoPE positions, then text at the position after them): text, a 3 x 2 grid of rows,
// text again, on the GPU backend against the CPU reference's rows (the F32 bar), and the next decode row
void run_pictures(const std::string & name) {
    std::unique_ptr<q4::model> m = q4::model::load("bench/qwen4moe/" + name + ".gguf");
    const int64_t              V = m->hp().n_vocab, E = m->hp().n_embd;
    q4::cpu_backend_options    co;
    co.n_ctx     = 512;
    co.n_seq_max = 1;
    co.n_threads = 4;
    auto                    cpu = q4::make_cpu_backend(*m, co);
    q4::gpu_backend_options go;
    go.n_ctx      = 512;
    go.n_seq_max  = 1;
    go.n_ubatch   = 64;
    go.kv_type    = "f32";
    go.repeatable = true;
    auto gpu      = q4::make_gpu_backend(*m, go);
    CHECK(gpu->info().embd_input, "%s: the GPU backend takes no embedding rows", name.c_str());
    const std::vector<int32_t> a = tokens(5, (uint32_t) V, 21), b = tokens(4, (uint32_t) V, 22);
    const int                  nx = 3, ny = 2, np = nx * ny;
    std::vector<float>         rows((size_t) (np * E));
    uint32_t                   seed = 5;
    for (float & v : rows) {
        seed = seed * 1664525u + 1013904223u;
        v    = (float) ((seed >> 8) & 0xffff) / 65536.0f - 0.5f;
    }
    std::vector<int32_t> ppos;  // (t, y, x, z) a row: the picture at t = 5, y and x its grid
    for (int y = 0; y < ny; ++y) {
        for (int x = 0; x < nx; ++x) {
            ppos.insert(ppos.end(), {5, 5 + y, 5 + x, 0});
        }
    }
    std::vector<int32_t> bpos;  // the text after it continues at 5 + max(nx, ny)
    for (size_t i = 0; i < b.size(); ++i) {
        bpos.push_back(5 + std::max(nx, ny) + (int32_t) i);
    }
    const auto run = [&](q4::backend & be) {
        const int32_t      s = be.seq_new();
        std::vector<float> out, all;
        q4::append_options o;
        o.logits     = q4::logits_mode::all;
        o.logits_out = &out;
        q4::seq_input in;
        in.n      = (int64_t) a.size();
        in.tokens = a.data();
        be.append(s, in, o);
        all.insert(all.end(), out.begin(), out.end());
        q4::seq_input pic;
        pic.n    = np;
        pic.embd = rows.data();
        pic.pos  = ppos.data();
        be.append(s, pic, o);
        all.insert(all.end(), out.begin(), out.end());
        q4::seq_input txt;
        txt.n      = (int64_t) b.size();
        txt.tokens = b.data();
        txt.pos    = bpos.data();
        be.append(s, txt, o);
        all.insert(all.end(), out.begin(), out.end());
        be.seq_free(s);
        return all;
    };
    const std::vector<float> g = run(*gpu), c = run(*cpu);
    check_n("picture rows (text, rows, text)", compare(g, c, V), 2e-5);
}

// Steering (q4_backend.h steer_table): a control vector (projected, and added) and a refusal direction, random unit
// directions with scales on most layers, on the GPU backend against the CPU reference's rows (the same arithmetic,
// q4_steer.h; the rest within the F32 bar), and the steered rows unlike the plain ones
void run_steer(const std::string & name, int n_prompt) {
    std::unique_ptr<q4::model> m = q4::model::load("bench/qwen4moe/" + name + ".gguf");
    const q4::hparams &        hp = m->hp();
    const int64_t              V  = hp.n_vocab, E = hp.n_embd, nl = hp.n_layer;
    q4::cpu_backend_options    co;
    co.n_ctx     = 512;
    co.n_seq_max = 1;
    co.n_threads = 4;
    auto                    cpu = q4::make_cpu_backend(*m, co);
    q4::gpu_backend_options go;
    go.n_ctx      = 512;
    go.n_seq_max  = 1;
    go.n_ubatch   = 64;
    go.kv_type    = "f32";
    go.repeatable = true;
    auto gpu      = q4::make_gpu_backend(*m, go);
    CHECK(gpu->steering(q4::steer_kind::control_vector) && gpu->steering(q4::steer_kind::ablation),
          "%s: the GPU backend does not steer", name.c_str());
    uint32_t   seed = 7;
    const auto rnd  = [&]() {
        seed = seed * 1664525u + 1013904223u;
        return (float) ((seed >> 8) & 0xffff) / 32768.0f - 1.0f;
    };
    const auto table = [&](q4::steer_kind kind, bool add, float scale) {
        q4::steer_table t;
        t.kind   = kind;
        t.n_embd = (int32_t) E;
        t.add    = add;
        t.dir.assign((size_t) (nl * E), 0.0f);
        t.scale.assign((size_t) nl, 0.0f);
        for (int64_t l = 0; l < nl; ++l) {
            double n2 = 0.0;
            for (int64_t i = 0; i < E; ++i) {
                t.dir[(size_t) (l * E + i)] = rnd();
                n2 += (double) t.dir[(size_t) (l * E + i)] * t.dir[(size_t) (l * E + i)];
            }
            for (int64_t i = 0; i < E; ++i) {
                t.dir[(size_t) (l * E + i)] /= (float) std::sqrt(n2);
            }
            t.scale[(size_t) l] = l % 3 == 2 ? 0.0f : scale;  // (some layers not steered)
        }
        return t;
    };
    const std::vector<int32_t> p = tokens(n_prompt, (uint32_t) V, 17);
    const auto rows = [&](q4::backend & b, bool cvec, bool ablate) {
        const int32_t s = b.seq_new();
        q4::seq_input in;
        in.n      = (int64_t) p.size();
        in.tokens = p.data();
        q4::append_options o;
        o.logits = q4::logits_mode::all;
        std::vector<float> out;
        o.logits_out = &out;
        o.cvec       = cvec;
        o.ablate     = ablate;
        b.append(s, in, o);
        b.seq_free(s);
        return out;
    };
    for (int mode = 0; mode < 2; ++mode) {  // the control vector projected, then added
        const q4::steer_table cv = table(q4::steer_kind::control_vector, mode == 1, mode == 1 ? 0.5f : 0.8f);
        const q4::steer_table ab = table(q4::steer_kind::ablation, false, 1.0f);
        for (q4::backend * b : {cpu.get(), gpu.get()}) {
            b->set_steer(cv);
            b->set_steer(ab);
        }
        const std::vector<float> plain = rows(*gpu, false, false);
        const std::vector<float> g     = rows(*gpu, true, true);
        const std::vector<float> c     = rows(*cpu, true, true);
        const row_cmp            cc    = compare(g, c, V);
        check_n(mode == 0 ? "steered rows (project)" : "steered rows (add)", cc, 2e-5);
        const row_cmp dp = compare(g, plain, V);
        CHECK(dp.rel > 1e-3, "%s: the steered rows are the plain ones (rel %.3e)", name.c_str(), dp.rel);
    }
    gpu->clear_steer(q4::steer_kind::control_vector);
    gpu->clear_steer(q4::steer_kind::ablation);
}

// Decode graphs (gpu_backend_options::graphs; ops seg_begin) and copies between devices without peer access (the
// bounce slots, MAYA_Q4_GPU_NO_PEER=1): one device with graphs, and two devices with both, against one device eager -
// prompt rows and n_dec greedy decode rows bit for bit (from the third decode step on a segment's graph replays)
void run_graphs(const std::string & name, int n_prompt, int n_dec) {
    int n_dev = 0;
    Q4G_CHECK(Q4G(GetDeviceCount)(&n_dev));
    std::unique_ptr<q4::model> m = q4::model::load("bench/qwen4moe/" + name + ".gguf");
    const int64_t              V = m->hp().n_vocab;
    q4::gpu_backend_options    go;
    go.n_ctx      = 512;
    go.n_seq_max  = 1;
    go.n_ubatch   = 64;
    go.kv_type    = "f32";
    go.repeatable = true;
    go.adapt_every = 0;
    auto eager    = q4::make_gpu_backend(*m, go);
    go.graphs     = true;
    auto graphs   = q4::make_gpu_backend(*m, go);
    std::unique_ptr<q4::backend> two;
    if (n_dev >= 2) {
        setenv("MAYA_Q4_GPU_NO_PEER", "1", 1);
        go.devices = {0, 1};
        go.tp      = 2;
        two        = q4::make_gpu_backend(*m, go);
        unsetenv("MAYA_Q4_GPU_NO_PEER");
    }
    const std::vector<int32_t> p  = tokens(n_prompt, (uint32_t) V, 13);
    const int32_t              s0 = eager->seq_new(), s1 = graphs->seq_new(), s2 = two ? two->seq_new() : -1;
    std::vector<float>         r0 = append(*eager, s0, p, q4::logits_mode::all);
    std::vector<float>         r1 = append(*graphs, s1, p, q4::logits_mode::all);
    std::vector<float>         r2 = two ? append(*two, s2, p, q4::logits_mode::all) : r0;
    CHECK(r1 == r0 && r2 == r0, "%s: graphs / bounce prompt rows differ", name.c_str());
    for (int i = 0; i < n_dec; ++i) {
        const int32_t t = greedy(r0, V);
        r0              = append(*eager, s0, {t}, q4::logits_mode::last);
        r1              = append(*graphs, s1, {t}, q4::logits_mode::last);
        r2              = two ? append(*two, s2, {t}, q4::logits_mode::last) : r0;
        CHECK(r1 == r0, "%s: decode graphs' row %d differs from eager", name.c_str(), i);
        CHECK(r2 == r0, "%s: two devices without peer access (and graphs), row %d differs", name.c_str(), i);
    }
    std::printf("  %-28s %d prompt rows, %d decode rows: the same bits (graphs%s)\n", "decode graphs", n_prompt, n_dec,
                two ? "; two devices, heads split, bounce copies" : "");
}

int main(int argc, char ** argv) {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
#if defined(Q4_GPU_EMU)
    setenv("Q4_EMU_DEVICES", "2", 0);  // expert parallel needs a second device (a value given wins)
#endif
    // q4tiny-sparse first, with a prompt of 20 (2 pools picked of 5): every check then runs over the pool picks
    std::vector<std::string> names = {"q4tiny-sparse", "q4tiny-full", "q4tiny-split", "q4tiny-wide"};
    if (argc > 1) {
        names.assign(argv + 1, argv + argc);
    }
    // (the emulation is slow: the first model gets every check, the others the F32 rows and drafts; Q4T_FULL=all:
    // every check on every model)
    const bool full_all = std::getenv("Q4T_FULL") && std::string(std::getenv("Q4T_FULL")) == "all";
#if defined(Q4_GPU_EMU)
    try {
        test_budget(names[0]);
    } catch (const std::exception & e) {
        CHECK(false, "budget: %s", e.what());
    }
#endif
    try {
        run_ep(names[0], std::getenv("Q4T_N") ? std::atoi(std::getenv("Q4T_N")) : 10, 3, 1);
        run_ep(names[0], std::getenv("Q4T_N") ? std::atoi(std::getenv("Q4T_N")) : 10, 3, 2);
    } catch (const std::exception & e) {
        CHECK(false, "expert parallel: %s", e.what());
    }
    try {
        run_pictures(names[0]);
    } catch (const std::exception & e) {
        CHECK(false, "pictures: %s", e.what());
    }
    try {
        run_steer(names[0], 8);
    } catch (const std::exception & e) {
        CHECK(false, "steering: %s", e.what());
    }
    try {
        run_graphs(names[0], 6, 5);
    } catch (const std::exception & e) {
        CHECK(false, "decode graphs: %s", e.what());
    }
    if (std::getenv("Q4T_EP_ONLY")) {  // (the two-device checks alone)
        std::printf("test_backend: %s (%d failures)\n", g_fail ? "FAILED" : "ok", g_fail);
        return g_fail ? 1 : 0;
    }
    for (const std::string & n : names) {
        try {
            const bool full = full_all || n == names[0];
            run_model(n, std::getenv("Q4T_N") ? std::atoi(std::getenv("Q4T_N")) : (n == "q4tiny-sparse" ? 20 : 10),
                      full ? 3 : 2, full);
        } catch (const std::exception & e) {
            CHECK(false, "%s: %s", n.c_str(), e.what());
        }
    }
    std::printf("test_backend: %s (%d failures)\n", g_fail ? "FAILED" : "ok", g_fail);
    return g_fail ? 1 : 0;
}
