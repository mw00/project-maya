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
//   The first model of the run gets every check; the others (the emulation is slow) the F32 prompt and decode rows
//   and the drafts (Q4T_FULL=all: every check on every model). Q4T_N: the prompt's length (default 10).
// Built by the generic rule of cmake/qwen4moe.cmake (q4_gpu_test_backend_w<W>; through
// tests/qwen4moe/sycl/test_backend_sycl.cpp the same checks on the SYCL backend, q4_sycl_test_backend_sg<SG>; through
// tests/qwen4moe/metal/test_backend_metal.cpp on the Metal backend, q4_metal_test_backend). Usage: run from the
// repository root.

#if defined(SYCL_LANGUAGE_VERSION)  // tests/qwen4moe/sycl/test_backend_sycl.cpp: the SYCL twins
#    if !defined(Q4_GPU_SYCL)
#        define Q4_GPU_SYCL 1
#    endif
#    include "sycl/q4s_ctx.cpp"
#    include "sycl/q4s_attn.cpp"
#    include "sycl/q4s_dec_mm.cpp"
#    include "sycl/q4s_decode.cpp"
#    include "sycl/q4s_decode_fast.cpp"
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
#    include "sycl/q4s_fitq.cpp"
#    include "sycl/q4s_k2_dec.cpp"
#    include "sycl/q4s_backend.cpp"
#elif defined(Q4_TEST_METAL)  // tests/qwen4moe/metal/test_backend_metal.cpp: the Metal backend, linked (q4_metal)
#    include "metal/q4m_ctx.h"      // q4m_probe_devices
#    include "metal/q4m_structs.h"  // the argument structs (gpu/q4a_*.h)
#    include "q4_dev_forward.h"
#else
#    include "gpu/q4g_ctx.cu"  // first: it defines the probe kernel of q4_gpu.h
#    include "gpu/q4g_attn.cu"
#    include "gpu/q4g_attn_fast.cu"
#    include "gpu/q4g_decode.cu"
#    include "gpu/q4g_elem.cu"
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
#    include "gpu/q4g_fitq.cu"
#    include "gpu/q4g_backend.cu"
#endif

#include "q4_convo.h"
#include "q4_dev_weights.h"
#include "q4_model.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <utility>
#include <vector>
#if defined(_WIN32)
#    include <process.h>
#else
#    include <unistd.h>
#endif

namespace {

int g_fail = 0;
int g_skip = 0;  // checks skipped because their model file is absent (printed and counted in summary)

// The exit code of a run: 1 with failures; 77 when a check was skipped for a missing model file (what ran passed,
// but a green result would hide that the zero-launch proof did not run: ctest shows it as skipped); else 0.
int exit_code() { return g_fail ? 1 : (g_skip > 0 ? 77 : 0); }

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
    if (tmp == nullptr || *tmp == '\0') {
        tmp = std::getenv("TEMP");
    }
    if (tmp == nullptr || *tmp == '\0') {
        tmp = std::getenv("TMP");
    }
#if defined(_WIN32)
    const auto pid = ::_getpid();
#else
    const auto pid = ::getpid();
#endif
    const std::string file = std::string(tmp != nullptr && *tmp != '\0' ? tmp : "/tmp") + "/q4-kept-" +
                             std::to_string(pid) + ".q4slots";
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
        // the verify step's top-k lists (append_options::top_k): each row's best by (logit desc, id asc), the same
        // entries as a sort of the rows this backend gives without them
        {
            int n_lists = 0, n_rows_ret = 0;
            const int32_t sa = gpu->seq_new(), sb = gpu->seq_new();
            append(*gpu, sa, p, q4::logits_mode::none);
            append(*gpu, sb, p, q4::logits_mode::none);
            const std::vector<int32_t> more = tokens(16, (uint32_t) V, 4242);
            size_t                     at   = 0;
            for (int round = 0; round < 6; ++round) {
                const int     len  = 1 + round % 5;
                const int32_t topk = round % 3 == 0 ? 20 : (round % 3 == 1 ? 1 : 32);
                const auto    mode = round == 5 ? q4::logits_mode::last : q4::logits_mode::all;
                std::vector<int32_t> in_t(more.begin() + (ptrdiff_t) at, more.begin() + (ptrdiff_t) (at + len));
                at += (size_t) len;
                const std::vector<float>   ra = append(*gpu, sa, in_t, mode);
                q4::seq_input              si;
                si.n      = (int64_t) in_t.size();
                si.tokens = in_t.data();
                std::vector<float>         rb;
                std::vector<q4::top_logit> tb;
                q4::append_options         ao;
                ao.logits     = mode;
                ao.logits_out = &rb;
                ao.top_k      = topk;
                ao.top_out    = &tb;
                gpu->append(sb, si, ao);
                if (topk >= V) {
                    continue;
                }
                const size_t nr = ra.size() / (size_t) V;
                if (tb.empty()) {
                    ++n_rows_ret;
                    CHECK(rb.size() == ra.size() && std::equal(ra.begin(), ra.end(), rb.begin()),
                          "%s: rows without top lists differ (round %d)", name.c_str(), round);
                    continue;
                }
                ++n_lists;
                CHECK(rb.empty() && tb.size() == nr * (size_t) topk, "%s: top lists %zu for %zu rows of k %d",
                      name.c_str(), tb.size(), nr, topk);
                for (size_t r = 0; r < nr && tb.size() == nr * (size_t) topk; ++r) {
                    std::vector<q4::top_logit> want((size_t) V);
                    for (int64_t i = 0; i < V; ++i) {
                        want[(size_t) i] = q4::top_logit{ ra[r * (size_t) V + (size_t) i], (int32_t) i };
                    }
                    std::partial_sort(want.begin(), want.begin() + topk, want.end(),
                                      [](const q4::top_logit & x, const q4::top_logit & y) {
                                          return x.v > y.v || (x.v == y.v && x.id < y.id);
                                      });
                    bool same = true;
                    for (int32_t j = 0; j < topk; ++j) {
                        const q4::top_logit & g = tb[r * (size_t) topk + (size_t) j];
                        same = same && g.id == want[(size_t) j].id && g.v == want[(size_t) j].v;
                    }
                    CHECK(same, "%s: top list of row %zu differs (round %d, k %d)", name.c_str(), r, round, topk);
                }
            }
            std::printf("  %s KV: top lists %d appends, rows instead %d\n", kv, n_lists, n_rows_ret);
            gpu->seq_free(sa);
            gpu->seq_free(sb);
        }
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
    // embedding rows (pictures: M-RoPE 2-D positions, shifted trailing tokens, chunking, state save/read, refusals)
    if (full) {
        CHECK(gpu->info().embd_input, "%s: GPU backend reports embd_input = false", name.c_str());
        const int64_t E = (int64_t) m->hp().n_embd;
        const int32_t ny = 2, nx = 3, n_pic = ny * nx;
        std::vector<float> pic((size_t) (n_pic * E));
        for (int64_t i = 0; i < n_pic * E; ++i) {
            pic[(size_t) i] = 0.05f * std::sin((float) (i * 13 + 7) * 0.17f);
        }
        const std::vector<int32_t> pre = {1, 2, 3};
        const int32_t              p0  = (int32_t) pre.size();
        std::vector<int32_t>       epos((size_t) (n_pic * 4));
        for (int32_t y = 0; y < ny; ++y) {
            for (int32_t x = 0; x < nx; ++x) {
                const size_t k = (size_t) (y * nx + x) * 4u;
                epos[k + 0u]   = p0;
                epos[k + 1u]   = p0 + y;
                epos[k + 2u]   = p0 + x;
                epos[k + 3u]   = 0;
            }
        }
        const int32_t              next_p = p0 + std::max(ny, nx);
        const std::vector<int32_t> post   = {4, 5, 6};
        const std::vector<int32_t> tpos   = {next_p, next_p + 1, next_p + 2};

        auto run_pic = [&](q4::backend & b, int32_t seq, int64_t chunk) {
            append(b, seq, pre, q4::logits_mode::none);
            q4::seq_input ei;
            ei.n    = n_pic;
            ei.embd = pic.data();
            ei.pos  = epos.data();
            q4::append_options eo;
            eo.logits = q4::logits_mode::none;
            eo.chunk  = chunk;
            b.append(seq, ei, eo);
            q4::seq_input ti;
            ti.n      = (int64_t) post.size();
            ti.tokens = post.data();
            ti.pos    = tpos.data();
            q4::append_options to;
            to.logits = q4::logits_mode::all;
            std::vector<float> out;
            to.logits_out = &out;
            to.chunk      = chunk;
            b.append(seq, ti, to);
            return out;
        };

        const int32_t se_c = cpu->seq_new();
        const int32_t se_g = gpu->seq_new();
        const std::vector<float> lc = run_pic(*cpu, se_c, 0);
        const std::vector<float> lg = run_pic(*gpu, se_g, 0);
        check_n("embd_input rows", compare(lg, lc, m->hp().n_vocab), eps);
        CHECK(greedy(lg, m->hp().n_vocab) == greedy(lc, m->hp().n_vocab),
              "%s: embd_input argmax differs from CPU reference", name.c_str());

        // chunked embedding append + state save/read round-trip after a picture
        const int32_t se_g2 = gpu->seq_new();
        const std::vector<float> lg2 = run_pic(*gpu, se_g2, 2);
        CHECK(compare(lg2, lg, m->hp().n_vocab).same, "%s: chunked embd_input differs from unchunked", name.c_str());
        gpu->seq_free(se_g2);
        std::vector<uint8_t> sb;
        gpu->seq_write(se_g, sb);
        const int32_t se_g3 = gpu->seq_new();
        gpu->seq_read(se_g3, sb.data(), sb.size());
        const std::vector<float> cont1 = append(*gpu, se_g, {7, 8}, q4::logits_mode::all);
        const std::vector<float> cont2 = append(*gpu, se_g3, {7, 8}, q4::logits_mode::all);
        CHECK(compare(cont2, cont1, m->hp().n_vocab).same,
              "%s: state save/read after embd_input continues with different bits", name.c_str());

        // refusals: embedding rows without pos, both tokens and embd, verify_window on embd
        std::string why;
        {
            q4::seq_input bad;
            bad.n    = 1;
            bad.embd = pic.data();
            CHECK(refused([&] { gpu->append(se_g, bad, {}); }, why), "%s: embd without pos was accepted", name.c_str());
            bad.tokens = pre.data();
            bad.pos    = epos.data();
            CHECK(refused([&] { gpu->append(se_g, bad, {}); }, why), "%s: tokens+embd together was accepted",
                  name.c_str());
            q4::seq_input wbad;
            wbad.n    = 2;
            wbad.embd = pic.data();
            wbad.pos  = epos.data();
            q4::append_options wopt;
            wopt.verify_window = true;
            CHECK(refused([&] { gpu->append(se_g, wbad, wopt); }, why), "%s: verify_window on embd was accepted",
                  name.c_str());
        }
        cpu->seq_free(se_c);
        gpu->seq_free(se_g);
        gpu->seq_free(se_g3);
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

// Multi-GPU layer split under CPU emulation (requires Q4_EMU_DEVICES >= 2; tests 3-GPU too when >= 3):
//   - 2-GPU auto split, manual layer counts, and manual boundary split vs 1-GPU repeatable (bit-for-bit!)
//   - 3-GPU auto split vs 1-GPU repeatable (when Q4_EMU_DEVICES >= 3)
//   - Pipelined multi-chunk prompt vs 1-GPU single-step (bit-for-bit!)
//   - state_io cross-device portability: save on 2-GPU -> load on 1-GPU and save on 1-GPU -> load on 2-GPU
//   - Restore points (rp_take / seq_restore), verify window (window_keep), MTP draft_p, hybrid VRAM+RAM tiers
void test_multi_gpu(const std::string & name, bool require_mtp = false) {
    int n_emu = 0;
    CHECK(hipGetDeviceCount(&n_emu) == hipSuccess, "multi: hipGetDeviceCount");
    if (n_emu < 2) {
        CHECK(!require_mtp, "multi MTP: at least two emulated devices are required");
        return;
    }
    std::unique_ptr<q4::model> m  = q4::model::load("bench/qwen4moe/" + name + ".gguf");
    if (require_mtp && !m->has_mtp()) {
        CHECK(false, "multi MTP: %s has no MTP block", name.c_str());
        return;
    }
    const q4::hparams &        hp = m->hp();
    const int64_t              V  = hp.n_vocab;
    std::vector<int32_t>       prompt(8);
    for (size_t i = 0; i < prompt.size(); ++i) {
        prompt[i] = (int32_t) ((i * 7 + 3) % (size_t) V);
    }

    q4::gpu_backend_options o1;
    o1.n_ctx         = 128;
    o1.n_seq_max     = 2;
    o1.n_ubatch      = 16;
    o1.kv_type       = "f32";
    o1.repeatable    = true;
    o1.mtp           = m->has_mtp();
    o1.verify_window = 4;
    o1.devices       = {0};
    auto          g1 = q4::make_gpu_backend(*m, o1);
    const int32_t s1 = g1->seq_new();
    const std::vector<float> r1_prompt = append(*g1, s1, prompt, q4::logits_mode::last);
    std::vector<int32_t>     tok1;
    std::vector<float>       r1_dec;
    int32_t                  cur = greedy(r1_prompt, V);
    tok1.push_back(cur);
    for (int step = 0; step < 2; ++step) {
        const std::vector<float> row = append(*g1, s1, {cur}, q4::logits_mode::last);
        r1_dec.insert(r1_dec.end(), row.begin(), row.end());
        cur = greedy(row, V);
        tok1.push_back(cur);
    }
    std::vector<uint8_t> st_1gpu;
    g1->seq_write(s1, st_1gpu);
    std::vector<int32_t> d1;
    std::vector<float>   p1;
    if (m->has_mtp()) {
        g1->draft_p(s1, cur, 3, 0.0f, d1, p1);
        CHECK(d1.size() == 3 && p1.size() == 3, "multi MTP: reference did not produce three drafts/confidences");
    }
    std::printf("  multi: 1-GPU ref ready\n");

    // 2-GPU auto split + pipelined prompt (chunk=3 over 8 tokens -> 3 micro-batches) + decode + MTP + state_io
    q4::gpu_backend_options o2 = o1;
    o2.devices                 = {0, 1};
    auto          g2           = q4::make_gpu_backend(*m, o2);
    const int32_t s2           = g2->seq_new();
    const std::vector<float> r2_prompt = append(*g2, s2, prompt, q4::logits_mode::last, 3);
    {
        const row_cmp c = compare(r2_prompt, r1_prompt, V);
        CHECK(c.same, "multi 2-GPU auto pipelined prompt differs from 1-GPU (rel=%.2e maxr=%.2e)", c.rel, c.maxr);
    }
    std::vector<int32_t> tok2;
    std::vector<float>   r2_dec;
    cur = greedy(r2_prompt, V);
    tok2.push_back(cur);
    for (int step = 0; step < 2; ++step) {
        const std::vector<float> row = append(*g2, s2, {cur}, q4::logits_mode::last);
        r2_dec.insert(r2_dec.end(), row.begin(), row.end());
        cur = greedy(row, V);
        tok2.push_back(cur);
    }
    CHECK(tok2 == tok1, "multi 2-GPU auto decode tokens differ from 1-GPU");
    {
        const row_cmp c = compare(r2_dec, r1_dec, V);
        CHECK(c.same, "multi 2-GPU auto decode logits differ from 1-GPU (rel=%.2e)", c.rel);
    }
    if (m->has_mtp()) {
        std::vector<int32_t> d2;
        std::vector<float>   p2;
        g2->draft_p(s2, cur, 3, 0.0f, d2, p2);
        CHECK(d2 == d1 && p2 == p1, "multi 2-GPU draft_p differs from 1-GPU");
    }
    std::printf("  multi: 2-GPU auto + pipeline + decode + MTP ok\n");

    // Cross-device state_io portability: 2-GPU bytes == 1-GPU bytes, load 2-GPU state on 1-GPU & vice versa
    std::vector<uint8_t> st_2gpu;
    g2->seq_write(s2, st_2gpu);
    CHECK(st_2gpu == st_1gpu, "multi 2-GPU seq_write bytes (%zu) != 1-GPU (%zu)", st_2gpu.size(), st_1gpu.size());
    {
        const int32_t s1b = g1->seq_new();
        const int32_t s2b = g2->seq_new();
        g1->seq_read(s1b, st_2gpu.data(), st_2gpu.size());
        g2->seq_read(s2b, st_1gpu.data(), st_1gpu.size());
        if (m->has_mtp()) {
            const auto check_drafts = [&](q4::backend & b, int32_t seq) {
                std::vector<int32_t> drafts;
                std::vector<float>   probs;
                b.draft_p(seq, cur, 3, 0.0f, drafts, probs);
                CHECK(drafts == d1 && probs == p1, "multi MTP after cross-device seq_read differs from reference");
            };
            check_drafts(*g1, s1b);
            check_drafts(*g2, s2b);
            std::printf("  multi MTP: cross-device seq_read drafts/confidences ok\n");
        }
        const std::vector<float> a1 = append(*g1, s1b, {cur}, q4::logits_mode::last);
        const std::vector<float> a2 = append(*g2, s2b, {cur}, q4::logits_mode::last);
        CHECK(compare(a1, a2, V).same, "multi cross-device state_io next token differs");
        g1->seq_free(s1b);
        g2->seq_free(s2b);
    }
    std::printf("  multi: cross-device state_io ok\n");

    // Restore point + verify_window + window_keep on 2-GPU
    {
        const int32_t        s2r = g2->seq_new();
        std::vector<int32_t> p_first(prompt.begin(), prompt.begin() + 4);
        std::vector<int32_t> p_rest(prompt.begin() + 4, prompt.end());
        append(*g2, s2r, p_first, q4::logits_mode::none);
        const q4::restore_point rp = g2->rp_take(s2r);
        append(*g2, s2r, p_rest, q4::logits_mode::none);
        g2->seq_restore(s2r, rp.id);
        const std::vector<float> r_again = append(*g2, s2r, p_rest, q4::logits_mode::last);
        CHECK(compare(r_again, r1_prompt, V).same, "multi 2-GPU restore differs from 1-GPU");
        if (m->has_mtp()) {
            const int32_t sr = g1->seq_new();
            append(*g1, sr, prompt, q4::logits_mode::none);
            std::vector<int32_t> expected_drafts, drafts;
            std::vector<float> expected_probs, probs;
            g1->draft_p(sr, tok1[0], 3, 0.0f, expected_drafts, expected_probs);
            g2->draft_p(s2r, tok1[0], 3, 0.0f, drafts, probs);
            CHECK(expected_drafts.size() == 3 && expected_probs.size() == 3,
                  "multi MTP: fresh prompt reference did not produce three drafts/confidences");
            CHECK(drafts == expected_drafts && probs == expected_probs,
                  "multi MTP after restore differs from fresh prompt reference");
            std::printf("  multi MTP: restore drafts/confidences ok\n");
            g1->seq_free(sr);
        }
        q4::append_options vo;
        vo.logits                  = q4::logits_mode::last;
        vo.verify_window           = true;
        std::vector<int32_t> wtoks = {tok1[0], tok1[1], tok1[2]};
        q4::seq_input        wi;
        wi.tokens = wtoks.data();
        wi.n      = (int64_t) wtoks.size();
        g2->append(s2r, wi, vo);
        g2->window_keep(s2r, (int64_t) prompt.size() + 1);
        const std::vector<float> after_win = append(*g2, s2r, {tok1[1]}, q4::logits_mode::last);
        std::vector<float>       want_row(r1_dec.begin() + V, r1_dec.begin() + 2 * V);
        CHECK(compare(after_win, want_row, V).same, "multi 2-GPU window_keep differs from 1-GPU");
        if (m->has_mtp()) {
            std::vector<int32_t> drafts;
            std::vector<float> probs;
            g2->draft_p(s2r, tok1[2], 3, 0.0f, drafts, probs);
            CHECK(drafts == d1 && probs == p1, "multi MTP after window_keep differs from uninterrupted reference");
            std::printf("  multi MTP: window_keep drafts/confidences ok\n");
        }
        g2->rp_free(rp.id);
        g2->seq_free(s2r);
    }
    std::printf("  multi: restore + verify_window ok\n");

    // Manual layer counts (1, n_layer-1) AND manual boundary split (N-1 boundary index)
    if (hp.n_layer >= 2) {
        q4::gpu_backend_options om = o2;
        om.layer_counts            = {1, (int) hp.n_layer - 1};
        auto          gm           = q4::make_gpu_backend(*m, om);
        const int32_t sm           = gm->seq_new();
        const std::vector<float> rm = append(*gm, sm, prompt, q4::logits_mode::last);
        CHECK(compare(rm, r1_prompt, V).same, "multi 2-GPU manual counts (1, %u) differs from 1-GPU", hp.n_layer - 1);

        q4::gpu_backend_options ob = o2;
        ob.layer_counts            = {(int) (hp.n_layer / 2)};
        auto          gb           = q4::make_gpu_backend(*m, ob);
        const int32_t sb           = gb->seq_new();
        const std::vector<float> rb = append(*gb, sb, prompt, q4::logits_mode::last);
        CHECK(compare(rb, r1_prompt, V).same, "multi 2-GPU manual boundary (%u) differs from 1-GPU", hp.n_layer / 2);
    }
    std::printf("  multi: manual counts & boundary ok\n");

    // 3-GPU auto split when Q4_EMU_DEVICES >= 3 and n_layer >= 3
    if (n_emu >= 3 && hp.n_layer >= 3) {
        q4::gpu_backend_options o3 = o1;
        o3.devices                 = {0, 1, 2};
        auto          g3           = q4::make_gpu_backend(*m, o3);
        const int32_t s3           = g3->seq_new();
        const std::vector<float> r3 = append(*g3, s3, prompt, q4::logits_mode::last, 3);
        CHECK(compare(r3, r1_prompt, V).same, "multi 3-GPU auto pipelined prompt differs from 1-GPU");
        const std::vector<float> r3d = append(*g3, s3, {tok1[0]}, q4::logits_mode::last);
        std::vector<float>       want0(r1_dec.begin(), r1_dec.begin() + V);
        CHECK(compare(r3d, want0, V).same, "multi 3-GPU decode differs from 1-GPU");
    }
    std::printf("  multi: 3-GPU auto ok\n");

    // Hybrid VRAM + RAM tiers across 2 GPUs
    {
        setenv("MAYA_Q4_GPU_EXPERTS_VRAM", "50", 1);
        q4::gpu_backend_options oh = o2;
        oh.mtp                     = false;
        auto          gh           = q4::make_gpu_backend(*m, oh);
        unsetenv("MAYA_Q4_GPU_EXPERTS_VRAM");
        CHECK(gh->info().experts_ram > 0 && gh->info().experts_vram > 0,
              "multi 2-GPU hybrid expected both VRAM and RAM experts (got vram=%lld ram=%lld)",
              (long long) gh->info().experts_vram, (long long) gh->info().experts_ram);
        const int32_t sh            = gh->seq_new();
        const std::vector<float> rh = append(*gh, sh, prompt, q4::logits_mode::last);
        CHECK(compare(rh, r1_prompt, V).same, "multi 2-GPU hybrid VRAM+RAM differs from 1-GPU");
    }

    // 2-GPU fast mode (repeatable=false) + q8/f16 KV + pipelined prompt vs 1-GPU fast mode (same chunk!)
    if (hp.n_embd % 32 == 0 && !hp.n_ff_exp.empty() && hp.n_ff_exp[0] % 32 == 0) {
        q4::gpu_backend_options of1 = o1;
        of1.kv_type                 = hp.head_dim >= 32 ? "q8" : "f16";
        of1.repeatable              = false;
        of1.mtp                     = false;
        auto          gf1           = q4::make_gpu_backend(*m, of1);
        const int32_t sf1           = gf1->seq_new();
        const std::vector<float> rf1 = append(*gf1, sf1, prompt, q4::logits_mode::last, 3);
        const int32_t            t1  = greedy(rf1, V);
        const std::vector<float> df1 = append(*gf1, sf1, {t1}, q4::logits_mode::last);

        q4::gpu_backend_options of2 = of1;
        of2.devices                 = {0, 1};
        auto          gf2           = q4::make_gpu_backend(*m, of2);
        const int32_t sf2           = gf2->seq_new();
        const std::vector<float> rf2 = append(*gf2, sf2, prompt, q4::logits_mode::last, 3);
        const row_cmp            cp  = compare(rf2, rf1, V);
        CHECK(cp.same, "multi 2-GPU fast q8 KV pipelined prompt differs from 1-GPU (rel=%.2e maxr=%.2e)", cp.rel,
              cp.maxr);
        const int32_t t2 = greedy(rf2, V);
        CHECK(t2 == t1, "multi 2-GPU fast q8 KV greedy token (%d) != 1-GPU (%d)", t2, t1);
        const std::vector<float> df2 = append(*gf2, sf2, {t2}, q4::logits_mode::last);
        const row_cmp            cd  = compare(df2, df1, V);
        CHECK(cd.same, "multi 2-GPU fast q8 KV decode differs from 1-GPU (rel=%.2e maxr=%.2e)", cd.rel, cd.maxr);
        std::printf("  multi: 2-GPU fast + %s KV ok\n", of1.kv_type.c_str());
    }

    std::printf("%s: multi-GPU (%d emu devices) auto/manual/boundary/pipeline/state_io/restore/window/MTP/hybrid/fast-q8 ok\n",
                name.c_str(), n_emu);
}
#endif

// --repeatable is the canonical path whatever MAYA_Q4_GPU_SCALE says and whatever unit count the device reports
// (MAYA_Q4_GPU_N_SM_OVERRIDE): the default (auto) above 80 units, the fixed sizes (off) and forced adaptive sizing
// (on) give the bits of a run with neither variable set: prompt rows, decode rows, the state record and the drafts.
void test_repeatable_scale(const std::string & name) {
    auto set_env = [](const char * k, const char * v) {
#if defined(_WIN32)
        _putenv_s(k, v != nullptr ? v : "");
#else
        if (v != nullptr) {
            setenv(k, v, 1);
        } else {
            unsetenv(k);
        }
#endif
    };
    const char *      prev_sc  = std::getenv("MAYA_Q4_GPU_SCALE");
    const char *      prev_ov  = std::getenv("MAYA_Q4_GPU_N_SM_OVERRIDE");
    const bool        had_sc   = prev_sc != nullptr;
    const bool        had_ov   = prev_ov != nullptr;
    const std::string saved_sc = had_sc ? prev_sc : "";
    const std::string saved_ov = had_ov ? prev_ov : "";

    std::unique_ptr<q4::model> m = q4::model::load("bench/qwen4moe/" + name + ".gguf");
    const int64_t              V = m->hp().n_vocab;
    std::vector<int32_t>       prompt(12);
    for (size_t i = 0; i < prompt.size(); ++i) {
        prompt[i] = (int32_t) ((i * 7 + 3) % (size_t) V);
    }
    struct run_out {
        std::vector<float>   rows;   // every prompt row, then two decode rows
        std::vector<uint8_t> state;  // the sequence as bytes after them
        std::vector<int32_t> drafts;
        std::vector<float>   draft_p;
    };
    auto run = [&](const char * scale, const char * units, bool want_scaled) {
        set_env("MAYA_Q4_GPU_SCALE", scale);
        set_env("MAYA_Q4_GPU_N_SM_OVERRIDE", units);
        q4::gpu_backend_options o;
        o.n_ctx         = 128;
        o.n_seq_max     = 2;
        o.n_ubatch      = 16;
        o.kv_type       = "f32";
        o.repeatable    = true;
        o.mtp           = m->has_mtp();
        o.verify_window = 4;
        o.devices       = {0};
        {
            q4::gpu_backend_options oc{};
            oc.devices = {0};
            auto ops   = q4::make_gpu_dev_ops(oc);
            if (units != nullptr || scale != nullptr) {
                CHECK(ops->info(0).caps.scale_enabled == want_scaled,
                      "repeatable_scale: scale %s, units %s: adaptive sizing is %s on the device, expected %s",
                      scale ? scale : "(unset)", units ? units : "(unset)",
                      ops->info(0).caps.scale_enabled ? "on" : "off", want_scaled ? "on" : "off");
            }
        }
        auto          g = q4::make_gpu_backend(*m, o);
        const int32_t s = g->seq_new();
        run_out       r;
        r.rows          = append(*g, s, prompt, q4::logits_mode::all);
        int32_t cur     = greedy(r.rows, V);
        for (int step = 0; step < 2; ++step) {
            const std::vector<float> row = append(*g, s, {cur}, q4::logits_mode::last);
            r.rows.insert(r.rows.end(), row.begin(), row.end());
            cur = greedy(row, V);
        }
        g->seq_write(s, r.state);
        if (m->has_mtp()) {
            g->draft_p(s, cur, 3, 0.0f, r.drafts, r.draft_p);
        }
        return r;
    };
    const run_out ref = run(nullptr, nullptr, false);
    struct combo {
        const char * scale;
        const char * units;
        bool         scaled;
    };
    const combo combos[] = {
        {nullptr, "170", true},  // the default on a large device
        {nullptr, "82", true},   // the default just above the threshold
        {"off", "170", false},   // the fixed sizes on a large device
        {"on", "36", true},      // adaptive sizing forced on a small device
    };
    for (const combo & c : combos) {
        const run_out r   = run(c.scale, c.units, c.scaled);
        const bool    eq  = r.rows.size() == ref.rows.size() &&
                            std::memcmp(r.rows.data(), ref.rows.data(), ref.rows.size() * sizeof(float)) == 0;
        const bool    eqs = r.state == ref.state;
        const bool    eqd = r.drafts == ref.drafts && r.draft_p.size() == ref.draft_p.size() &&
                            (ref.draft_p.empty() || std::memcmp(r.draft_p.data(), ref.draft_p.data(),
                                                                ref.draft_p.size() * sizeof(float)) == 0);
        CHECK(eq && eqs && eqd, "repeatable_scale: scale %s, units %s differs from the plain run (rows %d state %d drafts %d)",
              c.scale ? c.scale : "(unset)", c.units ? c.units : "(unset)", (int) eq, (int) eqs, (int) eqd);
    }
    set_env("MAYA_Q4_GPU_SCALE", had_sc ? saved_sc.c_str() : nullptr);
    set_env("MAYA_Q4_GPU_N_SM_OVERRIDE", had_ov ? saved_ov.c_str() : nullptr);
    std::printf("  repeatable_scale (%s): %zu scale / unit-count settings give the plain run bit for bit\n", name.c_str(),
                sizeof(combos) / sizeof(combos[0]));
}

// Verify that single-launch verify-window fast norm (rows = T * hc, set_verify_window(true)) is bit-for-bit identical
// to the previous per-token split (T launches of rows = hc, what win_rows_ did on cc >= 80), while non-window
// multi-row norms stay on canonical q4g_norm when scale is off and --repeatable (no set_fast) always stays canonical.
void test_verify_window_norm() {
    q4::gpu_backend_options opt{};
    opt.devices = {0};
    auto        ops_fast  = q4::make_gpu_dev_ops(opt);
    auto        ops_canon = q4::make_gpu_dev_ops(opt);
#if !defined(Q4_GPU_SYCL) && !defined(Q4_TEST_METAL)
    CHECK(q4g_fitq_imma_launch_count() == 0ull, "GGUF backend start must launch zero FITQ IMMA kernels");
    CHECK(ops_fast->info(0).caps.fitq_imma_state == 0, "GGUF backend start must leave fitq_imma_state == 0");
    CHECK(q4g_i8g128_imma_launch_count() == 0ull, "GGUF backend start must launch zero T_I8G128 IMMA kernels");
    CHECK(ops_fast->info(0).caps.i8g128_imma_state == 0, "GGUF backend start must leave i8g128_imma_state == 0");
#endif
    q4_dev_fb * fb_fast   = dynamic_cast<q4_dev_fb *>(ops_fast.get());
    CHECK(fb_fast != nullptr, "verify_window_norm: q4_dev_fb missing");
    if (fb_fast == nullptr) {
        return;
    }
    fb_fast->set_fast(true);
    const q4_launch L{0, q4_queue_compute};
    const bool      scale_on = ops_fast->info(0).caps.scale_enabled;

    struct shape {
        int  E, T, hc, w_groups;
        bool has_w;
    };
    const shape cases[] = {
        {2048, 3, 4, 4, true},
        {2048, 4, 4, 4, true},
        {2048, 5, 4, 4, true},
        {2048, 8, 4, 4, true},
        {2048, 5, 4, 1, true},
        {2048, 5, 4, 1, false},
        {2048, 12, 1, 1, true},
        {256, 5, 4, 4, true},
        {4096, 4, 4, 4, true},
    };

    uint64_t rng  = 0x9e3779b97f4a7c15ull;
    auto     next = [&]() -> float {
        rng ^= rng >> 12;
        rng ^= rng << 25;
        rng ^= rng >> 27;
        const uint32_t u = (uint32_t) ((rng * 0x2545f4914f6cdd1dull) >> 40);
        return ((float) u / (float) (1u << 23)) - 1.0f;
    };

    for (const shape & s : cases) {
        const int    rows   = s.T * s.hc;
        const size_t n_elem = (size_t) rows * (size_t) s.E;
        const size_t x_b    = n_elem * sizeof(float);
        const size_t w_b    = (size_t) s.w_groups * (size_t) s.E * sizeof(float);

        std::vector<float> hx(n_elem), hw((size_t) s.w_groups * (size_t) s.E);
        for (size_t i = 0; i < n_elem; ++i) {
            hx[i] = next() * (1.0f + (float) (i % 7) * 0.25f);
        }
        for (size_t i = 0; i < hw.size(); ++i) {
            hw[i] = 0.5f + next() * 0.5f;
        }

        auto * dx_f = static_cast<float *>(ops_fast->alloc(0, x_b, q4_mem::device));
        auto * dy_f = static_cast<float *>(ops_fast->alloc(0, x_b, q4_mem::device));
        auto * dw_f = s.has_w ? static_cast<float *>(ops_fast->alloc(0, w_b, q4_mem::device)) : nullptr;
        ops_fast->copy(L, dx_f, hx.data(), x_b);
        if (dw_f != nullptr) {
            ops_fast->copy(L, dw_f, hw.data(), w_b);
        }

        // 1. Old cc >= 80 win_rows_ form: T separate launches of hc rows each (<= 8 rows per launch -> fast norm).
        fb_fast->set_verify_window(false);
        ops_fast->fill(L, dy_f, 0, x_b);
        for (int t = 0; t < s.T; ++t) {
            q4a_norm a{};
            a.x        = dx_f + (int64_t) t * s.hc * s.E;
            a.ldx      = s.E;
            a.y        = dy_f + (int64_t) t * s.hc * s.E;
            a.ldy      = s.E;
            a.rows     = s.hc;
            a.n        = s.E;
            a.eps      = 1e-6f;
            a.w        = dw_f;
            a.w_groups = s.w_groups;
            ops_fast->norm(L, a);
        }
        std::vector<float> y_split(n_elem);
        ops_fast->copy(L, y_split.data(), dy_f, x_b);
        ops_fast->sync(L);

        // 2. New verify-window form: one launch over all T * hc rows with set_verify_window(true).
        q4a_norm aw{};
        aw.x        = dx_f;
        aw.ldx      = s.E;
        aw.y        = dy_f;
        aw.ldy      = s.E;
        aw.rows     = rows;
        aw.n        = s.E;
        aw.eps      = 1e-6f;
        aw.w        = dw_f;
        aw.w_groups = s.w_groups;
        ops_fast->fill(L, dy_f, 0, x_b);
        fb_fast->set_verify_window(true);
        ops_fast->norm(L, aw);
        fb_fast->set_verify_window(false);
        std::vector<float> y_single(n_elem);
        ops_fast->copy(L, y_single.data(), dy_f, x_b);
        ops_fast->sync(L);

        CHECK(std::memcmp(y_single.data(), y_split.data(), x_b) == 0,
              "verify_window_norm E=%d T=%d hc=%d g=%d w=%d: single launch differs from per-token split", s.E, s.T,
              s.hc, s.w_groups, (int) s.has_w);

#if !defined(Q4_GPU_HIP) && !defined(SYCL_LANGUAGE_VERSION) && !defined(Q4_TEST_METAL)
        // 3. Non-window multi-row norm (rows > 8, !scale_enabled) stays bit-identical to canonical (--repeatable),
        //    while single-launch verify-window norm genuinely runs the fast norm (differs from canonical at E=2048).
        if (!scale_on && rows > 8) {
            ops_fast->fill(L, dy_f, 0, x_b);
            ops_fast->norm(L, aw);
            std::vector<float> y_nowin(n_elem);
            ops_fast->copy(L, y_nowin.data(), dy_f, x_b);
            ops_fast->sync(L);

            auto * dx_c = static_cast<float *>(ops_canon->alloc(0, x_b, q4_mem::device));
            auto * dy_c = static_cast<float *>(ops_canon->alloc(0, x_b, q4_mem::device));
            auto * dw_c = s.has_w ? static_cast<float *>(ops_canon->alloc(0, w_b, q4_mem::device)) : nullptr;
            ops_canon->copy(L, dx_c, hx.data(), x_b);
            if (dw_c != nullptr) {
                ops_canon->copy(L, dw_c, hw.data(), w_b);
            }
            q4a_norm ac = aw;
            ac.x        = dx_c;
            ac.y        = dy_c;
            ac.w        = dw_c;
            ops_canon->norm(L, ac);
            std::vector<float> y_canon(n_elem);
            ops_canon->copy(L, y_canon.data(), dy_c, x_b);
            ops_canon->sync(L);
            ops_canon->release(0, dx_c, q4_mem::device);
            ops_canon->release(0, dy_c, q4_mem::device);
            if (dw_c != nullptr) {
                ops_canon->release(0, dw_c, q4_mem::device);
            }

            CHECK(std::memcmp(y_nowin.data(), y_canon.data(), x_b) == 0,
                  "verify_window_norm E=%d rows=%d: non-window norm drifted from canonical", s.E, rows);
            if (s.E == 2048 && s.T == 4 && s.hc == 4 && s.has_w) {
                CHECK(std::memcmp(y_single.data(), y_canon.data(), x_b) != 0,
                      "verify_window_norm E=%d rows=%d: fast norm did not activate on verify window", s.E, rows);
            }
        }
#else
        (void) scale_on;
        (void) ops_canon;
#endif

        ops_fast->release(0, dx_f, q4_mem::device);
        ops_fast->release(0, dy_f, q4_mem::device);
        if (dw_f != nullptr) {
            ops_fast->release(0, dw_f, q4_mem::device);
        }
    }
    std::printf("  verify_window_norm: single launch == per-token split bit-for-bit (%zu shapes)\n",
                sizeof(cases) / sizeof(cases[0]));
}

// Verify T=1 vs window (T=4) bit-for-bit parity in q4g_dec_mm, q4g_shexp_gu_swiglu, and q4g_gemv_exact across
// every lane-group count the scaled planners can return (scale_cu in {0, 36, 80, 82, 96, 108, 128, 170}).
void test_dec_mm_and_gemvx_t1_vs_window() {
#if !defined(Q4_GPU_SYCL) && !defined(Q4_TEST_METAL)
    q4::gpu_backend_options opt{};
    opt.devices = {0};
    auto   ops  = q4::make_gpu_dev_ops(opt);
    auto * gops = dynamic_cast<q4g_ops_base *>(ops.get());
    CHECK(gops != nullptr, "dec_mm_t1_vs_window: q4g_ops_base missing");
    if (gops == nullptr) {
        return;
    }
    const q4_launch    L{0, q4_queue_compute};
    const q4g_stream_t st = static_cast<q4g_stream_t>(gops->stream(L));

    constexpr int n_in  = 1024;  // 4 super-blocks of 256, 32 blocks of 32
    constexpr int n_out = 64;    // hits g32 in {1, 2, 4, 8} across scale_cu
    constexpr int T     = 4;
    uint32_t      rng   = 0x51a7c3d1u;
    auto          nextf = [&]() -> float {
        rng = rng * 1664525u + 1013904223u;
        return ((float) (rng >> 8) * (1.0f / 16777216.0f) - 0.5f) * 1.5f;
    };
    auto nextb = [&]() -> uint8_t {
        rng = rng * 1664525u + 1013904223u;
        return (uint8_t) (rng >> 24);
    };

    std::vector<float> hx((size_t) T * (size_t) n_in);
    for (float & v : hx) {
        v = nextf();
    }
    auto * dx    = static_cast<float *>(ops->alloc(0, hx.size() * sizeof(float), q4_mem::device));
    auto * dy_w  = static_cast<float *>(ops->alloc(0, (size_t) T * (size_t) n_out * sizeof(float), q4_mem::device));
    auto * dy_1  = static_cast<float *>(ops->alloc(0, (size_t) T * (size_t) n_out * sizeof(float), q4_mem::device));
    ops->copy(L, dx, hx.data(), hx.size() * sizeof(float));

    const int scale_cus[] = {0, 36, 80, 82, 96, 108, 128, 170};

    auto make_weights = [&](uint32_t ty, uint64_t & rb) -> std::vector<uint8_t> {
        if (ty == q4::T_F32) {
            rb = (uint64_t) n_in * 4u;
            std::vector<uint8_t> buf((size_t) n_out * (size_t) rb);
            float *              fp = reinterpret_cast<float *>(buf.data());
            for (int i = 0; i < n_out * n_in; ++i) {
                fp[i] = nextf();
            }
            return buf;
        }
        if (ty == q4::T_BF16) {
            rb = (uint64_t) n_in * 2u;
            std::vector<uint8_t> buf((size_t) n_out * (size_t) rb);
            uint16_t *           bp = reinterpret_cast<uint16_t *>(buf.data());
            for (int i = 0; i < n_out * n_in; ++i) {
                float    v = nextf();
                uint32_t u = 0;
                std::memcpy(&u, &v, 4);
                bp[i] = (uint16_t) (u >> 16);
            }
            return buf;
        }
        if (ty == q4::T_Q8_0) {
            rb = (uint64_t) (n_in / 32) * 34u;
            std::vector<uint8_t> buf((size_t) n_out * (size_t) rb);
            for (int r = 0; r < n_out; ++r) {
                for (int b = 0; b < n_in / 32; ++b) {
                    uint8_t *      p = buf.data() + (size_t) r * (size_t) rb + (size_t) b * 34u;
                    const uint16_t d = (uint16_t) (0x2c00u + (nextb() & 0x03ffu));
                    std::memcpy(p, &d, 2);
                    for (int j = 2; j < 34; ++j) {
                        p[j] = nextb();
                    }
                }
            }
            return buf;
        }
        const size_t blk_b = ty == q4::T_Q4_K ? 144u : (ty == q4::T_Q5_K ? 176u : 210u);
        rb                 = (uint64_t) (n_in / 256) * blk_b;
        std::vector<uint8_t> buf((size_t) n_out * (size_t) rb);
        for (int r = 0; r < n_out; ++r) {
            for (int b = 0; b < n_in / 256; ++b) {
                uint8_t * p = buf.data() + (size_t) r * (size_t) rb + (size_t) b * blk_b;
                for (size_t j = 0; j < blk_b; ++j) {
                    p[j] = nextb();
                }
                const uint16_t d0 = (uint16_t) (0x2c00u + (nextb() & 0x03ffu));
                const uint16_t d1 = (uint16_t) (0x2800u + (nextb() & 0x03ffu));
                if (ty == q4::T_Q6_K) {
                    std::memcpy(p + 208, &d0, 2);
                } else {
                    std::memcpy(p, &d0, 2);
                    std::memcpy(p + 2, &d1, 2);
                }
            }
        }
        return buf;
    };

    const uint32_t dec_types[] = {q4::T_F32, q4::T_BF16, q4::T_Q4_K, q4::T_Q5_K, q4::T_Q8_0};
    for (uint32_t ty : dec_types) {
        uint64_t rb  = 0;
        auto     hw  = make_weights(ty, rb);
        auto *   dw  = static_cast<uint8_t *>(ops->alloc(0, hw.size(), q4_mem::device));
        ops->copy(L, dw, hw.data(), hw.size());
        q4a_mm a{};
        a.w.data      = dw;
        a.w.type      = ty;
        a.w.n_out     = n_out;
        a.w.n_in      = n_in;
        a.w.row_bytes = rb;
        a.x           = dx;
        a.ldx         = n_in;
        a.ldy         = n_out;
        for (int scu : scale_cus) {
            q4a_mm aw = a;
            aw.y      = dy_w;
            aw.T      = T;
            q4g_dec_mm(st, aw, scu);
            for (int t = 0; t < T; ++t) {
                q4a_mm a1 = a;
                a1.x      = dx + (int64_t) t * n_in;
                a1.y      = dy_1 + (int64_t) t * n_out;
                a1.T      = 1;
                q4g_dec_mm(st, a1, scu);
            }
            std::vector<float> yw((size_t) T * (size_t) n_out), y1((size_t) T * (size_t) n_out);
            ops->copy(L, yw.data(), dy_w, yw.size() * sizeof(float));
            ops->copy(L, y1.data(), dy_1, y1.size() * sizeof(float));
            ops->sync(L);
            CHECK(std::memcmp(yw.data(), y1.data(), yw.size() * sizeof(float)) == 0,
                  "q4g_dec_mm type=%u scale_cu=%d: T=4 window differs from T=1", ty, scu);
        }
        ops->release(0, dw, q4_mem::device);
    }

    // Fused Q5_K shared-expert gate+up+SwiGLU
    {
        uint64_t rb  = 0;
        auto     hg  = make_weights(q4::T_Q5_K, rb);
        auto     hu  = make_weights(q4::T_Q5_K, rb);
        auto *   dg  = static_cast<uint8_t *>(ops->alloc(0, hg.size(), q4_mem::device));
        auto *   du  = static_cast<uint8_t *>(ops->alloc(0, hu.size(), q4_mem::device));
        ops->copy(L, dg, hg.data(), hg.size());
        ops->copy(L, du, hu.data(), hu.size());
        q4a_mm g{}, u{};
        g.w.data = dg; g.w.type = q4::T_Q5_K; g.w.n_out = n_out; g.w.n_in = n_in; g.w.row_bytes = rb;
        u.w.data = du; u.w.type = q4::T_Q5_K; u.w.n_out = n_out; u.w.n_in = n_in; u.w.row_bytes = rb;
        g.x = u.x = dx; g.ldx = u.ldx = n_in; g.ldy = u.ldy = n_out;
        for (int scu : scale_cus) {
            q4a_mm gw = g, uw = u;
            gw.y = uw.y = dy_w;
            gw.T = uw.T = T;
            q4g_shexp_gu_swiglu(st, gw, uw, dy_w, scu);
            for (int t = 0; t < T; ++t) {
                q4a_mm g1 = g, u1 = u;
                g1.x = u1.x = dx + (int64_t) t * n_in;
                g1.y = u1.y = dy_1 + (int64_t) t * n_out;
                g1.T = u1.T = 1;
                q4g_shexp_gu_swiglu(st, g1, u1, dy_1 + (int64_t) t * n_out, scu);
            }
            std::vector<float> yw((size_t) T * (size_t) n_out), y1((size_t) T * (size_t) n_out);
            ops->copy(L, yw.data(), dy_w, yw.size() * sizeof(float));
            ops->copy(L, y1.data(), dy_1, y1.size() * sizeof(float));
            ops->sync(L);
            CHECK(std::memcmp(yw.data(), y1.data(), yw.size() * sizeof(float)) == 0,
                  "q4g_shexp_gu_swiglu scale_cu=%d: T=4 window differs from T=1", scu);
        }
        ops->release(0, dg, q4_mem::device);
        ops->release(0, du, q4_mem::device);
    }

    // Exact GEMV (Q6_K, Q4_K, Q8_0) with tiled_decode=false (the HIP / Volta path)
    const uint32_t gemvx_types[] = {q4::T_Q6_K, q4::T_Q4_K, q4::T_Q8_0};
    for (uint32_t ty : gemvx_types) {
        uint64_t rb  = 0;
        auto     hw  = make_weights(ty, rb);
        auto *   dw  = static_cast<uint8_t *>(ops->alloc(0, hw.size(), q4_mem::device));
        ops->copy(L, dw, hw.data(), hw.size());
        q4a_mm a{};
        a.w.data      = dw;
        a.w.type      = ty;
        a.w.n_out     = n_out;
        a.w.n_in      = n_in;
        a.w.row_bytes = rb;
        a.x           = dx;
        a.ldx         = n_in;
        a.ldy         = n_out;
        for (int scu : scale_cus) {
            q4a_mm aw = a;
            aw.y      = dy_w;
            aw.T      = T;
            q4g_gemv_exact(st, aw, 0, 0, false, scu);
            for (int t = 0; t < T; ++t) {
                q4a_mm a1 = a;
                a1.x      = dx + (int64_t) t * n_in;
                a1.y      = dy_1 + (int64_t) t * n_out;
                a1.T      = 1;
                q4g_gemv_exact(st, a1, 0, 0, false, scu);
            }
            std::vector<float> yw((size_t) T * (size_t) n_out), y1((size_t) T * (size_t) n_out);
            ops->copy(L, yw.data(), dy_w, yw.size() * sizeof(float));
            ops->copy(L, y1.data(), dy_1, y1.size() * sizeof(float));
            ops->sync(L);
            CHECK(std::memcmp(yw.data(), y1.data(), yw.size() * sizeof(float)) == 0,
                  "q4g_gemv_exact type=%u scale_cu=%d: T=4 window differs from T=1", ty, scu);
        }
        ops->release(0, dw, q4_mem::device);
    }

    ops->release(0, dx, q4_mem::device);
    ops->release(0, dy_w, q4_mem::device);
    ops->release(0, dy_1, q4_mem::device);
    std::printf("  dec_mm_and_gemvx_t1_vs_window: T=1 == T=4 bit-for-bit across all %zu scale_cu values\n",
                sizeof(scale_cus) / sizeof(scale_cus[0]));
#endif
}

// Verify T=1 vs verify-window (T=4) bit-for-bit parity on a long KV range (2,600 positions, > 64 chunks so slots
// fold multiple chunks) for q4g_attn_fast (fast_slots=64 and 128) and canonical q4g_attn with Q8_0 KV.
void test_long_kv_window_parity() {
#if !defined(Q4_GPU_SYCL) && !defined(Q4_TEST_METAL)
    q4::gpu_backend_options opt{};
    opt.devices = {0};
    auto   ops  = q4::make_gpu_dev_ops(opt);
    auto * gops = dynamic_cast<q4g_ops_base *>(ops.get());
    CHECK(gops != nullptr, "long_kv_window_parity: q4g_ops_base missing");
    if (gops == nullptr) {
        return;
    }
    const q4_launch    L{0, q4_queue_compute};
    const q4g_stream_t st = static_cast<q4g_stream_t>(gops->stream(L));

    constexpr int32_t  N_KV       = 2600;  // > 2048 so Q8_0 chunks (82) saturate 64 slots and fold multiple chunks
    constexpr int32_t  T          = 4;
    constexpr int32_t  N0         = N_KV - T;
    constexpr int32_t  NH         = 8;
    constexpr int32_t  NKV        = 1;
    constexpr int32_t  HD         = 256;
    constexpr int32_t  PAGE_CELLS = 256;
    constexpr int32_t  MAX_PAGES  = (N_KV + PAGE_CELLS - 1) / PAGE_CELLS;
    constexpr uint32_t KT         = q4a_kv_q8_0;
    const uint64_t     row_b      = q4a_kv_row_bytes(KT, HD);
    const uint64_t     k_bytes    = (uint64_t) PAGE_CELLS * (uint64_t) NKV * row_b;
    const uint64_t     page_bytes = 2u * k_bytes;

    uint32_t rng   = 0x71c3a509u;
    auto     nextf = [&]() -> float {
        rng = rng * 1664525u + 1013904223u;
        return ((float) (rng >> 8) * (1.0f / 16777216.0f) - 0.5f) * 1.5f;
    };
    auto nextb = [&]() -> uint8_t {
        rng = rng * 1664525u + 1013904223u;
        return (uint8_t) (rng >> 24);
    };

    // Fill KV pages with valid Q8_0 blocks (finite F16 scale in [0.004, 0.06] and signed int8 payload).
    std::vector<uint8_t> h_pages((size_t) MAX_PAGES * (size_t) page_bytes, 0);
    for (int32_t pg = 0; pg < MAX_PAGES; ++pg) {
        uint8_t * pb = h_pages.data() + (size_t) pg * (size_t) page_bytes;
        for (int32_t kv = 0; kv < 2; ++kv) {
            uint8_t * base = pb + (size_t) kv * (size_t) k_bytes;
            for (int32_t c = 0; c < PAGE_CELLS; ++c) {
                uint8_t * row = base + (size_t) c * (size_t) row_b;
                for (int32_t b = 0; b < HD / 32; ++b) {
                    uint8_t *      bp = row + (size_t) b * 34u;
                    const uint16_t d  = (uint16_t) (0x2400u + (nextb() & 0x03ffu));
                    bp[0]             = (uint8_t) (d & 0xffu);
                    bp[1]             = (uint8_t) (d >> 8);
                    for (int j = 0; j < 32; ++j) {
                        bp[2 + j] = nextb();
                    }
                }
            }
        }
    }
    std::vector<int32_t> h_ptab((size_t) MAX_PAGES);
    for (int32_t pg = 0; pg < MAX_PAGES; ++pg) {
        h_ptab[(size_t) pg] = MAX_PAGES - 1 - pg;  // reversed page table to exercise indirection
    }
    std::vector<int32_t> h_cpos((size_t) N_KV * 3u, 0);
    for (int32_t c = 0; c < N_KV; ++c) {
        h_cpos[(size_t) c * 3u + 0u] = c;
    }
    std::vector<float> h_q((size_t) T * (size_t) NH * (size_t) HD);
    std::vector<float> h_g((size_t) T * (size_t) NH * (size_t) HD);
    for (size_t i = 0; i < h_q.size(); ++i) {
        h_q[i] = nextf();
        h_g[i] = nextf();
    }

    auto * d_pages = static_cast<uint8_t *>(ops->alloc(0, h_pages.size(), q4_mem::device));
    auto * d_ptab  = static_cast<int32_t *>(ops->alloc(0, h_ptab.size() * sizeof(int32_t), q4_mem::device));
    auto * d_cpos  = static_cast<int32_t *>(ops->alloc(0, h_cpos.size() * sizeof(int32_t), q4_mem::device));
    auto * d_q     = static_cast<float *>(ops->alloc(0, h_q.size() * sizeof(float), q4_mem::device));
    auto * d_g     = static_cast<float *>(ops->alloc(0, h_g.size() * sizeof(float), q4_mem::device));
    auto * d_out_w = static_cast<float *>(ops->alloc(0, h_q.size() * sizeof(float), q4_mem::device));
    auto * d_out_1 = static_cast<float *>(ops->alloc(0, h_q.size() * sizeof(float), q4_mem::device));
    constexpr int32_t MAX_SLOTS = 128;
    const size_t      part_bytes =
        (size_t) T * (size_t) NH * (size_t) MAX_SLOTS * (size_t) (HD + 2) * sizeof(float);
    auto * d_part = static_cast<float *>(ops->alloc(0, part_bytes, q4_mem::device));

    const uint64_t rec_hdr_b = (sizeof(q4_step) + 15u) & ~(uint64_t) 15u;
    const size_t   rec_bytes = (size_t) rec_hdr_b + (size_t) T * 4u * sizeof(int32_t);
    auto *         d_rec     = static_cast<uint8_t *>(ops->alloc(0, rec_bytes, q4_mem::device));

    ops->copy(L, d_pages, h_pages.data(), h_pages.size());
    ops->copy(L, d_ptab, h_ptab.data(), h_ptab.size() * sizeof(int32_t));
    ops->copy(L, d_cpos, h_cpos.data(), h_cpos.size() * sizeof(int32_t));
    ops->copy(L, d_q, h_q.data(), h_q.size() * sizeof(float));
    ops->copy(L, d_g, h_g.data(), h_g.size() * sizeof(float));

    auto upload_step = [&](int32_t n0, int32_t tc) {
        std::vector<uint8_t> hrec(rec_bytes, 0);
        q4_step              step{};
        step.T       = tc;
        step.n0      = n0;
        step.slot    = 0;
        step.off_pin = (uint32_t) rec_hdr_b;
        std::memcpy(hrec.data(), &step, sizeof(step));
        auto * pin = reinterpret_cast<int32_t *>(hrec.data() + rec_hdr_b);
        for (int32_t t = 0; t < tc; ++t) {
            pin[t * 4 + 0] = n0 + t;
        }
        ops->copy(L, d_rec, hrec.data(), rec_bytes);
        ops->sync(L);
    };

    q4a_attn base{};
    base.seq.step       = reinterpret_cast<const q4_step *>(d_rec);
    base.seq.rec        = d_rec;
    base.kv.pages       = d_pages;
    base.kv.page_tab    = d_ptab;
    base.kv.cell_pos    = d_cpos;
    base.kv.n_ctx       = N_KV;
    base.kv.page_cells  = PAGE_CELLS;
    base.kv.max_pages   = MAX_PAGES;
    base.kv.page_bytes  = page_bytes;
    base.kv.k_off       = 0;
    base.kv.v_off       = k_bytes;
    base.kv.nkv         = NKV;
    base.kv.hd          = HD;
    base.kv.kv_type     = KT;
    base.nh             = NH;
    base.scale          = 1.0f / 16.0f;
    base.kp             = 0;
    base.ns_max         = q4a_attn_ns(N_KV);
    base.part           = d_part;

    std::vector<float> yw(h_q.size()), y1(h_q.size());
    const int32_t      slot_cases[] = {64, 128};
    for (int32_t fslots : slot_cases) {
        upload_step(N0, T);
        q4a_attn aw    = base;
        aw.seq.T_cap   = T;
        aw.fast_slots  = fslots;
        aw.q           = d_q;
        aw.gate        = d_g;
        aw.out         = d_out_w;
        q4g_attn_fast(st, aw);
        ops->copy(L, yw.data(), d_out_w, yw.size() * sizeof(float));
        ops->sync(L);

        for (int32_t t = 0; t < T; ++t) {
            upload_step(N0 + t, 1);
            q4a_attn a1   = base;
            a1.seq.T_cap  = 1;
            a1.fast_slots = fslots;
            a1.q          = d_q + (int64_t) t * NH * HD;
            a1.gate       = d_g + (int64_t) t * NH * HD;
            a1.out        = d_out_1 + (int64_t) t * NH * HD;
            q4g_attn_fast(st, a1);
        }
        ops->copy(L, y1.data(), d_out_1, y1.size() * sizeof(float));
        ops->sync(L);
        CHECK(std::memcmp(yw.data(), y1.data(), yw.size() * sizeof(float)) == 0,
              "q4g_attn_fast long KV (N_KV=%d, fast_slots=%d): T=%d window differs from T=1", N_KV, fslots, T);
    }

    // Also verify canonical q4g_attn on the same 2,600-position Q8_0 KV range.
    {
        upload_step(N0, T);
        q4a_attn aw  = base;
        aw.seq.T_cap = T;
        aw.q         = d_q;
        aw.gate      = d_g;
        aw.out       = d_out_w;
        q4g_attn(st, aw);
        ops->copy(L, yw.data(), d_out_w, yw.size() * sizeof(float));
        ops->sync(L);

        for (int32_t t = 0; t < T; ++t) {
            upload_step(N0 + t, 1);
            q4a_attn a1  = base;
            a1.seq.T_cap = 1;
            a1.q         = d_q + (int64_t) t * NH * HD;
            a1.gate      = d_g + (int64_t) t * NH * HD;
            a1.out       = d_out_1 + (int64_t) t * NH * HD;
            q4g_attn(st, a1);
        }
        ops->copy(L, y1.data(), d_out_1, y1.size() * sizeof(float));
        ops->sync(L);
        CHECK(std::memcmp(yw.data(), y1.data(), yw.size() * sizeof(float)) == 0,
              "q4g_attn long KV (N_KV=%d): T=%d window differs from T=1", N_KV, T);
    }

    ops->release(0, d_pages, q4_mem::device);
    ops->release(0, d_ptab, q4_mem::device);
    ops->release(0, d_cpos, q4_mem::device);
    ops->release(0, d_q, q4_mem::device);
    ops->release(0, d_g, q4_mem::device);
    ops->release(0, d_out_w, q4_mem::device);
    ops->release(0, d_out_1, q4_mem::device);
    ops->release(0, d_part, q4_mem::device);
    ops->release(0, d_rec, q4_mem::device);
    std::printf("  long_kv_window_parity: N_KV=%d Q8_0 T=1 == T=%d bit-for-bit (attn_fast slots 64/128 + attn)\n",
                N_KV, T);
#endif
}

// Verify MAYA_Q4_GPU_KERNELS2 policy (auto = on for FITQ and GGUF; off disables; --repeatable disables),
// prove GGUF models launch kernels2 kernels in auto mode (and zero with off / --repeatable) while keeping
// IMMA and 8-bit layers at zero, and verify dec_bf16_v2 + hc_up_mix_bf16_v2 against canonical kernels with
// 0-bit parity across T=1 vs T=4 and n_cu=36 vs 170.
void test_kernels2_gguf_zero_and_parity(const std::string & gguf_name) {
#if !defined(Q4_GPU_SYCL) && !defined(Q4_TEST_METAL)
    CHECK(q4_gpu_kernels2_active(q4_gpu_scale_mode::auto_mode, /*is_fitq=*/false, /*repeatable=*/false),
          "kernels2 auto must be on for GGUF");
    CHECK(q4_gpu_kernels2_active(q4_gpu_scale_mode::auto_mode, /*is_fitq=*/true, /*repeatable=*/false),
          "kernels2 auto must be on for FITQ");
    CHECK(!q4_gpu_kernels2_active(q4_gpu_scale_mode::off, /*is_fitq=*/false, /*repeatable=*/false),
          "kernels2 off must disable GGUF");
    CHECK(!q4_gpu_kernels2_active(q4_gpu_scale_mode::off, /*is_fitq=*/true, /*repeatable=*/false),
          "kernels2 off must disable FITQ");
    CHECK(q4_gpu_kernels2_active(q4_gpu_scale_mode::on, /*is_fitq=*/false, /*repeatable=*/false),
          "kernels2 on must enable GGUF");
    CHECK(!q4_gpu_kernels2_active(q4_gpu_scale_mode::auto_mode, /*is_fitq=*/false, /*repeatable=*/true),
          "kernels2 auto must stay off under --repeatable for GGUF");
    CHECK(!q4_gpu_kernels2_active(q4_gpu_scale_mode::on, /*is_fitq=*/true, /*repeatable=*/true),
          "kernels2 must stay off under --repeatable");
    CHECK(!q4_gpu_dense8_active(q4_gpu_scale_mode::auto_mode, /*is_fitq=*/false, /*repeatable=*/false),
          "8-bit layers auto must be off for GGUF");
    CHECK(!q4_gpu_dense8_active(q4_gpu_scale_mode::on, /*is_fitq=*/true, /*repeatable=*/true),
          "8-bit layers must stay off under --repeatable");

    // 1. Run a real GGUF model in auto mode (fast path ON): verify its plan holds no 8-bit tensor, run a prompt > 8
    //    tokens + decode step, assert kernels2 runs in auto (matching on) while IMMA / 8-bit stay at zero, and verify
    //    KERNELS2=off and --repeatable launch zero kernels2 kernels.
    if (!gguf_name.empty()) {
        std::string path = "bench/qwen4moe/" + gguf_name + ".gguf";
        {
            std::ifstream f0(path, std::ios::binary);
            if (!f0.good()) {
                path = "bench/qwen4moe/layouts/" + gguf_name + ".gguf";
            }
        }
        std::ifstream fg(path, std::ios::binary);
        if (!fg.good()) {
            ++g_skip;
            std::printf("  kernels2 gguf zero-launch: skipped: bench/qwen4moe/%s.gguf not found "
                        "(tools/qwen4/make_tiny_gguf.py --out bench/qwen4moe --variant all)\n",
                        gguf_name.c_str());
        } else {
            auto set_env = [](const char * k, const char * v) {
#    if defined(_WIN32)
                _putenv_s(k, v != nullptr ? v : "");
#    else
                if (v != nullptr) {
                    setenv(k, v, 1);
                } else {
                    unsetenv(k);
                }
#    endif
            };
            auto saved = [](const char * k) {
                const char * v = std::getenv(k);
                return std::make_pair(v != nullptr, v != nullptr ? std::string(v) : std::string());
            };
            const auto fast0 = saved("MAYA_Q4_GPU_FAST");
            const auto k2_0  = saved("MAYA_Q4_GPU_KERNELS2");
            const auto d8_0  = saved("MAYA_Q4_GPU_DENSE8");
            set_env("MAYA_Q4_GPU_FAST", std::to_string(q4_fast_default & ~q4fast_experts).c_str());
            set_env("MAYA_Q4_GPU_DENSE8", nullptr);
            auto m = q4::model::load(path);

            // Assert directly that a GGUF weight plan in auto mode marks zero tensors as 8-bit (T_I8G128).
            {
                q4w_options wo{};
                wo.dense8     = q4_gpu_dense8_active(q4_gpu_dense8_env(), m->file().is_fitq(), false);
                q4w_plan plan = q4w_make_plan(*m, wo);
                size_t   n_d8 = 0;
                for (const q4w_tensor & wt : plan.tensors) {
                    if (wt.dense8) {
                        ++n_d8;
                    }
                }
                CHECK(n_d8 == 0u, "GGUF plan in auto mode must hold zero 8-bit tensors (got %zu)", n_d8);
            }

            auto run = [&](const char * k2, bool repeatable = false) -> uint64_t {
                set_env("MAYA_Q4_GPU_KERNELS2", k2);
                q4::gpu_backend_options go;
                go.devices    = {0};
                go.n_ctx      = 128;
                go.n_seq_max  = 2;
                go.n_ubatch   = 32;
                go.kv_type    = "f32";
                go.repeatable = repeatable;
                go.mtp        = false;
                const uint64_t k2_before = q4g_kernels2_launch_count();
                auto           g         = q4::make_gpu_backend(*m, go);
                const int32_t  seq       = g->seq_new();
                (void) append(*g, seq, {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12}, q4::logits_mode::last);
                (void) append(*g, seq, {5}, q4::logits_mode::last);
                return q4g_kernels2_launch_count() - k2_before;
            };
            const uint64_t d8_before        = q4g_dense8_launch_count();
            const uint64_t fitq_imma_before = q4g_fitq_imma_launch_count();
            const uint64_t i8_imma_before   = q4g_i8g128_imma_launch_count();
            const uint64_t k2_auto          = run(nullptr);
            CHECK(k2_auto > 0u, "GGUF model in auto mode must launch kernels2 kernels (got %llu)",
                  (unsigned long long) k2_auto);
            CHECK(q4g_fitq_imma_launch_count() == fitq_imma_before,
                  "GGUF model in auto mode must launch zero FITQ IMMA kernels");
            CHECK(q4g_i8g128_imma_launch_count() == i8_imma_before,
                  "GGUF model in auto mode must launch zero T_I8G128 IMMA kernels");
            CHECK(q4g_dense8_launch_count() == d8_before,
                  "GGUF model in auto mode must launch zero 8-bit decode/prompt kernels (got %llu)",
                  (unsigned long long) (q4g_dense8_launch_count() - d8_before));
            const uint64_t k2_off = run("off");
            CHECK(k2_off == 0u, "GGUF model with MAYA_Q4_GPU_KERNELS2=off must launch zero kernels2 kernels (got %llu)",
                  (unsigned long long) k2_off);
            const uint64_t k2_rep = run(nullptr, true);
            CHECK(k2_rep == 0u, "GGUF model under --repeatable must launch zero kernels2 kernels (got %llu)",
                  (unsigned long long) k2_rep);
            const uint64_t k2_on = run("on");
            CHECK(k2_on == k2_auto,
                  "GGUF model with MAYA_Q4_GPU_KERNELS2=on must match auto kernels2 launches (on=%llu, auto=%llu)",
                  (unsigned long long) k2_on, (unsigned long long) k2_auto);
            CHECK(q4g_dense8_launch_count() == d8_before, "MAYA_Q4_GPU_KERNELS2=on must not make an 8-bit layer");
            set_env("MAYA_Q4_GPU_FAST", fast0.first ? fast0.second.c_str() : nullptr);
            set_env("MAYA_Q4_GPU_KERNELS2", k2_0.first ? k2_0.second.c_str() : nullptr);
            set_env("MAYA_Q4_GPU_DENSE8", d8_0.first ? d8_0.second.c_str() : nullptr);
            std::printf("  kernels2 gguf auto/off: ok (%s: plan 8-bit 0; prompt 12 + decode 1; auto: k2 %llu, IMMA 0, "
                        "8-bit 0; off: k2 0; rep: k2 0; on: k2 %llu)\n",
                        gguf_name.c_str(), (unsigned long long) k2_auto, (unsigned long long) k2_on);
        }
    }

    // 2. Direct parity & invariance checks for dec_bf16_v2 and hc_up_mix_bf16_v2.
    q4::gpu_backend_options opt{};
    opt.devices = {0};
    auto ops    = q4::make_gpu_dev_ops(opt);
    auto * fb   = dynamic_cast<q4_dev_fb *>(ops.get());
    CHECK(fb != nullptr, "kernels2 parity: q4_dev_fb missing");
    if (fb == nullptr) {
        return;
    }
    const q4_launch L{0, q4_queue_compute};
    uint64_t        rng  = 0x243f6a8885a308d3ull;
    auto            next = [&]() -> float {
        rng ^= rng >> 12;
        rng ^= rng << 25;
        rng ^= rng >> 27;
        const uint32_t u = (uint32_t) ((rng * 0x2545f4914f6cdd1dull) >> 40);
        return ((float) u / (float) (1u << 23)) - 1.0f;
    };
    auto to_bf16 = [](float f) -> uint16_t {
        uint32_t u = 0;
        std::memcpy(&u, &f, 4);
        return (uint16_t) (u >> 16);
    };

    struct mm_case {
        int n_out, n_in;
    };
    const mm_case mm_cases[] = {{64, 512}, {256, 2048}, {64, 8192}};
    for (const mm_case & mc : mm_cases) {
        const int             T = 4;
        std::vector<uint16_t> hw((size_t) mc.n_out * (size_t) mc.n_in);
        std::vector<float>    hx((size_t) T * (size_t) mc.n_in);
        for (uint16_t & v : hw) {
            v = to_bf16(next() * 0.5f);
        }
        for (float & v : hx) {
            v = next();
        }
        auto * dw  = static_cast<uint8_t *>(ops->alloc(0, hw.size() * 2, q4_mem::device));
        auto * dx  = static_cast<float *>(ops->alloc(0, hx.size() * 4, q4_mem::device));
        auto * dy0 = static_cast<float *>(ops->alloc(0, (size_t) T * (size_t) mc.n_out * 4, q4_mem::device));
        auto * dy1 = static_cast<float *>(ops->alloc(0, (size_t) T * (size_t) mc.n_out * 4, q4_mem::device));
        auto * dy2 = static_cast<float *>(ops->alloc(0, (size_t) T * (size_t) mc.n_out * 4, q4_mem::device));
        ops->copy(L, dw, hw.data(), hw.size() * 2);
        ops->copy(L, dx, hx.data(), hx.size() * 4);

        q4a_mm a{};
        a.w.data      = dw;
        a.w.type      = q4::T_BF16;
        a.w.n_out     = mc.n_out;
        a.w.n_in      = mc.n_in;
        a.w.row_bytes = (uint64_t) mc.n_in * 2u;
        a.x           = dx;
        a.ldx         = mc.n_in;
        a.y           = dy0;
        a.ldy         = mc.n_out;
        a.T           = T;
        a.epi         = q4_epi_scale_silu_lo;
        a.alpha       = 0.25f;
        a.n_lo        = mc.n_out;

        fb->set_fast(false);
        fb->set_kernels2(false);
        ops->mm(L, a);
        std::vector<float> ref((size_t) T * (size_t) mc.n_out);
        ops->copy(L, ref.data(), dy0, ref.size() * 4);
        ops->sync(L);

        auto * gops = dynamic_cast<q4g_ops_base *>(ops.get());
        CHECK(gops != nullptr, "kernels2 parity: q4g_ops_base missing");
        if (gops != nullptr) {
            const q4g_stream_t st = static_cast<q4g_stream_t>(gops->stream(L));
            q4a_mm a36 = a;
            a36.y      = dy1;
#if defined(Q4_GPU_EMU) && Q4_EMU_WARP < 32
            CHECK(!q4g_dec_bf16_v2_supported(a36), "dec_bf16_v2 (%dx%d): must be refused below 32 lanes", mc.n_out,
                  mc.n_in);
            bool refused = false;
            try {
                q4g_dec_bf16_v2(st, a36, 36);
            } catch (const q4::error &) {
                refused = true;
            }
            CHECK(refused, "dec_bf16_v2 (%dx%d): direct launcher must refuse below 32 lanes", mc.n_out, mc.n_in);
            fb->set_fast(true);
            fb->set_kernels2(true);
            ops->mm(L, a36);
            std::vector<float> y_gen(ref.size());
            ops->copy(L, y_gen.data(), dy1, ref.size() * 4);
            ops->sync(L);
            double max_rel = 0.0;
            for (size_t i = 0; i < ref.size(); ++i) {
                const double d = std::fabs((double) y_gen[i] - (double) ref[i]);
                max_rel        = std::max(max_rel, d / std::max(1.0, std::fabs((double) ref[i])));
            }
            CHECK(max_rel <= 1e-5, "dec_bf16_v2 (%dx%d) general fallback: max_rel %.3e > 1e-5", mc.n_out, mc.n_in,
                  max_rel);
#else
            q4g_dec_bf16_v2(st, a36, 36);
            q4a_mm a170 = a;
            a170.y      = dy2;
            q4g_dec_bf16_v2(st, a170, 170);
            std::vector<float> y36(ref.size()), y170(ref.size());
            ops->copy(L, y36.data(), dy1, ref.size() * 4);
            ops->copy(L, y170.data(), dy2, ref.size() * 4);
            ops->sync(L);
            CHECK(std::memcmp(y36.data(), y170.data(), ref.size() * 4) == 0,
                  "dec_bf16_v2 (%dx%d): n_cu=36 vs 170 must be bit-identical", mc.n_out, mc.n_in);
            double max_rel = 0.0;
            for (size_t i = 0; i < ref.size(); ++i) {
                const double d = std::fabs((double) y36[i] - (double) ref[i]);
                max_rel        = std::max(max_rel, d / std::max(1.0, std::fabs((double) ref[i])));
            }
            CHECK(max_rel <= 1e-5, "dec_bf16_v2 (%dx%d): max_rel %.3e > 1e-5", mc.n_out, mc.n_in, max_rel);
            q4a_mm a1 = a;
            a1.y      = dy2;
            a1.T      = 1;
            q4g_dec_bf16_v2(st, a1, 36);
            std::vector<float> y1((size_t) mc.n_out);
            ops->copy(L, y1.data(), dy2, y1.size() * 4);
            ops->sync(L);
            CHECK(std::memcmp(y1.data(), y36.data(), y1.size() * 4) == 0,
                  "dec_bf16_v2 (%dx%d): T=1 vs T=4 tok0 must be bit-identical", mc.n_out, mc.n_in);
#endif
        }
        ops->release(0, dw, q4_mem::device);
        ops->release(0, dx, q4_mem::device);
        ops->release(0, dy0, q4_mem::device);
        ops->release(0, dy1, q4_mem::device);
        ops->release(0, dy2, q4_mem::device);
    }

    {
        const int             E = 128, R = 256, HC = 4, T = 4;
        std::vector<uint16_t> hw((size_t) HC * (size_t) E * (size_t) R);
        std::vector<float>    hlo((size_t) T * (size_t) R);
        std::vector<float>    hxn((size_t) T * (size_t) HC * (size_t) E);
        for (uint16_t & v : hw) {
            v = to_bf16(next() * 0.25f);
        }
        for (float & v : hlo) {
            v = next();
        }
        for (float & v : hxn) {
            v = next();
        }
        auto * dw  = static_cast<uint8_t *>(ops->alloc(0, hw.size() * 2, q4_mem::device));
        auto * dlo = static_cast<float *>(ops->alloc(0, hlo.size() * 4, q4_mem::device));
        auto * dxn = static_cast<float *>(ops->alloc(0, hxn.size() * 4, q4_mem::device));
        auto * dm0 = static_cast<float *>(ops->alloc(0, (size_t) T * (size_t) E * 4, q4_mem::device));
        auto * dm1 = static_cast<float *>(ops->alloc(0, (size_t) T * (size_t) E * 4, q4_mem::device));
        auto * dm2 = static_cast<float *>(ops->alloc(0, (size_t) T * (size_t) E * 4, q4_mem::device));
        ops->copy(L, dw, hw.data(), hw.size() * 2);
        ops->copy(L, dlo, hlo.data(), hlo.size() * 4);
        ops->copy(L, dxn, hxn.data(), hxn.size() * 4);

        q4a_hc h{};
        h.mix.w_up.data      = dw;
        h.mix.w_up.type      = q4::T_BF16;
        h.mix.w_up.n_out     = HC * E;
        h.mix.w_up.n_in      = R;
        h.mix.w_up.row_bytes = (uint64_t) R * 2u;
        h.mix.w_up.scale     = 1.0f;
        h.mix.xn             = dxn;
        h.mix.ldx            = HC * E;
        h.mix.lo             = dlo;
        h.mix.ldl            = R;
        h.mix.mixed          = dm0;
        h.mix.ldm            = E;
        h.mix.T              = T;
        h.mix.hc             = HC;
        h.mix.n_embd         = E;

        fb->set_fast(false);
        fb->set_kernels2(false);
        ops->hc_up_mix(L, h);
        std::vector<float> ref((size_t) T * (size_t) E);
        ops->copy(L, ref.data(), dm0, ref.size() * 4);
        ops->sync(L);

        auto * gops = dynamic_cast<q4g_ops_base *>(ops.get());
        if (gops != nullptr) {
            const q4g_stream_t st = static_cast<q4g_stream_t>(gops->stream(L));
            q4a_hc_mix m36 = h.mix;
            m36.mixed      = dm1;
#if defined(Q4_GPU_EMU) && Q4_EMU_WARP < 32
            CHECK(!q4g_hc_up_mix_bf16_v2_supported(m36), "hc_up_mix_bf16_v2: must be refused below 32 lanes");
            bool refused = false;
            try {
                q4g_hc_up_mix_bf16_v2(st, m36, 36);
            } catch (const q4::error &) {
                refused = true;
            }
            CHECK(refused, "hc_up_mix_bf16_v2: direct launcher must refuse below 32 lanes");
            q4a_hc h_gen     = h;
            h_gen.mix.mixed  = dm1;
            fb->set_fast(true);
            fb->set_kernels2(true);
            ops->hc_up_mix(L, h_gen);
            std::vector<float> y_gen(ref.size());
            ops->copy(L, y_gen.data(), dm1, ref.size() * 4);
            ops->sync(L);
            double max_rel = 0.0;
            for (size_t i = 0; i < ref.size(); ++i) {
                const double d = std::fabs((double) y_gen[i] - (double) ref[i]);
                max_rel        = std::max(max_rel, d / std::max(1.0, std::fabs((double) ref[i])));
            }
            CHECK(max_rel <= 1e-5, "hc_up_mix_bf16_v2 general fallback: max_rel %.3e > 1e-5", max_rel);
#else
            q4g_hc_up_mix_bf16_v2(st, m36, 36);
            q4a_hc_mix m170 = h.mix;
            m170.mixed      = dm2;
            q4g_hc_up_mix_bf16_v2(st, m170, 170);
            std::vector<float> y36(ref.size()), y170(ref.size());
            ops->copy(L, y36.data(), dm1, ref.size() * 4);
            ops->copy(L, y170.data(), dm2, ref.size() * 4);
            ops->sync(L);
            CHECK(std::memcmp(y36.data(), y170.data(), ref.size() * 4) == 0,
                  "hc_up_mix_bf16_v2: n_cu=36 vs 170 must be bit-identical");
            double max_rel = 0.0;
            for (size_t i = 0; i < ref.size(); ++i) {
                const double d = std::fabs((double) y36[i] - (double) ref[i]);
                max_rel        = std::max(max_rel, d / std::max(1.0, std::fabs((double) ref[i])));
            }
            CHECK(max_rel <= 1e-5, "hc_up_mix_bf16_v2: max_rel %.3e > 1e-5", max_rel);
            q4a_hc_mix m1 = h.mix;
            m1.mixed      = dm2;
            m1.T          = 1;
            q4g_hc_up_mix_bf16_v2(st, m1, 36);
            std::vector<float> y1((size_t) E);
            ops->copy(L, y1.data(), dm2, y1.size() * 4);
            ops->sync(L);
            CHECK(std::memcmp(y1.data(), y36.data(), y1.size() * 4) == 0,
                  "hc_up_mix_bf16_v2: T=1 vs T=4 tok0 must be bit-identical");
#endif
        }
        ops->release(0, dw, q4_mem::device);
        ops->release(0, dlo, q4_mem::device);
        ops->release(0, dxn, q4_mem::device);
        ops->release(0, dm0, q4_mem::device);
        ops->release(0, dm1, q4_mem::device);
        ops->release(0, dm2, q4_mem::device);
    }

    // DENSE8 (T_I8G128): default AUTO when MAYA_Q4_GPU_DENSE8 is unset (ON for FITQ, OFF for GGUF, NEVER under
    // --repeatable), plus bit-exact n_cu=36 vs 170 and T=1 vs T=4 parity for dec_i8g128, dec_i8g128_f32x,
    // dec_mixed_v2_multi, and hc_up_mix_i8g128.
    if (std::getenv("MAYA_Q4_GPU_DENSE8") == nullptr) {
        CHECK(q4_gpu_dense8_env() == q4_gpu_scale_mode::auto_mode,
              "DENSE8: MAYA_Q4_GPU_DENSE8 must default to auto");
    }
    CHECK(q4_gpu_dense8_active(q4_gpu_scale_mode::auto_mode, /*is_fitq=*/true, /*repeatable=*/false),
          "DENSE8: auto must be active for FITQ models");
    CHECK(!q4_gpu_dense8_active(q4_gpu_scale_mode::auto_mode, /*is_fitq=*/false, /*repeatable=*/false),
          "DENSE8: auto must be inactive for GGUF models");
    CHECK(!q4_gpu_dense8_active(q4_gpu_scale_mode::auto_mode, /*is_fitq=*/true, /*repeatable=*/true) &&
              !q4_gpu_dense8_active(q4_gpu_scale_mode::on, /*is_fitq=*/true, /*repeatable=*/true) &&
              !q4_gpu_dense8_active(q4_gpu_scale_mode::on, /*is_fitq=*/false, /*repeatable=*/true) &&
              !q4_gpu_dense8_active(q4_gpu_scale_mode::off, /*is_fitq=*/true, /*repeatable=*/false),
          "DENSE8: must never be active under --repeatable or when off");
    auto quant_bf16_to_i8g128 = [](const std::vector<uint16_t> & hw, int64_t n_out, int64_t n_in) {
        const uint64_t       rb = q4_i8g128_row_bytes(n_in);
        std::vector<uint8_t> out((size_t) n_out * (size_t) rb, 0u);
        const int64_t        ng = n_in / 128;
        for (int64_t r = 0; r < n_out; ++r) {
            uint8_t *      dst = out.data() + (size_t) r * (size_t) rb;
            int8_t *       qs  = reinterpret_cast<int8_t *>(dst);
            float *        sc  = reinterpret_cast<float *>(dst + n_in);
            const uint16_t * sr = hw.data() + (size_t) r * (size_t) n_in;
            for (int64_t g = 0; g < ng; ++g) {
                float amax = 0.0f;
                float fv[128];
                for (int i = 0; i < 128; ++i) {
                    const uint32_t u = (uint32_t) sr[g * 128 + i] << 16;
                    std::memcpy(&fv[i], &u, 4);
                    const float a = std::fabs(fv[i]);
                    if (a > amax) {
                        amax = a;
                    }
                }
                const float s   = amax > 0.0f ? amax / 127.0f : 0.0f;
                const float inv = amax > 0.0f ? 127.0f / amax : 0.0f;
                sc[g]           = s;
                for (int i = 0; i < 128; ++i) {
                    int q = (int) std::nearbyintf(fv[i] * inv);
                    if (q < -127) {
                        q = -127;
                    } else if (q > 127) {
                        q = 127;
                    }
                    qs[g * 128 + i] = (int8_t) q;
                }
            }
        }
        return out;
    };
    auto * gops = dynamic_cast<q4g_ops_base *>(ops.get());
    if (gops != nullptr) {
        const q4g_stream_t st = static_cast<q4g_stream_t>(gops->stream(L));
        const int          N_OUT = 128, N_IN = 256, T = 4;
        std::vector<uint16_t> hw((size_t) N_OUT * (size_t) N_IN);
        std::vector<float>    hx((size_t) T * (size_t) N_IN);
        for (uint16_t & v : hw) {
            v = to_bf16(next() * 0.25f);
        }
        for (float & v : hx) {
            v = next();
        }
        const std::vector<uint8_t> hq = quant_bf16_to_i8g128(hw, N_OUT, N_IN);
        const uint64_t             rb = q4_i8g128_row_bytes(N_IN);
        auto * dwb = static_cast<uint8_t *>(ops->alloc(0, hw.size() * 2, q4_mem::device));
        auto * dwq = static_cast<uint8_t *>(ops->alloc(0, hq.size(), q4_mem::device));
        auto * dx  = static_cast<float *>(ops->alloc(0, hx.size() * 4, q4_mem::device));
        auto * dxq = static_cast<uint8_t *>(ops->alloc(0, (size_t) T * (size_t) rb, q4_mem::device));
        auto * dy0 = static_cast<float *>(ops->alloc(0, (size_t) T * (size_t) N_OUT * 4, q4_mem::device));
        auto * dy1 = static_cast<float *>(ops->alloc(0, (size_t) T * (size_t) N_OUT * 4, q4_mem::device));
        auto * dy2 = static_cast<float *>(ops->alloc(0, (size_t) T * (size_t) N_OUT * 4, q4_mem::device));
        ops->copy(L, dwb, hw.data(), hw.size() * 2);
        ops->copy(L, dwq, hq.data(), hq.size());
        ops->copy(L, dx, hx.data(), hx.size() * 4);

        q4a_mm aref{};
        aref.w.data      = dwb;
        aref.w.type      = q4::T_BF16;
        aref.w.n_out     = N_OUT;
        aref.w.n_in      = N_IN;
        aref.w.row_bytes = (uint64_t) N_IN * 2u;
        aref.x           = dx;
        aref.ldx         = N_IN;
        aref.y           = dy0;
        aref.ldy         = N_OUT;
        aref.T           = T;
        fb->set_fast(false);
        fb->set_kernels2(false);
        ops->mm(L, aref);
        std::vector<float> ref((size_t) T * (size_t) N_OUT);
        ops->copy(L, ref.data(), dy0, ref.size() * 4);

        q4a_mm aq      = aref;
        aq.w.data      = dwq;
        aq.w.type      = q4::T_I8G128;
        aq.w.row_bytes = rb;
#if defined(Q4_GPU_EMU) && Q4_EMU_WARP < 32
        CHECK(!q4g_dec_i8g128_supported(aq), "dec_i8g128: must be refused below 32 lanes");
        auto check_refuses = [&](const char * name, auto && fn) {
            bool refused = false;
            try {
                fn();
            } catch (const q4::error &) {
                refused = true;
            }
            CHECK(refused, "%s: direct launcher must refuse below 32 lanes", name);
        };
        aq.y = dy1;
        check_refuses("quant_i8g128", [&]() { q4g_quant_i8g128(st, dx, N_IN, T, N_IN, dxq); });
        check_refuses("dec_i8g128", [&]() { q4g_dec_i8g128(st, aq, dxq, 36); });
        check_refuses("dec_i8g128_f32x", [&]() { q4g_dec_i8g128_f32x(st, aq, 36); });
        q4a_mm mix_ops[2] = {aref, aq};
        mix_ops[0].y      = dy1;
        mix_ops[1].y      = dy2;
        CHECK(!q4g_dec_mixed_v2_multi_supported(mix_ops, 2), "dec_mixed_v2_multi: must be refused below 32 lanes");
        check_refuses("dec_mixed_v2_multi", [&]() { q4g_dec_mixed_v2_multi(st, mix_ops, 2, 36); });
        fb->set_fast(true);
        fb->set_kernels2(true);
        ops->mm(L, aq);
        std::vector<float> y_gen(ref.size());
        ops->copy(L, y_gen.data(), dy1, ref.size() * 4);
        ops->sync(L);
        double max_rel = 0.0, sum_sq = 0.0, ref_sq = 0.0;
        for (size_t i = 0; i < ref.size(); ++i) {
            const double d = std::fabs((double) y_gen[i] - (double) ref[i]);
            max_rel        = std::max(max_rel, d / std::max(1.0, std::fabs((double) ref[i])));
            sum_sq += d * d;
            ref_sq += (double) ref[i] * (double) ref[i];
        }
        const double rms_rel = std::sqrt(sum_sq / std::max(1.0, ref_sq));
        CHECK(rms_rel <= 1e-2 && max_rel <= 4e-2, "dec_i8g128 general fallback: rms_rel %.3e max_rel %.3e", rms_rel,
              max_rel);
#else
        q4g_quant_i8g128(st, dx, N_IN, T, N_IN, dxq);
        aq.y = dy1;
        q4g_dec_i8g128(st, aq, dxq, 36);
        aq.y = dy2;
        q4g_dec_i8g128(st, aq, dxq, 170);
        std::vector<float> y36(ref.size()), y170(ref.size());
        ops->copy(L, y36.data(), dy1, ref.size() * 4);
        ops->copy(L, y170.data(), dy2, ref.size() * 4);
        ops->sync(L);
        CHECK(std::memcmp(y36.data(), y170.data(), ref.size() * 4) == 0,
              "dec_i8g128: n_cu=36 vs 170 must be bit-identical");
        double max_rel = 0.0, sum_sq = 0.0, ref_sq = 0.0;
        for (size_t i = 0; i < ref.size(); ++i) {
            const double d = std::fabs((double) y36[i] - (double) ref[i]);
            max_rel        = std::max(max_rel, d / std::max(1.0, std::fabs((double) ref[i])));
            sum_sq += d * d;
            ref_sq += (double) ref[i] * (double) ref[i];
        }
        const double rms_rel = std::sqrt(sum_sq / std::max(1.0, ref_sq));
        CHECK(rms_rel <= 1e-2 && max_rel <= 4e-2, "dec_i8g128: rms_rel %.3e max_rel %.3e", rms_rel, max_rel);
        q4a_mm aq1 = aq;
        aq1.T      = 1;
        aq1.y      = dy2;
        q4g_dec_i8g128(st, aq1, dxq, 36);
        std::vector<float> y1((size_t) N_OUT);
        ops->copy(L, y1.data(), dy2, y1.size() * 4);
        ops->sync(L);
        CHECK(std::memcmp(y1.data(), y36.data(), y1.size() * 4) == 0,
              "dec_i8g128: T=1 vs T=4 tok0 must be bit-identical");

        // Fused in-LDS quant + dec_i8g128 (single and multi): 0-bit identical to quant_i8g128 + dec_i8g128.
        CHECK(q4g_dec_i8g128_fused_supported(aq, 65536u), "dec_i8g128_fused: must be supported for T=4");
        aq.y = dy1;
        q4g_dec_i8g128_fused(st, aq, 36);
        aq.y = dy2;
        q4g_dec_i8g128_fused(st, aq, 170);
        std::vector<float> qf36(ref.size()), qf170(ref.size());
        ops->copy(L, qf36.data(), dy1, ref.size() * 4);
        ops->copy(L, qf170.data(), dy2, ref.size() * 4);
        ops->sync(L);
        CHECK(std::memcmp(qf36.data(), y36.data(), ref.size() * 4) == 0 &&
                  std::memcmp(qf170.data(), y36.data(), ref.size() * 4) == 0,
              "dec_i8g128_fused: must be 0-bit identical to quant_i8g128 + dec_i8g128 across n_cu");
        aq1.y = dy2;
        q4g_dec_i8g128_fused(st, aq1, 36);
        std::vector<float> qf1((size_t) N_OUT);
        ops->copy(L, qf1.data(), dy2, qf1.size() * 4);
        ops->sync(L);
        CHECK(std::memcmp(qf1.data(), y36.data(), qf1.size() * 4) == 0,
              "dec_i8g128_fused: T=1 vs T=4 tok0 must be 0-bit identical");
        q4a_mm i8m_ops[2] = {aq, aq};
        i8m_ops[0].y      = dy1;
        i8m_ops[1].y      = dy2;
        q4g_dec_i8g128_multi_fused(st, i8m_ops, 2, 36);
        std::vector<float> im0(ref.size()), im1(ref.size());
        ops->copy(L, im0.data(), dy1, ref.size() * 4);
        ops->copy(L, im1.data(), dy2, ref.size() * 4);
        ops->sync(L);
        CHECK(std::memcmp(im0.data(), y36.data(), ref.size() * 4) == 0 &&
                  std::memcmp(im1.data(), y36.data(), ref.size() * 4) == 0,
              "dec_i8g128_multi_fused: must be 0-bit identical to quant_i8g128 + dec_i8g128");

        // Direct-FP32-x G32 decode path (q4g_dec_i8g128_f32x) & mixed BF16/T_I8G128 multi path:
        // bit-identical n_cu=36 vs 170 and T=1 vs T=4, and accurate vs BF16 reference.
        aq.y = dy1;
        q4g_dec_i8g128_f32x(st, aq, 36);
        aq.y = dy2;
        q4g_dec_i8g128_f32x(st, aq, 170);
        std::vector<float> f36(ref.size()), f170(ref.size());
        ops->copy(L, f36.data(), dy1, ref.size() * 4);
        ops->copy(L, f170.data(), dy2, ref.size() * 4);
        ops->sync(L);
        CHECK(std::memcmp(f36.data(), f170.data(), ref.size() * 4) == 0,
              "dec_i8g128_f32x: n_cu=36 vs 170 must be bit-identical");
        double f_max_rel = 0.0, f_sum_sq = 0.0;
        for (size_t i = 0; i < ref.size(); ++i) {
            const double d = std::fabs((double) f36[i] - (double) ref[i]);
            f_max_rel      = std::max(f_max_rel, d / std::max(1.0, std::fabs((double) ref[i])));
            f_sum_sq += d * d;
        }
        const double f_rms_rel = std::sqrt(f_sum_sq / std::max(1.0, ref_sq));
        CHECK(f_rms_rel <= 1e-2 && f_max_rel <= 4e-2, "dec_i8g128_f32x: rms_rel %.3e max_rel %.3e", f_rms_rel,
              f_max_rel);
        q4a_mm af1 = aq;
        af1.T      = 1;
        af1.y      = dy2;
        q4g_dec_i8g128_f32x(st, af1, 36);
        std::vector<float> fy1((size_t) N_OUT);
        ops->copy(L, fy1.data(), dy2, fy1.size() * 4);
        ops->sync(L);
        CHECK(std::memcmp(fy1.data(), f36.data(), fy1.size() * 4) == 0,
              "dec_i8g128_f32x: T=1 vs T=4 tok0 must be bit-identical");

        q4a_mm mix_ops[2] = {aref, aq};
        mix_ops[0].y      = dy1;
        mix_ops[1].y      = dy2;
        q4g_dec_mixed_v2_multi(st, mix_ops, 2, 36);
        std::vector<float> m0_36(ref.size()), m1_36(ref.size());
        ops->copy(L, m0_36.data(), dy1, ref.size() * 4);
        ops->copy(L, m1_36.data(), dy2, ref.size() * 4);
        q4g_dec_mixed_v2_multi(st, mix_ops, 2, 170);
        std::vector<float> m0_170(ref.size()), m1_170(ref.size());
        ops->copy(L, m0_170.data(), dy1, ref.size() * 4);
        ops->copy(L, m1_170.data(), dy2, ref.size() * 4);
        ops->sync(L);
        CHECK(std::memcmp(m0_36.data(), m0_170.data(), ref.size() * 4) == 0 &&
                  std::memcmp(m1_36.data(), m1_170.data(), ref.size() * 4) == 0,
              "dec_mixed_v2_multi: n_cu=36 vs 170 must be bit-identical");
#endif

        ops->release(0, dwb, q4_mem::device);
        ops->release(0, dwq, q4_mem::device);
        ops->release(0, dx, q4_mem::device);
        ops->release(0, dxq, q4_mem::device);
        ops->release(0, dy0, q4_mem::device);
        ops->release(0, dy1, q4_mem::device);
        ops->release(0, dy2, q4_mem::device);

        const int E = 128, R = 256, HC = 4;
        std::vector<uint16_t> hhw((size_t) HC * (size_t) E * (size_t) R);
        std::vector<float>    hlo((size_t) T * (size_t) R);
        std::vector<float>    hxn((size_t) T * (size_t) HC * (size_t) E);
        for (uint16_t & v : hhw) {
            v = to_bf16(next() * 0.25f);
        }
        for (float & v : hlo) {
            v = next();
        }
        for (float & v : hxn) {
            v = next();
        }
        const std::vector<uint8_t> hhq = quant_bf16_to_i8g128(hhw, HC * E, R);
        const uint64_t             hrb = q4_i8g128_row_bytes(R);
        auto * hdw  = static_cast<uint8_t *>(ops->alloc(0, hhw.size() * 2, q4_mem::device));
        auto * hdwq = static_cast<uint8_t *>(ops->alloc(0, hhq.size(), q4_mem::device));
        auto * dlo  = static_cast<float *>(ops->alloc(0, hlo.size() * 4, q4_mem::device));
        auto * dxn  = static_cast<float *>(ops->alloc(0, hxn.size() * 4, q4_mem::device));
        auto * dm0  = static_cast<float *>(ops->alloc(0, (size_t) T * (size_t) E * 4, q4_mem::device));
        auto * dm1  = static_cast<float *>(ops->alloc(0, (size_t) T * (size_t) E * 4, q4_mem::device));
        auto * dm2  = static_cast<float *>(ops->alloc(0, (size_t) T * (size_t) E * 4, q4_mem::device));
        ops->copy(L, hdw, hhw.data(), hhw.size() * 2);
        ops->copy(L, hdwq, hhq.data(), hhq.size());
        ops->copy(L, dlo, hlo.data(), hlo.size() * 4);
        ops->copy(L, dxn, hxn.data(), hxn.size() * 4);
        q4a_hc hh{};
        hh.mix.w_up.data      = hdw;
        hh.mix.w_up.type      = q4::T_BF16;
        hh.mix.w_up.n_out     = HC * E;
        hh.mix.w_up.n_in      = R;
        hh.mix.w_up.row_bytes = (uint64_t) R * 2u;
        hh.mix.w_up.scale     = 1.0f;
        hh.mix.xn             = dxn;
        hh.mix.ldx            = HC * E;
        hh.mix.lo             = dlo;
        hh.mix.ldl            = R;
        hh.mix.mixed          = dm0;
        hh.mix.ldm            = E;
        hh.mix.T              = T;
        hh.mix.hc             = HC;
        hh.mix.n_embd         = E;
        ops->hc_up_mix(L, hh);
        std::vector<float> href((size_t) T * (size_t) E);
        ops->copy(L, href.data(), dm0, href.size() * 4);
        q4a_hc_mix mq      = hh.mix;
        mq.w_up.data       = hdwq;
        mq.w_up.type       = q4::T_I8G128;
        mq.w_up.row_bytes  = hrb;
        mq.mixed           = dm1;
#if defined(Q4_GPU_EMU) && Q4_EMU_WARP < 32
        CHECK(!q4g_hc_up_mix_i8g128_supported(mq), "hc_up_mix_i8g128: must be refused below 32 lanes");
        check_refuses("hc_up_mix_i8g128", [&]() { q4g_hc_up_mix_i8g128(st, mq, 36); });
        q4a_hc hhq_op      = hh;
        hhq_op.mix         = mq;
        fb->set_fast(true);
        fb->set_kernels2(true);
        ops->hc_up_mix(L, hhq_op);
        std::vector<float> hm_gen(href.size());
        ops->copy(L, hm_gen.data(), dm1, href.size() * 4);
        ops->sync(L);
        double hrel = 0.0;
        for (size_t i = 0; i < href.size(); ++i) {
            const double d = std::fabs((double) hm_gen[i] - (double) href[i]);
            hrel           = std::max(hrel, d / std::max(1.0, std::fabs((double) href[i])));
        }
        CHECK(hrel <= 2e-2, "hc_up_mix_i8g128 general fallback: max_rel %.3e > 2e-2", hrel);
#else
        q4g_hc_up_mix_i8g128(st, mq, 36);
        mq.mixed = dm2;
        q4g_hc_up_mix_i8g128(st, mq, 170);
        std::vector<float> hm36(href.size()), hm170(href.size());
        ops->copy(L, hm36.data(), dm1, href.size() * 4);
        ops->copy(L, hm170.data(), dm2, href.size() * 4);
        ops->sync(L);
        CHECK(std::memcmp(hm36.data(), hm170.data(), href.size() * 4) == 0,
              "hc_up_mix_i8g128: n_cu=36 vs 170 must be bit-identical");
        double hrel = 0.0;
        for (size_t i = 0; i < href.size(); ++i) {
            const double d = std::fabs((double) hm36[i] - (double) href[i]);
            hrel           = std::max(hrel, d / std::max(1.0, std::fabs((double) href[i])));
        }
        CHECK(hrel <= 2e-2, "hc_up_mix_i8g128: max_rel %.3e > 2e-2", hrel);
        q4a_hc_mix mq1 = mq;
        mq1.T          = 1;
        mq1.mixed      = dm2;
        q4g_hc_up_mix_i8g128(st, mq1, 36);
        std::vector<float> hm1((size_t) E);
        ops->copy(L, hm1.data(), dm2, hm1.size() * 4);
        ops->sync(L);
        CHECK(std::memcmp(hm1.data(), hm36.data(), hm1.size() * 4) == 0,
              "hc_up_mix_i8g128: T=1 vs T=4 tok0 must be bit-identical");
#endif
        ops->release(0, hdw, q4_mem::device);
        ops->release(0, hdwq, q4_mem::device);
        ops->release(0, dlo, q4_mem::device);
        ops->release(0, dxn, q4_mem::device);
        ops->release(0, dm0, q4_mem::device);
        ops->release(0, dm1, q4_mem::device);
        ops->release(0, dm2, q4_mem::device);
    }
    std::printf("  kernels2_gguf_zero_and_parity: ok\n");
#elif defined(Q4_GPU_SYCL)
    auto set_k2_env = [](const char * v) {
#    if defined(_WIN32)
        _putenv_s("MAYA_Q4_GPU_KERNELS2", v != nullptr ? v : "");
#    else
        if (v != nullptr) {
            setenv("MAYA_Q4_GPU_KERNELS2", v, 1);
        } else {
            unsetenv("MAYA_Q4_GPU_KERNELS2");
        }
#    endif
    };
    const char *      saved_k2_p = std::getenv("MAYA_Q4_GPU_KERNELS2");
    const bool        had_k2     = saved_k2_p != nullptr;
    const std::string saved_k2   = had_k2 ? std::string(saved_k2_p) : std::string();

    set_k2_env("auto");
    CHECK(q4_gpu_kernels2_active(q4_gpu_kernels2_env(), false, false), "kernels2 auto must be ON for GGUF");
    CHECK(q4_gpu_kernels2_active(q4_gpu_kernels2_env(), true, false), "kernels2 auto must be ON for FITQ");
    CHECK(!q4_gpu_kernels2_active(q4_gpu_kernels2_env(), false, true), "kernels2 auto must be OFF under repeatable for GGUF");
    CHECK(!q4_gpu_kernels2_active(q4_gpu_kernels2_env(), true, true), "kernels2 auto must be OFF under repeatable");
    set_k2_env("on");
    CHECK(q4_gpu_kernels2_active(q4_gpu_kernels2_env(), false, false), "kernels2 on must be ON for GGUF");
    CHECK(!q4_gpu_kernels2_active(q4_gpu_kernels2_env(), false, true), "kernels2 on must be OFF under repeatable");
    set_k2_env("off");
    CHECK(!q4_gpu_kernels2_active(q4_gpu_kernels2_env(), false, false), "kernels2 off must be OFF for GGUF");
    CHECK(!q4_gpu_kernels2_active(q4_gpu_kernels2_env(), true, false), "kernels2 off must be OFF for FITQ");

    // DENSE8 policy: auto = ON for FITQ, OFF for GGUF, never under --repeatable.
    CHECK(!q4_gpu_dense8_active(q4_gpu_scale_mode::auto_mode, false, false), "dense8 auto must be OFF for GGUF");
    CHECK(q4_gpu_dense8_active(q4_gpu_scale_mode::auto_mode, true, false), "dense8 auto must be ON for FITQ");
    CHECK(!q4_gpu_dense8_active(q4_gpu_scale_mode::auto_mode, true, true), "dense8 auto must be OFF under repeatable");
    CHECK(!q4_gpu_dense8_active(q4_gpu_scale_mode::on, true, true), "dense8 on must be OFF under repeatable");
    CHECK(!q4_gpu_dense8_active(q4_gpu_scale_mode::off, true, false), "dense8 off must be OFF for FITQ");

    // SYCL T_I8G128 decode & HC up-mix accuracy + 36-vs-170 & T=1-vs-T=4 bit-exact parity.
    {
        q4::gpu_backend_options opt{};
        opt.devices = {0};
        auto             ops  = q4::make_gpu_dev_ops(opt);
        q4s_ops_base *   sops = dynamic_cast<q4s_ops_base *>(ops.get());
        CHECK(sops != nullptr, "SYCL dense8 parity: q4s_ops_base missing");
        if (sops != nullptr) {
            const q4_launch L{0, q4_queue_compute};
            sycl::queue &   q = sops->queue(L);
            const int32_t   N = 256, K = 512, T = 4;
            const uint64_t  rb = q4_i8g128_row_bytes(K);
            std::vector<float>   hx((size_t) T * K);
            std::vector<float>   hw((size_t) N * K);
            std::vector<uint8_t> hq((size_t) N * (size_t) rb, 0u);
            uint32_t             rng = 0x13572468u;
            auto                 nf  = [&]() {
                rng ^= rng << 13;
                rng ^= rng >> 17;
                rng ^= rng << 5;
                return ((float) (int32_t) (rng & 0xffffu) - 32768.0f) * (1.0f / 32768.0f);
            };
            for (float & v : hx) v = nf();
            for (int32_t r = 0; r < N; ++r) {
                uint8_t * dst = hq.data() + (size_t) r * (size_t) rb;
                int8_t *  qp  = reinterpret_cast<int8_t *>(dst);
                float *   sp  = reinterpret_cast<float *>(dst + K);
                for (int32_t g = 0; g < K / 128; ++g) {
                    float am = 0.0f;
                    for (int32_t i = 0; i < 128; ++i) {
                        const float v          = nf();
                        hw[(size_t) r * K + g * 128 + i] = v;
                        am                     = std::max(am, std::fabs(v));
                    }
                    const float sc = am > 0.0f ? am / 127.0f : 0.0f;
                    sp[g]          = sc;
                    for (int32_t i = 0; i < 128; ++i) {
                        const float v = hw[(size_t) r * K + g * 128 + i];
                        qp[g * 128 + i] = sc > 0.0f ? (int8_t) std::max(-127.0f, std::min(127.0f, std::nearbyintf(v / sc))) : 0;
                    }
                }
            }
            void *  dw  = ops->alloc(0, hq.size(), q4_mem::device);
            float * dx  = static_cast<float *>(ops->alloc(0, hx.size() * 4, q4_mem::device));
            float * dy0 = static_cast<float *>(ops->alloc(0, (size_t) T * N * 4, q4_mem::device));
            float * dy1 = static_cast<float *>(ops->alloc(0, (size_t) T * N * 4, q4_mem::device));
            float * dy2 = static_cast<float *>(ops->alloc(0, (size_t) N * 4, q4_mem::device));
            ops->copy(L, dw, hq.data(), hq.size());
            ops->copy(L, dx, hx.data(), hx.size() * 4);
            q4a_mm ma{};
            ma.w.data      = static_cast<const uint8_t *>(dw);
            ma.w.type      = q4::T_I8G128;
            ma.w.n_in      = K;
            ma.w.n_out     = N;
            ma.w.row_bytes = rb;
            ma.x           = dx;
            ma.ldx         = K;
            ma.y           = dy0;
            ma.ldy         = N;
            ma.T           = T;
            q4_gpu_caps c36 = ops->info(0).caps;
            c36.n_cu        = 36;
            q4_gpu_caps c170 = c36;
            c170.n_cu        = 170;
            q4s_k2_dec_i8g128(q, ma, &c36);
            ma.y = dy1;
            q4s_k2_dec_i8g128(q, ma, &c170);
            ma.y = dy2;
            ma.T = 1;
            q4s_k2_dec_i8g128(q, ma, &c36);
            std::vector<float> y36((size_t) T * N), y170((size_t) T * N), y1((size_t) N);
            ops->copy(L, y36.data(), dy0, y36.size() * 4);
            ops->copy(L, y170.data(), dy1, y170.size() * 4);
            ops->copy(L, y1.data(), dy2, y1.size() * 4);
            ops->sync(L);
            CHECK(std::memcmp(y36.data(), y170.data(), y36.size() * 4) == 0,
                  "SYCL k2_dec_i8g128: n_cu=36 vs 170 must be bit-identical");
            CHECK(std::memcmp(y1.data(), y36.data(), y1.size() * 4) == 0,
                  "SYCL k2_dec_i8g128: T=1 vs T=4 tok0 must be bit-identical");
            double sse = 0.0, sref = 0.0;
            for (int32_t t = 0; t < T; ++t) {
                for (int32_t r = 0; r < N; ++r) {
                    double ref = 0.0;
                    for (int32_t k = 0; k < K; ++k) {
                        ref += (double) hw[(size_t) r * K + k] * (double) hx[(size_t) t * K + k];
                    }
                    const double d = (double) y36[(size_t) t * N + r] - ref;
                    sse += d * d;
                    sref += ref * ref;
                }
            }
            const double rel_rms = std::sqrt(sse / (sref + 1e-12));
            CHECK(rel_rms < 0.015, "SYCL k2_dec_i8g128: rel_rms %.4f >= 0.015", rel_rms);
            ops->release(0, dw, q4_mem::device);
            ops->release(0, dx, q4_mem::device);
            ops->release(0, dy0, q4_mem::device);
            ops->release(0, dy1, q4_mem::device);
            ops->release(0, dy2, q4_mem::device);
            std::printf("  sycl dense8 i8g128 parity: ok (rel_rms=%.5f, 36==170, T1==T4)\n", rel_rms);
        }
    }

    // Run a real GGUF model through SYCL in auto, off, repeatable and on modes:
    // auto must match on (>0 launches), while off and repeatable must launch 0 kernels2 kernels.
    if (!gguf_name.empty()) {
        std::string gpath = gguf_name;
        {
            std::ifstream f0(gpath, std::ios::binary);
            if (!f0.good()) {
                gpath = "bench/qwen4moe/" + gguf_name + ".gguf";
            }
        }
        std::ifstream fg(gpath, std::ios::binary);
        if (!fg.good()) {
            ++g_skip;
            std::printf("  sycl kernels2 gguf auto/off: skipped: bench/qwen4moe/%s.gguf not found\n",
                        gguf_name.c_str());
        } else {
            auto m      = q4::model::load(gpath);
            auto run_sy = [&](const char * mode, bool repeatable) -> uint64_t {
                set_k2_env(mode);
                q4::gpu_backend_options go;
                go.devices    = {0};
                go.n_ctx      = 256;
                go.n_seq_max  = 2;
                go.n_ubatch   = 64;
                go.kv_type    = "f32";
                go.repeatable = repeatable;
                go.mtp        = false;
                auto          ops = q4::make_gpu_dev_ops(go);
                q4_dev_fb *   fb  = dynamic_cast<q4_dev_fb *>(ops.get());
                CHECK(fb != nullptr, "SYCL kernels2 gguf check: q4_dev_fb missing");
                auto          gpu = q4::make_dev_backend(*m, go, std::move(ops));
                const int64_t V   = m->hp().n_vocab;
                const int32_t s   = gpu->seq_new();
                const auto    p   = tokens(10, (uint32_t) V, 7);
                (void) append(*gpu, s, p, q4::logits_mode::last);
                (void) append(*gpu, s, {p[0]}, q4::logits_mode::last);
                return fb != nullptr ? fb->kernels2_launches() : 0u;
            };
            const uint64_t l_auto = run_sy("auto", false);
            const uint64_t l_on   = run_sy("on", false);
            const uint64_t l_off  = run_sy("off", false);
            const uint64_t l_rep  = run_sy("auto", true);
            CHECK(l_auto > 0u, "SYCL GGUF in MAYA_Q4_GPU_KERNELS2=auto must launch kernels2 kernels (got %llu)",
                  (unsigned long long) l_auto);
            CHECK(l_auto == l_on,
                  "SYCL GGUF auto kernels2 launches (%llu) must match on (%llu)",
                  (unsigned long long) l_auto, (unsigned long long) l_on);
            CHECK(l_off == 0u, "SYCL GGUF in MAYA_Q4_GPU_KERNELS2=off launched %llu kernels2 kernels (expected 0)",
                  (unsigned long long) l_off);
            CHECK(l_rep == 0u, "SYCL GGUF under --repeatable launched %llu kernels2 kernels (expected 0)",
                  (unsigned long long) l_rep);
            std::printf("  sycl kernels2 gguf auto/off: ok (auto=%llu, on=%llu, off=%llu, rep=%llu)\n",
                        (unsigned long long) l_auto, (unsigned long long) l_on, (unsigned long long) l_off,
                        (unsigned long long) l_rep);
        }
    }
    set_k2_env(had_k2 ? saved_k2.c_str() : nullptr);
#else  // Metal: no kernels2 or dense8 bodies (the canonical paths only)
    (void) gguf_name;
#endif
}

// Comprehensive proof for the cc >= 8.0 T_I8G128 INT8 IMMA prompt path (q4k_i8g128_imma.h + q4k_i8g128_imma_check.h):
//   1. Start-up self-check & declarative coverage manifest (positive + negative drop-each-bit guard).
//   2. Per-device prepare state machine (off, cc<8.0, alloc_failed non-caching, cached auto, on+fault fallback, force_unchecked).
//   3. 0-bit parity across all 3 dense tiles (<128,64,256>, <64,128,256>, <32,64,128>) and all 5 epilogues vs q4g_dec_i8g128.
//   4. 0-bit parity for fused 4-stream HC up-mix (q4g_i8g128_imma_hc_mix4) vs q4g_hc_up_mix_i8g128.
//   5. Real unit-count override test (n_cu = 36 vs 170) on N=1280, K=256, T=131 where the tile plan actually differs
//      (<64,128,256> vs <32,64,128>) -> 0-bit identical outputs.
//   6. End-to-end q4g_ops::reserve_fitq() + mm / mm_multi / hc_up_mix dispatch -> 0-bit identical to portable decode path.
void test_i8g128_imma() {
#if !defined(Q4_GPU_SYCL) && !defined(Q4_TEST_METAL) && Q4K_I8G128_IMMA_HOST_ENABLED
    q4g_i8g128_imma_test_reset();

    // 1. Self-check & declarative coverage manifest guard.
    {
        std::string                                why;
        q4k_i8_imma_chk::i8g128_selftest_coverage  cov{};
        const int                                  rc = q4g_i8g128_imma_test_run_selftest(false, why, &cov, false);
        CHECK(rc == 0, "i8g128_imma selftest failed: %s", why.c_str());
        std::string miss;
        CHECK(cov.complete(&miss), "i8g128_imma selftest coverage incomplete: %s", miss.c_str());
        CHECK(cov.cases_verified >= 7u, "i8g128_imma selftest expected >= 7 cases, got %u", cov.cases_verified);
        // Negative coverage guard: dropping any kernel, epilogue, or feature bit must fail complete().
        for (int b = 0; b < 4; ++b) {
            auto bad = cov;
            bad.kernels &= ~(1u << b);
            CHECK(!bad.complete(), "i8g128_imma coverage guard must reject missing kernel bit %d", b);
        }
        for (int b = 0; b < 5; ++b) {
            auto bad = cov;
            bad.epi_mask &= (uint8_t) ~(1u << b);
            CHECK(!bad.complete(), "i8g128_imma coverage guard must reject missing epi bit %d", b);
        }
        for (int b = 0; b < 16; ++b) {
            auto bad = cov;
            bad.features &= ~(1u << b);
            CHECK(!bad.complete(), "i8g128_imma coverage guard must reject missing feature bit %d", b);
        }
    }

    // 2. Prepare state machine: off, cc<8.0, alloc_failed non-caching, cached auto, on+fault, force_unchecked.
    {
        CHECK(q4g_i8_imma_parse_mode("force_unchecked", true) == q4g_i8_imma_mode::force_unchecked,
              "i8g128_imma: test build accepts force_unchecked");
        CHECK(q4g_i8_imma_parse_mode("force_unchecked", false) == q4g_i8_imma_mode::auto_mode,
              "i8g128_imma: release build rejects force_unchecked");
        q4g_i8g128_imma_test_reset();
        const uint64_t l0 = q4g_i8g128_imma_launch_count();

        q4_gpu_caps c_off{};
        c_off.has_sm80_mma = true;
        q4g_i8g128_imma_test_prepare_mode(&c_off, "off", false, false);
        CHECK(c_off.i8g128_imma_state == 3, "i8g128_imma off expected state=3, got %d", (int) c_off.i8g128_imma_state);
        CHECK(q4g_i8g128_imma_launch_count() == l0, "i8g128_imma off must launch zero kernels");

        q4_gpu_caps c_cc70{};
        c_cc70.has_sm80_mma = false;
        c_cc70.cc_major     = 7;
        c_cc70.cc_minor     = 0;
        q4g_i8g128_imma_test_prepare_mode(&c_cc70, "auto", false, false);
        CHECK(c_cc70.i8g128_imma_state == 0, "i8g128_imma cc<8.0 auto expected state=0");
        q4g_i8g128_imma_test_prepare_mode(&c_cc70, "on", false, false);
        CHECK(c_cc70.i8g128_imma_state == 1, "i8g128_imma cc<8.0 on expected fallback state=1");
        CHECK(q4g_i8g128_imma_launch_count() == l0, "i8g128_imma cc<8.0 must launch zero kernels");

        q4_gpu_caps c_oom{};
        c_oom.has_sm80_mma = true;
        q4g_i8g128_imma_test_prepare_mode(&c_oom, "auto", false, true);
        CHECK(c_oom.i8g128_imma_state == 1, "i8g128_imma alloc_failed expected state=1");

        // alloc_failed must NOT be cached: subsequent auto run must execute self-check and pass (state=2).
        q4_gpu_caps c_auto{};
        c_auto.has_sm80_mma = true;
        const uint64_t l_before_auto = q4g_i8g128_imma_launch_count();
        q4g_i8g128_imma_test_prepare_mode(&c_auto, "auto", false, false);
        CHECK(c_auto.i8g128_imma_state == 2, "i8g128_imma auto after alloc_failed must pass (state=2)");
        const uint64_t l_after_auto = q4g_i8g128_imma_launch_count();
        CHECK(l_after_auto > l_before_auto, "i8g128_imma first auto must run self-check launches");

        // Second auto call uses cached result -> zero additional launches.
        q4_gpu_caps c_cached{};
        c_cached.has_sm80_mma = true;
        q4g_i8g128_imma_test_prepare_mode(&c_cached, "auto", false, false);
        CHECK(c_cached.i8g128_imma_state == 2, "i8g128_imma cached auto expected state=2");
        CHECK(q4g_i8g128_imma_launch_count() == l_after_auto, "i8g128_imma cached auto must launch zero kernels");

        // Mode=on with injected fault must fall back (state=1) — on is always checked.
        q4_gpu_caps c_fault{};
        c_fault.has_sm80_mma = true;
        q4g_i8g128_imma_test_prepare_mode(&c_fault, "on", true, false);
        CHECK(c_fault.i8g128_imma_state == 1, "i8g128_imma on+fault must fall back (state=1)");

        // Test-only force_unchecked skips self-check with zero launches.
        q4_gpu_caps c_fu{};
        c_fu.has_sm80_mma = true;
        const uint64_t l_before_fu = q4g_i8g128_imma_launch_count();
        q4g_i8g128_imma_test_prepare_mode(&c_fu, "force_unchecked", false, false);
        CHECK(c_fu.i8g128_imma_state == 4, "i8g128_imma force_unchecked expected state=4");
        CHECK(q4g_i8g128_imma_launch_count() == l_before_fu, "i8g128_imma force_unchecked must launch zero kernels");
    }

    // 3. 0-bit parity vs q4g_dec_i8g128 across all 3 dense tiles + all 5 epilogues + n_cu=36 vs 170 divergence.
    q4::gpu_backend_options opt{};
    opt.devices = {0};
    auto        ops  = q4::make_gpu_dev_ops(opt);
    auto *      fb   = dynamic_cast<q4_dev_fb *>(ops.get());
    auto *      gops = dynamic_cast<q4g_ops_base *>(ops.get());
    auto *      mops = dynamic_cast<q4_dev_mm_multi_ops *>(ops.get());
    CHECK(fb != nullptr && gops != nullptr && mops != nullptr, "i8g128_imma: backend interfaces missing");
    if (fb == nullptr || gops == nullptr || mops == nullptr) {
        return;
    }
    const q4_launch    L{0, q4_queue_compute};
    const q4g_stream_t st = static_cast<q4g_stream_t>(gops->stream(L));

    uint64_t rng = 0xD8180000A5A55A5Aull;
    auto     next_f = [&]() -> float {
        const uint32_t u = q4k_i8_imma_chk::next_u32(rng);
        return ((float) ((int32_t) (u & 4095u) - 2048)) * (1.0f / 1024.0f);
    };

    auto run_dec_chunked = [&](const q4a_mm & a, const uint8_t * dxq, uint64_t rb) {
        for (int32_t t0 = 0; t0 < a.T; t0 += 8) {
            q4a_mm k = a;
            k.T      = (a.T - t0 < 8) ? (a.T - t0) : 8;
            k.x      = a.x + (int64_t) t0 * a.ldx;
            k.y      = a.y + (int64_t) t0 * a.ldy;
            if (a.y2 != nullptr) {
                k.y2 = a.y2 + (int64_t) t0 * a.ldy2;
            }
            if (a.col_scale != nullptr) {
                k.col_scale = a.col_scale + t0;
            }
            q4g_dec_i8g128(st, k, dxq + (uint64_t) t0 * rb, 36);
        }
    };

    struct gemm_case {
        const char * name;
        int32_t      N, K, T, n_cu;
        int32_t      want_bm, want_bn;
        int32_t      epi;
        float        alpha;
        int32_t      n_lo;
        bool         use_y2;
    };
    const gemm_case gcases[] = {
        {"tile_128_64_none", 257, 512, 69, 6, 128, 64, q4_epi_none, 1.0f, 0, false},
        {"tile_128_64_scale", 147, 256, 19, 1, 128, 64, q4_epi_scale, 0.73f, 0, false},
        {"tile_64_128_col", 195, 512, 131, 4, 64, 128, q4_epi_col, 1.0f, 0, false},
        {"tile_32_64_silu", 99, 512, 69, 170, 32, 64, q4_epi_scale_silu_lo, 0.61f, 52, false},
        {"tile_32_64_y2", 64, 256, 19, 170, 32, 64, q4_epi_scale_silu_lo, 1.15f, 40, true},
    };
    for (const gemm_case & gc : gcases) {
        q4_gpu_caps caps{};
        caps.has_sm80_mma      = true;
        caps.i8g128_imma_state = 2;
        caps.n_cu              = gc.n_cu;
        caps.smem_per_block    = 49152u;
        caps.smem_per_sm       = 98304u;
        caps.l2_bytes          = 4u * 1024u * 1024u;
        const q4k_i8_imma_tile pl = q4k_i8g128_imma_plan_tile(gc.N, gc.T, &caps);
        CHECK(pl.bm == gc.want_bm && pl.bn == gc.want_bn, "%s: expected tile <%d,%d>, got <%d,%d>", gc.name,
              gc.want_bm, gc.want_bn, pl.bm, pl.bn);

        std::vector<uint8_t> hw;
        uint64_t             rb = 0;
        q4k_i8_imma_chk::fill_i8g128_rows(rng, gc.N, gc.K, hw, rb);
        std::vector<float> hx((size_t) gc.T * (size_t) gc.K);
        for (float & v : hx) v = next_f();
        std::vector<float> hcol;
        if (gc.epi == q4_epi_col) {
            hcol.resize((size_t) gc.T + 4u);
            for (float & v : hcol) v = 0.5f + std::fabs(next_f());
        }
        const int32_t ldy  = gc.use_y2 ? gc.n_lo : gc.N;
        const int32_t ldy2 = gc.use_y2 ? (gc.N - gc.n_lo) : 0;

        auto * dw   = static_cast<uint8_t *>(ops->alloc(0, hw.size(), q4_mem::device));
        auto * dx   = static_cast<float *>(ops->alloc(0, hx.size() * 4u, q4_mem::device));
        auto * dxq  = static_cast<uint8_t *>(ops->alloc(0, (size_t) gc.T * (size_t) rb, q4_mem::device));
        auto * dy_r = static_cast<float *>(ops->alloc(0, (size_t) gc.T * (size_t) ldy * 4u, q4_mem::device));
        auto * dy_i = static_cast<float *>(ops->alloc(0, (size_t) gc.T * (size_t) ldy * 4u, q4_mem::device));
        float * dy2_r = gc.use_y2 ? static_cast<float *>(ops->alloc(0, (size_t) gc.T * (size_t) ldy2 * 4u, q4_mem::device)) : nullptr;
        float * dy2_i = gc.use_y2 ? static_cast<float *>(ops->alloc(0, (size_t) gc.T * (size_t) ldy2 * 4u, q4_mem::device)) : nullptr;
        float * dcol  = !hcol.empty() ? static_cast<float *>(ops->alloc(0, hcol.size() * 4u, q4_mem::device)) : nullptr;
        ops->copy(L, dw, hw.data(), hw.size());
        ops->copy(L, dx, hx.data(), hx.size() * 4u);
        if (dcol != nullptr) ops->copy(L, dcol, hcol.data(), hcol.size() * 4u);

        q4g_quant_i8g128(st, dx, gc.K, gc.T, gc.K, dxq);
        q4a_mm a{};
        a.w.data      = dw;
        a.w.type      = q4::T_I8G128;
        a.w.n_in      = gc.K;
        a.w.n_out     = gc.N;
        a.w.row_bytes = rb;
        a.x           = dx;
        a.ldx         = gc.K;
        a.T           = gc.T;
        a.ldy         = ldy;
        a.epi         = gc.epi;
        a.alpha       = gc.alpha;
        a.n_lo        = gc.n_lo;
        a.col_scale   = (dcol != nullptr) ? (dcol + 2) : nullptr;

        q4a_mm ar = a;
        ar.y      = dy_r;
        ar.y2     = dy2_r;
        ar.ldy2   = ldy2;
        run_dec_chunked(ar, dxq, rb);

        q4a_mm ai = a;
        ai.y      = dy_i;
        ai.y2     = dy2_i;
        ai.ldy2   = ldy2;
        q4g_i8g128_imma_mm(st, ai, dxq, &caps);

        std::vector<float> yr((size_t) gc.T * (size_t) ldy), yi(yr.size());
        ops->copy(L, yr.data(), dy_r, yr.size() * 4u);
        ops->copy(L, yi.data(), dy_i, yi.size() * 4u);
        ops->sync(L);
        CHECK(std::memcmp(yr.data(), yi.data(), yr.size() * 4u) == 0,
              "i8g128_imma %s: y must be 0-bit identical to q4g_dec_i8g128", gc.name);
        if (gc.use_y2) {
            std::vector<float> y2r((size_t) gc.T * (size_t) ldy2), y2i(y2r.size());
            ops->copy(L, y2r.data(), dy2_r, y2r.size() * 4u);
            ops->copy(L, y2i.data(), dy2_i, y2i.size() * 4u);
            ops->sync(L);
            CHECK(std::memcmp(y2r.data(), y2i.data(), y2r.size() * 4u) == 0,
                  "i8g128_imma %s: y2 must be 0-bit identical to q4g_dec_i8g128", gc.name);
        }
        ops->release(0, dw, q4_mem::device);
        ops->release(0, dx, q4_mem::device);
        ops->release(0, dxq, q4_mem::device);
        ops->release(0, dy_r, q4_mem::device);
        ops->release(0, dy_i, q4_mem::device);
        if (dy2_r) ops->release(0, dy2_r, q4_mem::device);
        if (dy2_i) ops->release(0, dy2_i, q4_mem::device);
        if (dcol) ops->release(0, dcol, q4_mem::device);
    }

    // 4. Real unit-count override test (n_cu = 36 vs 170) on N=1280, K=256, T=131 where tile plan differs.
    {
        const int32_t N = 1280, K = 256, T = 131;
        q4_gpu_caps   c36{}, c170{};
        c36.has_sm80_mma = c170.has_sm80_mma = true;
        c36.i8g128_imma_state = c170.i8g128_imma_state = 2;
        c36.smem_per_block = c170.smem_per_block = 49152u;
        c36.smem_per_sm = c170.smem_per_sm = 98304u;
        c36.l2_bytes = 4u * 1024u * 1024u;
        c170.l2_bytes = 96u * 1024u * 1024u;
        c36.n_cu  = 36;
        c170.n_cu = 170;
        const q4k_i8_imma_tile t36  = q4k_i8g128_imma_plan_tile(N, T, &c36);
        const q4k_i8_imma_tile t170 = q4k_i8g128_imma_plan_tile(N, T, &c170);
        CHECK(t36.bm == 64 && t36.bn == 128 && t170.bm == 32 && t170.bn == 64,
              "i8g128_imma 36 vs 170 must pick distinct tiles (got <%d,%d> vs <%d,%d>)", t36.bm, t36.bn, t170.bm,
              t170.bn);

        std::vector<uint8_t> hw;
        uint64_t             rb = 0;
        q4k_i8_imma_chk::fill_i8g128_rows(rng, N, K, hw, rb);
        std::vector<float> hx((size_t) T * (size_t) K);
        for (float & v : hx) v = next_f();
        auto * dw   = static_cast<uint8_t *>(ops->alloc(0, hw.size(), q4_mem::device));
        auto * dx   = static_cast<float *>(ops->alloc(0, hx.size() * 4u, q4_mem::device));
        auto * dxq  = static_cast<uint8_t *>(ops->alloc(0, (size_t) T * (size_t) rb, q4_mem::device));
        auto * dy36 = static_cast<float *>(ops->alloc(0, (size_t) T * (size_t) N * 4u, q4_mem::device));
        auto * dy17 = static_cast<float *>(ops->alloc(0, (size_t) T * (size_t) N * 4u, q4_mem::device));
        ops->copy(L, dw, hw.data(), hw.size());
        ops->copy(L, dx, hx.data(), hx.size() * 4u);
        q4g_quant_i8g128(st, dx, K, T, K, dxq);

        q4a_mm a{};
        a.w.data      = dw;
        a.w.type      = q4::T_I8G128;
        a.w.n_in      = K;
        a.w.n_out     = N;
        a.w.row_bytes = rb;
        a.x           = dx;
        a.ldx         = K;
        a.ldy         = N;
        a.T           = T;
        a.y           = dy36;
        q4g_i8g128_imma_mm(st, a, dxq, &c36);
        a.y = dy17;
        q4g_i8g128_imma_mm(st, a, dxq, &c170);

        std::vector<float> y36((size_t) T * (size_t) N), y170(y36.size());
        ops->copy(L, y36.data(), dy36, y36.size() * 4u);
        ops->copy(L, y170.data(), dy17, y170.size() * 4u);
        ops->sync(L);
        CHECK(std::memcmp(y36.data(), y170.data(), y36.size() * 4u) == 0,
              "i8g128_imma: n_cu=36 (<64,128>) vs n_cu=170 (<32,64>) must be 0-bit identical");
        ops->release(0, dw, q4_mem::device);
        ops->release(0, dx, q4_mem::device);
        ops->release(0, dxq, q4_mem::device);
        ops->release(0, dy36, q4_mem::device);
        ops->release(0, dy17, q4_mem::device);
    }

    // 5. Fused 4-stream HC up-mix 0-bit parity vs q4g_hc_up_mix_i8g128 + end-to-end ops dispatch.
    {
        const int32_t E = 75, K = 512, T = 69;
        std::vector<uint8_t> hw;
        uint64_t             rb = 0;
        q4k_i8_imma_chk::fill_i8g128_rows(rng, 4 * E, K, hw, rb);
        std::vector<float> hlo((size_t) T * (size_t) K), hxn((size_t) T * (size_t) (4 * E));
        for (float & v : hlo) v = next_f();
        for (float & v : hxn) v = next_f();

        auto * dw   = static_cast<uint8_t *>(ops->alloc(0, hw.size(), q4_mem::device));
        auto * dlo  = static_cast<float *>(ops->alloc(0, hlo.size() * 4u, q4_mem::device));
        auto * dxn  = static_cast<float *>(ops->alloc(0, hxn.size() * 4u, q4_mem::device));
        auto * dm_r = static_cast<float *>(ops->alloc(0, (size_t) T * (size_t) E * 4u, q4_mem::device));
        auto * dm_i = static_cast<float *>(ops->alloc(0, (size_t) T * (size_t) E * 4u, q4_mem::device));
        ops->copy(L, dw, hw.data(), hw.size());
        ops->copy(L, dlo, hlo.data(), hlo.size() * 4u);
        ops->copy(L, dxn, hxn.data(), hxn.size() * 4u);

        q4a_hc hc{};
        hc.mix.w_up.data      = dw;
        hc.mix.w_up.type      = q4::T_I8G128;
        hc.mix.w_up.n_in      = K;
        hc.mix.w_up.n_out     = 4 * E;
        hc.mix.w_up.row_bytes = rb;
        hc.mix.w_up.scale     = 0.83f;
        hc.mix.lo             = dlo;
        hc.mix.ldl            = K;
        hc.mix.xn             = dxn;
        hc.mix.ldx            = 4 * E;
        hc.mix.ldm            = E;
        hc.mix.T              = T;
        hc.mix.hc             = 4;
        hc.mix.n_embd         = E;

        // Portable decode reference (chunked by 8).
        for (int32_t t0 = 0; t0 < T; t0 += 8) {
            q4a_hc_mix k = hc.mix;
            k.T          = (T - t0 < 8) ? (T - t0) : 8;
            k.lo         = dlo + (int64_t) t0 * K;
            k.xn         = dxn + (int64_t) t0 * (4 * E);
            k.mixed      = dm_r + (int64_t) t0 * E;
            q4g_hc_up_mix_i8g128(st, k, 36);
        }

        // Direct cc>=8.0 IMMA hc_mix4 launch (shared xq quantised once) -> 0-bit identical to portable decode path.
        q4_gpu_caps caps_sm80{};
        caps_sm80.has_sm80_mma      = true;
        caps_sm80.i8g128_imma_state = 2;
        caps_sm80.n_cu              = 36;
        caps_sm80.smem_per_block    = 49152u;
        caps_sm80.smem_per_sm       = 98304u;
        caps_sm80.l2_bytes          = 4u * 1024u * 1024u;

        auto * dxq_hc = static_cast<uint8_t *>(ops->alloc(0, (size_t) T * (size_t) rb, q4_mem::device));
        q4g_quant_i8g128(st, dlo, K, T, K, dxq_hc);
        hc.mix.mixed = dm_i;
        CHECK(q4g_i8g128_imma_hc_mix4_supported(st, hc.mix, &caps_sm80),
              "q4g_i8g128_imma_hc_mix4_supported must return true for valid cc>=8.0 shape");
        const uint64_t lc0 = q4g_i8g128_imma_launch_count();
        q4g_i8g128_imma_hc_mix4(st, hc.mix, dxq_hc, &caps_sm80);
        CHECK(q4g_i8g128_imma_launch_count() == lc0 + 1u, "q4g_i8g128_imma_hc_mix4 must increment launch counter");

        std::vector<float> mr((size_t) T * (size_t) E), mi(mr.size());
        ops->copy(L, mr.data(), dm_r, mr.size() * 4u);
        ops->copy(L, mi.data(), dm_i, mi.size() * 4u);
        ops->sync(L);
        CHECK(std::memcmp(mr.data(), mi.data(), mr.size() * 4u) == 0,
              "q4g_i8g128_imma_hc_mix4 must be 0-bit identical to q4g_hc_up_mix_i8g128");

        // Portable fallback check via ops->hc_up_mix & ops->mm_multi on non-sm80 emu device (cc==0):
        // reserve_fitq leaves i8g128_imma_state==0, zero IMMA launches, portable path stays 0-bit identical.
        fb->reserve_fast(0, (uint64_t) T * (rb / sizeof(float)));
        fb->reserve_fitq(0, 4096u);
        CHECK(ops->info(0).caps.i8g128_imma_state == 0, "cc==0 emu reserve_fitq must leave i8g128_imma_state == 0");
        fb->set_fast(true);
        fb->set_prompt_fast(true);
        const uint64_t lfb0 = q4g_i8g128_imma_launch_count();
        const uint64_t d8_0 = q4g_dense8_launch_count();
        ops->hc_up_mix(L, hc);
        CHECK(q4g_i8g128_imma_launch_count() == lfb0, "cc==0 fallback hc_up_mix must launch zero IMMA kernels");
        CHECK(q4g_dense8_launch_count() == d8_0 + 1u, "8-bit launch counter must count hc_up_mix");
        ops->copy(L, mi.data(), dm_i, mi.size() * 4u);
        ops->sync(L);
        CHECK(std::memcmp(mr.data(), mi.data(), mr.size() * 4u) == 0,
              "ops->hc_up_mix portable fallback must be 0-bit identical to q4g_hc_up_mix_i8g128");

        // Multi-matrix shared-xq IMMA dispatch (n=3) -> 0-bit identical to chunked q4g_dec_i8g128.
        const int32_t M_N = 96, M_T = 19;
        auto *        dm0_r = static_cast<float *>(ops->alloc(0, (size_t) M_T * (size_t) M_N * 4u, q4_mem::device));
        auto *        dm1_r = static_cast<float *>(ops->alloc(0, (size_t) M_T * (size_t) M_N * 4u, q4_mem::device));
        auto *        dm2_r = static_cast<float *>(ops->alloc(0, (size_t) M_T * (size_t) M_N * 4u, q4_mem::device));
        auto *        dm0_i = static_cast<float *>(ops->alloc(0, (size_t) M_T * (size_t) M_N * 4u, q4_mem::device));
        auto *        dm1_i = static_cast<float *>(ops->alloc(0, (size_t) M_T * (size_t) M_N * 4u, q4_mem::device));
        auto *        dm2_i = static_cast<float *>(ops->alloc(0, (size_t) M_T * (size_t) M_N * 4u, q4_mem::device));
        auto *        dxq_m = static_cast<uint8_t *>(ops->alloc(0, (size_t) M_T * (size_t) rb, q4_mem::device));
        q4g_quant_i8g128(st, dlo, K, M_T, K, dxq_m);
        q4a_mm ma[3] = {};
        for (int i = 0; i < 3; ++i) {
            ma[i].w.data      = dw + (uint64_t) (i * M_N) * rb;
            ma[i].w.type      = q4::T_I8G128;
            ma[i].w.n_in      = K;
            ma[i].w.n_out     = M_N;
            ma[i].w.row_bytes = rb;
            ma[i].x           = dlo;
            ma[i].ldx         = K;
            ma[i].ldy         = M_N;
            ma[i].T           = M_T;
            ma[i].y           = (i == 0) ? dm0_r : (i == 1) ? dm1_r : dm2_r;
            run_dec_chunked(ma[i], dxq_m, rb);
            ma[i].y = (i == 0) ? dm0_i : (i == 1) ? dm1_i : dm2_i;
            q4g_i8g128_imma_mm(st, ma[i], dxq_m, &caps_sm80);
        }
        std::vector<float> br((size_t) M_T * (size_t) M_N), bi(br.size());
        for (int i = 0; i < 3; ++i) {
            ops->copy(L, br.data(), (i == 0) ? dm0_r : (i == 1) ? dm1_r : dm2_r, br.size() * 4u);
            ops->copy(L, bi.data(), (i == 0) ? dm0_i : (i == 1) ? dm1_i : dm2_i, bi.size() * 4u);
            ops->sync(L);
            CHECK(std::memcmp(br.data(), bi.data(), br.size() * 4u) == 0,
                  "shared-xq IMMA multi[%d] must be 0-bit identical to q4g_dec_i8g128", i);
        }

        // Precision-contract verification (W8A8 vs unquantised W8A32 activations):
        // q4g_i8g128_imma_mm is 0-bit identical to q4g_dec_i8g128 (W8A8), NOT bit-identical to unquantised-x
        // q4g_dec_i8g128_f32x (W8A32) or q4g_gemm_tc (W8A16) due to group-128 activation quantisation.
        {
            q4a_mm af = ma[0];
            af.T      = 4;
            af.y      = dm0_r;
            q4g_dec_i8g128_f32x(st, af, 82);
            af.y = dm0_i;
            q4g_i8g128_imma_mm(st, af, dxq_m, &caps_sm80);
            std::vector<float> yf32((size_t) 4 * (size_t) M_N), yimma(yf32.size());
            ops->copy(L, yf32.data(), dm0_r, yf32.size() * 4u);
            ops->copy(L, yimma.data(), dm0_i, yimma.size() * 4u);
            ops->sync(L);
            double max_abs = 0.0, max_ref = 0.0;
            for (size_t i = 0; i < yf32.size(); ++i) {
                max_abs = std::max(max_abs, (double) std::fabs(yf32[i] - yimma[i]));
                max_ref = std::max(max_ref, (double) std::fabs(yf32[i]));
            }
            CHECK(max_abs > 0.0 && max_abs < 0.05 * (max_ref + 1e-6),
                  "W8A8 IMMA vs W8A32 f32x expected small non-zero A8 quant diff (got max_abs=%.6g, max_ref=%.6g)",
                  max_abs, max_ref);
        }

        // Router / head precision guard: ops->mm and ops->mm_multi must NEVER dispatch W8A8 IMMA for q4fast_router,
        // q4fast_head, or unclassified (0), keeping those classes on the FP22/portable path.
        {
            const uint32_t excl_cls[3] = {0u, (uint32_t) q4fast_router, (uint32_t) q4fast_head};
            for (uint32_t cls : excl_cls) {
                fb->set_fast_class(cls);
                const uint64_t before = q4g_i8g128_imma_launch_count();
                q4a_mm         r_one  = ma[0];
                r_one.y               = dm0_i;
                ops->mm(L, r_one);
                mops->mm_multi(L, ma, 2);
                ops->sync(L);
                CHECK(q4g_i8g128_imma_launch_count() == before,
                      "ops->mm/mm_multi must launch zero T_I8G128 IMMA kernels for fast_cls=%u", cls);
            }
            fb->set_fast_class(0);
        }
        ops->release(0, dxq_hc, q4_mem::device);
        ops->release(0, dm0_r, q4_mem::device);
        ops->release(0, dm1_r, q4_mem::device);
        ops->release(0, dm2_r, q4_mem::device);
        ops->release(0, dm0_i, q4_mem::device);
        ops->release(0, dm1_i, q4_mem::device);
        ops->release(0, dm2_i, q4_mem::device);
        ops->release(0, dxq_m, q4_mem::device);
        ops->release(0, dw, q4_mem::device);
        ops->release(0, dlo, q4_mem::device);
        ops->release(0, dxn, q4_mem::device);
        ops->release(0, dm_r, q4_mem::device);
        ops->release(0, dm_i, q4_mem::device);
    }
    std::printf("  i8g128_imma: ok\n");
#endif
}

void test_fitq_selfcheck_scope() {
#if defined(Q4_GPU_EMU) && !defined(Q4_GPU_SYCL)
    const q4_gpu_scale_mode m_auto = q4_gpu_scale_mode::auto_mode;
    const q4_gpu_scale_mode m_off  = q4_gpu_scale_mode::off;
    const q4_gpu_scale_mode m_on   = q4_gpu_scale_mode::on;
    {  // default FITQ load: all three
        const q4g_fitq_selfchecks r = q4g_fitq_selfchecks_for(false, true, true, true, m_auto, m_auto);
        CHECK(r.fitq_int8 && r.dense8 && r.k2_tc, "selfcheck scope: default FITQ load runs all three");
    }
    {  // exact mode: none, even if switches or fast_reserved are set
        const q4g_fitq_selfchecks r = q4g_fitq_selfchecks_for(true, false, true, true, m_auto, m_auto);
        CHECK(!r.fitq_int8 && !r.dense8 && !r.k2_tc, "selfcheck scope: exact mode runs none");
        const q4g_fitq_selfchecks f = q4g_fitq_selfchecks_for(true, true, true, true, m_on, m_on);
        CHECK(!f.fitq_int8 && !f.dense8 && !f.k2_tc, "selfcheck scope: exact mode runs none with switches forced on");
    }
    {  // MAYA_Q4_GPU_FITQ_FAST=0
        const q4g_fitq_selfchecks r = q4g_fitq_selfchecks_for(false, true, false, true, m_auto, m_auto);
        CHECK(!r.fitq_int8 && r.dense8 && r.k2_tc, "selfcheck scope: FITQ_FAST=0 skips FITQ IMMA check");
    }
    {  // MAYA_Q4_GPU_DENSE8=off
        const q4g_fitq_selfchecks r = q4g_fitq_selfchecks_for(false, true, true, true, m_off, m_auto);
        CHECK(r.fitq_int8 && !r.dense8 && r.k2_tc, "selfcheck scope: DENSE8=off skips 8-bit IMMA check");
    }
    {  // MAYA_Q4_GPU_KERNELS2=off or MAYA_Q4_GPU_GEMMTC=0
        const q4g_fitq_selfchecks r = q4g_fitq_selfchecks_for(false, true, true, true, m_auto, m_off);
        CHECK(r.fitq_int8 && r.dense8 && !r.k2_tc, "selfcheck scope: KERNELS2=off skips HMMA1688 check");
        const q4g_fitq_selfchecks g = q4g_fitq_selfchecks_for(false, true, true, false, m_auto, m_auto);
        CHECK(g.fitq_int8 && g.dense8 && !g.k2_tc, "selfcheck scope: GEMMTC=0 skips HMMA1688 check");
    }
    {  // MAYA_Q4_GPU_FAST=0 outside exact mode: 8-bit layers remain active, FITQ fast and TC prompts do not
        const q4g_fitq_selfchecks r = q4g_fitq_selfchecks_for(false, false, true, true, m_auto, m_auto);
        CHECK(!r.fitq_int8 && r.dense8 && !r.k2_tc, "selfcheck scope: FAST=0 outside exact mode runs only 8-bit check");
    }
    std::printf("  selfcheck scope: exact mode none, FITQ_FAST=0 / DENSE8=off / KERNELS2=off each skip theirs\n");
#endif
}

void test_sm75_tc() {
#if defined(Q4_GPU_EMU) && !defined(Q4_GPU_SYCL)
    // 1. Verify PTX ldmatrix.m8n8.x4 + paired mma.sync.aligned.m16n8k8 fragment mapping is bit-exact for F32
    //    accumulation (and accurate for F16 accumulation) against direct K=16 dot products.
    {
        uint64_t rng = 0x75751688FEEDFACEull;
        uint16_t A[16][16], B[8][16];
        for (int r = 0; r < 16; ++r) {
            for (int c = 0; c < 16; ++c) {
                A[r][c] = q4k_sm75_chk::host_f32_to_f16(q4k_sm75_chk::rand_sym(rng, 4.0f));
            }
        }
        for (int r = 0; r < 8; ++r) {
            for (int c = 0; c < 16; ++c) {
                B[r][c] = q4k_sm75_chk::host_f32_to_f16(q4k_sm75_chk::rand_sym(rng, 4.0f));
            }
        }
        float D_pair[16][8], D_ref[16][8];
        q4k_sm75_chk::emulate_m16n8k8_pair_f32(A, B, D_pair, D_ref);
        for (int m = 0; m < 16; ++m) {
            for (int n = 0; n < 8; ++n) {
                uint32_t bp = 0, br = 0;
                std::memcpy(&bp, &D_pair[m][n], 4);
                std::memcpy(&br, &D_ref[m][n], 4);
                CHECK(bp == br, "sm75_tc: F32 m16n8k8 pair bit mismatch at (%d,%d): 0x%08x vs 0x%08x", m, n, bp, br);
            }
        }
        uint16_t H_pair[16][8], H_ref[16][8];
        q4k_sm75_chk::emulate_m16n8k8_pair_f16(A, B, H_pair, H_ref);
        float max_h_err = 0.0f;
        for (int m = 0; m < 16; ++m) {
            for (int n = 0; n < 8; ++n) {
                const float d = std::fabs(q4k_sm75_chk::host_f16_to_f32(H_pair[m][n]) -
                                          q4k_sm75_chk::host_f16_to_f32(H_ref[m][n]));
                if (d > max_h_err) {
                    max_h_err = d;
                }
            }
        }
        CHECK(max_h_err <= 0.25f, "sm75_tc: F16 m16n8k8 pair max err %.3e", max_h_err);
    }

    // 2. Mode parser: release builds reject force_unchecked; test builds accept it.
    CHECK(q4k_sm75_chk::parse_mode(nullptr) == q4k_sm75_chk::mode_t::auto_mode, "sm75_tc: null -> auto");
    CHECK(q4k_sm75_chk::parse_mode("off") == q4k_sm75_chk::mode_t::off, "sm75_tc: off");
    CHECK(q4k_sm75_chk::parse_mode("on") == q4k_sm75_chk::mode_t::on, "sm75_tc: on");
    CHECK(q4k_sm75_chk::parse_mode("force_unchecked", true) == q4k_sm75_chk::mode_t::force_unchecked,
          "sm75_tc: test build accepts force_unchecked");
    CHECK(q4k_sm75_chk::parse_mode("force_unchecked", false) == q4k_sm75_chk::mode_t::auto_mode,
          "sm75_tc: release build rejects force_unchecked");

    // 3. Declarative coverage guard: clearing any variant bit must fail complete().
    {
        q4k_sm75_chk::sm75_selftest_coverage full{};
        full.bits = q4k_sm75_chk::cov_all;
        CHECK(full.complete(), "sm75_tc: full coverage complete");
        for (uint32_t b = 0; b < 5; ++b) {
            q4k_sm75_chk::sm75_selftest_coverage c = full;
            c.bits &= ~(1u << b);
            CHECK(!c.complete(), "sm75_tc: missing bit %u must fail complete()", b);
        }
    }

    // 4. Start-up self-check state machine in emulation: non-HMMA1688, off, alloc_failed non-caching, fault, pass.
    {
        q4g_sm75_tc_test_reset();
        q4_gpu_caps c_other{};
        c_other.cc = 70;
        c_other.cc_major = 7;
        c_other.cc_minor = 0;
        c_other.has_hmma884 = true;
        q4g_sm75_tc_test_prepare(&c_other, "auto");
        CHECK(c_other.sm75_tc_state == 0, "sm75_tc: non-HMMA1688 device stays n/a (got %d)", (int) c_other.sm75_tc_state);

        q4_gpu_caps c75{};
        c75.cc = 75;
        c75.cc_major = 7;
        c75.cc_minor = 5;
        c75.has_hmma1688 = true;

        q4g_sm75_tc_test_reset();
        q4g_sm75_tc_test_prepare(&c75, "off");
        CHECK(c75.sm75_tc_state == 3 && !q4k_sm75_chk::ready_cur(), "sm75_tc: off disables path");

        // Allocation failure falls back for this load only and does not poison the cache.
        q4g_sm75_tc_test_reset();
        q4g_sm75_tc_test_prepare(&c75, "auto", false, /*inject_alloc_fail=*/true);
        CHECK(c75.sm75_tc_state == 1 && !q4k_sm75_chk::ready_cur(), "sm75_tc: alloc_fail falls back");

        q4k_sm75_chk::sm75_selftest_coverage cov{};
        q4g_sm75_tc_test_prepare(&c75, "auto", false, false, &cov);
        CHECK(c75.sm75_tc_state == 2 && cov.complete() && cov.cases_verified == 5u,
              "sm75_tc: self-check passes after transient alloc_fail (state=%d cases=%u)", (int) c75.sm75_tc_state,
              cov.cases_verified);

        // Fault injection must fall back.
        q4g_sm75_tc_test_reset();
        q4g_sm75_tc_test_prepare(&c75, "on", /*inject_fault=*/true);
        CHECK(c75.sm75_tc_state == 1 && !q4k_sm75_chk::ready_cur(), "sm75_tc: fault injection falls back");

        // Normal cached pass.
        q4g_sm75_tc_test_reset();
        q4g_sm75_tc_test_prepare(&c75, "auto");
        CHECK(c75.sm75_tc_state == 2 && q4k_sm75_chk::ready_cur(), "sm75_tc: normal pass enables path");
        q4g_sm75_tc_test_reset();
    }
    std::printf("  sm75_tc: fragment layout bit-exact, self-check state machine & fallback ok\n");
#endif
}

}  // namespace

int main(int argc, char ** argv) {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
#if defined(Q4_TEST_METAL)
    if (q4m_probe_devices().empty()) {
        std::printf("test_backend: no Metal GPU of family Apple7 under macOS 27 here: skipped\n");
        return 77;
    }
#endif
    // q4tiny-sparse first, with a prompt of 20 (2 pools picked of 5): every check then runs over the pool picks
    bool                     multi_only       = false;
    bool                     separate_mtp     = false;
    bool                     verify_norm_only = false;
    bool                     kernels2_only         = false;
    bool                     i8g128_imma_only      = false;
    bool                     repeatable_scale_only = false;
    bool                     require_mtp           = false;
    std::vector<std::string> names;
    for (int i = 1; i < argc; ++i) {
        if (std::string(argv[i]) == "--multi-only") {
            multi_only = true;
        } else if (std::string(argv[i]) == "--require-mtp") {
            require_mtp = true;
        } else if (std::string(argv[i]) == "--separate-mtp") {
            separate_mtp = true;
        } else if (std::string(argv[i]) == "--verify-norm-only") {
            verify_norm_only = true;
        } else if (std::string(argv[i]) == "--kernels2-only") {
            kernels2_only = true;
        } else if (std::string(argv[i]) == "--i8g128-imma-only") {
            i8g128_imma_only = true;
        } else if (std::string(argv[i]) == "--repeatable-scale-only") {
            repeatable_scale_only = true;
        } else {
            names.push_back(argv[i]);
        }
    }
    if (i8g128_imma_only) {
        try {
            test_i8g128_imma();
        } catch (const std::exception & e) {
            CHECK(false, "i8g128_imma: %s", e.what());
        }
        std::printf("test_backend (i8g128_imma): %s (%d failures)\n", g_fail ? "FAILED" : "ok", g_fail);
        return g_fail ? 1 : 0;
    }
    if (repeatable_scale_only) {
        try {
            test_repeatable_scale(names.empty() ? "q4tiny-sparse" : names[0]);
        } catch (const std::exception & e) {
            CHECK(false, "repeatable_scale: %s", e.what());
        }
        std::printf("test_backend (repeatable_scale): %s (%d failures)\n", g_fail ? "FAILED" : "ok", g_fail);
        return g_fail ? 1 : 0;
    }
    if (kernels2_only) {
        try {
            test_kernels2_gguf_zero_and_parity(names.empty() ? "q4tiny-sparse" : names[0]);
            test_i8g128_imma();
            test_sm75_tc();
            test_fitq_selfcheck_scope();
        } catch (const std::exception & e) {
            CHECK(false, "kernels2: %s", e.what());
        }
        std::printf("test_backend (kernels2): %s (%d failures, %d skipped for a missing model file)\n",
                    g_fail ? "FAILED" : (g_skip ? "incomplete" : "ok"), g_fail, g_skip);
        return exit_code();
    }
    if (verify_norm_only) {
        try {
            test_verify_window_norm();
            test_dec_mm_and_gemvx_t1_vs_window();
            test_long_kv_window_parity();
        } catch (const std::exception & e) {
            CHECK(false, "verify_window_norm: %s", e.what());
        }
        std::printf("test_backend (verify_window_norm): %s (%d failures)\n", g_fail ? "FAILED" : "ok", g_fail);
        return g_fail ? 1 : 0;
    }
    if (names.empty() && !separate_mtp) {
        names = {"q4tiny-sparse", "q4tiny-full", "q4tiny-split", "q4tiny-wide"};
    }
    // (the emulation is slow: the first model gets every check, the others the F32 rows and drafts; Q4T_FULL=all:
    // every check on every model)
    const bool full_all = std::getenv("Q4T_FULL") && std::string(std::getenv("Q4T_FULL")) == "all";
#if defined(Q4_GPU_EMU)
    if (multi_only) {
        try {
            test_multi_gpu(names[0], require_mtp);
        } catch (const std::exception & e) {
            CHECK(false, "multi: %s", e.what());
        }
        std::printf("test_backend (multi): %s (%d failures)\n", g_fail ? "FAILED" : "ok", g_fail);
        return g_fail ? 1 : 0;
    }
    if (!names.empty()) {
        try {
            test_verify_window_norm();
            test_dec_mm_and_gemvx_t1_vs_window();
            test_long_kv_window_parity();
            test_kernels2_gguf_zero_and_parity(names[0]);
            test_repeatable_scale(names[0]);
            test_i8g128_imma();  // (the 8-bit tensor-core self-check and its dispatch: part of the plain run too)
            test_sm75_tc();
            test_fitq_selfcheck_scope();
            test_budget(names[0]);
            test_multi_gpu(names[0]);
        } catch (const std::exception & e) {
            CHECK(false, "budget/multi: %s", e.what());
        }
    }
#else
    (void) multi_only;
    if (!names.empty()) {
        try {
            test_verify_window_norm();
            test_dec_mm_and_gemvx_t1_vs_window();
            test_long_kv_window_parity();
            test_kernels2_gguf_zero_and_parity(names[0]);
            test_repeatable_scale(names[0]);
        } catch (const std::exception & e) {
            CHECK(false, "verify_window_norm: %s", e.what());
        }
    }
#endif
    for (const std::string & n : names) {
        try {
            const bool full = full_all || n == names[0];
            run_model(n, std::getenv("Q4T_N") ? std::atoi(std::getenv("Q4T_N")) : (n == "q4tiny-sparse" ? 20 : 10),
                      full ? 3 : 2, full);
        } catch (const std::exception & e) {
            CHECK(false, "%s: %s", n.c_str(), e.what());
        }
    }
    // Separate --mtp file: both shared-head (byte-identical) and distinct token_embd/output tensors must match CPU.
    {
        const std::string trunk = "bench/qwen4moe/layouts/q4tiny-trunk.gguf";
        const std::string mtp_p = "bench/qwen4moe/layouts/mtp-q4tiny-trunk.gguf";
        std::ifstream     ft(trunk, std::ios::binary), fm(mtp_p, std::ios::binary);
        CHECK(ft.good() && fm.good(), "separate-mtp: missing %s or %s", trunk.c_str(), mtp_p.c_str());
        if (ft.good() && fm.good()) {
            try {
                auto check_sep = [&](const char * tag, const std::string & mf, bool expect_own_head) {
                    q4::model_files files;
                    files.model = {trunk};
                    files.mtp   = mf;
                    auto m      = q4::model::load(files);
                    CHECK(m->has_mtp() && m->mtp_file() != nullptr, "%s: mtp_file loaded", tag);
                    const bool own_head = !q4w_same_matrix(m->w().mtp_output, m->w().output) &&
                                          !q4w_same_matrix(m->w().mtp_tok_embd, m->w().tok_embd);
                    CHECK(own_head == expect_own_head, "%s: head sharing state (%d != %d)", tag, (int) own_head,
                          (int) expect_own_head);
                    q4::cpu_backend_options co;
                    co.n_ctx = 256; co.n_seq_max = 2; co.n_threads = 4; co.mtp = true;
                    auto cpu = q4::make_cpu_backend(*m, co);
                    q4::gpu_backend_options go;
                    go.n_ctx = 256; go.n_seq_max = 2; go.n_ubatch = 64; go.kv_type = "f32";
                    go.repeatable = true; go.mtp = true;
                    auto gpu = q4::make_gpu_backend(*m, go);
                    const int64_t              V = m->hp().n_vocab;
                    const std::vector<int32_t> p = tokens(8, (uint32_t) V, 11);
                    const int32_t              sc = cpu->seq_new(), sg = gpu->seq_new();
                    const std::vector<float>   rc = append(*cpu, sc, p, q4::logits_mode::last);
                    const std::vector<float>   rg = append(*gpu, sg, p, q4::logits_mode::last);
                    check_n(tag, compare(rg, rc, V), 1e-5);
                    int32_t best = 0;
                    for (int64_t k = 1; k < V; ++k) {
                        if (rc[(size_t) k] > rc[(size_t) best]) { best = (int32_t) k; }
                    }
                    std::vector<int32_t> dc, dg;
                    std::vector<float>   pc, pg;
                    cpu->draft_p(sc, best, 3, 0.0f, dc, pc);
                    gpu->draft_p(sg, best, 3, 0.0f, dg, pg);
                    CHECK(dc == dg && !dc.empty(), "%s: draft tokens match CPU (%zu vs %zu)", tag, dg.size(), dc.size());
                    double dp = 0.0;
                    for (size_t k = 0; k < std::min(pc.size(), pg.size()); ++k) {
                        dp = std::max(dp, std::fabs((double) pg[k] - (double) pc[k]));
                    }
                    CHECK(dp <= 1e-4, "%s: draft p_top max diff %.3e", tag, dp);
                    std::printf("  %s: ok (drafts %zu, p_top max diff %.3e)\n", tag, dg.size(), dp);
                };
                check_sep("separate-mtp shared-head", mtp_p, false);
                // Mutate token_embd.weight and output.weight in a temp copy so distinct-head GPU paths run too.
                std::vector<uint8_t> raw((std::istreambuf_iterator<char>(fm)), std::istreambuf_iterator<char>());
                auto                 orig = q4::gguf_model_file::open_file(mtp_p);
                const auto *         te   = orig->tensor("token_embd.weight");
                const auto *         ow   = orig->tensor("output.weight");
                if (te && ow && te->type == q4::T_F32 && ow->type == q4::T_F32 && te->nbytes >= 64 && ow->nbytes >= 64) {
                    auto find_off = [&](const q4::gguf_tensor * t) -> size_t {
                        auto it = std::search(raw.begin(), raw.end(), t->data, t->data + 64);
                        return it == raw.end() ? raw.size() : (size_t) (it - raw.begin());
                    };
                    const size_t base_off = find_off(te);
                    const size_t out_off  = find_off(ow);
                    if (base_off + te->nbytes <= raw.size() && out_off + ow->nbytes <= raw.size()) {
                        for (uint64_t o = 0; o < te->nbytes; o += 4) {
                            float v;
                            std::memcpy(&v, raw.data() + base_off + o, 4);
                            v = -v;
                            std::memcpy(raw.data() + base_off + o, &v, 4);
                        }
                        for (uint64_t o = 0; o < ow->nbytes; o += 4) {
                            float v;
                            std::memcpy(&v, raw.data() + out_off + o, 4);
                            v *= 2.0f;
                            std::memcpy(raw.data() + out_off + o, &v, 4);
                        }
                        const uint64_t tag_id =
                            (uint64_t) std::chrono::steady_clock::now().time_since_epoch().count() ^
                            (uint64_t) reinterpret_cast<uintptr_t>(raw.data());
                        const std::string tmp =
                            (std::filesystem::temp_directory_path() /
                             ("q4_test_sep_mtp_" + std::to_string((unsigned long long) tag_id) + ".gguf"))
                                .string();
                        {
                            std::ofstream fo(tmp, std::ios::binary);
                            fo.write(reinterpret_cast<const char *>(raw.data()), (std::streamsize) raw.size());
                        }
                        check_sep("separate-mtp distinct-head", tmp, true);
                        std::remove(tmp.c_str());
                    }
                }
            } catch (const std::exception & e) {
                CHECK(false, "separate-mtp: %s", e.what());
            }
        }
    }
    std::printf("test_backend: %s (%d failures, %d skipped for a missing model file)\n",
                g_fail ? "FAILED" : (g_skip ? "incomplete" : "ok"), g_fail, g_skip);
    return exit_code();
}
