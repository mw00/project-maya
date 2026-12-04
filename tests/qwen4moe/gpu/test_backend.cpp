// Project Maya - qwen4moe
//
// Tests for the GPU backend (src/qwen4moe/q4_dev_backend.cpp, q4_dev_forward.cpp, gpu/q4g_backend.cu; row G12 of
// docs/qwen4moe/GPU_DESIGN.md section 8) under the CPU emulation at warp widths 16, 32 and 64: it includes the CUDA
// sources of the context and of every landed kernel family, so it links q4_core only. On the tiny models of
// bench/qwen4moe, with F32 KV and repeatable (canonical) paths, against make_cpu_backend:
//   logits   prompt rows (logits all) and greedy decode rows: N(1e-5) per row (||y - r|| <= 1e-5 ||r|| and
//            max |y - r| <= 1e-4 max |r|); argmax equal wherever the reference's top-two margin is above 1e-3
//   chunked  the same prompt in steps of 5 inputs = one step (bit for bit)
//   restore  a restore point taken inside the prompt, restored, the rest appended again = the first run (bit for bit)
//   copy     seq_copy, then the same token on both = the same row (bit for bit)
//   draft    with the model's MTP block on both: before each decode step draft_p (3 drafts, p_min 0) gives the
//            reference's tokens and probabilities (within 1e-4), and leaves the sequence as it was (the decode rows
//            after it still match); after a restore the drafts equal those of the first run (bit for bit)
//   f16      the same run with F16 KV stays within N(1e-1) of the reference (a smoke bar: the reference keeps FP32 K/V
//            and the tiny models' random weights amplify the rounding; 4.0 sets the real target against the oracle);
//   budget   (the first model; emulation only) room for everything but 16 KiB: refused with the backend's own
//            message, nothing left allocated; 16 KiB to spare: made (the plan counts state, KV, record and scratch)
//   The first model of the run gets every check; the others (the emulation is slow) the F32 prompt and decode rows
//   and the drafts (Q4T_FULL=all: every check on every model). Q4T_N: the prompt's length (default 10).
// Built by the generic rule of cmake/qwen4moe.cmake (q4_gpu_test_backend_w<W>). Usage: run from the repository root.

#include "gpu/q4g_ctx.cu"
#include "gpu/q4g_decode.cu"
#include "gpu/q4g_elem.cu"
#include "gpu/q4g_gdn.cu"
#include "gpu/q4g_gemv.cu"
#include "gpu/q4g_norm.cu"
#include "gpu/q4g_selftest.cu"
#include "gpu/q4g_backend.cu"

#include "q4_model.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>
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
            } else if (ar2 < 0 || (i != ar && r[r0 + i] > r[r0 + ar2])) {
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
    co.n_seq_max = 1;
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
        go.n_seq_max  = 3;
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
        cpu->seq_clear(sc);
        const int32_t      sg   = gpu->seq_new();
        std::vector<float> rc   = append(*cpu, sc, p, q4::logits_mode::all);
        std::printf("  cpu prompt done\n");
        std::vector<float> rg   = append(*gpu, sg, p, q4::logits_mode::all);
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
        if (!f32 || !full) {
            continue;
        }
        // chunked = one-shot
        const int32_t s2 = gpu->seq_new();
        std::vector<float> rk = append(*gpu, s2, p, q4::logits_mode::all, 5);
        CHECK(compare(rk, rg, V).same, "%s: steps of 5 differ from one step", name.c_str());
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
        // taps: one row per input of the last append, per layer
        CHECK(gpu->tap_layers({0, 1}), "%s: tap_layers", name.c_str());
        append(*gpu, s3, {5, 6}, q4::logits_mode::none);
        std::vector<float> tr;
        CHECK(gpu->tap_read(s3, tr) && tr.size() == (size_t) (2 * 2 * m->hp().n_embd), "%s: tap_read", name.c_str());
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

int main(int argc, char ** argv) {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    std::vector<std::string> names = {"q4tiny-full", "q4tiny-split", "q4tiny-sparse", "q4tiny-wide"};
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
    for (const std::string & n : names) {
        try {
            const bool full = full_all || n == names[0];
            run_model(n, std::getenv("Q4T_N") ? std::atoi(std::getenv("Q4T_N")) : 10, full ? 3 : 2, full);
        } catch (const std::exception & e) {
            CHECK(false, "%s: %s", n.c_str(), e.what());
        }
    }
    std::printf("test_backend: %s (%d failures)\n", g_fail ? "FAILED" : "ok", g_fail);
    return g_fail ? 1 : 0;
}
