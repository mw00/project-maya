// Project Maya - qwen4moe
//
// Tests for the GPU backend's layer split (docs/qwen4moe/GPU_DESIGN.md 6.1; src/qwen4moe/q4_dev_backend.cpp
// plan_split / setup_parts) under the CPU emulation with two discrete devices (Q4_EMU_DEVICES=2, Q4_EMU_DISCRETE=1,
// set here before the first device query): on the tiny models of bench/qwen4moe, a backend over both devices (the
// layers split between them) against one over device 0 alone, F32 KV, repeatable paths. Bit for bit:
//   rows      the prompt's rows (logits all) and greedy decode rows
//   draft     with the model's MTP block: draft_p's tokens and probabilities (the block on the last device)
//   restore   a restore point taken inside the prompt, restored, the rest appended again
//   state     a sequence saved as bytes on the split backend and read into the one-device backend, and the other way
//             round: the next decode rows of both
// and the split is taken (the description names it). Usage: run from the repository root.

#include <cstdlib>

#include "gpu/q4g_ctx.cu"
#include "gpu/q4g_attn.cu"
#include "gpu/q4g_attn_fast.cu"
#include "gpu/q4g_decode.cu"
#include "gpu/q4g_elem.cu"
#include "gpu/q4g_exl3.cu"
#include "gpu/q4g_gdn.cu"
#include "gpu/q4g_gdn_fast.cu"
#include "gpu/q4g_gemm_tc.cu"
#include "gpu/q4g_pf_tc.cu"
#include "gpu/q4g_attn_pf.cu"
#include "gpu/q4g_gemm.cu"
#include "gpu/q4g_gemvf.cu"
#include "gpu/q4g_gemvp.cu"
#include "gpu/q4g_gemv.cu"
#include "gpu/q4g_gemvx.cu"
#include "gpu/q4g_dec_mm.cu"
#include "gpu/q4g_hc.cu"
#include "gpu/q4g_head.cu"
#include "gpu/q4g_hcfast.cu"
#include "gpu/q4g_moe.cu"
#include "gpu/q4g_moe_exl3.cu"
#include "gpu/q4g_moefast.cu"
#include "gpu/q4g_norm.cu"
#include "gpu/q4g_ple.cu"
#include "gpu/q4g_qsa.cu"
#include "gpu/q4g_route.cu"
#include "gpu/q4g_selftest.cu"
#include "gpu/q4g_pfil.cu"
#include "gpu/q4g_backend.cu"

#include "q4_model.h"

#include <cstdio>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

namespace {

int g_fail = 0;

#define CHECK(c, ...)                                                 \
    do {                                                              \
        if (!(c)) {                                                   \
            std::fprintf(stderr, "FAIL %s:%d: ", __FILE__, __LINE__); \
            std::fprintf(stderr, __VA_ARGS__);                        \
            std::fputc('\n', stderr);                                 \
            ++g_fail;                                                 \
        }                                                             \
    } while (0)

std::vector<int32_t> tokens(int n, uint32_t vocab, uint32_t seed) {
    std::vector<int32_t> t((size_t) n);
    uint64_t             s = seed * 2654435761ull + 12345;
    for (int i = 0; i < n; ++i) {
        s             = s * 6364136223846793005ull + 1442695040888963407ull;
        t[(size_t) i] = (int32_t) ((s >> 33) % vocab);
    }
    return t;
}

std::vector<float> append(q4::backend & b, int32_t seq, const std::vector<int32_t> & tok, q4::logits_mode mode,
                          std::vector<int64_t> snaps = {}, q4::append_result * res = nullptr) {
    q4::seq_input in;
    in.n      = (int64_t) tok.size();
    in.tokens = tok.data();
    q4::append_options o;
    o.logits = mode;
    std::vector<float> out;
    o.logits_out = &out;
    o.snap_at    = std::move(snaps);
    const q4::append_result r = b.append(seq, in, o);
    if (res) {
        *res = r;
    }
    return out;
}

bool same(const std::vector<float> & a, const std::vector<float> & b) {
    return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0;
}

int32_t argmax(const std::vector<float> & row, int64_t V) {
    int32_t best = 0;
    for (int64_t k = 1; k < V; ++k) {
        best = row[row.size() - (size_t) V + (size_t) k] > row[row.size() - (size_t) V + (size_t) best] ? (int32_t) k
                                                                                                        : best;
    }
    return best;
}

void run_model(const std::string & name) {
    const std::string          path = "bench/qwen4moe/" + name + ".gguf";
    std::unique_ptr<q4::model> m;
    try {
        m = q4::model::load(path);
    } catch (const std::exception & e) {
        CHECK(false, "%s: %s", name.c_str(), e.what());
        return;
    }
    const int64_t V   = m->hp().n_vocab;
    const bool    mtp = m->has_mtp();
    q4::gpu_backend_options go;
    go.n_ctx      = 512;
    go.n_seq_max  = 4;
    go.n_ubatch   = 64;
    go.kv_type    = "f32";
    go.repeatable = true;
    go.mtp        = mtp;
    q4::gpu_backend_options g1 = go;
    g1.devices                 = {0};
    auto one                   = q4::make_gpu_backend(*m, g1);
    auto two                   = q4::make_gpu_backend(*m, go);
    const std::string desc     = two->info().description;
    CHECK(desc.find("layer split") != std::string::npos, "%s: no layer split over two devices (%s)", name.c_str(),
          desc.c_str());
    std::printf("%s: %s\n", name.c_str(), desc.c_str());

    // rows: the prompt, then greedy decode (with drafts before each step when the model has the block)
    const std::vector<int32_t> p  = tokens(12, (uint32_t) V, 7);
    const int32_t              s1 = one->seq_new(), s2 = two->seq_new();
    std::vector<float>         r1 = append(*one, s1, p, q4::logits_mode::all);
    std::vector<float>         r2 = append(*two, s2, p, q4::logits_mode::all);
    CHECK(same(r1, r2), "%s: prompt rows differ", name.c_str());
    int bad_rows = 0, bad_drafts = 0;
    for (int i = 0; i < 6; ++i) {
        const int32_t t = argmax(r1, V);
        if (mtp) {
            std::vector<int32_t> d1, d2;
            std::vector<float>   q1, q2;
            one->draft_p(s1, t, 3, 0.0f, d1, q1);
            two->draft_p(s2, t, 3, 0.0f, d2, q2);
            bad_drafts += (d1 != d2 || !same(q1, q2)) ? 1 : 0;
        }
        r1 = append(*one, s1, {t}, q4::logits_mode::last);
        r2 = append(*two, s2, {t}, q4::logits_mode::last);
        bad_rows += same(r1, r2) ? 0 : 1;
    }
    CHECK(bad_rows == 0, "%s: %d decode rows differ", name.c_str(), bad_rows);
    CHECK(bad_drafts == 0, "%s: %d draft rounds differ", name.c_str(), bad_drafts);

    // restore: a point inside the prompt, restored, the rest appended again
    {
        const int32_t      a = one->seq_new(), b = two->seq_new();
        q4::append_result  ra, rb;
        const std::vector<float> x1 = append(*one, a, p, q4::logits_mode::last, {5}, &ra);
        const std::vector<float> x2 = append(*two, b, p, q4::logits_mode::last, {5}, &rb);
        CHECK(ra.snaps.size() == 1 && rb.snaps.size() == 1, "%s: restore points not taken", name.c_str());
        if (ra.snaps.size() == 1 && rb.snaps.size() == 1) {
            one->seq_restore(a, ra.snaps[0].id);
            two->seq_restore(b, rb.snaps[0].id);
            const std::vector<int32_t> rest(p.begin() + 5, p.end());
            const std::vector<float>   y1 = append(*one, a, rest, q4::logits_mode::last);
            const std::vector<float>   y2 = append(*two, b, rest, q4::logits_mode::last);
            CHECK(same(y1, x1) && same(y2, x2) && same(y1, y2), "%s: restored rows differ", name.c_str());
            one->rp_free(ra.snaps[0].id);
            two->rp_free(rb.snaps[0].id);
        }
        one->seq_free(a);
        two->seq_free(b);
    }

    // state: saved on one backend, read into the other, the next rows of both
    if (one->state_io() && two->state_io()) {
        std::vector<uint8_t> b1, b2;
        two->seq_write(s2, b1);
        one->seq_write(s1, b2);
        CHECK(b1 == b2, "%s: the state records differ (%zu and %zu bytes)", name.c_str(), b1.size(), b2.size());
        const int32_t a = one->seq_new(), b = two->seq_new();
        one->seq_read(a, b1.data(), b1.size());
        two->seq_read(b, b2.data(), b2.size());
        const int32_t            t  = argmax(r1, V);
        const std::vector<float> y0 = append(*one, s1, {t}, q4::logits_mode::last);
        const std::vector<float> y1 = append(*one, a, {t}, q4::logits_mode::last);
        const std::vector<float> y2 = append(*two, b, {t}, q4::logits_mode::last);
        CHECK(same(y0, y1) && same(y0, y2), "%s: rows after a state read differ", name.c_str());
    }
    std::printf("%s: rows, %sa restore and the state across the split bit for bit\n", name.c_str(),
                mtp ? "drafts, " : "");
}

}  // namespace

int main(int argc, char ** argv) {
    setenv("Q4_EMU_DEVICES", "2", 1);   // (before the emulation's first device query)
    setenv("Q4_EMU_DISCRETE", "1", 1);  // (the split takes discrete devices: their own memory each)
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    std::vector<std::string> names = {"q4tiny-full", "q4tiny-sparse"};
    if (argc > 1) {
        names.assign(argv + 1, argv + argc);
    }
    for (const std::string & n : names) {
        try {
            run_model(n);
        } catch (const std::exception & e) {
            CHECK(false, "%s: %s", n.c_str(), e.what());
        }
    }
    std::printf("test_split: %s (%d failures)\n", g_fail ? "FAILED" : "ok", g_fail);
    return g_fail ? 1 : 0;
}
