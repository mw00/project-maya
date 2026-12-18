// Project Maya - qwen4moe
//
// iquant_compare.cpp: the engine's FP32 reference forward pass (src/qwen4moe/q4_ref.cpp) against llama.cpp on the
// importance-matrix fixtures of tools/qwen4/make_iquant_fixtures.sh, whose --compare step builds and runs it.
// Specification: llama.cpp PR #33626 (commit c1ba741d), MIT
//
// usage: iquant_compare FIXTURE_DIR DUMP_DIR NAME...
//   FIXTURE_DIR/q4tiny-wide-<NAME>.gguf  a fixture; NAME F32 is FIXTURE_DIR/q4tiny-wide.gguf, the model they come from
//   DUMP_DIR/<NAME>/batch.q4o            llama.cpp's logits for that file: the batch run of tools/qwen4/oracle (the
//                                        fixed 40-token prompt in one batch, logits at every position)
//   DUMP_DIR/<NAME>-f32/batch.q4o        the same run on the fixture dequantized to F32 by llama-quantize (not for F32)
//
// The engine runs each dump's tokens and its logits are compared with llama.cpp's, as max_abs (the largest
// |engine - llama.cpp|), max_rel (max_abs over the largest |logit| of llama.cpp) and rms_rel
// (sqrt(sum (engine - llama.cpp)^2 / sum llama.cpp^2)), with the positions where the two pick another top token:
//   * llama.cpp on F32 weights: the F32 model, and each fixture dequantized by ggml's to_float, which the engine's
//     decoders match bit for bit (tests/qwen4moe/test_quant_ggml.cpp). Both compute FP32 products of the same weights
//     and differ only in summation order. Bar: rms_rel and max_rel at most 1e-5.
//   * llama.cpp on the fixture itself: ggml-cpu converts the activations to Q8_K, Q8_0 or BF16 (the vec_dot_type of the
//     weight type) before each product with a quantized or BF16 weight, while the engine keeps them in FP32, so the
//     difference is mostly that rounding.
//     Bar: rms_rel at most 0.05 and max_rel at most 0.15, about twice the largest measured (0.023 and 0.070).
// With NAME F32 first, it also prints each fixture's distance to the F32 model in the engine and in llama.cpp (the
// quantization error itself, which the two should share). Exit status: 0 when every difference is within its bar, 1
// when one is not, 2 on a usage error or an unreadable file.

#include "q4_model.h"
#include "q4_ref.h"
#include "q4o.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <exception>
#include <functional>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

constexpr double k_same_weights_bar = 1e-5;  // rms_rel and max_rel, llama.cpp on F32 weights
constexpr double k_quant_rms_bar    = 0.05;  // rms_rel, llama.cpp on the quantized fixture
constexpr double k_quant_max_bar    = 0.15;  // max_rel, llama.cpp on the quantized fixture

struct diff {
    double max_abs = 0;  // largest |a - b|
    double max_ref = 0;  // largest |b|
    double se      = 0;  // sum (a - b)^2
    double sb      = 0;  // sum b^2
    size_t top1    = 0;  // positions where a and b have the same argmax
    size_t rows    = 0;

    double max_rel() const { return max_ref > 0 ? max_abs / max_ref : max_abs; }

    double rms_rel() const { return sb > 0 ? std::sqrt(se / sb) : std::sqrt(se); }
};

size_t argmax(const float * p, size_t n) {
    return size_t(std::max_element(p, p + n) - p);
}

// a: the engine, b: llama.cpp, both [rows][n_vocab]
diff compare(const std::vector<float> & a, const std::vector<float> & b, size_t n_vocab) {
    diff d;
    for (size_t i = 0; i < a.size(); ++i) {
        const double e = std::fabs(double(a[i]) - double(b[i]));
        d.max_abs      = std::max(d.max_abs, e);
        d.max_ref      = std::max(d.max_ref, std::fabs(double(b[i])));
        d.se += e * e;
        d.sb += double(b[i]) * double(b[i]);
    }
    d.rows = a.size() / n_vocab;
    for (size_t r = 0; r < d.rows; ++r) {
        d.top1 += argmax(a.data() + r * n_vocab, n_vocab) == argmax(b.data() + r * n_vocab, n_vocab) ? 1 : 0;
    }
    return d;
}

// the positions where the engine picks another top token than llama.cpp, with llama.cpp's own margin there
void print_top1_changes(const std::vector<float> & a, const std::vector<float> & b, size_t n_vocab) {
    for (size_t r = 0; r < a.size() / n_vocab; ++r) {
        const float * pa = a.data() + r * n_vocab;
        const float * pb = b.data() + r * n_vocab;
        const size_t  ia = argmax(pa, n_vocab);
        const size_t  ib = argmax(pb, n_vocab);
        if (ia == ib) {
            continue;
        }
        std::vector<float> sorted(pb, pb + n_vocab);
        std::partial_sort(sorted.begin(), sorted.begin() + 2, sorted.end(), std::greater<float>());
        std::printf("           position %2zu: llama.cpp's top two logits differ by %.3g; the engine's pick (token %zu) "
                    "is %.3g below llama.cpp's top (token %zu)\n",
                    r, double(sorted[0]) - double(sorted[1]), ia, double(pb[ib]) - double(pb[ia]), ib);
    }
}

bool report(const char * against, const diff & d, double bar_rms, double bar_max) {
    const bool ok = d.rms_rel() <= bar_rms && d.max_rel() <= bar_max;
    std::printf("  %-34s max_abs %-9.3g max_rel %-9.3g rms_rel %-9.3g top-1 %2zu/%zu  bar %g / %g%s\n", against,
                d.max_abs, d.max_rel(), d.rms_rel(), d.top1, d.rows, bar_rms, bar_max, ok ? "" : "  FAIL");
    return ok;
}

std::vector<float> logits_of(const q4o::file & f, size_t expect) {
    std::vector<float> v = f.at("logits").f32();
    if (v.size() != expect) {
        throw std::runtime_error("a dump holds " + std::to_string(v.size()) + " logits, the engine " +
                                 std::to_string(expect));
    }
    return v;
}

}  // namespace

int main(int argc, char ** argv) {
    if (argc < 4) {
        std::fprintf(stderr, "usage: iquant_compare FIXTURE_DIR DUMP_DIR NAME... (see tests/qwen4moe/quant/"
                             "iquant_compare.cpp)\n");
        return 2;
    }
    const std::string fixtures = argv[1];
    const std::string dumps    = argv[2];
    int               failed   = 0;
    std::vector<float> engine_f32, llama_f32;  // the F32 model's logits, when NAME F32 came first
    std::vector<int32_t> tokens_f32;
    try {
        std::printf("the engine (FP32 reference) against llama.cpp: the oracle's batch run, logits at every position\n");
        for (int i = 3; i < argc; ++i) {
            const std::string name  = argv[i];
            const bool        base  = name == "F32";
            const std::string model = fixtures + (base ? "/q4tiny-wide.gguf" : "/q4tiny-wide-" + name + ".gguf");
            const q4o::file   f     = q4o::read(dumps + "/" + name + "/batch.q4o");
            const std::vector<int32_t> tokens = f.at("tokens").i32();

            const std::unique_ptr<q4::model> m = q4::model::load(model);
            q4::ref_options                  opt;
            opt.n_threads = 2;
            opt.n_ubatch  = 64;
            q4::ref_engine           e(*m, opt);
            const size_t             n_vocab = e.n_vocab();
            const std::vector<float> Q       = e.forward_tokens(e.seq_new(), tokens, q4::ref_logits::all);
            const std::vector<float> L       = logits_of(f, Q.size());
            if (Q.size() != tokens.size() * n_vocab) {
                throw std::runtime_error(name + ": the engine returned " + std::to_string(Q.size()) + " logits");
            }

            std::printf("%s (%zu tokens)\n", name.c_str(), tokens.size());
            if (base) {
                const diff d = compare(Q, L, n_vocab);
                failed += report("llama.cpp, the F32 model", d, k_same_weights_bar, k_same_weights_bar) ? 0 : 1;
                print_top1_changes(Q, L, n_vocab);
                engine_f32 = Q;
                llama_f32  = L;
                tokens_f32 = tokens;
                continue;
            }
            const q4o::file          fd = q4o::read(dumps + "/" + name + "-f32/batch.q4o");
            const std::vector<float> LD = logits_of(fd, Q.size());
            if (fd.at("tokens").i32() != tokens) {
                throw std::runtime_error(name + ": the two dumps ran other tokens");
            }
            const diff dd = compare(Q, LD, n_vocab);
            failed += report("llama.cpp, the file dequantized", dd, k_same_weights_bar, k_same_weights_bar) ? 0 : 1;
            print_top1_changes(Q, LD, n_vocab);
            const diff dq = compare(Q, L, n_vocab);
            failed += report("llama.cpp, the file itself", dq, k_quant_rms_bar, k_quant_max_bar) ? 0 : 1;
            print_top1_changes(Q, L, n_vocab);
            if (!engine_f32.empty() && tokens_f32 == tokens) {
                const diff de = compare(Q, engine_f32, n_vocab);
                const diff dl = compare(L, llama_f32, n_vocab);
                std::printf("  distance to the F32 model:         the engine rms_rel %.3g, top-1 %zu/%zu; llama.cpp "
                            "rms_rel %.3g, top-1 %zu/%zu\n",
                            de.rms_rel(), de.top1, de.rows, dl.rms_rel(), dl.top1, dl.rows);
            }
        }
    } catch (const std::exception & ex) {
        std::fprintf(stderr, "iquant_compare: %s\n", ex.what());
        return 2;
    }
    if (failed != 0) {
        std::fprintf(stderr, "iquant_compare: %d comparison(s) outside their bar\n", failed);
        return 1;
    }
    std::printf("every difference is within its bar\n");
    return 0;
}
