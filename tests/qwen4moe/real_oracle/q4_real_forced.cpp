// Project Maya - qwen4moe
//
// q4_real_forced.cpp: teacher-forced logits of the CPU reference engine (src/qwen4moe/q4_ref) on the token ids of a
// real-file golden (tests/qwen4moe/real_oracle/NAME.q4o), for compare.py in this directory.
//
// Specification: llama.cpp PR #33626 (commit c1ba741d), MIT
//
// usage: q4_real_forced MODEL.gguf GOLDEN.q4o OUT_DIR [THREADS]
//   Loads MODEL (part 1 of a split file is enough when the loader opens the other parts), feeds the golden's
//   `tokens` (prompt + llama.cpp's greedy continuation) as one micro-batch, as the oracle's forced run does, and
//   writes the logits of every position to OUT_DIR/forced_PPPP.f32 (raw little-endian float32, n_vocab values).
//   Exit status 0 when every row was written, 2 when the model cannot be loaded or run (the message says why).
//
// Built by compare.py against the q4_core library of a qwen4moe build (cmake -S tests/qwen4moe -B BUILD).

#include "q4_model.h"
#include "q4_ref.h"
#include "q4o.h"

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <filesystem>
#include <string>
#include <vector>

namespace {

double seconds_since(const std::chrono::steady_clock::time_point & t0) {
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
}

}  // namespace

int main(int argc, char ** argv) {
    if (argc < 4 || argc > 5) {
        std::fprintf(stderr, "usage: %s MODEL.gguf GOLDEN.q4o OUT_DIR [THREADS]\n", argv[0]);
        return 1;
    }
    const std::string model_path = argv[1];
    const std::string golden     = argv[2];
    const std::string out_dir    = argv[3];
    const int         threads    = argc == 5 ? std::atoi(argv[4]) : 2;

    std::vector<int32_t> tokens;
    try {
        tokens = q4o::read(golden).at("tokens").i32();
    } catch (const std::exception & e) {
        std::fprintf(stderr, "q4_real_forced: %s: %s\n", golden.c_str(), e.what());
        return 1;
    }

    try {
        auto t0 = std::chrono::steady_clock::now();
        auto m  = q4::model::load(model_path);
        std::printf("q4_real_forced: loaded %s in %.1f s (%zu file parts, n_vocab %u)\n", model_path.c_str(),
                    seconds_since(t0), m->file().n_parts(), m->hp().n_vocab);
        for (const auto & line : m->describe()) {
            std::printf("  %s\n", line.c_str());
        }

        q4::ref_options o;
        o.n_threads = threads > 0 ? threads : 2;
        o.n_ubatch  = (uint32_t) tokens.size();
        o.mtp       = false;
        q4::ref_engine e(*m, o);

        t0 = std::chrono::steady_clock::now();
        const std::vector<float> L = e.forward_tokens(e.seq_new(), tokens, q4::ref_logits::all);
        const size_t nv = e.n_vocab();
        if (L.size() != tokens.size() * nv) {
            std::fprintf(stderr, "q4_real_forced: %zu logits for %zu tokens of %zu\n", L.size(), tokens.size(), nv);
            return 2;
        }
        std::printf("q4_real_forced: %zu tokens in %.1f s on %d threads\n", tokens.size(), seconds_since(t0),
                    e.n_threads());

        std::filesystem::create_directories(out_dir);
        for (size_t i = 0; i < tokens.size(); ++i) {
            char name[64];
            std::snprintf(name, sizeof(name), "forced_%04zu.f32", i);
            const std::string path = (std::filesystem::path(out_dir) / name).string();
            std::FILE * fp = std::fopen(path.c_str(), "wb");
            if (fp == nullptr || std::fwrite(L.data() + i * nv, sizeof(float), nv, fp) != nv || std::fclose(fp) != 0) {
                std::fprintf(stderr, "q4_real_forced: cannot write %s\n", path.c_str());
                return 1;
            }
        }
    } catch (const std::exception & e) {
        std::fprintf(stderr, "q4_real_forced: %s\n", e.what());
        return 2;
    }
    return 0;
}
