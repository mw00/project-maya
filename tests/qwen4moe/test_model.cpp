// Project Maya - qwen4moe
//
// Tests for the Qwen4 model loader (src/qwen4moe/q4_model.cpp).
//   test_model                 loads the tiny models in bench/qwen4moe (make them with tools/qwen4/make_tiny_gguf.py);
//                              skips, with a note, when they are absent
//   test_model FILE.gguf       loads FILE and prints what the engine sees

#include "q4_model.h"

#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <string>

namespace {

int g_fail = 0;

#define CHECK(cond)                                                              \
    do {                                                                         \
        if (!(cond)) {                                                           \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
            ++g_fail;                                                            \
        }                                                                        \
    } while (0)

bool exists(const std::string & p) {
    std::error_code ec;
    return std::filesystem::exists(p, ec);
}

int show(const char * path) {
    try {
        auto m = q4::model::load(path);
        for (const auto & line : m->describe()) {
            std::printf("%s\n", line.c_str());
        }
        std::printf("types %s\n", m->type_summary().c_str());
        std::printf("mtp %s%s%s\n", m->has_mtp() ? "yes" : "no", m->mtp_note().empty() ? "" : ": ",
                    m->mtp_note().c_str());
    } catch (const q4::error & e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
    return 0;
}

}  // namespace

int main(int argc, char ** argv) {
    if (argc > 1) {
        return show(argv[1]);
    }
    const std::string dir = "bench/qwen4moe/";
    if (!exists(dir + "q4tiny-full.gguf")) {
        std::printf("test_model: skipped (no tiny models: run python3 tools/qwen4/make_tiny_gguf.py)\n");
        return 0;
    }
    {
        auto m = q4::model::load(dir + "q4tiny-full.gguf");
        const q4::hparams & hp = m->hp();
        CHECK(hp.n_layer == 8 && hp.n_nextn == 1 && hp.n_layer_all == 9);
        CHECK(hp.is_recr[3] == 0 && hp.is_recr[7] == 0 && hp.is_recr[0] == 1 && hp.is_recr[8] == 0);
        CHECK(hp.has_ple() && hp.is_ple[0] == 1);
        CHECK(hp.hc_mult == 4 && hp.kpool == 4);
        CHECK(m->has_mtp());
        const q4::layer_tensors & l0 = m->w().layers[0];
        CHECK(l0.wqkv_gate != nullptr && l0.ssm_beta_alpha != nullptr && l0.hc_attn_down_inject != nullptr);
    }
    {
        auto m = q4::model::load(dir + "q4tiny-split.gguf");
        const q4::hparams & hp = m->hp();
        CHECK(!hp.has_ple());
        CHECK(hp.n_nextn == 0 && !m->has_mtp());
        CHECK(m->w().output_tied);
        const q4::layer_tensors & l0 = m->w().layers[0];
        CHECK(l0.wqkv_lin && l0.wgate_lin && l0.ssm_beta && l0.ssm_alpha && l0.hc_attn_down && l0.hc_attn_inject);
    }
    {
        bool refused = false;
        try {
            q4::model::load(dir + "q4tiny-dense.gguf");
        } catch (const q4::error & e) {
            refused = std::string(e.what()).find("dense") != std::string::npos;
        }
        CHECK(refused);
    }
    if (g_fail) {
        std::fprintf(stderr, "test_model: %d check(s) failed\n", g_fail);
        return 1;
    }
    std::printf("test_model: all checks passed\n");
    return 0;
}
