// src/metal/q4_main.cpp - maya-metal-q4: Qwen4-35B-A3B on Apple Silicon, the CLI (no serve protocol yet).
//
//   maya-metal-q4 --gguf MODEL.gguf --ids 1,2,3 [--n 64]      greedy continuation of token ids, with timings
//   maya-metal-q4 --gguf MODEL.gguf --ids 1,2,3 --cpu         the same on ggml-cpu (the reference backend)
//   maya-metal-q4 --serve --gguf MODEL.gguf [...]             the serve protocol (q4_serve.cpp), as serve/server.py
//                                                             starts it: `exe --serve <the config's args>`
// MODEL.gguf is the model's GGUF as published (part 1 of a split set names every part); --ple gives the n-gram
// table as a file of its own.
#include "q4_metal.hpp"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

namespace maya::metal {
int q4_serve(Q4Metal& model, const std::vector<std::string>& args);
}

namespace {

void usage() {
    std::fprintf(stderr,
                 "usage: maya-metal-q4 --gguf MODEL.gguf [--serve | --ids 1,2,3 [--n N]]\n"
                 "  --serve              the serve protocol on stdin and stdout (serve/server.py)\n"
                 "  --eos ID,ID          with --serve: the ids an answer ends at (default: the vocabulary's)\n"
                 "  --mmproj FILE        with --serve: the model's vision projector (mmproj GGUF): pictures (GENI),\n"
                 "                       read by the Qwen3-VL tower on the CPU\n"
                 "  --image-max-tokens N with --mmproj: the most rows a picture is read at (mtmd's flag of that name;\n"
                 "                       default: the projector's budget); the tower's CPU time grows with it\n"
                 "  --ple FILE           the n-gram table as a file of its own\n"
                 "  --max-context N      tokens the KV cache holds (default 8192)\n"
                 "  --ubatch N           prompt tokens per slice (default 256)\n"
                 "  --attn-chunk N       query rows per gathered attention product (default 16)\n"
                 "  --kv-f16             K and V caches in F16 (default F32)\n"
                 "  --cpu                run on ggml-cpu instead of the GPU (reference runs)\n"
                 "MAYA_Q4_QSA_PICKS=FILE (debug, off by default) appends to FILE one line a token: how many of the\n"
                 "  pools each QSA layer picked hold a picture's rows (q4_metal.cpp, read_qsa_picks)\n");
}

std::vector<int32_t> parse_ids(const char* s) {
    std::vector<int32_t> v;
    for (const char* p = s; *p;) {
        char* end = nullptr;
        v.push_back((int32_t) std::strtol(p, &end, 10));
        if (end == p) {
            v.pop_back();
            break;
        }
        p = *end == ',' ? end + 1 : end;
    }
    return v;
}

}  // namespace

int main(int argc, char** argv) {
    std::string gguf;
    int64_t max_ctx = 8192;
    std::vector<int32_t> ids;
    int n_gen = 64;
    bool serve = false;
    std::vector<std::string> rest;   // with --serve: the flags the serve loop reads, and the server's other ones
    maya::metal::Q4Options o;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&]() -> const char* {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "maya-metal-q4: %s needs a value\n", a.c_str());
                std::exit(2);
            }
            return argv[++i];
        };
        if (a == "--gguf" || a == "--model" || a == "-m") gguf = next();
        else if (a == "--serve") serve = true;
        else if (a == "--eos" || a == "--mmproj" || a == "--image-max-tokens") {
            rest.push_back(a);
            rest.push_back(next());
        }
        else if (a == "--ple") o.ple_path = next();
        else if (a == "--max-context") max_ctx = std::atoll(next());
        else if (a == "--ids") ids = parse_ids(next());
        else if (a == "--n") n_gen = std::atoi(next());
        else if (a == "--ubatch") o.n_ubatch = std::atoi(next());
        else if (a == "--attn-chunk") o.attn_chunk = std::atoi(next());
        else if (a == "--kv-f16") o.kv_f16 = true;
        else if (a == "--cpu") o.use_gpu = false;
        else if (a == "-h" || a == "--help") {
            usage();
            return 0;
        } else if (serve) {
            rest.push_back(a);   // a flag of another engine that the server's config carries
        } else {
            usage();
            return 2;
        }
    }
    if (gguf.empty() || (!serve && (ids.empty() || n_gen < 1))) {
        usage();
        return 2;
    }
    if (const char* v = std::getenv("MAYA_Q4_QSA_PICKS"); v && *v) o.qsa_log = v;
    maya::metal::Q4Metal model;
    model.set_options(o);
    std::string err;
    const auto t0 = std::chrono::steady_clock::now();
    if (!model.load(gguf, max_ctx, err)) {
        std::fprintf(stderr, "maya-metal-q4: %s\n", err.c_str());
        return 1;
    }
    const double load_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::fprintf(stderr, "maya-metal-q4: loaded in %.1f s: %s\n", load_s, model.describe().c_str());
    if (serve) return maya::metal::q4_serve(model, rest);

    std::vector<float> logits;
    auto t1 = std::chrono::steady_clock::now();
    if (!model.forward(ids, logits, err)) {
        std::fprintf(stderr, "maya-metal-q4: %s\n", err.c_str());
        return 1;
    }
    const double pp = std::chrono::duration<double>(std::chrono::steady_clock::now() - t1).count();
    std::printf("prompt %zu tokens in %.2f s (%.1f tok/s)\n", ids.size(), pp, ids.size() / pp);
    const size_t V = (size_t) model.geometry().n_vocab;
    auto argmax = [&](const float* l) {
        int32_t best = 0;
        for (size_t v = 1; v < V; ++v)
            if (l[v] > l[(size_t) best]) best = (int32_t) v;
        return best;
    };
    std::vector<int32_t> out;
    const maya::metal::Q4Stats before = model.stats();
    t1 = std::chrono::steady_clock::now();
    for (int32_t t = argmax(logits.data());;) {
        out.push_back(t);
        if ((int) out.size() >= n_gen) break;
        if (!model.forward({t}, logits, err)) {
            std::fprintf(stderr, "maya-metal-q4: %s\n", err.c_str());
            return 1;
        }
        t = argmax(logits.data());
    }
    const double tg = std::chrono::duration<double>(std::chrono::steady_clock::now() - t1).count();
    std::printf("tokens:");
    for (int32_t t : out) std::printf(" %d", t);
    const maya::metal::Q4Stats& s = model.stats();
    const int steps = (int) out.size() - 1;   // the first token comes from the prompt's logits
    std::printf("\ndecode %d forwards in %.2f s (%.2f tok/s), gpu %.2f s, host %.2f s\n", steps, tg,
                steps > 0 ? steps / tg : 0.0, s.gpu_seconds - before.gpu_seconds, s.host_seconds - before.host_seconds);
    std::printf("a decode token: %d graph nodes (%d off the GPU), %.2f GB of weights read, %.1f KB of state added\n",
                s.last_nodes, s.last_cpu_nodes, s.token_weight_bytes / 1e9, s.token_state_bytes / 1e3);
    const std::string fb = model.cpu_fallbacks();
    if (!fb.empty()) std::printf("ops off the GPU:\n%s", fb.c_str());
    return 0;
}
