// Project Maya - qwen4moe
// Specification: llama.cpp PR #33626 (commit c1ba741d), MIT - the qwen4exp graph.
//
// tests/maya-core/gpu_real/q4_real_prompt.cpp - the prompt (prefill) bench of the GPU backend on a real file: the same
// backend q4_real_gpu.cpp drives, with the prompt lengths of a long context and, with Q4_PROF=1, the per family split
// of a chunk (the events q4g_backend.cu records around its launch groups). Not a CTest; built by the lane's run
// script (g++ against libq4_gpu.a / libq4_core.a).
//
// usage: q4_real_prompt MODEL.gguf TOKENS.bin [--kv f16|f32|q8] [--ctx N] [--sizes 512,2048,8192] [--fast|--repeatable]
//                        [--decode N] [--ube N]
//   TOKENS.bin: int32 token ids, little endian (tools/qwen4/make_prompt_tokens.py)
//   --sizes: the prompt lengths timed, in order (each one appends the first N tokens of the file to a fresh sequence)
//   --decode: single-token steps timed after the last prompt (the decode number the lane must not change)
//   --ube: n_ubatch of the backend (the prompt chunk; 0 keeps its default)
//   --dump FILE: the last-position logits of every size, one row per size, in the format of q4_real_gpu's --dump
//                ([n][V] floats after the two counts), so that two runs of the same sizes compare row by row
//                (top-1 flips above a margin, KL max, bit identity). This is the A/B the fast prompt bodies need:
//                q4_real_gpu's --dump asks for every position, and a logits step is capped at 64 rows (the backend's
//                out_cap), which cuts a prompt into 64-token steps and never reaches the fast bodies (>= 256 inputs).
//                Run it twice, the canonical reference (`--repeatable`, or `MAYA_Q4_GPU_GEMM=canon` with the default
//                paths) and the configuration under test, at sizes >= 256.

#include "q4_backend.h"
#include "q4_dev.h"
#include "q4_model.h"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

namespace {

std::vector<int32_t> read_tokens(const std::string & path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) {
        throw std::runtime_error("q4_real_prompt: cannot open " + path);
    }
    std::vector<int32_t> v;
    int32_t              x = 0;
    while (f.read(reinterpret_cast<char *>(&x), sizeof(x))) {
        v.push_back(x);
    }
    return v;
}

std::vector<int> parse_sizes(const std::string & s) {
    std::vector<int> out;
    size_t           i = 0;
    while (i < s.size()) {
        size_t j = s.find(',', i);
        if (j == std::string::npos) {
            j = s.size();
        }
        out.push_back(std::atoi(s.substr(i, j - i).c_str()));
        i = j + 1;
    }
    return out;
}

double now_s() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

// one row per prompt length: [n][V] floats after the two counts (q4_real_gpu's --dump layout)
void rows_save(const std::string & path, int64_t n, int64_t V, const std::vector<float> & rows) {
    FILE * f = std::fopen(path.c_str(), "wb");
    if (f == nullptr) {
        std::fprintf(stderr, "q4_real_prompt: cannot write %s\n", path.c_str());
        return;
    }
    const int64_t hdr[2] = { n, V };
    std::fwrite(hdr, sizeof(hdr), 1, f);
    std::fwrite(rows.data(), sizeof(float), rows.size(), f);
    std::fclose(f);
}

}  // namespace

int main(int argc, char ** argv) {
    if (argc < 3) {
        std::fprintf(stderr, "usage: q4_real_prompt MODEL.gguf TOKENS.bin [--kv f16|f32|q8] [--ctx N] [--sizes a,b,c]\n"
                             "                      [--fast] [--repeatable] [--decode N] [--ube N]\n");
        return 2;
    }
    std::string kv      = "f16";
    int64_t     n_ctx   = 16384;
    std::string sizes   = "512,2048,8192";
    bool        fast    = true;
    int         n_dec   = 32;
    int         ube     = 0;
    std::string dump;  // --dump FILE: the last-position logits of every size (the A/B of the fast bodies)
    for (int i = 3; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--kv" && i + 1 < argc) {
            kv = argv[++i];
        } else if (a == "--ctx" && i + 1 < argc) {
            n_ctx = std::atoll(argv[++i]);
        } else if (a == "--sizes" && i + 1 < argc) {
            sizes = argv[++i];
        } else if (a == "--fast") {
            fast = true;
        } else if (a == "--repeatable") {
            fast = false;
        } else if (a == "--decode" && i + 1 < argc) {
            n_dec = std::atoi(argv[++i]);
        } else if (a == "--ube" && i + 1 < argc) {
            ube = std::atoi(argv[++i]);
        } else if (a == "--dump" && i + 1 < argc) {
            dump = argv[++i];
        }
    }
    try {
        auto                       m   = q4::model::load(argv[1]);
        const std::vector<int32_t> tok = read_tokens(argv[2]);
        const std::vector<int>     ns  = parse_sizes(sizes);
        q4::gpu_backend_options    go;
        go.n_ctx      = n_ctx;
        go.n_seq_max  = 2;
        go.kv_type    = kv;
        go.repeatable = !fast;
        if (ube > 0) {
            go.n_ubatch = (uint32_t) ube;
        }
        auto gpu = q4::make_gpu_backend(*m, go);
        std::printf("%s: %zu tokens available; %s\n", argv[2], tok.size(), gpu->info().description.c_str());
        std::printf("ubatch %u, kv %s, %s\n", go.n_ubatch, kv.c_str(), fast ? "default paths" : "--repeatable");
        for (int n : ns) {
            if (n <= 0 || (size_t) n > tok.size()) {
                std::printf("  %d: skipped (the token file holds %zu)\n", n, tok.size());
                continue;
            }
            const int32_t      s = gpu->seq_new();
            q4::seq_input      in;
            in.n      = n;
            in.tokens = tok.data();
            q4::append_options o;
            o.logits = q4::logits_mode::none;
            std::vector<float> lg;
            const double       t0 = now_s();
            gpu->append(s, in, o);
            const double dt = now_s() - t0;
            // decode: the last tokens of the prompt, one step each (the number a change of the prompt path must keep)
            double td = 0;
            if (n_dec > 0) {
                const int32_t      sd = gpu->seq_new();
                q4::seq_input      i1;
                i1.n      = 1;
                q4::append_options o1;
                o1.logits_out = &lg;
                o1.logits     = q4::logits_mode::last;
                std::vector<int32_t> one((size_t) 1, tok[0]);
                i1.tokens     = one.data();
                gpu->append(sd, i1, o1);
                const double d0 = now_s();
                for (int k = 0; k < n_dec; ++k) {
                    one[0] = tok[(size_t) (k % tok.size())];
                    gpu->append(sd, i1, o1);
                }
                td = (now_s() - d0) / (double) n_dec;
                gpu->seq_free(sd);
            }
            std::printf("  prompt %5d: %8.2f ms  %8.1f tok/s   | decode %.2f ms/token (%.1f tok/s)\n", n, 1e3 * dt,
                        (double) n / dt, 1e3 * td, td > 0 ? 1.0 / td : 0.0);
            std::fflush(stdout);
            gpu->seq_free(s);
        }
        // --dump: one last-position row per size, a fresh sequence and one append each, so that a size of 256 inputs
        // and up runs the prompt bodies (the dense GEMMs' fast bodies and the grouped expert launch) that the A/B
        // compares. The row is the last position's logits; rows_save writes them in q4_real_gpu's --dump layout.
        if (!dump.empty()) {
            const int64_t        V = m->hp().n_vocab;
            std::vector<int>     used;
            std::vector<float>   rows;
            for (int n : ns) {
                if (n <= 0 || (size_t) n > tok.size()) {
                    continue;
                }
                const int32_t      s = gpu->seq_new();
                q4::seq_input      in;
                in.n      = n;
                in.tokens = tok.data();
                std::vector<float> row;
                q4::append_options o;
                o.logits     = q4::logits_mode::last;
                o.logits_out = &row;
                gpu->append(s, in, o);
                gpu->seq_free(s);
                if (row.size() != (size_t) V) {
                    throw std::runtime_error("q4_real_prompt: the logits row of " + std::to_string(n) + " inputs has " +
                                             std::to_string(row.size()) + " values, expected " + std::to_string(V));
                }
                rows.insert(rows.end(), row.begin(), row.end());
                used.push_back(n);
            }
            if (!used.empty()) {
                rows_save(dump, (int64_t) used.size(), V, rows);
                std::printf("  dump: %zu rows (%d .. %d inputs) -> %s\n", used.size(), used.front(), used.back(),
                            dump.c_str());
            }
        }
    } catch (const std::exception & e) {
        std::fprintf(stderr, "q4_real_prompt: %s\n", e.what());
        return 2;
    }
    return 0;
}
