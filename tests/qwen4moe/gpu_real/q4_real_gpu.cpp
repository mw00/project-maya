// Project Maya - qwen4moe
//
// q4_real_gpu.cpp: the GPU backend (make_gpu_backend) against the CPU reference (make_cpu_backend) on a real model
// and the token ids of a real-file golden (tests/qwen4moe/real_oracle/NAME.q4o): teacher-forced logits of every
// position from both, the next token (argmax) compared, a mismatch counted only where the reference's top-two margin
// is above --tie (default 0.05 logits); with --mtp the MTP drafts of both after every 16 inputs; then the GPU's prompt
// and decode speed. --fast: the GPU's default paths (fast GEMV) instead of the canonical ones. Not a CTest; built by
// hand against a CUDA build (cmake ... -DMAYA_ENABLE_CUDA=ON -DQ4_CUDA_ARCHITECTURES=70 in build-cu):
//   g++ -O2 -std=c++17 -Isrc/qwen4moe -Itests/qwen4moe tests/qwen4moe/gpu_real/q4_real_gpu.cpp build-cu/libq4_gpu.a
//       build-cu/libq4_core.a -lcudart -lpthread -ldl -o build-cu/q4_real_gpu
//
// usage: q4_real_gpu MODEL.gguf GOLDEN.q4o [--threads N] [--kv f16|f32] [--tie X] [--kl X] [--no-cpu]
//        [--fast|--repeatable] [--mtp]
//
// The reference is the CPU backend with MAYA_Q4_CPU_LANE=off (its canonical FP32 arithmetic) unless the caller sets
// that variable: its kernel lane rounds the activation rows to each weight type's 8-bit partner format, so a run
// against the lane measures that rounding, not the GPU (see the note in main). The header line prints the lane the
// reference resolved to and the path (repeatable, the default, or --fast), so the mode a run really took is in its
// own output, and an unknown option is reported instead of silently ignored. A run fails when a next token differs
// above --tie, and also when a position's KL(reference||gpu) exceeds --kl (default 1e-9 on the canonical path, 1e-2
// with --fast): 0 flips with a drifted distribution is a failure, not a pass. Exit status 1 on FAIL, 0 otherwise.

#include "q4_backend.h"
#include "q4_dev.h"
#include "q4_model.h"
#include "q4o.h"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

namespace {

std::vector<float> run(q4::backend & b, const std::vector<int32_t> & tok, q4::logits_mode mode, double * sec) {
    const int32_t s = b.seq_new();
    q4::seq_input in;
    in.n      = (int64_t) tok.size();
    in.tokens = tok.data();
    q4::append_options o;
    std::vector<float> out;
    o.logits     = mode;
    o.logits_out = &out;
    const auto t0 = std::chrono::steady_clock::now();
    b.append(s, in, o);
    *sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    b.seq_free(s);
    return out;
}

int argmax(const float * r, int64_t V, float * margin) {
    int a = 0, b = -1;
    for (int64_t i = 1; i < V; ++i) {
        if (r[i] > r[a]) {
            b = a;
            a = (int) i;
        } else if (b < 0 || r[i] > r[b]) {
            b = (int) i;
        }
    }
    *margin = b >= 0 ? r[a] - r[b] : 1e9f;
    return a;
}

}  // namespace

int main(int argc, char ** argv) {
    if (argc < 3) {
        std::fprintf(stderr, "usage: q4_real_gpu MODEL.gguf GOLDEN.q4o [--threads N] [--kv f16|f32] [--tie X] [--no-cpu]\n");
        return 2;
    }
    int         threads = 32;
    std::string kv      = "f16";
    double      tie     = 0.05;
    bool        cpu_on  = true;
    bool        fast    = false;  // the default paths (fast GEMV) instead of the canonical ones (--repeatable)
    bool        mtp     = false;  // the MTP block on both; drafts compared after every 16 inputs
    double      kl_max  = 0;      // the KL bar; 0: the default of the path taken (resolved below)
    for (int i = 3; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--threads" && i + 1 < argc) {
            threads = std::atoi(argv[++i]);
        } else if (a == "--kv" && i + 1 < argc) {
            kv = argv[++i];
        } else if (a == "--tie" && i + 1 < argc) {
            tie = std::atof(argv[++i]);
        } else if (a == "--kl" && i + 1 < argc) {
            kl_max = std::atof(argv[++i]);
        } else if (a == "--fast") {
            fast = true;
        } else if (a == "--repeatable") {
            fast = false;
        } else if (a == "--mtp") {
            mtp = true;
        } else if (a == "--no-cpu") {
            cpu_on = false;
        } else {
            std::fprintf(stderr, "q4_real_gpu: unknown option %s (ignored)\n", a.c_str());
        }
    }
    if (!(kl_max > 0)) {  // unset (or a NaN): the bar of the path, tight on the canonical one
        kl_max = fast ? 1e-2 : 1e-9;
    }
    // The parity reference is the CPU backend's canonical arithmetic: FP32 activations over rows decoded exactly.
    // Its kernel lane (docs/qwen4moe/CPU_LANE.md) rounds every activation row to the weight type's 8-bit partner
    // format, which is llama.cpp's CPU backend arithmetic, not this engine's: a comparison against it measures that
    // rounding (5e-4 for a Q8_0 weight, 2e-2 for Q4_K/IQ1_S at the real model's widths) and reads as a GPU defect.
    // MAYA_Q4_CPU_LANE=off unless the caller sets it (the lane itself: set the variable to avx2, avx512, ... ).
    setenv("MAYA_Q4_CPU_LANE", "off", 0);
    int rc = 0;
    try {
        auto                       m   = q4::model::load(argv[1]);
        const int64_t              V   = m->hp().n_vocab;
        const std::vector<int32_t> tok = q4o::read(argv[2]).at("tokens").i32();
        q4::gpu_backend_options    go;
        go.n_ctx      = 4096;
        go.n_seq_max  = 1;
        go.kv_type    = kv;
        go.repeatable = !fast;
        go.mtp        = mtp;
        auto   gpu    = q4::make_gpu_backend(*m, go);
        double tg = 0, tc = 0;
        if (const char * tn = std::getenv("Q4_TAPS")) {  // the layer inputs of the first N tokens, layer by layer
            const int                  n = std::atoi(tn);
            const std::vector<int32_t> pre(tok.begin(), tok.begin() + std::min<size_t>((size_t) n, tok.size()));
            std::vector<int32_t>       ls;
            for (uint32_t il = 0; il < m->hp().n_layer; ++il) {
                ls.push_back((int32_t) il);
            }
            q4::cpu_backend_options co;
            co.n_threads = threads;
            co.n_ctx     = 4096;
            co.n_seq_max = 1;
            auto cpu     = q4::make_cpu_backend(*m, co);
            std::vector<float> tgp, tcp;
            for (q4::backend * b : {gpu.get(), cpu.get()}) {
                b->tap_layers(ls);
                const int32_t      s = b->seq_new();
                q4::seq_input      in;
                in.n      = (int64_t) pre.size();
                in.tokens = pre.data();
                q4::append_options o;
                o.logits = q4::logits_mode::none;
                b->append(s, in, o);
                b->tap_read(s, b == gpu.get() ? tgp : tcp);
                b->seq_free(s);
                b->tap_layers({});
            }
            const size_t E = m->hp().n_embd, rows = pre.size();
            for (size_t il = 0; il < ls.size(); ++il) {
                double wr = 0;
                size_t wp = 0;
                for (size_t p = 0; p < rows; ++p) {
                    double d2 = 0, r2 = 0;
                    for (size_t i = 0; i < E; ++i) {
                        const size_t k = (il * rows + p) * E + i;
                        d2 += ((double) tgp[k] - tcp[k]) * ((double) tgp[k] - tcp[k]);
                        r2 += (double) tcp[k] * tcp[k];
                    }
                    const double r = std::sqrt(d2 / std::max(r2, 1e-30));
                    if (il >= 1 && il <= 2) {
                        std::printf("    layer %zu position %zu: rel %.3e\n", il, p, r);
                    }
                    if (r > wr) {
                        wr = r;
                        wp = p;
                    }
                }
                std::printf("  layer %2zu input: worst rel %.3e at position %zu\n", il, wr, wp);
            }
            return 0;
        }
        const char * lane = std::getenv("MAYA_Q4_CPU_LANE");
        std::printf("%s: %zu tokens; reference lane %s; %s path; KL bar %.3g; %s\n", argv[2], tok.size(),
                    lane ? lane : "(unset)", fast ? "fast" : "repeatable", kl_max, gpu->info().description.c_str());
        const std::vector<float> lg = run(*gpu, tok, q4::logits_mode::all, &tg);
        if (cpu_on) {
            q4::cpu_backend_options co;
            co.n_threads = threads;
            co.n_ctx     = 4096;
            co.n_seq_max = 1;
            auto cpu     = q4::make_cpu_backend(*m, co);
            const std::vector<float> lc = run(*cpu, tok, q4::logits_mode::all, &tc);
            int    bad = 0, ties = 0;
            double worst = 0, worst_kl = 0;
            for (size_t p = 0; p < tok.size(); ++p) {
                float      mg = 0, mc = 0;
                const int  ag = argmax(lg.data() + p * V, V, &mg), ac = argmax(lc.data() + p * V, V, &mc);
                double     d2 = 0, r2 = 0, mxg = -1e300, mxc = -1e300;
                for (int64_t i = 0; i < V; ++i) {
                    const double d = (double) lg[p * V + i] - lc[p * V + i];
                    d2 += d * d;
                    r2 += (double) lc[p * V + i] * (double) lc[p * V + i];
                    mxg = std::max(mxg, (double) lg[p * V + i]);
                    mxc = std::max(mxc, (double) lc[p * V + i]);
                }
                double sg = 0, sc = 0;
                for (int64_t i = 0; i < V; ++i) {
                    sg += std::exp((double) lg[p * V + i] - mxg);
                    sc += std::exp((double) lc[p * V + i] - mxc);
                }
                const double lseg = mxg + std::log(sg), lsec = mxc + std::log(sc);
                double       kl   = 0;  // KL(reference || gpu) over the full rows
                for (int64_t i = 0; i < V; ++i) {
                    const double lr = (double) lc[p * V + i] - lsec;
                    kl += std::exp(lr) * (lr - ((double) lg[p * V + i] - lseg));
                }
                worst_kl = std::max(worst_kl, kl);
                worst    = std::max(worst, std::sqrt(d2 / std::max(r2, 1e-30)));
                if (ag != ac) {
                    (mc > tie ? bad : ties) += 1;
                    std::printf("  pos %zu: gpu %d, cpu %d (cpu margin %.4f)\n", p, ag, ac, mc);
                }
            }
            std::printf("next tokens: %zu positions, %d differ above the %.3g margin, %d near-ties; worst row rel %.3e; "
                        "KL(reference||gpu) max %.3e (bar %.3g); cpu %.1f s\n", tok.size(), bad, tie, ties, worst,
                        worst_kl, kl_max, tc);
            if (bad > 0 || worst_kl > kl_max) {
                std::printf("RESULT: FAIL\n");
                rc = 1;
            }
            if (mtp) {  // drafts (3, p_min 0) after every 16 inputs, the next input as `last`, on both
                co.mtp    = true;
                auto cpm  = q4::make_cpu_backend(*m, co);
                const int32_t sg = gpu->seq_new(), sc = cpm->seq_new();
                int    n_cmp = 0, n_same = 0;
                double pd = 0, tdr = 0;
                for (size_t p0 = 0; p0 + 17 <= tok.size(); p0 += 16) {
                    q4::seq_input in;
                    in.n      = 16;
                    in.tokens = tok.data() + p0;
                    q4::append_options o;
                    o.logits = q4::logits_mode::none;
                    gpu->append(sg, in, o);
                    cpm->append(sc, in, o);
                    std::vector<int32_t> dg, dc;
                    std::vector<float>   qg, qc;
                    const auto t0 = std::chrono::steady_clock::now();
                    gpu->draft_p(sg, tok[p0 + 16], 3, 0.0f, dg, qg);
                    tdr += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
                    cpm->draft_p(sc, tok[p0 + 16], 3, 0.0f, dc, qc);
                    ++n_cmp;
                    n_same += dg == dc ? 1 : 0;
                    for (size_t k = 0; k < qg.size() && k < qc.size(); ++k) {
                        pd = std::max(pd, (double) std::fabs(qg[k] - qc[k]));
                    }
                    std::printf("  drafts at %zu: gpu %d %d %d, cpu %d %d %d\n", p0 + 16, dg.size() > 0 ? dg[0] : -1,
                                dg.size() > 1 ? dg[1] : -1, dg.size() > 2 ? dg[2] : -1, dc.size() > 0 ? dc[0] : -1,
                                dc.size() > 1 ? dc[1] : -1, dc.size() > 2 ? dc[2] : -1);
                }
                std::printf("drafts: %d of %d rounds equal; p diff %.3e; gpu %.1f ms per 3-draft round\n", n_same,
                            n_cmp, pd, n_cmp ? 1e3 * tdr / n_cmp : 0.0);
                gpu->seq_free(sg);
            }
        }
        // speed: the prompt in one call (last row), then 32 single-token steps
        const int32_t s = gpu->seq_new();
        q4::seq_input in;
        in.n      = (int64_t) tok.size();
        in.tokens = tok.data();
        q4::append_options o;
        std::vector<float> out;
        o.logits_out = &out;
        auto t0      = std::chrono::steady_clock::now();
        gpu->append(s, in, o);
        const double tp = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        t0              = std::chrono::steady_clock::now();
        for (int i = 0; i < 32; ++i) {
            const int32_t t = tok[(size_t) i % tok.size()];
            in.n            = 1;
            in.tokens       = &t;
            gpu->append(s, in, o);
        }
        const double td = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        std::printf("gpu: prompt %.1f tok/s (%zu tokens), decode %.2f tok/s; teacher-forced all rows %.1f s\n",
                    (double) tok.size() / tp, tok.size(), 32.0 / td, tg);
    } catch (const std::exception & e) {
        std::fprintf(stderr, "q4_real_gpu: %s\n", e.what());
        return 2;
    }
    return rc;
}
