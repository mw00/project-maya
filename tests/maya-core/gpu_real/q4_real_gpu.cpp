// Project Maya - qwen4moe
//
// q4_real_gpu.cpp: the GPU backend (make_gpu_backend) against the CPU reference (make_cpu_backend) on a real model
// and the token ids of a real-file golden (tests/maya-core/real_oracle/NAME.q4o): teacher-forced logits of every
// position from both, the next token (argmax) compared, a mismatch counted only where the reference's top-two margin
// is above --tie (default 0.05 logits); with --mtp the MTP drafts of both after every 16 inputs; then the GPU's prompt
// and decode speed. --fast: the GPU's default paths (fast GEMV) instead of the canonical ones. Not a CTest; built by
// hand against a CUDA build (cmake ... -DMAYA_ENABLE_CUDA=ON -DQ4_CUDA_ARCHITECTURES=70 in build-cu):
//   g++ -O2 -std=c++17 -Imaya-core -Itests/maya-core tests/maya-core/gpu_real/q4_real_gpu.cpp build-cu/libq4_gpu.a
//       build-cu/libq4_core.a -lcudart -lpthread -ldl -o build-cu/q4_real_gpu
//
// usage: q4_real_gpu MODEL.gguf GOLDEN.q4o [--threads N] [--kv f16|f32] [--tie X] [--no-cpu] [--fast] [--mtp]
//                    [--ref FILE] [--decode N] [--steps N] [--kl X] [--speed-only] [--dump FILE]
// --dump FILE writes the GPU's logits rows ([n][V] floats after the two counts: the same layout as the reference
// file below, without its key) so that a run with the default paths can be compared against a canonical run's
// --ref FILE caches the CPU reference's logits (made on the first run). exit 1 on a failed check (RESULT: FAIL).
//
// The reference is the CPU backend's canonical FP32 arithmetic: its kernel lane (docs/maya-core/CPU_LANE.md) rounds
// every activation row to the weight type's 8-bit partner before the integer dot, which is llama.cpp's CPU backend
// arithmetic and not this engine's, so comparing against it measures that rounding and reads as a GPU defect.
// MAYA_Q4_CPU_LANE=off is set below unless the caller sets it (the lane itself: set it to avx2, avx512, ...).
// The run fails when a position's next token differs above --tie, or when its KL(reference || gpu) exceeds --kl.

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

// steps > 0: the tokens are appended `steps` at a time (a decode step of one, say), so that the rows a step of
// T <= 8 produces are compared as well; 0: one append of them all
std::vector<float> run(q4::backend & b, const std::vector<int32_t> & tok, q4::logits_mode mode, double * sec,
                       int steps = 0) {
    const int32_t s = b.seq_new();
    std::vector<float> out;
    const auto         t0 = std::chrono::steady_clock::now();
    if (steps <= 0) {
        q4::seq_input in;
        in.n      = (int64_t) tok.size();
        in.tokens = tok.data();
        q4::append_options o;
        o.logits     = mode;
        o.logits_out = &out;
        b.append(s, in, o);
    } else {
        for (size_t p = 0; p < tok.size(); p += (size_t) steps) {
            q4::seq_input in;
            in.n      = (int64_t) std::min<size_t>((size_t) steps, tok.size() - p);
            in.tokens = tok.data() + p;
            std::vector<float> part;  // this step's rows (the append fills its own output)
            q4::append_options o;
            o.logits     = mode;
            o.logits_out = &part;
            b.append(s, in, o);
            out.insert(out.end(), part.begin(), part.end());
        }
    }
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

// KL(p_ref || p_test) of the softmax of two logit rows
double kl_rows(const float * ref, const float * test, int64_t V) {
    double mr = -1e300, mt = -1e300;
    for (int64_t i = 0; i < V; ++i) {
        mr = std::max(mr, (double) ref[i]);
        mt = std::max(mt, (double) test[i]);
    }
    double zr = 0, zt = 0;
    for (int64_t i = 0; i < V; ++i) {
        zr += std::exp((double) ref[i] - mr);
        zt += std::exp((double) test[i] - mt);
    }
    double kl = 0;
    for (int64_t i = 0; i < V; ++i) {
        const double lr = (double) ref[i] - mr - std::log(zr), lt = (double) test[i] - mt - std::log(zt);
        kl += std::exp(lr) * (lr - lt);
    }
    return std::max(kl, 0.0);
}

// The cached reference's header (--ref FILE): everything its rows depend on, so a file another reference made (the
// kernel lane on, another KV type, thread count, step size or model) is refused and rebuilt, not compared.
struct ref_key {
    size_t  n       = 0;  // logits rows
    int64_t V       = 0;  // values of a row
    int64_t lane    = 0;  // 1: the CPU kernel lane rounds the activations (MAYA_Q4_CPU_LANE set to a lane)
    int64_t kv      = 0;  // 1 f16, 2 f32
    int64_t threads = 0;
    int64_t steps   = 0;  // the append size the rows were made with
    int64_t n_layer = 0, n_embd = 0, n_expert = 0;
};
constexpr int64_t k_ref_tag = 0x0004514du;  // "q4M" + 1: the header's shape (a file without it is refused)

// the CPU reference's logits rows, cached in a file (--ref FILE): the key above, then [n][V] floats. A file whose
// header differs is refused (false) and the caller makes the reference again.
bool ref_load(const std::string & path, const ref_key & k, std::vector<float> & out) {
    FILE * f = std::fopen(path.c_str(), "rb");
    if (f == nullptr) {
        return false;
    }
    int64_t hdr[10] = {};
    bool    ok      = std::fread(hdr, sizeof(hdr), 1, f) == 1;
    const int64_t want[10] = {k_ref_tag,           (int64_t) k.n, k.V,         k.lane,      k.kv,
                              k.threads,           k.steps,         k.n_layer, k.n_embd,    k.n_expert};
    if (ok) {
        for (int i = 0; i < 10; ++i) {
            ok = ok && hdr[i] == want[i];
        }
        if (!ok) {
            std::printf("ref: %s was made by another reference (header differs), rebuilt\n", path.c_str());
        }
    }
    if (ok) {
        out.resize(k.n * (size_t) k.V);
        ok = std::fread(out.data(), sizeof(float), out.size(), f) == out.size();
    }
    std::fclose(f);
    return ok;
}

void ref_save(const std::string & path, const ref_key & k, const std::vector<float> & lc) {
    FILE * f = std::fopen(path.c_str(), "wb");
    if (f == nullptr) {
        return;
    }
    const int64_t hdr[10] = {k_ref_tag, (int64_t) k.n, k.V, k.lane, k.kv, k.threads, k.steps, k.n_layer, k.n_embd,
                             k.n_expert};
    std::fwrite(hdr, sizeof(hdr), 1, f);
    std::fwrite(lc.data(), sizeof(float), lc.size(), f);
    std::fclose(f);
}

// the GPU's logits rows (--dump FILE): [n][V] floats after the two counts, so that two runs' rows compare without a
// reference (the lane's prefix A/B: the default paths against the canonical ones at the same inputs)
void dump_save(const std::string & path, size_t n, int64_t V, const std::vector<float> & lg) {
    FILE * f = std::fopen(path.c_str(), "wb");
    if (f == nullptr) {
        std::printf("dump: cannot write %s\n", path.c_str());
        return;
    }
    const int64_t hdr[2] = { (int64_t) n, V };
    std::fwrite(hdr, sizeof(hdr), 1, f);
    std::fwrite(lg.data(), sizeof(float), lg.size(), f);
    std::fclose(f);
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
    double      kl_gate = 0;     // --kl: the most KL(reference || gpu) a position may reach and still pass
    bool        cpu_on  = true;
    bool        fast    = false;  // the default paths (fast GEMV) instead of the canonical ones (--repeatable)
    bool        mtp     = false;  // the MTP block on both; drafts compared after every 16 inputs
    std::string ref;              // --ref FILE: the CPU reference's logits cached there (made when missing)
    std::string dump;             // --dump FILE: the GPU's logits rows there (for the A/B against a canonical run)
    int         n_dec   = 64;     // --decode N: single-token steps timed
    int         steps   = 0;      // --steps N: the goldens appended N tokens at a time (0: one append)
    bool        speed_only = false;
    for (int i = 3; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--ref" && i + 1 < argc) {
            ref = argv[++i];
        } else if (a == "--steps" && i + 1 < argc) {
            steps = std::max(0, std::atoi(argv[++i]));
        } else if (a == "--decode" && i + 1 < argc) {
            n_dec = std::max(1, std::atoi(argv[++i]));
        } else if (a == "--threads" && i + 1 < argc) {
            threads = std::atoi(argv[++i]);
        } else if (a == "--kv" && i + 1 < argc) {
            kv = argv[++i];
        } else if (a == "--tie" && i + 1 < argc) {
            tie = std::atof(argv[++i]);
        } else if (a == "--kl" && i + 1 < argc) {
            kl_gate = std::atof(argv[++i]);
        } else if (a == "--fast") {
            fast = true;
        } else if (a == "--mtp") {
            mtp = true;
        } else if (a == "--speed-only") {  // only the speed runs (for a profiler)
            speed_only = true;
            cpu_on     = false;
        } else if (a == "--dump" && i + 1 < argc) {
            dump = argv[++i];
        } else if (a == "--no-cpu") {
            cpu_on = false;
        }
    }
    int fail = 0;
    if (!(kl_gate > 0)) {  // unset: the bar of the path taken, tight on the canonical one
        kl_gate = fast ? 1e-2 : 1e-9;
    }
    // The reference is the CPU backend's canonical FP32 arithmetic unless the caller picks a lane: the kernel lane
    // rounds every activation row to the weight type's 8-bit partner format (llama.cpp's CPU arithmetic, not this
    // engine's), and a comparison against it measures that rounding, not the GPU (docs/maya-core/CPU_LANE.md).
#ifdef _WIN32
    if (!std::getenv("MAYA_Q4_CPU_LANE")) _putenv_s("MAYA_Q4_CPU_LANE", "off");
#else
    setenv("MAYA_Q4_CPU_LANE", "off", 0);
#endif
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
        std::printf("%s: %zu tokens; %s\n", argv[2], tok.size(), gpu->info().description.c_str());
        const std::vector<float> lg = speed_only ? std::vector<float>() : run(*gpu, tok, q4::logits_mode::all, &tg, steps);
        if (!dump.empty() && lg.size() == tok.size() * (size_t) V) {
            dump_save(dump, tok.size(), V, lg);
        }
        if (cpu_on) {
            q4::cpu_backend_options co;
            co.n_threads = threads;
            co.n_ctx     = 4096;
            co.n_seq_max = 1;
            std::vector<float> lc;
            ref_key            rk;
            rk.n        = tok.size();
            rk.V        = V;
            rk.lane     = std::strcmp(std::getenv("MAYA_Q4_CPU_LANE"), "off") == 0 ? 0 : 1;
            rk.kv       = kv == "f32" ? 2 : 1;
            rk.threads  = threads;
            rk.steps    = steps;
            rk.n_layer  = (int64_t) m->hp().n_layer;
            rk.n_embd   = (int64_t) m->hp().n_embd;
            rk.n_expert = (int64_t) m->hp().n_expert;
            if (ref.empty() || !ref_load(ref, rk, lc)) {
                auto cpu = q4::make_cpu_backend(*m, co);
                lc       = run(*cpu, tok, q4::logits_mode::all, &tc, steps);
                if (!ref.empty() && lc.size() == tok.size() * (size_t) V) {
                    ref_save(ref, rk, lc);
                }
            }
            if (lg.size() != tok.size() * (size_t) V || lc.size() != lg.size()) {
                std::printf("logits rows: gpu %zu, cpu %zu values, %zu expected\nRESULT: FAIL\n", lg.size(), lc.size(),
                            tok.size() * (size_t) V);
                return 1;
            }
            int    bad = 0, ties = 0;
            double worst = 0, kl_sum = 0, kl_max = 0;
            for (size_t p = 0; p < tok.size(); ++p) {
                float      mg = 0, mc = 0;
                const int  ag = argmax(lg.data() + p * V, V, &mg), ac = argmax(lc.data() + p * V, V, &mc);
                double     d2 = 0, r2 = 0;
                for (int64_t i = 0; i < V; ++i) {
                    const double d = (double) lg[p * V + i] - lc[p * V + i];
                    d2 += d * d;
                    r2 += (double) lc[p * V + i] * lc[p * V + i];
                }
                worst          = std::max(worst, std::sqrt(d2 / std::max(r2, 1e-30)));
                const double k = kl_rows(lc.data() + p * V, lg.data() + p * V, V);
                kl_sum += k;
                kl_max = std::max(kl_max, k);
                if (ag != ac) {
                    (mc > tie ? bad : ties) += 1;
                    std::printf("  pos %zu: gpu %d, cpu %d (cpu margin %.4f)\n", p, ag, ac, mc);
                }
            }
            std::printf("next tokens: %zu positions, %d differ above the %.3g margin, %d near-ties; worst row rel %.3e; "
                        "KL mean %.3e max %.3e (gate %.3g); cpu %.1f s\n", tok.size(), bad, tie, ties, worst,
                        kl_sum / (double) tok.size(), kl_max, kl_gate, tc);
            if (kl_max > kl_gate) {
                std::printf("KL: max %.3e is above the gate %.3g\n", kl_max, kl_gate);
            }
            if (bad > 0 || kl_max > kl_gate) {
                std::printf("RESULT: FAIL\n");
                fail = 1;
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
                if (n_same < n_cmp) {
                    std::printf("RESULT: FAIL (drafts)\n");
                    fail = 1;
                }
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
        for (int i = 0; i < n_dec; ++i) {
            const int32_t t = tok[(size_t) i % tok.size()];
            in.n            = 1;
            in.tokens       = &t;
            gpu->append(s, in, o);
        }
        const double td = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        std::printf("gpu: prompt %.1f tok/s (%zu tokens), decode %.2f tok/s (%.2f ms/token); teacher-forced all rows "
                    "%.1f s\n", (double) tok.size() / tp, tok.size(), n_dec / td, 1e3 * td / n_dec, tg);
    } catch (const std::exception & e) {
        std::fprintf(stderr, "q4_real_gpu: %s\n", e.what());
        return 2;
    }
    if (fail == 0) {
        std::printf("RESULT: PASS\n");
    }
    return fail;
}
