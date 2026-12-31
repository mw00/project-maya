// Project Maya - qwen4moe
//
// q4_real_tiers.cpp: the memory side of the GPU backend (q4_dev_tiers.h) on a real model and the tokens of a real-file
// golden (tests/maya-core/real_oracle/NAME.q4o). A reference run with every weight in VRAM (prompt rows, logits all,
// then greedy decode), then the same run under each memory setting (the environment knobs of q4_dev_tiers.h: every
// routed expert in VRAM but read through its table, part
// of the routed experts in VRAM and the rest in pinned RAM read in place, the drive tier, a forced small VRAM budget,
// the KV pages in RAM): every row and token must equal the reference's bit for bit; prompt and decode speeds of each.
// Not a CTest; built by hand against a CUDA build (as q4_real_gpu.cpp):
//   g++ -O2 -std=c++17 -Imaya-core -Itests/maya-core tests/maya-core/gpu_real/q4_real_tiers.cpp build-cu/libq4_gpu.a
//       build-cu/libq4_core.a -lcudart -lpthread -ldl -o build-cu/q4_real_tiers
//
// usage: q4_real_tiers MODEL.gguf GOLDEN.q4o [--kv f16|q8|f32] [--prompt N] [--dec N] [--fast] [--only NAME]...
//                      [--vs KV]
// Prints one line per setting and "RESULT: ok" when every setting equals the reference; --vs KV: the next tokens of
// a reference run with another KV type, against the first.
//
//        q4_real_tiers --same-bits [--only CASE] [--gguf-dir DIR] [--gguf NAME] [--lean]
// The cases of tests/maya-core/gpu/q4t_same_bits.h (placement by use, the drafter block's K/V-only step, the draft
// head's prefix, RAM-held experts computed by the host) on the device, on models the test writes itself and the
// tiny GGUF models of DIR (default bench/qwen4moe); needs no model file. Add -Itests/maya-core/gpu to the build line.

#include "q4_backend.h"
#include "q4_dev.h"
#include "q4_model.h"
#include "q4o.h"
#include "gpu/q4t_same_bits.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

namespace {

const char * const k_env[] = {"MAYA_Q4_GPU_VRAM_MIB", "MAYA_Q4_GPU_EXPERTS_VRAM", "MAYA_Q4_GPU_EXPERTS_RAM",
                              "MAYA_Q4_GPU_KV_RAM", "MAYA_Q4_GPU_EXPERT_TABLES"};
constexpr int k_n_env = (int) (sizeof k_env / sizeof k_env[0]);

int argmax(const float * r, int64_t V) {
    int a = 0;
    for (int64_t i = 1; i < V; ++i) {
        a = r[i] > r[a] ? (int) i : a;
    }
    return a;
}

struct result {
    std::vector<float>   rows;
    std::vector<int32_t> toks;
    double               t_prompt = 0, t_dec = 0;
    std::string          desc;
    uint64_t             lookups = 0, hits = 0;
};

result run(const q4::model & m, const std::vector<int32_t> & p, int n_dec, const std::string & kv, bool fast) {
    q4::gpu_backend_options go;
    go.n_ctx      = 4096;
    go.n_seq_max  = 1;
    go.kv_type    = kv;
    go.repeatable = !fast;
    auto          b = q4::make_gpu_backend(m, go);
    const int64_t V = m.hp().n_vocab;
    result        r;
    r.desc          = b->info().description;
    const int32_t s = b->seq_new();
    q4::seq_input in;
    in.n      = (int64_t) p.size();
    in.tokens = p.data();
    q4::append_options o;
    o.logits     = q4::logits_mode::all;
    o.logits_out = &r.rows;
    auto t0      = std::chrono::steady_clock::now();
    b->append(s, in, o);
    r.t_prompt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    int32_t            t = argmax(r.rows.data() + r.rows.size() - (size_t) V, V);
    std::vector<float> row;
    t0 = std::chrono::steady_clock::now();
    for (int k = 0; k < n_dec; ++k) {
        r.toks.push_back(t);
        q4::seq_input one;
        one.n      = 1;
        one.tokens = &t;
        q4::append_options od;
        od.logits     = q4::logits_mode::last;
        od.logits_out = &row;
        b->append(s, one, od);
        r.rows.insert(r.rows.end(), row.begin(), row.end());
        t = argmax(row.data(), V);
    }
    r.t_dec   = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    r.lookups = b->counters().expert_lookups;
    r.hits    = b->counters().expert_hits;
    return r;
}

struct setting {
    const char * name;
    const char * env[k_n_env];  // values of k_env (nullptr: unset)
};

}  // namespace

int main(int argc, char ** argv) {
    if (argc >= 2 && std::string(argv[1]) == "--same-bits") {
        bool                skip_no_dev = false;
        std::vector<char *> fwd;
        fwd.push_back(argv[0]);
        for (int i = 2; i < argc; ++i) {
            if (std::string(argv[i]) == "--skip-if-no-device") {
                skip_no_dev = true;
            } else {
                fwd.push_back(argv[i]);
            }
        }
        if (skip_no_dev) {
            try {
                auto ops = q4::make_gpu_dev_ops(q4::gpu_backend_options{});
                if (!ops || ops->n_devices() <= 0) {
                    std::printf("q4_real_tiers --same-bits: skipped (no GPU device available)\n");
                    return 77;
                }
            } catch (const std::exception & e) {
                std::printf("q4_real_tiers --same-bits: skipped (%s)\n", e.what());
                return 77;
            }
        }
        return q4sb::run_all((int) fwd.size(), fwd.data(), 1, 2);  // (a device is fast: every setting)
    }
    if (argc < 3) {
        std::fprintf(stderr, "usage: q4_real_tiers MODEL.gguf GOLDEN.q4o [--kv f16|q8|f32] [--prompt N] [--dec N] "
                             "[--fast] [--only NAME]... [--vs KV]\n");
        return 2;
    }
    std::string              kv    = "f16";
    int                      n_p   = 0, n_dec = 32;
    bool                     fast  = false;
    std::vector<std::string> only;
    std::string              vs;  // another KV type: the next-token agreement of its reference run
    for (int i = 3; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--kv" && i + 1 < argc) {
            kv = argv[++i];
        } else if (a == "--prompt" && i + 1 < argc) {
            n_p = std::atoi(argv[++i]);
        } else if (a == "--dec" && i + 1 < argc) {
            n_dec = std::atoi(argv[++i]);
        } else if (a == "--fast") {
            fast = true;
        } else if (a == "--only" && i + 1 < argc) {
            only.push_back(argv[++i]);
        } else if (a == "--vs" && i + 1 < argc) {
            vs = argv[++i];
        }
    }
    const setting all[] = {
        {"tables", {nullptr, nullptr, nullptr, nullptr, "1"}},  // every expert in VRAM, read through the tables
        {"vram50", {nullptr, "50", nullptr, nullptr, nullptr}},
        {"vram10", {nullptr, "10", nullptr, nullptr, nullptr}},
        {"cap8g", {"8192", nullptr, nullptr, nullptr, nullptr}},  // a forced small VRAM budget: 8 GiB for everything
        {"kvram", {nullptr, "50", nullptr, "1", nullptr}},
        {"drive", {nullptr, "10", "50", nullptr, nullptr}},  // 10 % VRAM, 45 % RAM, 45 % read from the drive
    };
    try {
        auto                 m   = q4::model::load(argv[1]);
        const int64_t        V   = m->hp().n_vocab;
        std::vector<int32_t> tok = q4o::read(argv[2]).at("tokens").i32();
        if (n_p > 0 && (size_t) n_p < tok.size()) {
            tok.resize((size_t) n_p);
        }
        for (const char * e : k_env) {
            q4sb::env_set(e, nullptr);
        }
        const result ref = run(*m, tok, n_dec, kv, fast);
        std::printf("reference (every weight in VRAM), %s KV: %zu prompt tokens %.1f tok/s, decode %.2f tok/s\n  %s\n",
                    kv.c_str(), tok.size(), (double) tok.size() / ref.t_prompt, n_dec / ref.t_dec, ref.desc.c_str());
        if (!vs.empty()) {  // the prompt's next tokens and the greedy tokens of another KV type
            const result o    = run(*m, tok, n_dec, vs, fast);
            int          diff = 0;
            for (size_t p = 0; p < tok.size(); ++p) {
                diff += argmax(o.rows.data() + p * V, V) != argmax(ref.rows.data() + p * V, V) ? 1 : 0;
            }
            size_t same = 0;
            while (same < o.toks.size() && o.toks[same] == ref.toks[same]) {
                ++same;
            }
            std::printf("%s KV vs %s KV: %d of %zu prompt next tokens differ; the first %zu of %d greedy tokens agree; "
                        "%s: prompt %.1f tok/s, decode %.2f tok/s\n",
                        kv.c_str(), vs.c_str(), diff, tok.size(), same, n_dec, vs.c_str(),
                        (double) tok.size() / o.t_prompt, n_dec / o.t_dec);
        }
        int bad = 0;
        for (const setting & s : all) {
            if (!only.empty() && std::find(only.begin(), only.end(), std::string(s.name)) == only.end()) {
                continue;
            }
            for (int k = 0; k < k_n_env; ++k) {
                if (s.env[k]) {
                    q4sb::env_set(k_env[k], s.env[k]);
                } else {
                    q4sb::env_set(k_env[k], nullptr);
                }
            }
            const result r     = run(*m, tok, n_dec, kv, fast);
            const bool   same  = r.rows == ref.rows && r.toks == ref.toks;
            size_t       first = 0;
            while (first < r.rows.size() && first < ref.rows.size() && r.rows[first] == ref.rows[first]) {
                ++first;
            }
            bad += same ? 0 : 1;
            std::printf("%-8s %s: prompt %.1f tok/s, decode %.2f tok/s, ring %llu lookups %llu hits%s\n  %s\n", s.name,
                        same ? "equal" : "DIFFERS", (double) tok.size() / r.t_prompt, n_dec / r.t_dec,
                        (unsigned long long) r.lookups, (unsigned long long) r.hits,
                        same ? "" : (" (first at row " + std::to_string(first / (size_t) V) + ")").c_str(),
                        r.desc.c_str());
        }
        for (const char * e : k_env) {
            q4sb::env_set(e, nullptr);
        }
        std::printf("RESULT: %s\n", bad ? "FAIL" : "ok");
        return bad ? 1 : 0;
    } catch (const std::exception & e) {
        std::fprintf(stderr, "q4_real_tiers: %s\n", e.what());
        return 1;
    }
}
