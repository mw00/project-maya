// Project Maya - nemochonk
//
// maya-nemochonk: NemoChonk (Mistral 5 Nano / Flash) on Maya.
//   maya-nemochonk --serve --model M [--max-context N] [--reserve-gb G] [--cpu]
//                                          the server's stdio protocol (docs/qwen4moe/PROTOCOL.md, q4_serve)
//   maya-nemochonk --model M --ids 1,2,3   the top 8 logits of every row, as the llama.cpp oracle prints them
//   maya-nemochonk --model M --ids ... --gpu --gen N   a speed run: the prompt, then N greedy tokens

#include "nc_backend.h"
#include "nc_model.h"
#include "q4_serve.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <numeric>
#include <string>
#include <vector>

static const char * k_usage =
    "maya-nemochonk - the NemoChonk (Mistral 5 Nano) engine of Project Maya\n"
    "usage: maya-nemochonk --serve --model <file.gguf> [options]   the server's stdio protocol\n"
    "       maya-nemochonk --model <file.gguf> --ids 1,2,3 [--gpu] [--gen N]   checks and speed runs\n"
    "  --model F, -m F, --gguf F   the GGUF\n"
    "  --max-context N, --ctx N    the context (default 32768 with --serve, 8192 otherwise)\n"
    "  --reserve-gb G              VRAM left free on the card (default 2.5)\n"
    "  --slots N                   expert slots in VRAM at most (default: what fits)\n"
    "  --cpu                       the CPU reference instead of the GPU (--serve); --threads N its threads\n"
    "  --parallel N                accepted, 1 only (one conversation at a time)\n";

int main(int argc, char ** argv) {
    std::string path, ids_s;
    int threads = 0;
    bool gpu = false, serve = false, cpu = false;
    int64_t ctx = 0, slots = 0, gen = 0;
    double reserve_gb = -1.0;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&]() -> std::string { return i + 1 < argc ? argv[++i] : ""; };
        if (a == "--model" || a == "-m" || a == "--gguf") path = next();
        else if (a == "--ids") ids_s = next();
        else if (a == "--threads") threads = std::atoi(next().c_str());
        else if (a == "--gpu") gpu = true;
        else if (a == "--cpu") cpu = true;
        else if (a == "--serve") serve = true;
        else if (a == "--ctx" || a == "--max-context") ctx = std::atoll(next().c_str());
        else if (a == "--slots") slots = std::atoll(next().c_str());
        else if (a == "--gen") gen = std::atoll(next().c_str());
        else if (a == "--reserve-gb") reserve_gb = std::atof(next().c_str());
        else if (a == "--parallel") {
            if (std::atoi(next().c_str()) > 1) {
                std::fprintf(stderr, "maya-nemochonk: --parallel: one conversation at a time for now, 1 used\n");
            }
        } else if (a == "--vram-reserve-mib" || a == "--expert-cache" || a == "--kv-streaming" || a == "--kv-resident" ||
                   a == "--dflash" || a == "--prefill" || a == "--layer-split" || a == "--gpus" || a == "--kv") {
            // (a GLM engine's flags the Models page may write into a config it has no branch for: PROTOCOL.md 1.1)
            const std::string v = next();
            std::fprintf(stderr, "maya-nemochonk: %s %s: not this engine's flag, ignored\n", a.c_str(), v.c_str());
        } else if (a == "--version") {
            std::printf("maya-nemochonk %s\n", q4::engine_version());
            return 0;
        } else if (a == "--help" || a == "-h") {
            std::printf("%s", k_usage);
            return 0;
        } else {
            std::fprintf(stderr, "maya-nemochonk: unknown argument %s\n%s", a.c_str(), k_usage);
            return 2;
        }
    }
    if (path.empty() || (ids_s.empty() && !serve)) {
        std::fprintf(stderr, "%s", k_usage);
        return 2;
    }
    if (serve) {
#if defined(NC_WITH_GPU)
        gpu = !cpu;
#else
        gpu = false;
#endif
    }
    if (ctx <= 0) {
        ctx = serve ? 32768 : 8192;
    }
    if (serve) {
        std::setvbuf(stderr, nullptr, _IONBF, 0);
        try {
            auto m = nc::model::load(path);
            const nc::hparams & hp = m->hp();
            std::fprintf(stderr, "maya-nemochonk: %s - %u layers, %u experts (%u used), vocab %u\n", hp.name.c_str(),
                         hp.n_layer, hp.n_expert, hp.n_expert_used, hp.n_vocab);
            std::unique_ptr<q4::backend> be;
            std::string kv = "f32";
            if (gpu) {
#if defined(NC_WITH_GPU)
                nc::gpu_options go;
                go.n_ctx = ctx;
                go.max_slots = slots;
                if (reserve_gb >= 0.0) {
                    go.vram_reserve = (uint64_t) (reserve_gb * 1073741824.0);
                }
                be = nc::make_gpu_backend(*m, go);
                kv = "q8";
#endif
            } else {
                nc::cpu_options co;
                co.n_threads = threads;
                co.n_ctx = ctx;
                be = nc::make_cpu_backend(*m, co);
            }
            std::fprintf(stderr, "maya-nemochonk: %s\n", be->info().description.c_str());
            std::vector<std::string> odd;
            const q4::vocab_facts vf = q4::vocab_facts_of(m->file(), &odd);
            std::vector<int32_t> ends;
            for (const int32_t id : q4::default_end_ids(vf, &odd)) {
                if (id >= 0 && (uint32_t) id < hp.n_vocab) {
                    ends.push_back(id);
                }
            }
            for (const std::string & n : odd) {
                std::fprintf(stderr, "maya-nemochonk: %s\n", n.c_str());
            }
            q4::serve_options so;
            so.arch = "mistral5";
            so.kv = kv;
            so.spec = "off";
            so.path = gpu ? "vram+map" : "map";
            so.n_ctx = std::min<int64_t>(ctx, be->info().n_ctx);
            so.prefill_chunk = 1024;
            so.end_ids = ends;
            for (size_t i = 0; i < vf.tokens.size(); ++i) {
                if (vf.tokens[i] == "[INST]") {
                    so.turn_id = (int32_t) i;  // the user turn: restore points at the prompt's turns
                    break;
                }
            }
            const char * wd = std::getenv("MAYA_Q4_WATCHDOG_S");
            so.watchdog_s = wd ? std::atof(wd) : 1800.0;
#if defined(NC_WITH_GPU)
            if (gpu) {
                // the GPU map's line, before the session's start lines (the server reads it until READY)
                const std::string vl = nc::gpu_vram_line(*be);
                if (!vl.empty()) {
                    std::printf("%s\n", vl.c_str());
                    std::fflush(stdout);
                }
            }
#endif
            q4::serve_session sess(*be, so, std::cin, std::cout, std::cerr);
            return sess.run();
        } catch (const std::exception & e) {
            std::fprintf(stderr, "maya-nemochonk: %s\n", e.what());
            return 1;
        }
    }
    try {
        const auto t0 = std::chrono::steady_clock::now();
        auto m = nc::model::load(path);
        const nc::hparams & hp = m->hp();
        std::fprintf(stderr, "maya-nemochonk: %s - %u layers, %u embd, %u experts (%u used), vocab %u; experts %.1f GiB, "
                     "the rest %.1f GiB\n", hp.name.c_str(), hp.n_layer, hp.n_embd, hp.n_expert, hp.n_expert_used,
                     hp.n_vocab, m->expert_bytes() / 1073741824.0, m->dense_bytes() / 1073741824.0);
        std::vector<int32_t> ids;
        for (char * p = std::strtok(&ids_s[0], ","); p; p = std::strtok(nullptr, ",")) ids.push_back(std::atoi(p));
        std::unique_ptr<q4::backend> be;
        if (gpu) {
#if defined(NC_WITH_GPU)
            nc::gpu_options go;
            go.n_ctx = std::max<int64_t>(ctx, (int64_t) ids.size());
            go.max_slots = slots;
            be = nc::make_gpu_backend(*m, go);
#else
            std::fprintf(stderr, "maya-nemochonk: built without a GPU backend\n");
            return 2;
#endif
        } else {
            nc::cpu_options co;
            co.n_threads = threads;
            be = nc::make_cpu_backend(*m, co);
        }
        std::fprintf(stderr, "maya-nemochonk: %s\n", be->info().description.c_str());
        const int32_t s = be->seq_new();
        if (gen > 0) {
            // a speed run: the prompt (PP), then gen greedy tokens one at a time (TG)
            using clk = std::chrono::steady_clock;
            std::vector<float> lg1;
            std::vector<int32_t> am;
            q4::append_options ao;
            ao.logits = q4::logits_mode::last;
            ao.logits_out = &lg1;
            ao.argmax_out = &am;
            q4::seq_input in;
            in.n = (int64_t) ids.size();
            in.tokens = ids.data();
            const auto c0 = be->counters();
            const auto p0 = clk::now();
            be->append(s, in, ao);
            const double pp = std::chrono::duration<double>(clk::now() - p0).count();
            const auto c1 = be->counters();
            std::vector<int32_t> out;
            const auto g0 = clk::now();
            for (int64_t i = 0; i < gen; ++i) {
                int32_t tok = am[0];
                out.push_back(tok);
                in.n = 1;
                in.tokens = &tok;
                be->append(s, in, ao);
            }
            const double tg = std::chrono::duration<double>(clk::now() - g0).count();
            const auto c2 = be->counters();
            std::printf("tokens");
            for (int32_t t : out) std::printf(" %d", t);
            std::printf("\n");
            auto rate = [](const q4::backend_counters & a, const q4::backend_counters & b) {
                return b.expert_lookups > a.expert_lookups
                           ? 100.0 * (double) (b.expert_hits - a.expert_hits) / (double) (b.expert_lookups - a.expert_lookups)
                           : 0.0;
            };
            std::fprintf(stderr, "maya-nemochonk: PP %zu tokens in %.2f s = %.1f tok/s (expert hits %.1f%%); "
                         "TG %lld tokens in %.2f s = %.2f tok/s (expert hits %.1f%%)\n", ids.size(), pp,
                         ids.size() / pp, rate(c0, c1), (long long) gen, tg, gen / tg, rate(c1, c2));
            return 0;
        }
        std::vector<float> lg;
        // NC_LAST=n: the rows of the last n inputs only (the ones before without logits)
        const size_t last = std::getenv("NC_LAST") ? std::min(ids.size(), (size_t) std::atoi(std::getenv("NC_LAST")))
                                                   : ids.size();
        const size_t first = ids.size() - last;
        if (first > 0) {
            q4::append_options a0;
            a0.logits = q4::logits_mode::none;
            q4::seq_input i0;
            i0.n = (int64_t) first;
            i0.tokens = ids.data();
            be->append(s, i0, a0);
        }
        q4::append_options ao;
        ao.logits = q4::logits_mode::all;
        ao.logits_out = &lg;
        q4::seq_input in;
        in.n = (int64_t) last;
        in.tokens = ids.data() + first;
        be->append(s, in, ao);
        const double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        const int64_t nv = hp.n_vocab;
        for (size_t r = 0; r < last; ++r) {
            const float * l = lg.data() + r * nv;
            std::vector<int> o((size_t) nv);
            std::iota(o.begin(), o.end(), 0);
            std::partial_sort(o.begin(), o.begin() + 8, o.end(), [&](int a, int b) { return l[a] > l[b]; });
            std::printf("row %zu", first + r);
            for (int k = 0; k < 8; ++k) std::printf(" %d:%.4f", o[k], l[o[k]]);
            std::printf("\n");
        }
        std::fprintf(stderr, "maya-nemochonk: %.1f s\n", secs);
    } catch (const std::exception & e) {
        std::fprintf(stderr, "maya-nemochonk: %s\n", e.what());
        return 1;
    }
    return 0;
}
