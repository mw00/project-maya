// Project Maya - nemochonk
//
// maya-nemochonk: NemoChonk (Mistral 5 Nano / Flash) on Maya. For now the checks:
//   maya-nemochonk --model M --ids 1,2,3   the top 8 logits of every row, as the llama.cpp oracle prints them

#include "nc_backend.h"
#include "nc_model.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <string>
#include <vector>

int main(int argc, char ** argv) {
    std::string path, ids_s;
    int threads = 0;
    bool gpu = false;
    int64_t ctx = 8192, slots = 0, gen = 0;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&]() -> std::string { return i + 1 < argc ? argv[++i] : ""; };
        if (a == "--model") path = next();
        else if (a == "--ids") ids_s = next();
        else if (a == "--threads") threads = std::atoi(next().c_str());
        else if (a == "--gpu") gpu = true;
        else if (a == "--ctx") ctx = std::atoll(next().c_str());
        else if (a == "--slots") slots = std::atoll(next().c_str());
        else if (a == "--gen") gen = std::atoll(next().c_str());
        else { std::fprintf(stderr, "maya-nemochonk: unknown argument %s\n", a.c_str()); return 2; }
    }
    if (path.empty() || ids_s.empty()) {
        std::fprintf(stderr, "usage: maya-nemochonk --model M.gguf --ids 1,2,3 [--threads N] [--gpu [--ctx N] [--slots N]]\n");
        return 2;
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
