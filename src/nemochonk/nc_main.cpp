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
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&]() -> std::string { return i + 1 < argc ? argv[++i] : ""; };
        if (a == "--model") path = next();
        else if (a == "--ids") ids_s = next();
        else if (a == "--threads") threads = std::atoi(next().c_str());
        else { std::fprintf(stderr, "maya-nemochonk: unknown argument %s\n", a.c_str()); return 2; }
    }
    if (path.empty() || ids_s.empty()) {
        std::fprintf(stderr, "usage: maya-nemochonk --model M.gguf --ids 1,2,3 [--threads N]\n");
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
        nc::cpu_options co;
        co.n_threads = threads;
        auto be = nc::make_cpu_backend(*m, co);
        const int32_t s = be->seq_new();
        std::vector<float> lg;
        q4::append_options ao;
        ao.logits = q4::logits_mode::all;
        ao.logits_out = &lg;
        q4::seq_input in;
        in.n = (int64_t) ids.size();
        in.tokens = ids.data();
        be->append(s, in, ao);
        const double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        const int64_t nv = hp.n_vocab;
        for (size_t r = 0; r < ids.size(); ++r) {
            const float * l = lg.data() + r * nv;
            std::vector<int> o((size_t) nv);
            std::iota(o.begin(), o.end(), 0);
            std::partial_sort(o.begin(), o.begin() + 8, o.end(), [&](int a, int b) { return l[a] > l[b]; });
            std::printf("row %zu", r);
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
