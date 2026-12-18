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
#include <cmath>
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
    "  --parallel N                accepted, 1 only (one conversation at a time)\n"
    "  --mtp F                     the MTP head's GGUF (tools/nemochonk_mtp_gguf.py; GPU): drafts for the decode\n"
    "  --spec N                    inputs a drafting round checks (the pending token and N - 1 drafts; default 4)\n"
    "  --spec-min-p P              a draft's confidence floor (default 0)\n";

int main(int argc, char ** argv) {
    std::string path, ids_s, mtp_path;
    int spec = 4;
    float spec_min_p = 0.0f;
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
        else if (a == "--mtp") mtp_path = next();
        else if (a == "--spec") spec = std::max(1, std::min(8, std::atoi(next().c_str())));
        else if (a == "--spec-min-p") spec_min_p = (float) std::atof(next().c_str());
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
            if (!mtp_path.empty() && gpu) {
                m->load_mtp(mtp_path);
            }
            const nc::hparams & hp = m->hp();
            std::fprintf(stderr, "maya-nemochonk: %s - %u layers%s, %u experts (%u used), vocab %u\n", hp.name.c_str(),
                         hp.n_layer, m->has_mtp() ? " and the MTP head" : "", hp.n_expert, hp.n_expert_used,
                         hp.n_vocab);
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
            if (be->info().mtp && spec > 1) {
                so.spec = "mtp";
                so.mtp = true;
                so.draft.mtp = true;
                so.draft.window = spec;
                so.draft.min_p = spec_min_p;
            }
            so.path = gpu ? "vram+map" : "map";
            so.n_ctx = std::min<int64_t>(ctx, be->info().n_ctx);
            so.prefill_chunk = 4096;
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
        if (!mtp_path.empty() && gpu) {
            m->load_mtp(mtp_path);
        }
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
        if (std::getenv("NC_WKTEST")) {
            // the verify window's cut: [x y z] verified, cut to keep, then w; against x (.. y) and w appended plainly
            std::vector<float> l1, l2;
            q4::append_options an;
            an.logits = q4::logits_mode::none;
            q4::seq_input in;
            in.n = (int64_t) ids.size() - 4;
            in.tokens = ids.data();
            be->append(s, in, an);
            const int64_t len0 = be->seq_len(s);
            const int32_t * xyz = ids.data() + ids.size() - 4;
            const int32_t w = ids.back();
            for (int keep = 1; keep <= 3; ++keep) {
                const q4::restore_point rp = be->rp_take(s);
                std::vector<float> rows;
                q4::append_options av;
                av.logits = q4::logits_mode::all;
                av.logits_out = &rows;
                av.verify_window = std::atoi(std::getenv("NC_WKTEST")) == 1;
                if (std::atoi(std::getenv("NC_WKTEST")) == 3) {
                    av.logits = q4::logits_mode::none;
                }
                in.n = 3;
                in.tokens = xyz;
                be->append(s, in, av);
                if (av.verify_window) {
                    be->window_keep(s, len0 + keep);
                } else if (keep < 3) {
                    continue;
                }
                q4::append_options al;
                al.logits = q4::logits_mode::last;
                al.logits_out = &l1;
                in.n = 1;
                in.tokens = &w;
                be->append(s, in, al);
                be->seq_restore(s, rp.id);
                in.n = keep;
                in.tokens = xyz;
                be->append(s, in, an);
                al.logits_out = &l2;
                in.n = 1;
                in.tokens = &w;
                be->append(s, in, al);
                be->seq_restore(s, rp.id);
                be->rp_free(rp.id);
                double md = 0;
                for (size_t i = 0; i < l1.size(); ++i) md = std::max(md, (double) std::fabs(l1[i] - l2[i]));
                const size_t a1 = std::max_element(l1.begin(), l1.end()) - l1.begin();
                const size_t a2 = std::max_element(l2.begin(), l2.end()) - l2.begin();
                std::printf("keep %d: max |diff| %.4f, top %zu / %zu\n", keep, md, a1, a2);
            }
            return 0;
        }
        if (gen > 0) {
            // a speed run: the prompt (PP), then gen greedy tokens one at a time (TG)
            using clk = std::chrono::steady_clock;
            std::vector<float> lg1;
            std::vector<int32_t> am;
            q4::append_options ao;
            ao.logits = q4::logits_mode::last;
            const bool dev_am = be->info().fast_greedy_argmax;  // the argmax alone, as the server asks for it
            ao.logits_out = dev_am ? nullptr : &lg1;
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
            int64_t rounds = 0, drafted = 0, kept = 0;
            if (be->info().mtp && spec > 1) {
                // greedy drafting as the server's loop does it (q4_draft.h): the pending token and the MTP head's
                // drafts in one append with every row; the rows say how many drafts stand; on a rejection the
                // sequence goes back to the restore point and the kept inputs are appended again
                std::vector<float> rows;
                std::vector<int32_t> amr, dr;
                q4::append_options av;
                av.logits = q4::logits_mode::all;
                av.logits_out = dev_am ? nullptr : &rows;
                av.argmax_out = &amr;
                const bool vw = be->info().verify_window >= spec;  // the cut back on the device (window_keep)
                av.verify_window = vw;
                int32_t pending = am[0];
                double t_dr = 0, t_rp = 0, t_ver = 0, t_rep = 0;
                auto now = [] { return std::chrono::duration<double>(clk::now().time_since_epoch()).count(); };
                while ((int64_t) out.size() < gen) {
                    double ta = now();
                    be->draft(s, pending, spec - 1, spec_min_p, dr);
                    t_dr += now() - ta;
                    ta = now();
                    std::vector<int32_t> win{pending};
                    win.insert(win.end(), dr.begin(), dr.end());
                    const int64_t len0 = be->seq_len(s);
                    q4::restore_point rp;
                    if (!vw) {
                        rp = be->rp_take(s);
                    }
                    t_rp += now() - ta;
                    ta = now();
                    in.n = (int64_t) win.size();
                    in.tokens = win.data();
                    be->append(s, in, av);
                    t_ver += now() - ta;
                    ta = now();
                    out.push_back(pending);
                    size_t k = 0;
                    while (k < dr.size() && amr[k] == dr[k] && (int64_t) out.size() < gen) {
                        out.push_back(dr[k]);
                        ++k;
                    }
                    ++rounds;
                    drafted += (int64_t) dr.size();
                    kept += (int64_t) k;
                    pending = amr[k];
                    if (vw) {
                        be->window_keep(s, len0 + (int64_t) k + 1);
                    } else if (k < dr.size()) {
                        // drafts k.. were wrong: back to the point, the pending token and the k kept drafts again
                        be->seq_restore(s, rp.id);
                        in.n = (int64_t) (k + 1);
                        in.tokens = win.data();
                        ao.logits = q4::logits_mode::none;
                        be->append(s, in, ao);
                        ao.logits = q4::logits_mode::last;
                    }
                    if (!vw) {
                        be->rp_free(rp.id);
                    }
                    t_rep += now() - ta;
                }
                std::fprintf(stderr, "maya-nemochonk: MTP time: drafts %.2f s, restore points %.2f s, verify %.2f s, "
                             "replays %.2f s\n", t_dr, t_rp, t_ver, t_rep);
            } else {
            for (int64_t i = 0; i < gen; ++i) {
                int32_t tok = am[0];
                out.push_back(tok);
                in.n = 1;
                in.tokens = &tok;
                be->append(s, in, ao);
            }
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
            if (rounds > 0) {
                std::fprintf(stderr, "maya-nemochonk: MTP %lld rounds, %lld drafts, %lld kept (%.1f%%), %.2f tokens a "
                             "round\n", (long long) rounds, (long long) drafted, (long long) kept,
                             drafted ? 100.0 * kept / drafted : 0.0, (double) gen / rounds);
            }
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
