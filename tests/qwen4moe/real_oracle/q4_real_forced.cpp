// Project Maya - qwen4moe
//
// q4_real_forced.cpp: teacher-forced logits of the CPU reference engine (src/qwen4moe/q4_ref) on the token ids of a
// real-file golden (tests/qwen4moe/real_oracle/NAME.q4o), for compare.py in this directory.
//
// Specification: llama.cpp PR #33626 (commit c1ba741d), MIT
//
// usage: q4_real_forced MODEL.gguf GOLDEN.q4o OUT_DIR [THREADS] [--ubatch N] [--act-round] [--dump-pos LIST --dump F]
//                       [--force-routing DUMP]
//   Loads MODEL (part 1 of a split file is enough when the loader opens the other parts), feeds the golden's
//   `tokens` (prompt + llama.cpp's greedy continuation) as one micro-batch, as the oracle's forced run does, and
//   writes the logits of every position to OUT_DIR/forced_PPPP.f32 (raw little-endian float32, n_vocab values).
//   Exit status 0 when every row was written, 2 when the model cannot be loaded or run (the message says why).
//   --ubatch N   feed the tokens in calls of N (the engine's n_ubatch is N), as the oracle's --prompt-ids NAME=F@N
//   --act-round  ref_options::act_round: the activations of every weight product are rounded to the weight type's
//                vec_dot type (Q8_K, Q8_0, BF16) first, as llama.cpp's CPU backend does (plan, section 5)
//   --dump-pos L with --dump F: the engine's named activations (q4_ref.h, ref_tensor) at the comma-separated
//                positions L, written to F in the layout of the oracle's --dump-pos files (q4_oracle.cpp): records
//                "dump_positions", "tokens" and "process_sizes", then one f32 record per tensor name ("name-il",
//                "#k" appended when a name is reported k > 1 times in one call), dims [positions, inner...] where
//                inner is the tensor's ggml shape without the token axis, outermost first. Only the names the
//                oracle keeps for its compact dumps are written, and only tensors whose outermost axis is the token
//                axis. Positions past the tokens are left out.
//   --force-routing DUMP: at every (layer, position) that DUMP (an oracle --dump-pos file of the same tokens) has an
//                ffn_moe_topk record for, the engine uses llama.cpp's experts instead of its own picks
//                (ref_engine::set_moe_select); positions not in DUMP keep the engine's picks. README.md, "Tracing a
//                position".
//
// Built as the target q4_real_forced of a qwen4moe build (cmake -S tests/qwen4moe -B BUILD), or by compare.py --build
// against that build's libq4_core.a.

#include "q4_model.h"
#include "q4_ref.h"
#include "q4o.h"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <filesystem>
#include <map>
#include <set>
#include <string>
#include <vector>

namespace {

double seconds_since(const std::chrono::steady_clock::time_point & t0) {
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
}

// the tensor names (without "-il") of the oracle's compact dumps and its --dump-pos extras (q4_oracle.cpp)
const std::set<std::string> k_names = {
    "ffn_moe_probs", "ffn_moe_topk", "ffn_moe_weights_norm", "indexer_top_k", "ple_embd", "ple_gate", "ple_conv_out",
    "model.input_embed", "hc_init", "hc_norm", "hc_inject", "hc_gate", "hc_mixed", "Qcur", "Kcur", "Vcur",
    "indexer_k_raw", "indexer_q", "attn_pregate", "attn_output", "linear_attn_qkv_mixed", "z", "beta", "alpha",
    "conv_output_silu", "q_conv_predelta", "k_conv_predelta", "v_conv_predelta", "final_output", "linear_attn_out",
    "hc_combine", "ffn_moe_out", "ffn_shexp", "shared_expert_gate_sigmoid", "ffn_out", "l_last", "h_nextn",
    "result_norm", "result_output", "ffn_moe_logits", "ffn_moe_weights", "ple_gated_value", "attn_gated",
};

std::string base_name(const std::string & name) {
    const size_t dash = name.rfind('-');
    if (dash == std::string::npos || dash + 1 == name.size()) {
        return name;
    }
    for (size_t i = dash + 1; i < name.size(); ++i) {
        if (name[i] < '0' || name[i] > '9') {
            return name;
        }
    }
    return name.substr(0, dash);
}

// The dumps of one call: the rows of the kept tokens, then split per position as the oracle's free_dump does.
struct dumps {
    std::vector<int>         pos;        // the positions kept, ascending
    std::vector<int>         keep;       // of the current call: kept token indices within the call
    std::vector<int>         call_pos;   // ... and their positions
    int64_t                  call_tokens = 0;
    std::vector<q4o::record> items;      // of the current call, in report order, dims [keep, inner...]
    std::set<std::string>    skipped;
    std::vector<std::string> order;      // names in the order they were first seen
    std::map<std::string, std::map<int, q4o::record>> rows;

    void take(const q4::ref_tensor & t) {
        if (keep.empty() || t.name == nullptr || !k_names.count(base_name(t.name))) {
            return;
        }
        int nd = 1;
        for (int d = 0; d < 4; ++d) {
            if (t.ne[d] > 1) {
                nd = d + 1;
            }
        }
        if (call_tokens > 1 && t.ne[nd - 1] != call_tokens) {
            skipped.insert(std::string(t.name) + " (token axis is not the outermost)");
            return;
        }
        const int td  = call_tokens == 1 ? nd : nd - 1;  // the dims of one token's slice
        int64_t   row = 1;
        for (int d = 0; d < td; ++d) {
            row *= t.ne[d];
        }
        q4o::record r;
        r.name = t.name;
        r.type = q4o::dtype::f32;
        r.dims.push_back((uint64_t) keep.size());
        for (int d = td - 1; d >= 0; --d) {
            r.dims.push_back((uint64_t) t.ne[d]);
        }
        r.data.resize(keep.size() * (size_t) row * sizeof(float));
        for (size_t k = 0; k < keep.size(); ++k) {
            const int64_t tok = call_tokens == 1 ? 0 : keep[k];
            const size_t  nb  = (size_t) row * sizeof(float);
            std::memcpy(r.data.data() + k * nb, t.data + tok * row, nb);
        }
        items.push_back(std::move(r));
    }

    // a name reported n > 1 times in one call becomes name#0 .. name#(n-1), in report order, as in the oracle
    void end_call() {
        std::map<std::string, int> count, seen;
        for (const auto & r : items) {
            count[r.name]++;
        }
        for (auto & r : items) {
            if (count[r.name] > 1) {
                r.name += "#" + std::to_string(seen[r.name]++);
            }
            if (!rows.count(r.name)) {
                order.push_back(r.name);
            }
            const size_t bytes = r.data.size() / call_pos.size();
            for (size_t k = 0; k < call_pos.size(); ++k) {
                q4o::record one;
                one.name    = r.name;
                one.type    = r.type;
                one.dims    = r.dims;
                one.dims[0] = 1;
                const auto at = r.data.begin() + (ptrdiff_t) (k * bytes);
                one.data.assign(at, at + (ptrdiff_t) bytes);
                rows[r.name][call_pos[k]] = std::move(one);
            }
        }
        items.clear();
    }

    void write_to(q4o::file & f) const {
        for (const auto & name : order) {
            const auto & by_pos = rows.at(name);
            if (by_pos.size() != pos.size()) {
                std::printf("  dump: %s is missing at %zu of %zu positions, not written\n", name.c_str(),
                            pos.size() - by_pos.size(), pos.size());
                continue;
            }
            const q4o::record & first = by_pos.begin()->second;
            bool same = true, same_n = true;
            for (const auto & kv : by_pos) {
                same   = same && kv.second.dims == first.dims;
                same_n = same_n && kv.second.data.size() == first.data.size();
            }
            if (!same_n) {
                std::printf("  dump: %s has rows of different sizes, not written\n", name.c_str());
                continue;
            }
            q4o::record r;
            r.name    = name;
            r.type    = first.type;
            r.dims    = same ? first.dims : std::vector<uint64_t>{ 1, first.numel() };
            r.dims[0] = (uint64_t) pos.size();
            for (int p : pos) {
                const auto & d = by_pos.at(p).data;
                r.data.insert(r.data.end(), d.begin(), d.end());
            }
            f.records.push_back(std::move(r));
        }
    }
};

bool parse_int(const char * s, long & v) {
    char * end = nullptr;
    v          = std::strtol(s, &end, 10);
    return end != s && *end == '\0';
}

}  // namespace

int main(int argc, char ** argv) {
    std::vector<std::string> pos_args;
    long                     ubatch    = 0;
    bool                     act_round = false;
    std::vector<int>         dump_pos;
    std::string              dump_file;
    std::string              force_file;
    bool                     bad       = false;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        long              v = 0;
        if (a == "--ubatch" && i + 1 < argc && parse_int(argv[i + 1], v) && v > 0) {
            ubatch = v;
            ++i;
        } else if (a == "--act-round") {
            act_round = true;
        } else if (a == "--dump" && i + 1 < argc) {
            dump_file = argv[++i];
        } else if (a == "--force-routing" && i + 1 < argc) {
            force_file = argv[++i];
        } else if (a == "--dump-pos" && i + 1 < argc) {
            std::string list = argv[++i];
            size_t      p0   = 0;
            while (p0 <= list.size()) {
                const size_t      p1  = std::min(list.find(',', p0), list.size());
                const std::string one = list.substr(p0, p1 - p0);
                if (!parse_int(one.c_str(), v) || v < 0) {
                    bad = true;
                    break;
                }
                dump_pos.push_back((int) v);
                p0 = p1 + 1;
            }
        } else if (a.rfind("--", 0) == 0) {
            bad = true;
        } else {
            pos_args.push_back(a);
        }
    }
    if (bad || pos_args.size() < 3 || pos_args.size() > 4 || dump_pos.empty() != dump_file.empty()) {
        std::fprintf(stderr,
                     "usage: %s MODEL.gguf GOLDEN.q4o OUT_DIR [THREADS] [--ubatch N] [--act-round] "
                     "[--dump-pos LIST --dump FILE] [--force-routing DUMP]\n",
                     argv[0]);
        return 1;
    }
    const std::string model_path = pos_args[0];
    const std::string golden     = pos_args[1];
    const std::string out_dir    = pos_args[2];
    const int         threads    = pos_args.size() == 4 ? std::atoi(pos_args[3].c_str()) : 2;

    std::vector<int32_t> tokens;
    try {
        tokens = q4o::read(golden).at("tokens").i32();
    } catch (const std::exception & e) {
        std::fprintf(stderr, "q4_real_forced: %s: %s\n", golden.c_str(), e.what());
        return 1;
    }
    const int64_t T  = (int64_t) tokens.size();
    const int64_t ub = ubatch > 0 ? std::min<int64_t>(ubatch, T) : T;
    std::sort(dump_pos.begin(), dump_pos.end());
    dump_pos.erase(std::unique(dump_pos.begin(), dump_pos.end()), dump_pos.end());
    // positions past the tokens are left out, as the oracle leaves them out (one list serves several prompts)
    while (!dump_pos.empty() && dump_pos.back() >= T) {
        std::printf("q4_real_forced: --dump-pos %d is past the %lld tokens, left out\n", dump_pos.back(), (long long) T);
        dump_pos.pop_back();
    }
    if (!dump_file.empty() && dump_pos.empty()) {
        std::fprintf(stderr, "q4_real_forced: no --dump-pos position below %lld\n", (long long) T);
        return 1;
    }

    try {
        auto t0 = std::chrono::steady_clock::now();
        auto m  = q4::model::load(model_path);
        std::printf("q4_real_forced: loaded %s in %.1f s (%zu file parts, n_vocab %u)\n", model_path.c_str(),
                    seconds_since(t0), m->file().n_parts(), m->hp().n_vocab);
        for (const auto & line : m->describe()) {
            std::printf("  %s\n", line.c_str());
        }

        q4::ref_options o;
        o.n_threads = threads > 0 ? threads : 2;
        o.n_ubatch  = (uint32_t) ub;
        o.mtp       = false;
        o.act_round = act_round;
        q4::ref_engine e(*m, o);

        dumps d;
        d.pos = dump_pos;
        if (!dump_pos.empty()) {
            e.set_dump([&d](const q4::ref_tensor & t) { d.take(t); });
        }

        // --force-routing: the experts of the dump's ffn_moe_topk-IL records, per (layer, position)
        std::map<std::pair<int, int32_t>, std::vector<int32_t>> forced;
        int64_t n_forced = 0, n_changed = 0;
        if (!force_file.empty()) {
            const q4o::file            ff  = q4o::read(force_file);
            const std::vector<int32_t> fps = ff.at("dump_positions").i32();
            for (const auto & r : ff.records) {
                const size_t dash = r.name.rfind('-');
                if (r.name.rfind("ffn_moe_topk-", 0) != 0 || r.dims.size() < 2 || r.dims[0] != fps.size()) {
                    continue;
                }
                const int                  il = std::atoi(r.name.c_str() + dash + 1);
                const std::vector<float>   v  = r.f32();
                const size_t               k  = v.size() / fps.size();
                for (size_t i = 0; i < fps.size(); ++i) {
                    std::vector<int32_t> ex(k);
                    for (size_t j = 0; j < k; ++j) {
                        ex[j] = (int32_t) v[i * k + j];
                    }
                    forced[{ il, fps[i] }] = ex;
                }
            }
            std::printf("q4_real_forced: forcing the routing of %s: %zu (layer, position) selections\n",
                        force_file.c_str(), forced.size());
            e.set_moe_select([&](const q4::ref_moe_step & s, std::vector<int32_t> & ex) {
                const auto it = forced.find({ s.il, s.pos });
                if (it == forced.end()) {
                    return false;
                }
                ex = it->second;
                std::vector<int32_t> a(s.picked, s.picked + s.n_used), b = ex;
                std::sort(a.begin(), a.end());
                std::sort(b.begin(), b.end());
                n_forced++;
                n_changed += a != b ? 1 : 0;
                return true;
            });
        }

        t0 = std::chrono::steady_clock::now();
        const int32_t      seq = e.seq_new();
        const size_t       nv  = e.n_vocab();
        std::vector<float> L;
        L.reserve((size_t) T * nv);
        std::vector<int32_t> sizes;
        for (int64_t i0 = 0; i0 < T; i0 += ub) {
            const int64_t n = std::min(ub, T - i0);
            d.keep.clear();
            d.call_pos.clear();
            for (int p : dump_pos) {
                if (p >= i0 && p < i0 + n) {
                    d.keep.push_back((int) (p - i0));
                    d.call_pos.push_back(p);
                }
            }
            d.call_tokens = n;
            const std::vector<int32_t> part(tokens.begin() + i0, tokens.begin() + i0 + n);
            const std::vector<float>   l = e.forward_tokens(seq, part, q4::ref_logits::all);
            if (l.size() != (size_t) n * nv) {
                std::fprintf(stderr, "q4_real_forced: %zu logits for %lld tokens of %zu\n", l.size(), (long long) n,
                             nv);
                return 2;
            }
            L.insert(L.end(), l.begin(), l.end());
            sizes.push_back((int32_t) n);
            if (!d.call_pos.empty()) {
                d.end_call();
            }
        }
        std::printf("q4_real_forced: %lld tokens in %.1f s on %d threads (calls of %lld tokens%s)\n", (long long) T,
                    seconds_since(t0), e.n_threads(), (long long) ub, act_round ? ", activations rounded" : "");
        if (!force_file.empty()) {
            std::printf("q4_real_forced: %lld expert selections forced, %lld of them other than the engine's own\n",
                        (long long) n_forced, (long long) n_changed);
        }

        std::filesystem::create_directories(out_dir);
        for (int64_t i = 0; i < T; ++i) {
            char name[64];
            std::snprintf(name, sizeof(name), "forced_%04lld.f32", (long long) i);
            const std::string path = (std::filesystem::path(out_dir) / name).string();
            std::FILE * fp = std::fopen(path.c_str(), "wb");
            if (fp == nullptr || std::fwrite(L.data() + i * nv, sizeof(float), nv, fp) != nv || std::fclose(fp) != 0) {
                std::fprintf(stderr, "q4_real_forced: cannot write %s\n", path.c_str());
                return 1;
            }
        }

        if (!dump_pos.empty()) {
            for (const auto & s : d.skipped) {
                std::printf("  dump: not recorded: %s\n", s.c_str());
            }
            q4o::file df;
            df.add_i32("dump_positions", { (uint64_t) dump_pos.size() },
                       std::vector<int32_t>(dump_pos.begin(), dump_pos.end()));
            df.add_i32("tokens", { (uint64_t) T }, tokens);
            df.add_i32("process_sizes", { (uint64_t) sizes.size() }, sizes);
            d.write_to(df);
            q4o::write(dump_file, df);
            std::printf("q4_real_forced: %zu dumped tensors at %zu positions -> %s\n", df.records.size() - 3,
                        dump_pos.size(), dump_file.c_str());
        }
    } catch (const std::exception & e) {
        std::fprintf(stderr, "q4_real_forced: %s\n", e.what());
        return 2;
    }
    return 0;
}
