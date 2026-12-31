// SPDX-License-Identifier: Apache-2.0
// Spec: docs/maya-core/spec/test-runner.md
// Project Maya - qwen4moe
//
// Bench of the CPU kernel lane (maya-core/cpu/q4_cpu.h, docs/maya-core/CPU_LANE.md). Not a test: run it by hand,
// on a quiet machine, and read the numbers as indicative (the load average is printed with them).
//
//   q4_bench_cpu_lane [--lane generic|avx2|avx512|all] [--threads N] [--types Q4_K,IQ2_XXS,...] [--seconds S]
//                     [--pin off|nodes|cores|interleave] [--model <first .gguf of the real model>] [--layer L]
//                     [--json <path|->]
//
// --threads defaults to the physical cores, not the hyperthreads. --pin (default: MAYA_Q4_NUMA) places the threads
// per NUMA node or per physical core; with interleave the model file's weight pages are spread over the nodes first
// (maya-core/q4_numa.h). The bench prints the placement it got.
//
// Per weight type and lane:
//   matvec   GB/s of weights read: one token through a matrix of 2048-value rows of at least 64 MiB (larger than the
//            L2 and most L3 caches), with 1 thread and with N threads
//   matmul   tokens/s of a 512-token prefill through an expert-sized matrix (512 rows of 2048 values), N threads
//   scalar   GB/s over the first 4096 rows of that matrix, 1 thread: the lane's matvec, q4_quant's dot_row_f32 and the
//            reference's product (dequantize_row, then q4_ref's dot), the three on the same rows
// Per lane, one MoE layer with the real model's types (layer 0: IQ1_S gate/up, IQ2_XXS down, Q5_K shared expert;
// 256 experts of 512, 8 used, n_embd 2048) or, with --model, the real layer's own tensors:
//   decode   1 token through its 8 experts and the shared expert: microseconds per layer and the GB/s that implies
//   prefill  512 tokens, routed at random: tokens/s per layer
//   ref      the same token through the reference's products (dequantize_row + dot per row), for comparison

#include "cpu/q4_cpu.h"
#include "q4_gguf.h"
#include "q4_model.h"
#include "q4_quant.h"
#include "q4_threads.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <memory>
#include <string>
#include <thread>
#include <vector>

#if defined(__clang__)
#pragma clang fp contract(off)
#elif defined(_MSC_VER)
#pragma fp_contract(off)
#endif

namespace {

namespace cpu = q4::cpu;
namespace wt  = q4::cpu::wt;
using clk     = std::chrono::steady_clock;

struct rng {
    uint64_t s;
    explicit rng(uint64_t seed) : s(seed) {}
    uint64_t next() {
        uint64_t z = (s += 0x9E3779B97F4A7C15ull);
        z          = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
        z          = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
        return z ^ (z >> 31);
    }
    float uniform() { return (float) ((double) (next() >> 40) * (1.0 / 16777216.0)); }
    float normal() { return (uniform() + uniform() + uniform() + uniform() - 2.0f) * 1.7320508f; }
};

const uint32_t k_types[] = {wt::F32,    wt::F16,    wt::BF16,   wt::Q8_0,    wt::Q5_1,   wt::IQ4_NL,
                            wt::Q3_K,   wt::Q4_K,   wt::Q5_K,   wt::Q6_K,    wt::IQ4_XS, wt::IQ3_XXS,
                            wt::IQ3_S,  wt::IQ2_XXS, wt::IQ2_XS, wt::IQ2_S,  wt::IQ1_S,  wt::IQ1_M};

std::string upper(std::string s) {
    for (char & c : s) {
        c = (char) std::toupper((unsigned char) c);
    }
    return s;
}

void put16(uint8_t * p, uint16_t v) {
    p[0] = (uint8_t) v;
    p[1] = (uint8_t) (v >> 8);
}

// n_out rows of n_in values: random bytes with sane FP16 scales (the speed of the kernels does not depend on values)
std::vector<uint8_t> random_matrix(uint32_t t, int64_t n_in, int64_t n_out, rng & R) {
    const size_t         rb = (size_t) q4::row_bytes(t, n_in);
    std::vector<uint8_t> m(rb * (size_t) n_out);
    if (t == wt::F32 || t == wt::F16 || t == wt::BF16) {
        std::vector<float> v((size_t) n_in);
        for (int64_t r = 0; r < n_out; ++r) {
            for (auto & x : v) {
                x = R.normal() * 0.05f;
            }
            q4::quantize_row(t, v.data(), m.data() + rb * (size_t) r, n_in);
        }
        return m;
    }
    for (size_t i = 0; i < m.size(); i += 8) {
        const uint64_t v = R.next();
        std::memcpy(m.data() + i, &v, std::min<size_t>(8, m.size() - i));
    }
    const q4::type_info * ti = q4::get_type_info(t);
    const uint16_t        d  = q4::fp32_to_fp16(0.002f);
    for (size_t b = 0; b < m.size() / (size_t) ti->bytes; ++b) {
        uint8_t * p = m.data() + b * (size_t) ti->bytes;
        if (t == wt::Q6_K) {
            put16(p + 208, d);
        } else if (t == wt::Q3_K) {
            put16(p + 108, d);
        } else if (t == wt::IQ1_M) {
            for (int i = 0; i < 4; ++i) {
                p[48 + 2 * i + 1] = (uint8_t) ((p[48 + 2 * i + 1] & 0x0F) | (((d >> (4 * i)) & 0xF) << 4));
            }
        } else {
            put16(p, d);
            if (t == wt::Q4_K || t == wt::Q5_K || t == wt::Q5_1) {
                put16(p + 2, d);
            }
        }
    }
    return m;
}

std::vector<float> random_vec(int64_t n, rng & R) {
    std::vector<float> v((size_t) n);
    for (auto & x : v) {
        x = R.normal();
    }
    return v;
}

// seconds per call: the median of the calls made in about `budget` seconds (at least 3, after one warm-up)
template <typename F> double time_it(F && fn, double budget) {
    fn();
    std::vector<double> ts;
    const auto          start = clk::now();
    do {
        const auto t0 = clk::now();
        fn();
        ts.push_back(std::chrono::duration<double>(clk::now() - t0).count());
    } while (ts.size() < 3 || (std::chrono::duration<double>(clk::now() - start).count() < budget && ts.size() < 1000));
    std::sort(ts.begin(), ts.end());
    return ts[ts.size() / 2];
}

// q4_ref.cpp's dot()
float ref_dot(const float * a, const float * b, int64_t n) {
    float   acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    int64_t i      = 0;
    for (; i + 8 <= n; i += 8) {
        for (int k = 0; k < 8; ++k) {
            acc[k] += a[i + k] * b[i + k];
        }
    }
    float s = ((acc[0] + acc[1]) + (acc[2] + acc[3])) + ((acc[4] + acc[5]) + (acc[6] + acc[7]));
    for (; i < n; ++i) {
        s += a[i] * b[i];
    }
    return s;
}

// the reference's product for one token (q4_ref.cpp matmul without its threads)
void ref_matvec(const cpu::wmat_view & w, const float * x, float * y, std::vector<float> & buf) {
    buf.resize((size_t) w.n_in);
    for (int64_t r = 0; r < w.n_out; ++r) {
        q4::dequantize_row(w.type, static_cast<const uint8_t *>(w.data) + w.rb * (size_t) r, buf.data(), w.n_in);
        y[r] = ref_dot(buf.data(), x, w.n_in);
    }
}

std::string load_line() {
    std::ifstream f("/proc/loadavg");
    std::string   s;
    std::getline(f, s);
    return s.empty() ? "n/a" : s;
}

struct layer_data {
    std::string                         what;
    int64_t                             D = 2048, F = 512, E = 256, Fs = 512;
    std::vector<std::vector<uint8_t>>   own;  // synthetic weights
    std::vector<cpu::wmat_view>         gate, up, gate_up, down;
    cpu::wmat_view                      sh_gate, sh_up, sh_down, sh_inp;
    uint64_t                            expert_bytes = 0, shared_bytes = 0;
    std::unique_ptr<q4::model>          model;
};

cpu::wmat_view view_of(const q4::gguf_tensor * t, int64_t slice) {
    cpu::wmat_view v;
    v.type  = t->type;
    v.n_in  = t->ne[0];
    v.n_out = t->ne[1];
    v.rb    = (size_t) q4::row_bytes(t->type, t->ne[0]);
    v.data  = t->data + (uint64_t) slice * (uint64_t) v.n_out * v.rb;
    return v;
}

void synthetic_layer(layer_data & L, rng & R) {
    L.what = "synthetic, the real model's layer-0 types: IQ1_S gate/up, IQ2_XXS down, Q5_K shared, F32 gate";
    auto add = [&](uint32_t t, int64_t n_in, int64_t n_out) {
        L.own.push_back(random_matrix(t, n_in, n_out, R));
        cpu::wmat_view v;
        v.data  = L.own.back().data();
        v.type  = t;
        v.n_in  = n_in;
        v.n_out = n_out;
        v.rb    = (size_t) q4::row_bytes(t, n_in);
        return v;
    };
    L.own.reserve((size_t) (3 * L.E + 4));
    for (int64_t e = 0; e < L.E; ++e) {
        L.gate.push_back(add(wt::IQ1_S, L.D, L.F));
        L.up.push_back(add(wt::IQ1_S, L.D, L.F));
        L.down.push_back(add(wt::IQ2_XXS, L.F, L.D));
    }
    L.sh_gate = add(wt::Q5_K, L.D, L.Fs);
    L.sh_up   = add(wt::Q5_K, L.D, L.Fs);
    L.sh_down = add(wt::Q5_K, L.Fs, L.D);
    L.sh_inp  = add(wt::F32, L.D, 1);
}

bool real_layer(layer_data & L, const std::string & path, int il) {
    L.model                    = q4::model::load(path);
    const q4::gguf_model_file & f = L.model->file();
    auto                       T = [&](const char * n) { return f.tensor("blk." + std::to_string(il) + "." + n); };
    const q4::gguf_tensor *    g = T("ffn_gate_exps.weight"), *u = T("ffn_up_exps.weight"),
                          *gu = T("ffn_gate_up_exps.weight"), *d = T("ffn_down_exps.weight");
    if ((g == nullptr || u == nullptr) && gu == nullptr) {
        return false;
    }
    if (d == nullptr) {
        return false;
    }
    L.D = d->ne[1];
    L.F = d->ne[0];
    L.E = d->ne[2];
    for (int64_t e = 0; e < L.E; ++e) {
        if (gu != nullptr) {
            L.gate_up.push_back(view_of(gu, e));
        } else {
            L.gate.push_back(view_of(g, e));
            L.up.push_back(view_of(u, e));
        }
        L.down.push_back(view_of(d, e));
    }
    const q4::gguf_tensor *sg = T("ffn_gate_shexp.weight"), *su = T("ffn_up_shexp.weight"),
                          *sd = T("ffn_down_shexp.weight"), *si = T("ffn_gate_inp_shexp.weight");
    L.Fs = 0;
    if (sg != nullptr && su != nullptr && sd != nullptr) {
        L.sh_gate = view_of(sg, 0);
        L.sh_up   = view_of(su, 0);
        L.sh_down = view_of(sd, 0);
        L.Fs      = sd->ne[0];
        if (si != nullptr) {
            L.sh_inp       = view_of(si, 0);
            L.sh_inp.n_out = 1;
        }
    }
    L.what = "layer " + std::to_string(il) + " of " + path + ": " + q4::type_name(d->type) + " down, " +
             (gu ? std::string(q4::type_name(gu->type)) + " gate_up" : std::string(q4::type_name(g->type)) + " gate/up");
    return true;
}

cpu::moe_weights weights_of(layer_data & L) {
    cpu::moe_weights mw;
    mw.n_embd   = L.D;
    mw.n_ff     = L.F;
    mw.n_expert = L.E;
    mw.gate     = L.gate.empty() ? nullptr : L.gate.data();
    mw.up       = L.up.empty() ? nullptr : L.up.data();
    mw.gate_up  = L.gate_up.empty() ? nullptr : L.gate_up.data();
    mw.down     = L.down.data();
    if (L.Fs > 0) {
        mw.n_ff_sh     = L.Fs;
        mw.sh_gate     = L.sh_gate;
        mw.sh_up       = L.sh_up;
        mw.sh_down     = L.sh_down;
        mw.sh_gate_inp = L.sh_inp;
    }
    return mw;
}

uint64_t bytes_of(const cpu::wmat_view & v) { return v.data ? (uint64_t) v.rb * (uint64_t) v.n_out : 0; }

}  // namespace

int main(int argc, char ** argv) {
    std::string              lane_arg = "all", model_path, types_arg, json_path;
    int                      n_thr    = q4::physical_core_count();  // the physical cores, not the hyperthreads
    q4::numa::mode           pin      = q4::numa::mode_from_env();
    double                   budget   = 0.4;
    int                      layer    = 0;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto              next = [&]() -> std::string { return i + 1 < argc ? argv[++i] : ""; };
        if (a == "--lane") {
            lane_arg = next();
        } else if (a == "--threads") {
            n_thr = std::max(1, std::atoi(next().c_str()));
        } else if (a == "--pin") {
            const std::string v = next();
            pin = v == "off" || v == "0"     ? q4::numa::mode::off
                  : v == "cores"             ? q4::numa::mode::cores
                  : v == "interleave"        ? q4::numa::mode::interleave
                  : v == "nodes" || v == "1" || v == "on" ? q4::numa::mode::nodes
                                                           : q4::numa::mode_from_env();
        } else if (a == "--types") {
            types_arg = upper(next());
        } else if (a == "--seconds") {
            budget = std::max(0.05, std::atof(next().c_str()));
        } else if (a == "--model") {
            model_path = next();
        } else if (a == "--layer") {
            layer = std::atoi(next().c_str());
        } else if (a == "--json") {
            json_path = next();
        } else {
            std::printf("usage: q4_bench_cpu_lane [--lane generic|avx2|avx512|all] [--threads N] [--types A,B] "
                        "[--seconds S] [--pin off|nodes|cores|interleave] [--model file.gguf] [--layer L] "
                        "[--json path|-]\n");
            return a == "--help" || a == "-h" ? 0 : 2;
        }
    }
    std::vector<const cpu::lane *> lanes;
    for (const cpu::lane * l : cpu::available_lanes()) {
        if (lane_arg == "all" || lane_arg == cpu::isa_name(l->level)) {
            lanes.push_back(l);
        }
    }
    if (lanes.empty()) {
        std::printf("no lane %s on this CPU\n", lane_arg.c_str());
        return 2;
    }
    // the weight pages of a real model, placed over the nodes before the first read (MAYA_Q4_NUMA's interleave level;
    // the file's page cache is what the bench and the engine read). One node: nothing to spread, and no 0 GiB line.
    // Before the pool: it pins the calling thread to one node, and then placeable_nodes() sees that node only.
    if (pin == q4::numa::mode::interleave && !model_path.empty() && q4::numa::placeable_nodes().size() >= 2) {
        std::string why;
        uint64_t    placed = 0;
        if (q4::numa::interleave_file(model_path, &why, &placed)) {
            const double mib = (double) placed / (1u << 20);
            std::printf("bench_cpu_lane: %s interleaved (%.2f %s)\n", model_path.c_str(), mib < 1024.0 ? mib : mib / 1024.0,
                        mib < 1024.0 ? "MiB" : "GiB");
        } else {
            std::printf("bench_cpu_lane: %s not interleaved: %s\n", model_path.c_str(), why.c_str());
        }
    }
    q4::thread_pool pool(n_thr, pin);
    std::printf("bench_cpu_lane: %d thread(s); %s; load average %s; lanes:", pool.size(), pool.placement().c_str(),
                load_line().c_str());
    for (const cpu::lane * l : lanes) {
        std::printf(" %s", cpu::lane_name(*l).c_str());
    }
    std::printf("\n%s\n", cpu::describe(*lanes.back(), nullptr).c_str());

    // ---- per type
    struct type_json_row {
        std::string type, lane;
        double      matvec1_gbps = 0, matvecN_gbps = 0, prefill512_tps = 0;
        double      lane_4096r_gbps = 0, dot_row_f32_gbps = 0, ref_matvec_gbps = 0;
    };
    struct moe_json_row {
        std::string lane;
        double      decode_1t_us = 0, decode_1t_gbps = 0, decode_nt_us = 0, decode_nt_gbps = 0, prefill512_tps = 0;
    };
    std::vector<type_json_row> json_types;
    std::vector<moe_json_row>  json_moe;

    std::printf("\n%-8s %-8s %10s %10s %12s | %12s %12s %12s\n", "type", "lane", "matvec1", "matvecN", "prefill512",
                "lane 4096r", "dot_row_f32", "ref matvec");
    std::printf("%-8s %-8s %10s %10s %12s | %12s %12s %12s\n", "", "", "GB/s", "GB/s", "tok/s", "GB/s", "GB/s",
                "GB/s");
    rng R(11);
    for (uint32_t t : k_types) {
        const std::string tn = upper(q4::type_name(t));
        if (!types_arg.empty() && ("," + types_arg + ",").find("," + tn + ",") == std::string::npos) {
            continue;
        }
        const int64_t n    = 2048;
        const size_t  rb   = (size_t) q4::row_bytes(t, n);
        int64_t       rows = std::max<int64_t>(4096, (int64_t) ((64u << 20) / rb));
        rows               = (rows + 15) / 16 * 16;
        const std::vector<uint8_t> big = random_matrix(t, n, rows, R);
        const std::vector<uint8_t> exp = random_matrix(t, n, 512, R);
        // with interleave, the weight bytes the lane reads live in pages spread over the nodes, as the engine's model
        // file's are: an anonymous region, which mbind does place (a file's page-cache pages need move_pages, which
        // interleave_file does for the model above); the copy keeps the same bytes
        std::unique_ptr<q4::numa::interleaved_region> big_region;
        const uint8_t *                               bigp = big.data();
        if (pin == q4::numa::mode::interleave) {
            big_region = std::make_unique<q4::numa::interleaved_region>(big.size());
            if (big_region->data() != nullptr) {
                std::memcpy(big_region->data(), big.data(), big.size());
                bigp = static_cast<const uint8_t *>(big_region->data());
            }
        }
        const cpu::wmat_view       vb{bigp, t, n, rows, rb};
        const cpu::wmat_view       ve{exp.data(), t, n, 512, rb};
        const std::vector<float>   x  = random_vec(n, R);
        const std::vector<float>   X  = random_vec(512 * n, R);
        std::vector<float>         y((size_t) rows), Y((size_t) (512 * 512));
        const double               gb = (double) big.size() / 1e9;
        // the scalar path of q4_quant, one thread, over the first 4096 rows
        const int64_t      rs = 4096;
        std::vector<float> buf;
        const double t_dr = time_it([&] {
            for (int64_t r = 0; r < rs; ++r) {
                y[(size_t) r] = q4::dot_row_f32(t, bigp + rb * (size_t) r, x.data(), n);
            }
        }, budget);
        const double t_rm = time_it([&] { ref_matvec(cpu::wmat_view{bigp, t, n, rs, rb}, x.data(), y.data(), buf); },
                                    budget);
        const double gs = (double) rb * (double) rs / 1e9;
        const cpu::wmat_view vs{bigp, t, n, rs, rb};
        for (const cpu::lane * l : lanes) {
            const double t1 = time_it([&] { cpu::matvec(*l, nullptr, vb, x.data(), y.data()); }, budget);
            const double tn_ = time_it([&] { cpu::matvec(*l, &pool, vb, x.data(), y.data()); }, budget);
            const double tp = time_it([&] { cpu::matmul(*l, &pool, ve, X.data(), n, 512, Y.data(), 512); }, budget);
            const double ts = time_it([&] { cpu::matvec(*l, nullptr, vs, x.data(), y.data()); }, budget);
            std::printf("%-8s %-8s %10.2f %10.2f %12.0f | %12.2f %12.2f %12.2f\n", tn.c_str(), cpu::isa_name(l->level),
                        gb / t1, gb / tn_, 512.0 / tp, gs / ts, gs / t_dr, gs / t_rm);
            std::fflush(stdout);
            json_types.push_back(type_json_row{
                tn, cpu::isa_name(l->level), gb / t1, gb / tn_, 512.0 / tp, gs / ts, gs / t_dr, gs / t_rm});
        }
    }

    // ---- one MoE layer
    layer_data L;
    if (!model_path.empty()) {
        try {
            if (!real_layer(L, model_path, layer)) {
                std::printf("\nmoe: layer %d of %s has no expert tensors\n", layer, model_path.c_str());
                return 1;
            }
        } catch (const std::exception & e) {
            std::printf("\nmoe: %s\n", e.what());
            return 1;
        }
    } else {
        synthetic_layer(L, R);
    }
    const cpu::moe_weights mw = weights_of(L);
    for (int64_t e = 0; e < L.E; ++e) {
        L.expert_bytes += (L.gate_up.empty() ? bytes_of(L.gate[(size_t) e]) + bytes_of(L.up[(size_t) e])
                                             : bytes_of(L.gate_up[(size_t) e])) +
                          bytes_of(L.down[(size_t) e]);
    }
    L.shared_bytes = bytes_of(L.sh_gate) + bytes_of(L.sh_up) + bytes_of(L.sh_down) + bytes_of(L.sh_inp);
    const int k = 8;
    std::printf("\nmoe layer: %s\n  n_embd %lld, %lld experts of %lld (%.1f MB), 8 used, shared expert of %lld (%.2f MB)"
                "\n", L.what.c_str(), (long long) L.D, (long long) L.E, (long long) L.F, L.expert_bytes / 1e6,
                (long long) L.Fs, L.shared_bytes / 1e6);
    // decode: one token, a different set of experts each call (the weights come from memory, not the caches)
    const std::vector<float> x1 = random_vec(L.D, R);
    std::vector<float>       o1((size_t) L.D);
    std::vector<int32_t>     ids1((size_t) k);
    std::vector<float>       w1((size_t) k, 1.0f / k);
    int64_t                  call = 0;
    auto pick = [&](int32_t * ids, int64_t t) {
        for (int j = 0; j < k; ++j) {
            ids[j] = (int32_t) ((t * 61 + j * 31 + call * 17) % L.E);
        }
    };
    const double read_tok = (double) L.expert_bytes / (double) L.E * k + (double) L.shared_bytes;
    // the reference's products for the same token
    std::vector<float> buf, g((size_t) (2 * L.F)), a((size_t) std::max(L.F, L.Fs)), d((size_t) L.D);
    const double       t_ref = time_it([&] {
        pick(ids1.data(), 0);
        ++call;
        for (int j = 0; j < k; ++j) {
            const int32_t e = ids1[(size_t) j];
            if (!L.gate_up.empty()) {
                ref_matvec(L.gate_up[(size_t) e], x1.data(), g.data(), buf);
            } else {
                ref_matvec(L.gate[(size_t) e], x1.data(), g.data(), buf);
                ref_matvec(L.up[(size_t) e], x1.data(), g.data() + L.F, buf);
            }
            ref_matvec(L.down[(size_t) e], g.data(), d.data(), buf);
        }
        if (L.Fs > 0) {
            ref_matvec(L.sh_gate, x1.data(), a.data(), buf);
            ref_matvec(L.sh_up, x1.data(), a.data(), buf);
            ref_matvec(L.sh_down, a.data(), d.data(), buf);
        }
    }, budget);
    std::printf("  reference products (dequantize_row + dot), 1 thread: decode %.0f us/layer (%.2f GB/s)\n",
                t_ref * 1e6, read_tok / t_ref / 1e9);
    const int64_t        NP = 512;
    const std::vector<float> XP = random_vec(NP * L.D, R);
    std::vector<float>   OP((size_t) (NP * L.D));
    std::vector<int32_t> idsP((size_t) (NP * k));
    std::vector<float>   wP((size_t) (NP * k), 1.0f / k);
    rng                  RP(77);
    for (int64_t t = 0; t < NP; ++t) {
        for (int j = 0; j < k; ++j) {
            int32_t e;
            do {
                e = (int32_t) (RP.next() % (uint64_t) L.E);
            } while (std::find(idsP.begin() + t * k, idsP.begin() + t * k + j, e) != idsP.begin() + t * k + j);
            idsP[(size_t) (t * k + j)] = e;
        }
    }
    for (const cpu::lane * l : lanes) {
        const double t1 = time_it([&] {
            pick(ids1.data(), 0);
            ++call;
            cpu::moe_ffn(*l, nullptr, mw, x1.data(), L.D, 1, ids1.data(), w1.data(), k, k, o1.data(), L.D);
        }, budget);
        const double tN = time_it([&] {
            pick(ids1.data(), 0);
            ++call;
            cpu::moe_ffn(*l, &pool, mw, x1.data(), L.D, 1, ids1.data(), w1.data(), k, k, o1.data(), L.D);
        }, budget);
        const double tP = time_it([&] {
            cpu::moe_ffn(*l, &pool, mw, XP.data(), L.D, NP, idsP.data(), wP.data(), k, k, OP.data(), L.D);
        }, budget);
        std::printf("  lane %-8s decode 1 token: %.0f us/layer 1 thread (%.2f GB/s), %.0f us/layer %d threads "
                    "(%.2f GB/s); prefill 512: %.0f tok/s per layer, %d threads\n",
                    cpu::isa_name(l->level), t1 * 1e6, read_tok / t1 / 1e9, tN * 1e6, pool.size(),
                    read_tok / tN / 1e9, NP / tP, pool.size());
        std::fflush(stdout);
        json_moe.push_back(moe_json_row{
            cpu::isa_name(l->level), t1 * 1e6, read_tok / t1 / 1e9, tN * 1e6, read_tok / tN / 1e9, NP / tP});
    }
    std::printf("load average %s\n", load_line().c_str());

    if (!json_path.empty()) {
        auto esc = [](const std::string & s) {
            std::string out;
            out.reserve(s.size() + 8);
            for (char c : s) {
                if (c == '\\' || c == '"') out.push_back('\\');
                if (c == '\n') { out += "\\n"; continue; }
                out.push_back(c);
            }
            return out;
        };
        std::string j;
        j += "{\n";
        j += "  \"threads\": " + std::to_string(pool.size()) + ",\n";
        j += "  \"placement\": \"" + esc(pool.placement()) + "\",\n";
        j += "  \"budget_seconds\": " + std::to_string(budget) + ",\n";
        j += "  \"per_type\": [\n";
        for (size_t i = 0; i < json_types.size(); ++i) {
            const auto & r = json_types[i];
            char buf_row[512];
            std::snprintf(buf_row, sizeof(buf_row),
                          "    {\"type\": \"%s\", \"lane\": \"%s\", \"matvec1_gbps\": %.3f, \"matvecN_gbps\": %.3f, "
                          "\"prefill512_tps\": %.2f, \"lane_4096r_gbps\": %.3f, \"dot_row_f32_gbps\": %.3f, "
                          "\"ref_matvec_gbps\": %.3f}%s\n",
                          r.type.c_str(), r.lane.c_str(), r.matvec1_gbps, r.matvecN_gbps, r.prefill512_tps,
                          r.lane_4096r_gbps, r.dot_row_f32_gbps, r.ref_matvec_gbps,
                          i + 1 < json_types.size() ? "," : "");
            j += buf_row;
        }
        j += "  ],\n";
        j += "  \"moe_layer\": {\n";
        j += "    \"what\": \"" + esc(L.what) + "\",\n";
        j += "    \"n_embd\": " + std::to_string(L.D) + ",\n";
        j += "    \"n_expert\": " + std::to_string(L.E) + ",\n";
        j += "    \"n_ff\": " + std::to_string(L.F) + ",\n";
        char ref_buf[256];
        std::snprintf(ref_buf, sizeof(ref_buf),
                      "    \"ref_decode_us\": %.2f,\n    \"ref_decode_gbps\": %.3f,\n",
                      t_ref * 1e6, read_tok / t_ref / 1e9);
        j += ref_buf;
        j += "    \"lanes\": [\n";
        for (size_t i = 0; i < json_moe.size(); ++i) {
            const auto & m = json_moe[i];
            char mbuf[512];
            std::snprintf(mbuf, sizeof(mbuf),
                          "      {\"lane\": \"%s\", \"decode_1t_us\": %.2f, \"decode_1t_gbps\": %.3f, "
                          "\"decode_nt_us\": %.2f, \"decode_nt_gbps\": %.3f, \"prefill512_tps\": %.2f}%s\n",
                          m.lane.c_str(), m.decode_1t_us, m.decode_1t_gbps, m.decode_nt_us, m.decode_nt_gbps,
                          m.prefill512_tps, i + 1 < json_moe.size() ? "," : "");
            j += mbuf;
        }
        j += "    ]\n";
        j += "  }\n";
        j += "}\n";
        if (json_path == "-") {
            std::fwrite(j.data(), 1, j.size(), stdout);
        } else {
            std::ofstream jf(json_path, std::ios::binary);
            if (!jf) {
                std::fprintf(stderr, "bench_cpu_lane: failed to write %s\n", json_path.c_str());
                return 1;
            }
            jf.write(j.data(), static_cast<std::streamsize>(j.size()));
        }
    }
    return 0;
}
