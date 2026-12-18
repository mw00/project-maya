// src/metal/metal_q4_test.cpp - the Qwen4 Metal engine against llama.cpp's own numbers.
//
//   metal_q4_test MODEL.gguf ORACLE_DIR [--tol REL] [--greedy N]
//   metal_q4_test MODEL.gguf ORACLE_DIR --against OTHER.gguf [--against-cpu 1] [--tol REL] [--decode-tol REL]
//                 [--greedy N]
//
// MODEL.gguf is one of the tiny qwen4exp files tools/qwen4/make_tiny_gguf.py writes (random weights, the real
// tensor names and keys) and ORACLE_DIR its directory under tests/qwen4moe/oracle/: dumps written by libllama at
// llama.cpp c1ba741d on the CPU (tests/qwen4moe/oracle/README.md gives the format, "Q4O1", and the runs).  Both
// are test inputs only; nothing of them is compiled in.  Gates, each against the dump of the same run:
//   batch     the 40-token prompt in one slice, the logits of every dumped position
//   chunked   the prompt in slices of 5 (the state carries across forwards)
//   decode    16 tokens, then one token a forward
//   long      64 tokens in one slice (only the files whose QSA drops pools have this dump)
//   greedy    N tokens decoded greedily one a forward; the same sequence in one slice must give the same argmax at
//             every position, and on the GPU a second engine on ggml-cpu must write the same tokens
// With --against, ORACLE_DIR gives the prompt only and no dump is compared: a second engine loads OTHER.gguf (on
// ggml-cpu with --against-cpu 1) and the two are compared on the logits of all 40 positions (one slice, then one
// token a forward, gated by --decode-tol when given), on the routers' expert choices and on the greedy chain.
// MAYA_Q4_ROWS=1 prints every position.
// The use: a quantized file against a copy with the same weights dequantized to F32 (llama-quantize
// --allow-requantize ... F32), which measures the quantized kernels apart from the reference's own rounding.
// MAYA_Q4_CPU=1 runs the engine on ggml-cpu (the reference backend).  The numbers printed: relative L2 and largest
// absolute difference of the logits, argmax agreement, the nodes of a one-token graph and the ops that did not run on
// the GPU.
#include "q4_metal.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <string>
#include <vector>

namespace {

struct Record {
    uint32_t dtype = 0;   // 0 f32, 1 i32, 2 i64
    std::vector<uint64_t> dims;
    std::vector<uint8_t> data;
    size_t count() const {
        size_t n = 1;
        for (uint64_t d : dims) n *= (size_t) d;
        return n;
    }
    std::vector<float> f32() const {
        std::vector<float> v(count());
        if (dtype == 0) std::memcpy(v.data(), data.data(), v.size() * 4);
        return v;
    }
    std::vector<int32_t> i32() const {
        std::vector<int32_t> v(count());
        if (dtype == 1) std::memcpy(v.data(), data.data(), v.size() * 4);
        else if (dtype == 2)
            for (size_t i = 0; i < v.size(); ++i) {
                int64_t x;
                std::memcpy(&x, data.data() + i * 8, 8);
                v[i] = (int32_t) x;
            }
        return v;
    }
};

// a Q4O1 file: "Q4O1", u32 records, then per record u32 name length, the name, u32 dtype, u32 ndim, u64 dims, data
bool read_q4o(const std::string& path, std::map<std::string, Record>& out) {
    FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) return false;
    char magic[4];
    uint32_t n = 0;
    bool ok = std::fread(magic, 1, 4, f) == 4 && std::memcmp(magic, "Q4O1", 4) == 0 && std::fread(&n, 4, 1, f) == 1;
    for (uint32_t i = 0; ok && i < n; ++i) {
        uint32_t len = 0, ndim = 0;
        Record r;
        ok = std::fread(&len, 4, 1, f) == 1 && len < 4096;
        std::string name(len, '\0');
        ok = ok && std::fread(name.data(), 1, len, f) == len && std::fread(&r.dtype, 4, 1, f) == 1 &&
             std::fread(&ndim, 4, 1, f) == 1 && ndim <= 8 && r.dtype <= 2;
        r.dims.resize(ndim);
        ok = ok && (ndim == 0 || std::fread(r.dims.data(), 8, ndim, f) == ndim);
        if (!ok) break;
        r.data.resize(r.count() * (r.dtype == 2 ? 8 : 4));
        ok = std::fread(r.data.data(), 1, r.data.size(), f) == r.data.size();
        out[name] = std::move(r);
    }
    std::fclose(f);
    return ok;
}

struct Diff {
    double rel = 0, max_abs = 0;
    int rows = 0, argmax_same = 0;
};

int32_t argmax(const float* l, size_t V) {
    size_t best = 0;
    for (size_t v = 1; v < V; ++v)
        if (l[v] > l[best]) best = v;
    return (int32_t) best;
}

// rows of a [n, V] against rows of b [m, V]: a's row ia[i] with b's row ib[i]
Diff compare(const std::vector<float>& a, const std::vector<int>& ia, const std::vector<float>& b,
             const std::vector<int>& ib, size_t V) {
    Diff d;
    double num = 0, den = 0;
    for (size_t r = 0; r < ia.size(); ++r) {
        const float* x = a.data() + (size_t) ia[r] * V;
        const float* y = b.data() + (size_t) ib[r] * V;
        for (size_t v = 0; v < V; ++v) {
            const double e = (double) x[v] - y[v];
            num += e * e;
            den += (double) y[v] * y[v];
            d.max_abs = std::max(d.max_abs, std::fabs(e));
        }
        ++d.rows;
        d.argmax_same += argmax(x, V) == argmax(y, V);
    }
    d.rel = std::sqrt(num) / std::sqrt(den);
    return d;
}

std::vector<int> iota(int n) {
    std::vector<int> v((size_t) n);
    for (int i = 0; i < n; ++i) v[(size_t) i] = i;
    return v;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 3) {
        std::fprintf(stderr, "usage: metal_q4_test MODEL.gguf ORACLE_DIR [--tol REL] [--greedy N] "
                             "[--against OTHER.gguf [--against-cpu 1] [--decode-tol REL]]\n");
        return 2;
    }
    const std::string gguf = argv[1], dir = argv[2];
    double tol = 1e-3, decode_tol = -1;
    int n_greedy = 16;
    std::string against;
    bool against_cpu = false;
    for (int i = 3; i + 1 < argc; i += 2) {
        if (!std::strcmp(argv[i], "--tol")) tol = std::atof(argv[i + 1]);
        else if (!std::strcmp(argv[i], "--greedy")) n_greedy = std::atoi(argv[i + 1]);
        else if (!std::strcmp(argv[i], "--against")) against = argv[i + 1];
        else if (!std::strcmp(argv[i], "--against-cpu")) against_cpu = std::atoi(argv[i + 1]) != 0;
        else if (!std::strcmp(argv[i], "--decode-tol")) decode_tol = std::atof(argv[i + 1]);
    }
    std::map<std::string, Record> batch;
    if (!read_q4o(dir + "/batch.q4o", batch) || !batch.count("tokens") || !batch.count("logits") ||
        !batch.count("logit_positions")) {
        std::fprintf(stderr, "metal_q4_test: cannot read %s/batch.q4o\n", dir.c_str());
        return 2;
    }
    const std::vector<int32_t> prompt = batch["tokens"].i32();

    maya::metal::Q4Options o;
    if (const char* v = std::getenv("MAYA_Q4_CPU"); v && *v && *v != '0') o.use_gpu = false;
    if (const char* v = std::getenv("MAYA_Q4_KV_F16"); v && *v && *v != '0') o.kv_f16 = true;
    if (const char* v = std::getenv("MAYA_Q4_ATTN_CHUNK"); v && *v) o.attn_chunk = std::atoi(v);
    o.keep_routes = !against.empty();
    maya::metal::Q4Metal model;
    model.set_options(o);
    std::string err;
    const int64_t ctx = 256;
    if (!model.load(gguf, ctx, err)) {
        std::fprintf(stderr, "metal_q4_test: %s\n", err.c_str());
        return 1;
    }
    std::fprintf(stderr, "metal_q4_test: %s\n", model.describe().c_str());
    const size_t V = (size_t) model.geometry().n_vocab;
    int fails = 0;
    auto fail = [&](const char* what) {
        std::fprintf(stderr, "metal_q4_test: %s: %s\n", what, err.c_str());
        return 1;
    };
    auto report = [&](const char* name, const Diff& d, double limit = -1) {
        const bool ok = d.rel < (limit > 0 ? limit : tol) && d.argmax_same == d.rows;
        std::printf("%-26s %s  rel L2 %.3e  max |diff| %.3e  argmax %d/%d\n", name, ok ? "OK" : "MISMATCH", d.rel,
                    d.max_abs, d.argmax_same, d.rows);
        if (!ok) ++fails;
    };

    // a greedy chain of n_greedy tokens after the prompt, one token a forward
    auto chain = [&](maya::metal::Q4Metal& mdl, std::vector<int32_t>& out) {
        mdl.reset();
        std::vector<float> lg;
        if (!mdl.forward(prompt, lg, err)) return false;
        out.clear();
        for (int i = 0; i < n_greedy; ++i) {
            out.push_back(argmax(lg.data(), V));
            if (i + 1 < n_greedy && !mdl.forward({out.back()}, lg, err)) return false;
        }
        return true;
    };

    // gate 1: the prompt in one slice, every dumped position against llama.cpp
    std::vector<float> one_shot;
    if (!model.forward_all(prompt, one_shot, err)) return fail("batch");
    const std::string fallbacks_prompt = model.cpu_fallbacks();
    const int nodes_prompt = model.stats().last_nodes;
    const std::vector<int32_t> routes = model.stats().last_routes;
    if (!against.empty()) {
        // --against: the same prompt through a second file.  The routers' expert sets of both runs are compared per
        // layer and token: a different set is a discrete change of the forward, after which the logits of that
        // position and of the later ones differ by more than rounding.  The gate is therefore on the positions
        // before the first such change (all of them when there is none).
        maya::metal::Q4Options o2 = o;
        if (against_cpu) o2.use_gpu = false;
        maya::metal::Q4Metal other;
        other.set_options(o2);
        if (!other.load(against, ctx, err) || (size_t) other.geometry().n_vocab != V) return fail("against");
        const size_t T = prompt.size(), nu = (size_t) model.geometry().n_expert_used;
        // cells of nu expert ids; by_token: the token is the outer index (one forward a token), else the inner one
        auto route_diff = [&](const std::vector<int32_t>& ra, const std::vector<int32_t>& rb, bool by_token,
                              size_t& differ, size_t& cells) {
            differ = cells = 0;
            size_t first = T;
            if (nu == 0 || ra.size() != rb.size() || ra.size() % (nu * T) != 0) return first;
            cells = ra.size() / nu;
            const size_t L = cells / T;
            for (size_t c = 0; c < cells; ++c) {
                std::vector<int32_t> x(ra.begin() + (long) (c * nu), ra.begin() + (long) ((c + 1) * nu));
                std::vector<int32_t> y(rb.begin() + (long) (c * nu), rb.begin() + (long) ((c + 1) * nu));
                std::sort(x.begin(), x.end());
                std::sort(y.begin(), y.end());
                if (x == y) continue;
                ++differ;
                first = std::min(first, by_token ? c / L : c % T);
            }
            return first;
        };
        const char* rows_env = std::getenv("MAYA_Q4_ROWS");
        const bool all_rows = rows_env && *rows_env && *rows_env != '0';
        auto gate = [&](const char* name, const std::vector<float>& la, const std::vector<float>& lb,
                        const std::vector<int32_t>& ra, const std::vector<int32_t>& rb, bool by_token,
                        double limit) {
            size_t differ = 0, cells = 0;
            const size_t first = route_diff(ra, rb, by_token, differ, cells);
            const Diff d = compare(la, iota((int) T), lb, iota((int) T), V);
            if (all_rows)
                for (int r = 0; r < (int) T; ++r) {
                    const Diff dr = compare(la, {r}, lb, {r}, V);
                    std::printf("  row %2d token %4d  rel L2 %.3e  max |diff| %.3e\n", r, prompt[(size_t) r], dr.rel,
                                dr.max_abs);
                }
            if (differ == 0) {
                report(name, d, limit);
                std::printf("%-26s 0 of %zu (layer, token) expert sets differ\n", "  router choices", cells);
                return;
            }
            std::printf("%-26s --  rel L2 %.3e  max |diff| %.3e  argmax %d/%d (all positions, not gated)\n", name, d.rel,
                        d.max_abs, d.argmax_same, d.rows);
            std::printf("%-26s %zu of %zu (layer, token) expert sets differ, the first at position %zu\n",
                        "  router choices", differ, cells, first);
            if (first == 0) {
                std::printf("%-26s MISMATCH  no position before the first router difference\n", name);
                ++fails;
                return;
            }
            char label[64];
            std::snprintf(label, sizeof label, "  positions 0 to %zu", first - 1);
            report(label, compare(la, iota((int) first), lb, iota((int) first), V), limit);
        };

        // one slice: ggml-metal's mul_mm for the quantized products
        std::vector<float> ref;
        if (!other.forward_all(prompt, ref, err)) return fail("against");
        gate(o2.use_gpu == o.use_gpu ? "batch vs other file" : "batch vs other on ggml-cpu", one_shot, ref, routes,
             other.stats().last_routes, false, tol);

        // one token a forward: the matvec kernels
        {
            std::vector<float> la, lb, rows;
            std::vector<int32_t> ra, rb;
            model.reset();
            other.reset();
            for (size_t at = 0; at < T; ++at) {
                if (!model.forward_all({prompt[at]}, rows, err)) return fail("against, decode");
                la.insert(la.end(), rows.begin(), rows.end());
                ra.insert(ra.end(), model.stats().last_routes.begin(), model.stats().last_routes.end());
                if (!other.forward_all({prompt[at]}, rows, err)) return fail("against, decode");
                lb.insert(lb.end(), rows.begin(), rows.end());
                rb.insert(rb.end(), other.stats().last_routes.begin(), other.stats().last_routes.end());
            }
            gate(o2.use_gpu == o.use_gpu ? "decode vs other file" : "decode vs other on ggml-cpu", la, lb, ra, rb, true,
                 decode_tol > 0 ? decode_tol : tol);
        }

        std::vector<int32_t> a, b;
        if (!chain(model, a) || !chain(other, b)) return fail("greedy");
        int same = 0, first = n_greedy;
        for (int i = 0; i < n_greedy; ++i) {
            same += a[(size_t) i] == b[(size_t) i];
            if (a[(size_t) i] != b[(size_t) i] && first == n_greedy) first = i;
        }
        std::printf("%-26s %s  %d/%d tokens, equal up to token %d\n", "greedy vs other",
                    same == n_greedy ? "OK" : "MISMATCH", same, n_greedy, first);
        if (same != n_greedy) ++fails;
        std::printf("%s\n", fails == 0 ? "PASS" : "FAIL");
        return fails == 0 ? 0 : 1;
    }
    {
        const std::vector<float> ref = batch["logits"].f32();
        const std::vector<int32_t> lp = batch["logit_positions"].i32();
        report("batch vs llama.cpp", compare(one_shot, std::vector<int>(lp.begin(), lp.end()), ref, iota((int) lp.size()), V));
    }

    // gate 2: the prompt in slices of 5 against its dump, and against the one-slice run
    std::map<std::string, Record> rec;
    if (read_q4o(dir + "/chunked.q4o", rec) && rec.count("logits")) {
        model.reset();
        std::vector<float> all, rows;
        for (size_t at = 0; at < prompt.size(); at += 5) {
            const std::vector<int32_t> part(prompt.begin() + (long) at,
                                            prompt.begin() + (long) std::min(prompt.size(), at + 5));
            if (!model.forward_all(part, rows, err)) return fail("chunked");
            all.insert(all.end(), rows.begin(), rows.end());
        }
        const std::vector<int> every = iota((int) prompt.size());
        report("chunked vs llama.cpp", compare(all, every, rec["logits"].f32(), every, V));
        report("chunked vs one slice", compare(all, every, one_shot, every, V));
    }

    // gate 3: 16 tokens, then one token a forward
    rec.clear();
    int nodes_token = 0;
    std::string fallbacks_token;
    if (read_q4o(dir + "/decode.q4o", rec) && rec.count("logits")) {
        model.reset();
        std::vector<float> all, rows;
        if (!model.forward_all(std::vector<int32_t>(prompt.begin(), prompt.begin() + 16), all, err)) return fail("decode");
        for (size_t at = 16; at < prompt.size(); ++at) {
            if (!model.forward_all({prompt[at]}, rows, err)) return fail("decode");
            all.insert(all.end(), rows.begin(), rows.end());
        }
        nodes_token = model.stats().last_nodes;
        fallbacks_token = model.cpu_fallbacks();
        const std::vector<int> every = iota((int) prompt.size());
        report("decode vs llama.cpp", compare(all, every, rec["logits"].f32(), every, V));
        report("decode vs one slice", compare(all, every, one_shot, every, V));
    }

    // gate 4: the 64-token prompt, where QSA keeps fewer cells than a token sees
    rec.clear();
    if (read_q4o(dir + "/long.q4o", rec) && rec.count("logits") && rec.count("tokens")) {
        model.reset();
        const std::vector<int32_t> ids = rec["tokens"].i32();
        std::vector<float> all;
        if (!model.forward_all(ids, all, err)) return fail("long");
        const std::vector<int> every = iota((int) ids.size());
        report("long (QSA drops pools)", compare(all, every, rec["logits"].f32(), every, V));
        // the same, one token a forward from position 40: the decode path over a pruned selection
        model.reset();
        std::vector<float> step, rows;
        if (!model.forward_all(std::vector<int32_t>(ids.begin(), ids.begin() + 40), step, err)) return fail("long");
        for (size_t at = 40; at < ids.size(); ++at) {
            if (!model.forward_all({ids[at]}, rows, err)) return fail("long");
            step.insert(step.end(), rows.begin(), rows.end());
        }
        report("long, decoded from 40", compare(step, every, rec["logits"].f32(), every, V));
    }

    // gate 5: a greedy chain, one token a forward; the whole sequence in one slice gives the same argmax at every
    // position, and (on the GPU) ggml-cpu writes the same tokens
    {
        std::vector<int32_t> a;
        if (!chain(model, a)) return fail("greedy");
        model.reset();
        std::vector<int32_t> seq = prompt;
        seq.insert(seq.end(), a.begin(), a.end() - 1);
        std::vector<float> all;
        if (!model.forward_all(seq, all, err)) return fail("greedy");
        int same = 0;
        for (int i = 0; i < n_greedy; ++i)
            same += argmax(all.data() + (prompt.size() - 1 + (size_t) i) * V, V) == a[(size_t) i];
        std::printf("%-26s %s  %d/%d tokens\n", "greedy vs one slice", same == n_greedy ? "OK" : "MISMATCH", same, n_greedy);
        if (same != n_greedy) ++fails;
        if (o.use_gpu) {
            maya::metal::Q4Options oc = o;
            oc.use_gpu = false;
            maya::metal::Q4Metal ref;
            ref.set_options(oc);
            std::vector<int32_t> b;
            if (!ref.load(gguf, ctx, err) || !chain(ref, b)) return fail("greedy on ggml-cpu");
            same = 0;
            for (int i = 0; i < n_greedy; ++i) same += a[(size_t) i] == b[(size_t) i];
            std::printf("%-26s %s  %d/%d tokens\n", "greedy vs ggml-cpu", same == n_greedy ? "OK" : "MISMATCH", same,
                        n_greedy);
            if (same != n_greedy) ++fails;
        }
        std::printf("greedy tokens:");
        for (int32_t t : a) std::printf(" %d", t);
        std::printf("\n");
    }

    std::printf("graph nodes: %d for the %zu-token prompt, %d for one token\n", nodes_prompt, prompt.size(), nodes_token);
    if (o.use_gpu) {
        std::printf("ops off the GPU, one-token graph: %s", fallbacks_token.empty() ? "none\n" : "\n");
        std::printf("%s", fallbacks_token.c_str());
        if (fallbacks_prompt != fallbacks_token) {
            std::printf("ops off the GPU, prompt graph: %s", fallbacks_prompt.empty() ? "none\n" : "\n");
            std::printf("%s", fallbacks_prompt.c_str());
        }
    }
    std::printf("%s\n", fails == 0 ? "PASS" : "FAIL");
    return fails == 0 ? 0 : 1;
}
