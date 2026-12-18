// metal-kernel-bench: ggml-metal's matrix kernels one at a time, at the shapes and quant types of GLM-5.3-Flash
// Maya-S-v2-IQ2_XXS, for 1 .. 32 rows.  A decode token is one row through every matrix of the model and a verify
// window is T rows; this program times each matrix product alone and scales it by the number of times a token runs
// it, so the kernel that owns the time of a token or of a window row has a name.
//
//   metal-kernel-bench [--rows 1,2,3,4,8,16,32] [--only <text>] [--min-ms 200] [--check] [--verbose]
//
// --check also runs each product on ggml-cpu and prints the largest difference (relative to the largest output):
// a kernel that computes nothing would be fast and wrong.  It doubles the peak memory.
//
// Weights are synthetic (random, valid blocks), and a case holds several copies of its matrix (or 288 experts) so a
// call reads memory the previous call did not touch, as a layer does in the model.  The time of one call is the
// slope between a graph of 1 and a graph of n products (the fixed cost of a graph, the command buffer and its
// wait, is reported apart).  Peak memory is about 1 GB: the cases run one after another.
//
// GGML_METAL_CONCURRENCY_DISABLE=1 gives each product alone on the GPU (ggml-metal otherwise encodes independent
// nodes as concurrent dispatches, in this program and in the engine).  Not a ctest: it measures, it does not gate.
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"

#include <algorithm>
#include <chrono>
#include <cinttypes>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <string>
#include <vector>

namespace {

// ---------------------------------------------------------------- the pipelines ggml-metal compiles (its debug log)

std::vector<std::string> g_compiled;   // every pipeline name, in the order ggml-metal compiled them
bool g_verbose = false;

void log_cb(ggml_log_level level, const char* text, void*) {
    if (level == GGML_LOG_LEVEL_DEBUG) {
        if (const char* p = std::strstr(text, "compiling pipeline:")) {
            if (const char* n = std::strstr(p, "name = '")) {
                n += 8;
                if (const char* e = std::strchr(n, '\'')) g_compiled.emplace_back(n, e);
            }
        }
        return;
    }
    if (g_verbose || level == GGML_LOG_LEVEL_WARN || level == GGML_LOG_LEVEL_ERROR) std::fputs(text, stderr);
}

// ---------------------------------------------------------------- cases

enum Kind { MAT, MAT_ID, SMALL };

struct Case {
    const char* name;
    Kind kind;
    ggml_type type;
    int n_in, n_out;
    int heads;          // MAT: one matrix per head (the weight's third axis, the DSA layers' attn_k_b)
    bool x_per_expert;  // MAT_ID: the input has one column per routed expert (the down projection)
    int calls;          // products of this case in one decode token (see the table below)
    const char* group;  // for the summary
};

constexpr int kExperts = 288, kUsed = 8;

// The main stack of Maya-S-v2-IQ2_XXS, from the GGUF's tensor list: blocks 0 .. 44 (34 KDA, 11 DSA), dense FFN in
// blocks 0 .. 2, MoE in blocks 3 .. 44, two mHC mixes a block, one head.  Block 45 (the NextN block of MTP) and the
// DSA layers' attention products themselves (gathers, mul_mm or ggml_sparse_mla, attn_v_b) are not in this list.
const Case kCases[] = {
    {"kda q/k/v", MAT, GGML_TYPE_Q6_K, 4096, 8192, 1, false, 34 * 3, "dense Q6_K"},
    {"kda attn_output", MAT, GGML_TYPE_Q6_K, 8192, 4096, 1, false, 34, "dense Q6_K"},
    {"dsa attn_output", MAT, GGML_TYPE_Q6_K, 16384, 4096, 1, false, 11, "dense Q6_K"},
    {"dsa q_a", MAT, GGML_TYPE_Q6_K, 4096, 1536, 1, false, 11, "dense Q6_K"},
    {"dsa q_b", MAT, GGML_TYPE_Q6_K, 1536, 16384, 1, false, 11, "dense Q6_K"},
    {"dsa kv_a", MAT, GGML_TYPE_Q6_K, 4096, 512, 1, false, 11, "dense Q6_K"},
    {"dsa k_b x64 heads", MAT, GGML_TYPE_Q6_K, 256, 512, 64, false, 11, "dense Q6_K"},
    {"shared gate/up", MAT, GGML_TYPE_Q6_K, 4096, 2048, 1, false, 42 * 2, "dense Q6_K"},
    {"shared down", MAT, GGML_TYPE_Q6_K, 2048, 4096, 1, false, 42, "dense Q6_K"},
    {"ffn gate/up", MAT, GGML_TYPE_Q6_K, 4096, 12288, 1, false, 3 * 2, "dense Q6_K"},
    {"ffn down", MAT, GGML_TYPE_Q6_K, 12288, 4096, 1, false, 3, "dense Q6_K"},
    {"head", MAT, GGML_TYPE_Q6_K, 4096, 154880, 1, false, 1, "head Q6_K"},
    // ssm_f_a, ssm_g_a (KDA), indexer.attn_k, indexer_compressor_gate (DSA)
    {"gate_a / indexer", MAT, GGML_TYPE_Q8_0, 4096, 128, 1, false, 34 * 2 + 11 * 2, "small Q8_0"},
    {"kda gate_b", MAT, GGML_TYPE_Q8_0, 128, 8192, 1, false, 34 * 2, "small Q8_0"},
    {"kda beta", MAT, GGML_TYPE_Q8_0, 4096, 64, 1, false, 34, "small Q8_0"},
    {"dsa indexer q_b", MAT, GGML_TYPE_Q8_0, 1536, 4096, 1, false, 11, "small Q8_0"},
    {"dsa indexer proj", MAT, GGML_TYPE_Q8_0, 4096, 32, 1, false, 11, "small Q8_0"},
    {"router", MAT, GGML_TYPE_F32, 4096, kExperts, 1, false, 42, "float F32"},
    {"mhc mix", MAT, GGML_TYPE_F32, 16384, 24, 1, false, 45 * 2, "float F32"},
    {"experts gate/up", MAT_ID, GGML_TYPE_IQ2_XXS, 4096, 2048, 1, false, 42 * 2, "experts gate/up"},
    {"experts down", MAT_ID, GGML_TYPE_IQ2_S, 2048, 4096, 1, true, 34, "experts down"},
    {"experts down", MAT_ID, GGML_TYPE_IQ3_XXS, 2048, 4096, 1, true, 8, "experts down"},
    // an add of a [4096, rows] tensor: what one of the graph's few thousand small nodes costs (no call count:
    // the engine's small nodes are of many kinds)
    {"small node (add)", SMALL, GGML_TYPE_F32, 4096, 4096, 1, false, 0, "-"},
};

bool is_float(ggml_type t) { return t == GGML_TYPE_F32 || t == GGML_TYPE_F16 || t == GGML_TYPE_BF16; }

// ---------------------------------------------------------------- synthetic data

uint64_t g_rng = 0x9E3779B97F4A7C15ull;
uint64_t rnd() {   // xorshift64*
    g_rng ^= g_rng >> 12;
    g_rng ^= g_rng << 25;
    g_rng ^= g_rng >> 27;
    return g_rng * 0x2545F4914F6CDD1Dull;
}
float rndf() { return (float) ((rnd() >> 40) / (double) (1 << 24)) * 2.0f - 1.0f; }

// Random weights of type t: every bit pattern of these block formats is a valid block, apart from the block's f16
// scale (random bits there can be inf or NaN), which is set to a small number.
void fill_weights(ggml_tensor* t) {
    const size_t total = ggml_nbytes(t);
    std::vector<uint8_t> pat;
    if (t->type == GGML_TYPE_F32) {
        pat.resize(std::min<size_t>(total, 4u << 20));
        for (size_t i = 0; i + 4 <= pat.size(); i += 4) {
            const float v = 0.05f * rndf();
            std::memcpy(&pat[i], &v, 4);
        }
    } else {
        const size_t bs = ggml_type_size(t->type);
        size_t d_at = 0;   // offset of the block's f16 scale
        switch (t->type) {
            case GGML_TYPE_Q6_K: GGML_ASSERT(bs == 210); d_at = 208; break;
            case GGML_TYPE_Q5_K: GGML_ASSERT(bs == 176); break;   // (d, then dmin: both set below)
            case GGML_TYPE_Q8_0: GGML_ASSERT(bs == 34); break;
            case GGML_TYPE_IQ2_XXS: GGML_ASSERT(bs == 66); break;
            case GGML_TYPE_IQ2_S: GGML_ASSERT(bs == 82); break;
            case GGML_TYPE_IQ3_XXS: GGML_ASSERT(bs == 98); break;
            default: GGML_ABORT("metal-kernel-bench: no synthetic blocks for this type");
        }
        const size_t nb = std::min<size_t>(total / bs, (4u << 20) / bs);
        pat.resize(nb * bs);
        for (size_t i = 0; i + 8 <= pat.size(); i += 8) {
            const uint64_t v = rnd();
            std::memcpy(&pat[i], &v, 8);
        }
        const ggml_fp16_t d = ggml_fp32_to_fp16(1.0f / 256.0f);
        for (size_t b = 0; b < nb; ++b) {
            std::memcpy(&pat[b * bs + d_at], &d, sizeof d);
            if (t->type == GGML_TYPE_Q5_K) std::memcpy(&pat[b * bs + 2], &d, sizeof d);
        }
    }
    for (size_t off = 0; off < total; off += pat.size())
        ggml_backend_tensor_set(t, pat.data(), off, std::min(pat.size(), total - off));
}

// ---------------------------------------------------------------- the kernel a product takes

std::string lower_type(ggml_type t) { return ggml_type_name(t); }

// ggml-metal's choice (ggml_metal_op_mul_mat, ggml_metal_op_mul_mat_id), as a pipeline-name prefix.  It names the
// kernel of a product whose pipeline an earlier product already compiled (then the log has no line to read).
// q6_r1: Q6_K weights take the multi-row matvec of third_party/ggml/metal-q6k-multirow-matvec.patch at 2 .. 8 rows
// (probed at start); upstream they take the plain matvec at 2 and 3 rows and the small-batch kernels from 4.
std::string predict(const Case& c, int rows, bool q6_r1) {
    const std::string ty = lower_type(c.type);
    if (c.kind == MAT_ID) return (rows >= 32 ? "kernel_mul_mm_id_" : "kernel_mul_mv_id_") + ty + "_f32";
    if (is_float(c.type)) return "kernel_mul_mv_" + ty + "_f32";   // the engine's mm(): a matvec per column
    const bool kq = c.type == GGML_TYPE_Q6_K;
    if (kq && q6_r1 && rows >= 2 && rows <= 8)
        return "kernel_mul_mv_" + ty + "_f32_r1_" + std::to_string(rows <= 4 ? rows : (rows + 1) / 2);
    if (c.n_in % 128 == 0 && rows >= (kq ? 4 : 2) && rows <= 8) {
        static const int r1[] = {0, 0, 2, 3, 4, 5, 3, 4, 4};
        return "kernel_mul_mv_ext_" + ty + "_f32_r1_" + std::to_string(r1[rows]);
    }
    if (c.n_in >= 64 && rows > 8) return "kernel_mul_mm_" + ty + "_f32";
    return "kernel_mul_mv_" + ty + "_f32";
}

bool starts_with(const std::string& s, const std::string& p) { return s.compare(0, p.size(), p) == 0; }

// is pipeline `name` one of kernel `want`?  A suffix is a variant of the kernel ("_4" of the F32 matvec) or its
// specialization constants; "_r1_<n>" after the plain matvec's name is a kernel of its own (the multi-row one).
bool is_kernel(const std::string& name, const std::string& want) {
    if (!starts_with(name, want)) return false;
    if (name.size() == want.size()) return true;
    return name[want.size()] == '_' && name.compare(want.size(), 4, "_r1_") != 0;
}

// the pipeline name without its specialization constants ("_nsg=2_ne12=1..."), which no reader needs
std::string short_name(const std::string& n) {
    std::string s = n;
    const size_t eq = s.find('=');
    if (eq != std::string::npos) {
        const size_t us = s.rfind('_', eq);
        if (us != std::string::npos) s.erase(us);
    }
    if (starts_with(s, "kernel_")) s.erase(0, 7);
    return s;
}

// ---------------------------------------------------------------- one measurement

struct Bench {
    ggml_backend_t gpu = nullptr, cpu = nullptr;
    ggml_backend_sched_t sched = nullptr;
    double min_ms = 200;
    bool check = false;
};

struct Timing {
    double med = 0, best = 0;   // ms per graph
    std::string compiled;       // the matrix pipeline this graph compiled, if it was new
    double err = -1;            // --check: the first product against ggml-cpu, max |diff| / max |cpu|
};

// the product y (weights w, input x, expert ids or null) again on ggml-cpu, from host copies of its tensors
double check_cpu(const Case& c, ggml_tensor* w, ggml_tensor* x, ggml_tensor* ids, ggml_tensor* y) {
    const size_t mem = ggml_nbytes(w) + ggml_nbytes(x) + 2 * ggml_nbytes(y) + (64u << 20);
    ggml_init_params ip{mem, nullptr, false};
    ggml_context* ctx = ggml_init(ip);
    GGML_ASSERT(ctx);
    auto host = [&](ggml_tensor* t) {
        ggml_tensor* h = ggml_dup_tensor(ctx, t);
        ggml_backend_tensor_get(t, h->data, 0, ggml_nbytes(t));
        return h;
    };
    ggml_tensor* hw = host(w);
    ggml_tensor* hx = host(x);
    ggml_tensor* ref = c.kind == MAT_ID ? ggml_mul_mat_id(ctx, hw, hx, host(ids)) : ggml_mul_mat(ctx, hw, hx);
    ggml_cgraph* gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, ref);
    GGML_ASSERT(ggml_graph_compute_with_ctx(ctx, gf, 8) == GGML_STATUS_SUCCESS);
    std::vector<float> got((size_t) ggml_nelements(y));
    ggml_backend_tensor_get(y, got.data(), 0, got.size() * sizeof(float));
    GGML_ASSERT(ggml_nelements(ref) == ggml_nelements(y));
    const float* r = (const float*) ref->data;
    double diff = 0, top = 0;
    for (size_t i = 0; i < got.size(); ++i) {
        diff = std::max(diff, (double) std::fabs(got[i] - r[i]));
        top = std::max(top, (double) std::fabs(r[i]));
    }
    ggml_free(ctx);
    return top > 0 ? diff / top : (diff > 0 ? 1.0 : 0.0);
}

// a graph of n products of case c over `rows` rows, weights w[i % w.size()]
Timing run_graph(Bench& B, const Case& c, const std::vector<ggml_tensor*>& w, int rows, int n) {
    // the inputs: on the GPU like the weights, so the graph has nothing to upload
    ggml_init_params ip{ggml_tensor_overhead() * (size_t) (n + 4), nullptr, true};
    ggml_context* ictx = ggml_init(ip);
    ggml_tensor* x = nullptr;
    std::vector<ggml_tensor*> ids;
    if (c.kind == MAT_ID) {
        x = ggml_new_tensor_3d(ictx, GGML_TYPE_F32, c.n_in, c.x_per_expert ? kUsed : 1, rows);
        for (int i = 0; i < n; ++i) ids.push_back(ggml_new_tensor_2d(ictx, GGML_TYPE_I32, kUsed, rows));
    } else if (c.kind == MAT && is_float(c.type)) {
        x = ggml_new_tensor_3d(ictx, GGML_TYPE_F32, c.n_in, 1, rows);   // the engine's mm(): columns on a broadcast axis
    } else if (c.kind == MAT && c.heads > 1) {
        x = ggml_new_tensor_3d(ictx, GGML_TYPE_F32, c.n_in, rows, c.heads);
    } else {
        x = ggml_new_tensor_2d(ictx, GGML_TYPE_F32, c.n_in, rows);
    }
    ggml_backend_buffer_t ibuf = ggml_backend_alloc_ctx_tensors(ictx, B.gpu);
    GGML_ASSERT(ibuf);
    {
        std::vector<float> v((size_t) ggml_nelements(x));
        for (float& f : v) f = rndf();
        ggml_backend_tensor_set(x, v.data(), 0, v.size() * sizeof(float));
        std::vector<int32_t> e((size_t) kUsed * rows);
        for (ggml_tensor* t : ids) {   // 8 different experts a row, as a top-k gives
            for (int r = 0; r < rows; ++r)
                for (int k = 0; k < kUsed;) {
                    const int32_t id = (int32_t) (rnd() % kExperts);
                    bool dup = false;
                    for (int j = 0; j < k; ++j) dup |= e[(size_t) r * kUsed + j] == id;
                    if (!dup) e[(size_t) r * kUsed + k++] = id;
                }
            ggml_backend_tensor_set(t, e.data(), 0, e.size() * sizeof(int32_t));
        }
    }

    const size_t nodes = (size_t) n + 16;
    const size_t mem = ggml_tensor_overhead() * nodes + ggml_graph_overhead_custom(nodes, false);
    ggml_init_params gp{mem, nullptr, true};
    ggml_context* ctx = ggml_init(gp);
    ggml_cgraph* gf = ggml_new_graph_custom(ctx, nodes, false);
    ggml_tensor* chain = x;
    ggml_tensor* first = nullptr;
    for (int i = 0; i < n; ++i) {
        ggml_tensor* y;
        if (c.kind == MAT_ID) y = ggml_mul_mat_id(ctx, w[0], x, ids[(size_t) i]);
        else if (c.kind == MAT) y = ggml_mul_mat(ctx, w[(size_t) i % w.size()], x);
        else y = chain = ggml_add(ctx, chain, x);
        if (c.kind != SMALL || i == n - 1) {
            ggml_set_output(y);
            ggml_build_forward_expand(gf, y);
        }
        if (!first) first = y;
    }

    const size_t seen = g_compiled.size();
    ggml_backend_sched_reset(B.sched);
    GGML_ASSERT(ggml_backend_sched_alloc_graph(B.sched, gf));
    for (int i = 0; i < ggml_graph_n_nodes(gf); ++i)
        if (ggml_backend_sched_get_tensor_backend(B.sched, ggml_graph_node(gf, i)) != B.gpu)
            GGML_ABORT("metal-kernel-bench: a node of this case runs on the CPU");

    auto once = [&] {
        const auto t0 = std::chrono::steady_clock::now();
        GGML_ASSERT(ggml_backend_sched_graph_compute(B.sched, gf) == GGML_STATUS_SUCCESS);
        return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    };
    Timing T;
    once();   // compiles the pipelines
    for (size_t i = seen; i < g_compiled.size(); ++i)
        if (starts_with(g_compiled[i], "kernel_mul_m") && g_compiled[i].find("_amax") == std::string::npos &&
            g_compiled[i].find("_map0") == std::string::npos)
            T.compiled = g_compiled[i];
    once();
    std::vector<double> ms;
    double sum = 0;
    while (ms.size() < 12 || (sum < B.min_ms && ms.size() < 400)) {
        ms.push_back(once());
        sum += ms.back();
    }
    std::sort(ms.begin(), ms.end());
    T.med = ms[ms.size() / 2];
    T.best = ms[0];
    if (B.check && n == 1 && c.kind != SMALL) T.err = check_cpu(c, w[0], x, ids.empty() ? nullptr : ids[0], first);

    ggml_backend_sched_reset(B.sched);
    ggml_free(ctx);
    ggml_backend_buffer_free(ibuf);
    ggml_free(ictx);
    return T;
}

struct Result {
    double call = 0, call_best = 0, fixed = 0;   // ms: one product (median, best), the graph's fixed cost
    double gbs = 0;                              // weight bytes x rows a second, GB/s
    std::string kernel;
};

// does Q6_K weight take the multi-row matvec at 2 rows (third_party/ggml/metal-q6k-multirow-matvec.patch) or the
// plain one (upstream)?  2 heads: a pipeline has its head count in its name, and no case has 2, so this one is new.
bool probe_q6_r1(Bench& B) {
    const Case c{"probe", MAT, GGML_TYPE_Q6_K, 256, 64, 2, false, 0, "-"};
    ggml_init_params ip{ggml_tensor_overhead() * 2, nullptr, true};
    ggml_context* wctx = ggml_init(ip);
    ggml_tensor* w = ggml_new_tensor_3d(wctx, c.type, c.n_in, c.n_out, c.heads);
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(wctx, B.gpu);
    GGML_ASSERT(buf);
    fill_weights(w);
    const double keep = B.min_ms;
    B.min_ms = 0;
    const Timing t = run_graph(B, c, {w}, 2, 1);
    B.min_ms = keep;
    ggml_backend_buffer_free(buf);
    ggml_free(wctx);
    return starts_with(t.compiled, "kernel_mul_mv_q6_K_f32_r1_");
}

}  // namespace

int main(int argc, char** argv) {
    std::vector<int> rows_list = {1, 2, 3, 4, 8, 16, 32};
    std::string only;
    Bench B;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--rows" && i + 1 < argc) {
            rows_list.clear();
            for (char* p = std::strtok(argv[++i], ","); p; p = std::strtok(nullptr, ",")) rows_list.push_back(std::atoi(p));
        } else if (a == "--only" && i + 1 < argc) {
            only = argv[++i];
        } else if (a == "--min-ms" && i + 1 < argc) {
            B.min_ms = std::atof(argv[++i]);
        } else if (a == "--check") {
            B.check = true;
        } else if (a == "--verbose") {
            g_verbose = true;
        } else {
            std::fprintf(stderr, "usage: metal-kernel-bench [--rows 1,2,3,4,8,16,32] [--only <text>] [--min-ms 200] [--check] [--verbose]\n");
            return 2;
        }
    }
    for (int r : rows_list)
        if (r < 1 || r > 1024) {
            std::fprintf(stderr, "metal-kernel-bench: rows are 1 .. 1024\n");
            return 2;
        }

    ggml_log_set(log_cb, nullptr);
    ggml_backend_dev_t dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU);
    if (!dev) dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_IGPU);
    if (!dev || !(B.gpu = ggml_backend_dev_init(dev, nullptr))) {
        std::fprintf(stderr, "metal-kernel-bench: no Metal GPU (inside a command sandbox the GPU is hidden)\n");
        return 1;
    }
    B.cpu = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
    ggml_backend_t be[2] = {B.gpu, B.cpu};
    B.sched = ggml_backend_sched_new(be, nullptr, 2, 1024, false, false);   // as the engine's (glm_metal_load.cpp)
    GGML_ASSERT(B.cpu && B.sched);

    const bool q6_r1 = probe_q6_r1(B);
    std::printf("# metal-kernel-bench on %s\n", ggml_backend_dev_description(dev));
    std::printf("# Q6_K at 2 .. 8 rows: %s\n",
                q6_r1 ? "multi-row matvec (metal-q6k-multirow-matvec.patch applied)" : "upstream kernels, patch not applied");
    std::printf("# concurrency %s; ms/call = slope between graphs of 1 and n products (median; best in brackets)\n",
                std::getenv("GGML_METAL_CONCURRENCY_DISABLE") ? "off" : "on");
    std::printf("# GB/s = weight bytes one row reads x rows / time\n\n");
    std::printf("%-18s %-8s %-14s %4s %10s %10s %9s %8s %8s%s  %s\n", "case", "type", "shape", "rows", "ms/call",
                "(best)", "ms/row", "GB/s", "graph ms", B.check ? "  vs cpu" : "", "kernel");

    const size_t n_cases = sizeof kCases / sizeof kCases[0];
    std::vector<std::vector<Result>> res(n_cases, std::vector<Result>(rows_list.size()));
    for (size_t ci = 0; ci < n_cases; ++ci) {
        const Case& c = kCases[ci];
        const std::string label = std::string(c.name) + " " + ggml_type_name(c.type);
        if (!only.empty() && label.find(only) == std::string::npos) continue;

        // the weights: copies of the matrix up to about 256 MB (at most 16), or the 288 experts
        ggml_init_params ip{ggml_tensor_overhead() * 20, nullptr, true};
        ggml_context* wctx = ggml_init(ip);
        std::vector<ggml_tensor*> w;
        size_t row_bytes = 0;   // weight bytes one row reads
        if (c.kind == MAT_ID) {
            w.push_back(ggml_new_tensor_3d(wctx, c.type, c.n_in, c.n_out, kExperts));
            row_bytes = ggml_nbytes(w[0]) / kExperts * kUsed;
        } else if (c.kind == MAT) {
            ggml_tensor* t0 = c.heads > 1 ? ggml_new_tensor_3d(wctx, c.type, c.n_in, c.n_out, c.heads)
                                          : ggml_new_tensor_2d(wctx, c.type, c.n_in, c.n_out);
            w.push_back(t0);
            row_bytes = ggml_nbytes(t0);
            const size_t copies = std::clamp<size_t>((256u << 20) / row_bytes, 1, 16);
            while (w.size() < copies) w.push_back(ggml_dup_tensor(wctx, t0));
        }
        ggml_backend_buffer_t wbuf = w.empty() ? nullptr : ggml_backend_alloc_ctx_tensors(wctx, B.gpu);
        GGML_ASSERT(w.empty() || wbuf);
        for (ggml_tensor* t : w) fill_weights(t);

        // graphs of n_lo and n_hi products: the slope is one product, the rest is the graph's fixed cost
        const int n_lo = c.kind == SMALL ? 16 : 1;
        const int n_hi = c.kind == SMALL ? 272 : row_bytes > (256u << 20) ? 4 : 16;
        char shape[64];
        if (c.kind == MAT_ID) std::snprintf(shape, sizeof shape, "%d>%d %d/%d", c.n_in, c.n_out, kUsed, kExperts);
        else if (c.heads > 1) std::snprintf(shape, sizeof shape, "%d>%d x%d", c.n_in, c.n_out, c.heads);
        else std::snprintf(shape, sizeof shape, "%d>%d", c.n_in, c.n_out);

        for (size_t ri = 0; ri < rows_list.size(); ++ri) {
            const int rows = rows_list[ri];
            const Timing lo = run_graph(B, c, w, rows, n_lo);
            const Timing hi = run_graph(B, c, w, rows, n_hi);
            Result& R = res[ci][ri];
            R.call = std::max(0.0, (hi.med - lo.med) / (n_hi - n_lo));
            R.call_best = std::max(0.0, (hi.best - lo.best) / (n_hi - n_lo));
            R.fixed = std::max(0.0, lo.med - R.call * n_lo);
            R.gbs = R.call > 0 ? (double) row_bytes * rows / (R.call * 1e-3) / 1e9 : 0;
            if (c.kind != SMALL) {
                // the pipeline this case compiled, else the one of ggml-metal's rule among those compiled before
                const std::string want = predict(c, rows, q6_r1);
                std::string name = !lo.compiled.empty() ? lo.compiled : hi.compiled;
                if (name.empty())
                    for (const std::string& s : g_compiled)
                        if (is_kernel(s, want)) name = s;
                R.kernel = name.empty() ? short_name(want) + " ?" : short_name(name);
                if (!name.empty() && !is_kernel(name, want))
                    std::fprintf(stderr, "note: %s, %d rows: expected %s, ggml-metal compiled %s\n", label.c_str(), rows,
                                 want.c_str(), name.c_str());
            } else {
                R.kernel = "add";
            }
            char chk[32] = "";
            if (B.check && lo.err >= 0) std::snprintf(chk, sizeof chk, "  %7.0e", lo.err);
            else if (B.check) std::snprintf(chk, sizeof chk, "  %7s", "-");
            std::printf("%-18s %-8s %-14s %4d %10.4f %10.4f %9.4f %8.1f %8.3f%s  %s\n", c.name, ggml_type_name(c.type), shape,
                        rows, R.call, R.call_best, R.call / rows, c.kind == SMALL ? 0.0 : R.gbs, R.fixed, chk,
                        R.kernel.c_str());
            std::fflush(stdout);
        }
        if (wbuf) ggml_backend_buffer_free(wbuf);
        ggml_free(wctx);
    }

    // one slice of T rows = every product of the table once at T rows
    if (only.empty()) {
        std::vector<std::string> groups;
        for (const Case& c : kCases)
            if (c.calls > 0 && std::find(groups.begin(), groups.end(), c.group) == groups.end()) groups.push_back(c.group);
        std::printf("\n# one slice of T rows: products x ms/call, per group (ms; median slopes, best in brackets)\n");
        std::printf("%-18s %6s", "group", "calls");
        for (int r : rows_list) std::printf(" %9s", ("T=" + std::to_string(r)).c_str());
        std::printf("\n");
        std::vector<double> tot(rows_list.size(), 0.0), tot_best(rows_list.size(), 0.0);
        for (const std::string& g : groups) {
            int calls = 0;
            std::vector<double> ms(rows_list.size(), 0.0);
            for (size_t ci = 0; ci < n_cases; ++ci) {
                if (kCases[ci].calls <= 0 || g != kCases[ci].group) continue;
                calls += kCases[ci].calls;
                for (size_t ri = 0; ri < rows_list.size(); ++ri) {
                    ms[ri] += kCases[ci].calls * res[ci][ri].call;
                    tot[ri] += kCases[ci].calls * res[ci][ri].call;
                    tot_best[ri] += kCases[ci].calls * res[ci][ri].call_best;
                }
            }
            std::printf("%-18s %6d", g.c_str(), calls);
            for (double v : ms) std::printf(" %9.2f", v);
            std::printf("\n");
        }
        std::printf("%-18s %6s", "all products", "");
        for (double v : tot) std::printf(" %9.2f", v);
        std::printf("\n%-18s %6s", "  (best)", "");
        for (double v : tot_best) std::printf(" %9.2f", v);
        std::printf("\n%-18s %6s", "  per row", "");
        for (size_t ri = 0; ri < rows_list.size(); ++ri) std::printf(" %9.2f", tot[ri] / rows_list[ri]);
        std::printf("\n");
    }

    ggml_backend_sched_free(B.sched);
    ggml_backend_free(B.cpu);
    ggml_backend_free(B.gpu);
    return 0;
}
