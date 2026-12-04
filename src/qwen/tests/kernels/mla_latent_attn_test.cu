// mla_latent_attn_test.cu - unit tests of strata::kernels::mla_latent_attn against a float64 CPU reference.
//   mla_latent_attn_test [quick|full|bench]
// Random queries and cache with large score magnitudes (the std of scale * q.k is `sd`, Ling-like 8..12).  Reports per case the worst
// relative L2 error and worst absolute error over all (token, head) rows, and the number of rows where the argmax of the context vector
// differs.  The "probe" cases use one-hot latent rows so that ctx == the softmax weights themselves: that gives max |p - p_ref| and the
// argmax of the softmax.
#include "maya/qwen/kernels/mla_latent_attn.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <numeric>
#include <random>
#include <string>
#include <vector>

using namespace maya::qwen::kernels;

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { std::printf("CUDA error %s at %d: %s\n", #x, __LINE__, cudaGetErrorString(e_)); std::exit(2); } } while (0)

static int g_fail = 0, g_cases = 0;
static MlaPrecision g_prec = MlaPrecision::kSimt;
static double g_tol_mult = 1.0;   // tolerance multiplier of the current precision mode
static bool g_check_argmax = true;

struct Case {
    std::string name;
    int H = 32, T = 1, R = 512, P = 64;
    int L = 1000;             // visible slots of the last token (kv_base = L - T)
    MlaCacheType type = MlaCacheType::kF32;
    bool sep_pe = false;      // k_pe in a separate array
    bool hy4_layout = false;  // q_abs [H][T][R], q_rope [T][H][P]
    bool ling_layout = false; // q_rope inside a [T][H][nope+rope] buffer
    int page_size = 0;
    int n_sel = 0;            // sparse
    bool pos_window = false;
    bool qcap = false;        // n_kv(t) = min(n_kv(t), q_pos[t] + 1)  (needs pos_window)
    bool mask = false;        // per-token slot bitmask
    int window = 100;
    bool nkv_dev_array = false, nkv_dev_scalar = false;
    bool sinks = false;
    bool q8_fused = false;    // Q8_0 rows as [512 int8 | 16 f16 scales] (544 bytes) in one array
    int n_split = 0;
    bool bit_exact = false;
    int lat_pad = 0;          // extra elements in the row stride (odd values force the generic kernel)
    float sd = 10.0f;         // std of the scaled scores
    bool probe = false;
    double tol_rel = 3e-5;
    int seed = 1;
    bool allow_mma = true;
    MlaPrecision prec = MlaPrecision::kAuto;
};

struct Host {
    std::vector<float> qa, qr, lat32, pe32, sinks;
    std::vector<__half> lat16, pe16;
    std::vector<int8_t> q8;
    std::vector<__half> q8s;
    std::vector<int> page_table, sel, kv_pos, q_pos, nkv;
    std::vector<uint32_t> mask;
    int mask_words = 0;
    int64_t qa_tok, qa_head, qr_tok, qr_head, lat_stride, pe_stride, scale_stride;
    int rows = 0;  // physical rows
    int64_t qr_off = 0;
};

static double lat_val(const Case& c, const Host& h, int row, int i) {
    if (c.type == MlaCacheType::kF32) return h.lat32[(int64_t)row * h.lat_stride + i];
    if (c.type == MlaCacheType::kF16) return __half2float(h.lat16[(int64_t)row * h.lat_stride + i]);
    return (double)h.q8[(int64_t)row * h.lat_stride + i] * (double)__half2float(h.q8s[(int64_t)row * h.scale_stride + i / 32]);
}
static double pe_val(const Case& c, const Host& h, int row, int i) {
    if (c.type == MlaCacheType::kF32) return c.sep_pe ? h.pe32[(int64_t)row * h.pe_stride + i] : h.lat32[(int64_t)row * h.lat_stride + c.R + i];
    if (c.type == MlaCacheType::kF16) return __half2float(c.sep_pe ? h.pe16[(int64_t)row * h.pe_stride + i] : h.lat16[(int64_t)row * h.lat_stride + c.R + i]);
    return __half2float(h.pe16[(int64_t)row * h.pe_stride + i]);
}

static int nkv_of(const Case& c, const Host& h, int t) {
    int n = c.L - c.T + t + 1;
    if (c.nkv_dev_array) n = h.nkv[t];
    else if (c.nkv_dev_scalar) n = h.nkv[0];
    if (c.qcap) n = std::min(n, h.q_pos[t] + 1);
    return n;
}

// float64 reference of one case; returns ctx [T][H][R]; if probs != null also the weights (probe mode: the first L entries of each row)
static void reference(const Case& c, const Host& h, std::vector<double>& ctx, std::vector<double>* probs) {
    ctx.assign((size_t)c.T * c.H * c.R, 0.0);
    if (probs) probs->assign((size_t)c.T * c.H * c.L, 0.0);
    const double scale = 1.0 / std::sqrt(192.0);
    std::vector<double> sc;
    std::vector<int> rows;
    for (int t = 0; t < c.T; ++t) {
        const int nk = nkv_of(c, h, t);
        // visible slots
        std::vector<int> slots;
        const int cnt = c.n_sel ? c.n_sel : nk;
        for (int i = 0; i < cnt; ++i) {
            int slot = c.n_sel ? h.sel[(size_t)t * c.n_sel + i] : i;
            if (slot < 0 || slot >= nk) continue;
            if (c.mask && !((h.mask[(size_t)t * h.mask_words + (slot >> 5)] >> (slot & 31)) & 1u)) continue;
            if (c.pos_window) {
                const int p = h.kv_pos[slot], q = h.q_pos[t];
                if (p > q || (c.window > 0 && q - p >= c.window)) continue;
            }
            slots.push_back(slot);
        }
        rows.assign(slots.size(), 0);
        for (size_t i = 0; i < slots.size(); ++i) {
            const int s = slots[i];
            rows[i] = c.page_size ? h.page_table[s / c.page_size] * c.page_size + s % c.page_size : s;
        }
        for (int hd = 0; hd < c.H; ++hd) {
            const float* qa = &h.qa[(size_t)t * h.qa_tok + (size_t)hd * h.qa_head];
            const float* qr = &h.qr[(size_t)t * h.qr_tok + (size_t)hd * h.qr_head + h.qr_off];
            sc.assign(slots.size(), 0.0);
            double mx = -1e300;
            for (size_t i = 0; i < slots.size(); ++i) {
                double a = 0;
                for (int k = 0; k < c.R; ++k) a += (double)qa[k] * lat_val(c, h, rows[i], k);
                for (int k = 0; k < c.P; ++k) a += (double)qr[k] * pe_val(c, h, rows[i], k);
                sc[i] = a * scale;
                mx = std::max(mx, sc[i]);
            }
            double den = 0;
            if (c.sinks) mx = std::max(mx, (double)h.sinks[hd]);
            for (size_t i = 0; i < slots.size(); ++i) { sc[i] = std::exp(sc[i] - mx); den += sc[i]; }
            if (c.sinks) den += std::exp((double)h.sinks[hd] - mx);
            double* o = &ctx[((size_t)t * c.H + hd) * c.R];
            for (size_t i = 0; i < slots.size(); ++i) {
                const double p = sc[i] / den;
                if (probs && slots[i] < c.L) (*probs)[((size_t)t * c.H + hd) * c.L + slots[i]] = p;
                for (int k = 0; k < c.R; ++k) o[k] += p * lat_val(c, h, rows[i], k);
            }
        }
    }
}

template <class T> static T* to_dev(const std::vector<T>& v) {
    if (v.empty()) return nullptr;
    T* d;
    CK(cudaMalloc(&d, v.size() * sizeof(T)));
    CK(cudaMemcpy(d, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice));
    return d;
}

struct Result { double rel = 0, abs = 0; int argmax_bad = 0; double pmax = 0; };

static void gen(const Case& c, Host& h) {
    std::mt19937 rng(1234u + c.seed);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    const double scale = 1.0 / std::sqrt(192.0);
    // std(score) = scale * sqrt(R + P) * sq * sc -> sq = sc = sqrt(sd / (scale * sqrt(R + P)))
    const float sq = (float)std::sqrt(c.sd / (scale * std::sqrt((double)(c.R + c.P))));
    const int nslots = c.L + 8;
    int phys = nslots;
    if (c.page_size) {
        const int npg = (nslots + c.page_size - 1) / c.page_size;
        h.page_table.resize(npg);
        std::vector<int> perm(npg + 2);
        std::iota(perm.begin(), perm.end(), 0);
        std::shuffle(perm.begin(), perm.end(), rng);
        for (int i = 0; i < npg; ++i) h.page_table[i] = perm[i];
        phys = (npg + 2) * c.page_size;
    }
    h.rows = phys;
    // queries
    if (c.hy4_layout) { h.qa_tok = c.R; h.qa_head = (int64_t)c.T * c.R; h.qr_tok = (int64_t)c.H * c.P; h.qr_head = c.P; }
    else if (c.ling_layout) { h.qa_tok = (int64_t)c.H * c.R; h.qa_head = c.R; h.qr_tok = (int64_t)c.H * (128 + c.P); h.qr_head = 128 + c.P; }
    else { h.qa_tok = (int64_t)c.H * c.R; h.qa_head = c.R; h.qr_tok = (int64_t)c.H * c.P; h.qr_head = c.P; }
    h.qa.assign((size_t)c.T * c.H * c.R, 0.f);
    h.qr.assign(c.ling_layout ? (size_t)c.T * c.H * (128 + c.P) + 128 : (size_t)c.T * c.H * c.P, 0.f);
    const int64_t qr_off = c.ling_layout ? 128 : 0;
    for (auto& v : h.qa) v = nd(rng) * sq;
    for (auto& v : h.qr) v = nd(rng) * sq;
    // cache
    const bool inter = !c.sep_pe && c.type != MlaCacheType::kQ8_0;
    h.lat_stride = (inter ? c.R + c.P : c.R) + c.lat_pad;
    h.pe_stride = c.P;
    h.scale_stride = c.R / 32;
    if (c.type == MlaCacheType::kF32) {
        h.lat32.assign((size_t)phys * h.lat_stride, 0.f);
        for (auto& v : h.lat32) v = nd(rng) * sq;
        if (c.sep_pe) { h.pe32.assign((size_t)phys * h.pe_stride, 0.f); for (auto& v : h.pe32) v = nd(rng) * sq; }
    } else if (c.type == MlaCacheType::kF16) {
        h.lat16.resize((size_t)phys * h.lat_stride);
        for (auto& v : h.lat16) v = __float2half(nd(rng) * sq);
        if (c.sep_pe) { h.pe16.resize((size_t)phys * h.pe_stride); for (auto& v : h.pe16) v = __float2half(nd(rng) * sq); }
    } else {
        h.q8.resize((size_t)phys * h.lat_stride);
        h.q8s.resize((size_t)phys * h.scale_stride);
        h.pe16.resize((size_t)phys * h.pe_stride);
        for (int r = 0; r < phys; ++r) {
            for (int b = 0; b < c.R / 32; ++b) {
                float v[32], am = 0;
                for (int i = 0; i < 32; ++i) { v[i] = nd(rng) * sq; am = std::max(am, std::fabs(v[i])); }
                const __half sh = __float2half(am / 127.0f);
                const float s = __half2float(sh);
                h.q8s[(size_t)r * h.scale_stride + b] = sh;
                for (int i = 0; i < 32; ++i) h.q8[(size_t)r * h.lat_stride + b * 32 + i] = (int8_t)std::lrintf(s > 0 ? v[i] / s : 0.f);
            }
            for (int i = 0; i < c.P; ++i) h.pe16[(size_t)r * h.pe_stride + i] = __float2half(nd(rng) * sq);
        }
    }
    if (c.probe) {  // one-hot latent rows: c_lat[j][k] = (k == j % R); scores come from q_abs[j] and the rope part only
        for (int r = 0; r < phys; ++r)
            for (int k = 0; k < c.R; ++k) {
                const float v = (k == r % c.R) ? 1.0f : 0.0f;
                if (c.type == MlaCacheType::kF32) h.lat32[(size_t)r * h.lat_stride + k] = v;
                else if (c.type == MlaCacheType::kF16) h.lat16[(size_t)r * h.lat_stride + k] = __float2half(v);
                else h.q8[(size_t)r * h.lat_stride + k] = (int8_t)(v > 0 ? 64 : 0);
            }
        if (c.type == MlaCacheType::kQ8_0) for (auto& s : h.q8s) s = __float2half(1.0f / 64.0f);
    }
    h.qr_off = qr_off;
    // visibility inputs
    if (c.mask) {
        h.mask_words = (nslots + 31) / 32;
        h.mask.resize((size_t)c.T * h.mask_words);
        for (auto& w : h.mask) { w = 0; for (int b = 0; b < 32; ++b) if (rng() % 10 < 7) w |= (1u << b); }
    }
    if (c.pos_window) {
        h.kv_pos.resize(nslots); h.q_pos.resize(c.T);
        int p = 0;
        for (int i = 0; i < nslots; ++i) { h.kv_pos[i] = p; p += 1 + (rng() % 3 == 0); }
        for (int t = 0; t < c.T; ++t) h.q_pos[t] = h.kv_pos[std::min(nslots - 1, c.L - c.T + t)];
    }
    if (c.nkv_dev_array) { h.nkv.resize(c.T); for (int t = 0; t < c.T; ++t) h.nkv[t] = std::max(1, c.L - 1 - (int)(rng() % 20) - (c.T - 1 - t)); }
    if (c.nkv_dev_scalar) h.nkv = {c.L - 3};
    if (c.n_sel) {
        h.sel.resize((size_t)c.T * c.n_sel);
        for (int t = 0; t < c.T; ++t) {
            std::vector<int> all(c.L - c.T + t + 1);
            std::iota(all.begin(), all.end(), 0);
            std::shuffle(all.begin(), all.end(), rng);
            for (int i = 0; i < c.n_sel; ++i) h.sel[(size_t)t * c.n_sel + i] = (i < (int)all.size() && i < c.n_sel - 5) ? all[i] : -1;
        }
    }
    if (c.sinks) { h.sinks.resize(c.H); for (auto& v : h.sinks) v = nd(rng) * 3.0f; }
}

static Result run_case(const Case& c, Host& h, bool* graph_ok = nullptr) {
    float *dqa = to_dev(h.qa), *dqr = to_dev(h.qr), *dsink = to_dev(h.sinks);
    void *dlat = nullptr, *dpe = nullptr, *dsc = nullptr;
    if (c.type == MlaCacheType::kF32) { dlat = to_dev(h.lat32); dpe = to_dev(h.pe32); }
    else if (c.type == MlaCacheType::kF16) { dlat = to_dev(h.lat16); dpe = to_dev(h.pe16); }
    else if (c.q8_fused) {
        std::vector<uint8_t> fb((size_t)h.rows * 544, 0);
        for (int r = 0; r < h.rows; ++r) {
            std::memcpy(&fb[(size_t)r * 544], &h.q8[(size_t)r * h.lat_stride], c.R);
            std::memcpy(&fb[(size_t)r * 544 + 512], &h.q8s[(size_t)r * h.scale_stride], (c.R / 32) * 2);
        }
        dlat = to_dev(fb); dsc = (uint8_t*)dlat + 512; dpe = to_dev(h.pe16);
    } else { dlat = to_dev(h.q8); dsc = to_dev(h.q8s); dpe = to_dev(h.pe16); }
    int *dpt = to_dev(h.page_table), *dsel = to_dev(h.sel), *dkp = to_dev(h.kv_pos), *dqp = to_dev(h.q_pos), *dnk = to_dev(h.nkv);
    const size_t out_n = (size_t)c.T * c.H * c.R;
    float* dout;
    CK(cudaMalloc(&dout, out_n * 4));
    CK(cudaMemset(dout, 0xFF, out_n * 4));

    MlaLatentArgs a;
    a.n_head = c.H; a.n_tok = c.T; a.R = c.R; a.P = c.P; a.scale = (float)(1.0 / std::sqrt(192.0));
    a.q_abs = dqa; a.qa_tok = h.qa_tok; a.qa_head = h.qa_head;
    a.q_rope = dqr + (c.ling_layout ? 128 : 0); a.qr_tok = h.qr_tok; a.qr_head = h.qr_head;
    a.lat = dlat; a.type = c.type; a.lat_stride = c.q8_fused ? 544 : h.lat_stride; a.lat_scales = dsc; a.scale_stride = c.q8_fused ? 272 : h.scale_stride;
    a.pe = c.sep_pe || c.type == MlaCacheType::kQ8_0 ? dpe : nullptr; a.pe_stride = h.pe_stride;
    a.page_table = dpt; a.page_size = c.page_size; a.pt_tok = 0;
    a.kv_base = c.L - c.T;
    if (c.nkv_dev_array) { a.n_kv_dev = dnk; a.n_kv_dev_stride = 1; }
    if (c.nkv_dev_scalar) { a.n_kv_dev = dnk; a.n_kv_dev_stride = 0; }
    a.kv_pos = dkp; a.q_pos = dqp; a.window = c.pos_window ? c.window : 0; a.n_kv_cap_by_qpos = c.qcap;
    uint32_t* dmask = to_dev(h.mask);
    a.sel_mask = dmask; a.mask_words = h.mask_words;
    a.max_kv = c.L + 8;
    a.sel = dsel; a.n_sel = c.n_sel; a.sel_tok = c.n_sel;
    a.out = dout; a.out_tok = (int64_t)c.H * c.R; a.out_head = c.R;
    a.sinks = dsink;
    a.n_split = c.n_split; a.bit_exact_per_query = c.bit_exact; a.allow_mma = c.allow_mma; a.precision = g_prec;
    MlaLatentPlan plan;
    CK(mla_latent_plan(a, &plan));
    void* ws = nullptr;
    if (plan.workspace_bytes) { CK(cudaMalloc(&ws, plan.workspace_bytes)); a.workspace = ws; a.workspace_bytes = plan.workspace_bytes; }
    CK(mla_latent_attn(a, 0));
    CK(cudaDeviceSynchronize());
    std::vector<float> out(out_n);
    CK(cudaMemcpy(out.data(), dout, out_n * 4, cudaMemcpyDeviceToHost));

    static std::map<std::string, std::pair<std::vector<double>, std::vector<double>>> cache;  // the float64 reference is the slow part: once per case
    auto& ent = cache[c.name];
    if (ent.first.empty()) reference(c, h, ent.first, c.probe ? &ent.second : nullptr);
    const std::vector<double>& ref = ent.first;
    const std::vector<double>& probs = ent.second;
    Result r;
    for (int row = 0; row < c.T * c.H; ++row) {
        double e2 = 0, n2 = 0, mxr = -1e300, mxo = -1e300;
        int ar = 0, ao = 0;
        for (int k = 0; k < c.R; ++k) {
            const double rv = ref[(size_t)row * c.R + k], ov = out[(size_t)row * c.R + k];
            const double d = ov - rv;
            if (!std::isfinite(ov)) e2 = 1e30;
            e2 += d * d; n2 += rv * rv;
            r.abs = std::max(r.abs, std::fabs(d));
            if (rv > mxr) { mxr = rv; ar = k; }
            if (ov > mxo) { mxo = ov; ao = k; }
        }
        const double rel = n2 > 0 ? std::sqrt(e2 / n2) : std::sqrt(e2);
        r.rel = std::max(r.rel, rel);
        if (ar != ao) ++r.argmax_bad;
    }
    if (c.probe) {  // ctx[k] = sum of p over the slots j with j % R == k; with L <= R it is p itself
        for (int row = 0; row < c.T * c.H; ++row)
            for (int j = 0; j < c.L && j < c.R; ++j) r.pmax = std::max(r.pmax, std::fabs(out[(size_t)row * c.R + j] - probs[(size_t)row * c.L + j]));
    }
    std::printf("%-44s %-14s ns=%-2d  rel %.2e  abs %.2e  argmax-bad %d/%d%s\n", c.name.c_str(), plan.name, plan.n_split, r.rel, r.abs, r.argmax_bad, c.T * c.H,
                c.probe ? (std::string("  max|p-pref| ") + std::to_string(r.pmax)).c_str() : "");
    ++g_cases;
    if (!(r.rel <= c.tol_rel * g_tol_mult) || (g_check_argmax && r.argmax_bad > 0)) { ++g_fail; std::printf("   ^^^ FAIL\n"); }
    for (void* p : {(void*)dqa, (void*)dqr, (void*)dsink, dlat, dpe, dsc, (void*)dpt, (void*)dsel, (void*)dkp, (void*)dqp, (void*)dnk, (void*)dout, ws, (void*)dmask}) if (p) cudaFree(p);
    return r;
}

static Result go(Case c) {
    Host h;
    gen(c, h);
    return run_case(c, h);
}

// batched call vs the one-token calls: bit-identical rows
static void bit_exact_test(const char* name, MlaCacheType type, int H, int T, int L, bool vis = false) {
    Case c;
    c.name = name; c.H = H; c.T = T; c.L = L; c.type = type; c.sep_pe = (type == MlaCacheType::kQ8_0); c.bit_exact = true;
    c.pos_window = vis; c.nkv_dev_array = vis;   // vis: per-query n_kv array + kv_pos / q_pos / sliding window
    Host h;
    gen(c, h);
    auto build = [&](int t0, int nt, std::vector<float>& out) {
        Case cc = c; cc.T = nt;
        float *dqa = to_dev(h.qa), *dqr = to_dev(h.qr);
        void *dlat, *dpe = nullptr, *dsc = nullptr;
        if (type == MlaCacheType::kF32) { dlat = to_dev(h.lat32); dpe = to_dev(h.pe32); }
        else if (type == MlaCacheType::kF16) { dlat = to_dev(h.lat16); dpe = to_dev(h.pe16); }
        else { dlat = to_dev(h.q8); dsc = to_dev(h.q8s); dpe = to_dev(h.pe16); }
        float* dout; CK(cudaMalloc(&dout, (size_t)nt * H * c.R * 4));
        MlaLatentArgs a;
        a.n_head = H; a.n_tok = nt; a.scale = (float)(1.0 / std::sqrt(192.0));
        a.q_abs = dqa + (size_t)t0 * h.qa_tok; a.qa_tok = h.qa_tok; a.qa_head = h.qa_head;
        a.q_rope = dqr + (size_t)t0 * h.qr_tok; a.qr_tok = h.qr_tok; a.qr_head = h.qr_head;
        a.lat = dlat; a.type = type; a.lat_stride = h.lat_stride; a.lat_scales = dsc; a.scale_stride = h.scale_stride; a.pe = dpe; a.pe_stride = h.pe_stride;
        a.kv_base = L - T + t0; a.max_kv = L + 8;
        int *dkp = to_dev(h.kv_pos), *dqp = to_dev(h.q_pos), *dnk = to_dev(h.nkv);
        if (vis) { a.kv_pos = dkp; a.q_pos = dqp + t0; a.window = c.window; a.n_kv_dev = dnk + t0; a.n_kv_dev_stride = 1; }
        a.out = dout; a.out_tok = (int64_t)H * c.R; a.out_head = c.R; a.bit_exact_per_query = true; a.precision = g_prec;
        MlaLatentPlan plan; CK(mla_latent_plan(a, &plan));
        void* ws = nullptr; if (plan.workspace_bytes) { CK(cudaMalloc(&ws, plan.workspace_bytes)); a.workspace = ws; a.workspace_bytes = plan.workspace_bytes; }
        CK(mla_latent_attn(a, 0)); CK(cudaDeviceSynchronize());
        out.resize((size_t)nt * H * c.R);
        CK(cudaMemcpy(out.data(), dout, out.size() * 4, cudaMemcpyDeviceToHost));
        for (void* p : {(void*)dqa, (void*)dqr, dlat, dpe, dsc, (void*)dout, ws, (void*)dkp, (void*)dqp, (void*)dnk}) if (p) cudaFree(p);
    };
    std::vector<float> batch, one, all;
    build(0, T, batch);
    int bad = 0;
    for (int t = 0; t < T; ++t) {
        build(t, 1, one);
        if (std::memcmp(one.data(), batch.data() + (size_t)t * H * c.R, (size_t)H * c.R * 4) != 0) ++bad;
    }
    std::printf("%-44s bit-exact rows %d/%d%s\n", name, T - bad, T, bad ? "   ^^^ FAIL" : "");
    ++g_cases;
    if (bad) ++g_fail;
}

// The captured-graph contract of the Ling engine: one graph, replayed at several positions that are only written to a device scalar.
static void graph_test() {
    Case c;
    c.name = "graph replay"; c.H = 32; c.T = 2; c.L = 3000;
    Host h;
    gen(c, h);
    float *dqa = to_dev(h.qa), *dqr = to_dev(h.qr), *dlat = to_dev(h.lat32);
    int* dpos;
    CK(cudaMalloc(&dpos, 4));
    float* dout;
    const size_t out_n = (size_t)c.T * c.H * c.R;
    CK(cudaMalloc(&dout, out_n * 4));
    MlaLatentArgs a;
    a.n_head = c.H; a.n_tok = c.T; a.scale = (float)(1.0 / std::sqrt(192.0));
    a.q_abs = dqa; a.qa_tok = h.qa_tok; a.qa_head = h.qa_head; a.q_rope = dqr; a.qr_tok = h.qr_tok; a.qr_head = h.qr_head;
    a.lat = dlat; a.type = MlaCacheType::kF32; a.lat_stride = h.lat_stride;
    a.kv_base_dev = dpos; a.max_kv = c.L + 8;
    a.out = dout; a.out_tok = (int64_t)c.H * c.R; a.out_head = c.R;
    a.precision = g_prec; a.use_pdl = true;
    MlaLatentPlan plan;
    CK(mla_latent_plan(a, &plan));
    void* ws = nullptr;
    if (plan.workspace_bytes) { CK(cudaMalloc(&ws, plan.workspace_bytes)); a.workspace = ws; a.workspace_bytes = plan.workspace_bytes; }
    cudaStream_t st;
    CK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
    cudaGraph_t graph;
    cudaGraphExec_t exec;
    CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal));
    CK(mla_latent_attn(a, st));
    CK(cudaStreamEndCapture(st, &graph));
    CK(cudaGraphInstantiate(&exec, graph, 0));
    double worst = 0;
    for (int pos0 : {0, 700, 2100, c.L - c.T}) {
        CK(cudaMemcpy(dpos, &pos0, 4, cudaMemcpyHostToDevice));
        CK(cudaGraphLaunch(exec, st));
        CK(cudaStreamSynchronize(st));
        std::vector<float> out(out_n);
        CK(cudaMemcpy(out.data(), dout, out_n * 4, cudaMemcpyDeviceToHost));
        Case cc = c;
        cc.L = pos0 + c.T;   // token t sees pos0 + t + 1 slots
        cc.name = "graph replay ref pos0=" + std::to_string(pos0);
        std::vector<double> ref;
        reference(cc, h, ref, nullptr);
        for (int row = 0; row < c.T * c.H; ++row) {
            double e2 = 0, n2 = 0;
            for (int k = 0; k < c.R; ++k) { const double d = out[(size_t)row * c.R + k] - ref[(size_t)row * c.R + k]; e2 += d * d; n2 += ref[(size_t)row * c.R + k] * ref[(size_t)row * c.R + k]; }
            worst = std::max(worst, std::sqrt(e2 / n2));
        }
    }
    std::printf("%-44s %-14s ns=%-2d  worst rel over 4 replays (pos0 written to a device scalar): %.2e%s\n", "graph capture + replay (pdl requested)", plan.name, plan.n_split, worst,
                worst <= 3e-5 * g_tol_mult ? "" : "   ^^^ FAIL");
    ++g_cases;
    if (!(worst <= 3e-5 * g_tol_mult)) ++g_fail;
    cudaGraphExecDestroy(exec); cudaGraphDestroy(graph); cudaStreamDestroy(st);
    for (void* p : {(void*)dqa, (void*)dqr, (void*)dlat, (void*)dpos, (void*)dout, ws}) if (p) cudaFree(p);
}

static void quick() {
    for (MlaCacheType ty : {MlaCacheType::kF32, MlaCacheType::kF16, MlaCacheType::kQ8_0}) {
        const char* tn = ty == MlaCacheType::kF32 ? "f32" : ty == MlaCacheType::kF16 ? "f16" : "q8";
        const bool sep = ty == MlaCacheType::kQ8_0;
        for (int L : {1, 15, 16, 17, 255, 4096}) { Case c; c.name = std::string("decode ") + tn + " L=" + std::to_string(L); c.type = ty; c.sep_pe = sep; c.L = L; go(c); }
        { Case c; c.name = std::string("verify16 ") + tn; c.type = ty; c.sep_pe = sep; c.T = 16; c.L = 2048; go(c); }
        { Case c; c.name = std::string("prefill48 ") + tn; c.type = ty; c.sep_pe = sep; c.T = 48; c.L = 348; go(c); }
    }
    for (int H : {16, 40, 48, 64, 128}) { Case c; c.name = "decode heads=" + std::to_string(H); c.H = H; c.L = 1500; go(c); }
    { Case c; c.name = "decode sd=30 (huge scores)"; c.sd = 30; c.L = 3000; go(c); }
    { Case c; c.name = "hy4 layout verify T=8 sep f16 pe"; c.type = MlaCacheType::kF16; c.sep_pe = true; c.hy4_layout = true; c.T = 8; c.L = 1200; go(c); }
    { Case c; c.name = "ling layout (q_rope inside [nope+rope])"; c.ling_layout = true; c.T = 4; c.L = 600; go(c); }
    { Case c; c.name = "paged f32 ps=64"; c.page_size = 64; c.L = 1000; c.T = 3; go(c); }
    { Case c; c.name = "paged f16 ps=16 sep pe"; c.type = MlaCacheType::kF16; c.sep_pe = true; c.page_size = 16; c.L = 777; go(c); }
    { Case c; c.name = "sparse f32 n_sel=200"; c.n_sel = 200; c.L = 1500; c.T = 3; go(c); }
    { Case c; c.name = "sparse f16 paged n_sel=100"; c.type = MlaCacheType::kF16; c.n_sel = 100; c.page_size = 32; c.L = 900; go(c); }
    { Case c; c.name = "n_kv capped by q_pos + 1 (decode-equivalent window)"; c.pos_window = true; c.qcap = true; c.window = 0; c.L = 900; c.T = 6; go(c); }
    { Case c; c.name = "slot bitmask, dense"; c.mask = true; c.L = 1200; c.T = 3; go(c); }
    { Case c; c.name = "slot bitmask + sparse list + window (f16)"; c.type = MlaCacheType::kF16; c.mask = true; c.n_sel = 150; c.pos_window = true; c.L = 1300; c.T = 3; go(c); }
    { Case c; c.name = "window=40 deep in a long cache (tile skipping)"; c.pos_window = true; c.window = 40; c.L = 3000; c.T = 5; go(c); }
    { Case c; c.name = "window=40, f16, paged, mask"; c.type = MlaCacheType::kF16; c.pos_window = true; c.window = 40; c.page_size = 32; c.mask = true; c.L = 2500; c.T = 3; go(c); }
    { Case c; c.name = "kv_pos + window=100"; c.pos_window = true; c.L = 1100; c.T = 4; go(c); }
    { Case c; c.name = "n_kv per-query device array"; c.nkv_dev_array = true; c.L = 1000; c.T = 8; go(c); }
    { Case c; c.name = "n_kv device scalar"; c.nkv_dev_scalar = true; c.L = 1000; c.T = 2; go(c); }
    { Case c; c.name = "attention sinks"; c.sinks = true; c.L = 700; c.T = 2; go(c); }
    for (int ns : {1, 2, 7, 64}) { Case c; c.name = "decode n_split=" + std::to_string(ns); c.n_split = ns; c.L = 5000; go(c); }
    { Case c; c.name = "generic: unaligned f16 stride"; c.type = MlaCacheType::kF16; c.lat_pad = 3; c.L = 500; c.T = 2; go(c); }
    { Case c; c.name = "generic: R=256 P=32 f32"; c.R = 256; c.P = 32; c.L = 400; go(c); }
    { Case c; c.name = "q8 fused rows [512 int8 | 16 f16 scales]"; c.type = MlaCacheType::kQ8_0; c.sep_pe = true; c.q8_fused = true; c.T = 4; c.L = 900; go(c); }
    { Case c; c.name = "generic: R=128 P=64 q8"; c.R = 128; c.P = 64; c.type = MlaCacheType::kQ8_0; c.sep_pe = true; c.L = 300; go(c); }
    { Case c; c.name = "generic: R=1024 P=64 f32 sparse+split"; c.R = 1024; c.n_sel = 120; c.L = 700; c.n_split = 3; go(c); }
    for (MlaCacheType ty : {MlaCacheType::kF32, MlaCacheType::kF16, MlaCacheType::kQ8_0}) {
        Case c; c.name = std::string("probe softmax weights ") + (ty == MlaCacheType::kF32 ? "f32" : ty == MlaCacheType::kF16 ? "f16" : "q8");
        c.probe = true; c.type = ty; c.sep_pe = ty == MlaCacheType::kQ8_0; c.L = 500; c.T = 2; c.sd = 12; go(c);
    }
    bit_exact_test("bit-exact batch vs one-token f32 T=16", MlaCacheType::kF32, 32, 16, 2300);
    bit_exact_test("bit-exact batch vs one-token f16 T=16", MlaCacheType::kF16, 32, 16, 2300);
    bit_exact_test("bit-exact batch vs one-token q8 T=8", MlaCacheType::kQ8_0, 32, 8, 900);
    bit_exact_test("bit-exact N=9 vs N=1, f32, 4096 rows", MlaCacheType::kF32, 32, 9, 4096);
    bit_exact_test("bit-exact f16 per-query n_kv + window", MlaCacheType::kF16, 32, 12, 1500, true);
    bit_exact_test("bit-exact f32 per-query n_kv + window", MlaCacheType::kF32, 32, 12, 1500, true);
    graph_test();
}

int main(int argc, char** argv) {
    const std::string mode = argc > 1 ? argv[1] : "quick";
    cudaDeviceProp prop;
    CK(cudaGetDeviceProperties(&prop, 0));
    std::printf("device %s (sm_%d%d, %d SMs)\n", prop.name, prop.major, prop.minor, prop.multiProcessorCount);
    struct M { MlaPrecision p; const char* n; double tol; bool am; };
    std::vector<M> modes = {{MlaPrecision::kSimt, "simt", 1.0, true}};
    modes.push_back({MlaPrecision::kAuto, "auto", 3.0, true});
    if (prop.major >= 8) { modes.push_back({MlaPrecision::kTcSplit, "tc-split", 3.0, true}); modes.push_back({MlaPrecision::kTcFast, "tc-fast", 1e3, false}); }
    for (const M& m : modes) {
        g_prec = m.p; g_tol_mult = m.tol; g_check_argmax = m.am;
        std::printf("\n===== precision mode: %s =====\n", m.n);
        quick();
    }
    g_prec = MlaPrecision::kSimt; g_tol_mult = 1.0; g_check_argmax = true;
    if (mode == "full") {
        for (int L : {16384}) { Case c; c.name = "decode f32 L=" + std::to_string(L); c.L = L; go(c); }
        { Case c; c.name = "prefill T=64 f32 L=1064"; c.T = 64; c.L = 1064; go(c); }
        { Case c; c.name = "verify T=16 H=128 f16"; c.H = 128; c.T = 16; c.L = 3000; c.type = MlaCacheType::kF16; go(c); }
    }
    std::printf("\n%s: %d cases, %d failed\n", g_fail ? "FAIL" : "PASS", g_cases, g_fail);
    return g_fail ? 1 : 0;
}
