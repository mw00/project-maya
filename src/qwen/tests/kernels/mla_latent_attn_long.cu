// mla_latent_attn_long.cu - decode (N = 1) cost of the shared MLA latent-attention kernel at long context, per cache precision.
// H = 32, R = 512, P = 64 (Ling-3.2-Air); one layer's cache of `ctx` positions, position in a device scalar like the engine's graph; the decoded token sits at the last slot, so
// every cached row is read.  Prints ms per call, the cache bytes it must read, the effective GB/s, and the chunk count / kernel the planner chose.
//   mla_latent_attn_long [--ctx 4096,16384,...] [--fmt f32,f16,q8] [--split N[,N...]] [--mode simt|tc] [--reps N] [--sinks]
// --ntok N: N tokens per call (a verify batch), bit-exact per-query chunking like the engine; the time is the whole call.  --split overrides the chunk count (0 = the planner's own).  The time of one layer; a decode token runs 7 of them (8 with the MTP layer).
#include "maya/qwen/kernels/mla_latent_attn.hpp"
#include "ling32/ling32_kernels.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <chrono>
#include <cstring>
#include <random>
#include <string>
#include <utility>
#include <vector>

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { std::printf("CUDA error %s at %d: %s\n", #x, __LINE__, cudaGetErrorString(e_)); std::exit(2); } } while (0)

using namespace maya::qwen::kernels;

static std::vector<int> parse_list(const char* s) {
    std::vector<int> v;
    std::string t;
    for (const char* p = s;; ++p) {
        if (*p >= '0' && *p <= '9') t += *p;
        else { if (!t.empty()) v.push_back(std::atoi(t.c_str())); t.clear(); if (!*p) break; }
    }
    return v;
}

// --check: the engine's cache writer (gpu::mla_prep) at every precision against the exact fp32 rows, and the attention result over each cache
//   * Q8: the int8 / scale / k_pe planes equal a host quantisation of the fp32 row the same kernel wrote (bit for bit), f16: the halves equal fp16(fp32 row)
//   * attention over the Q8 / F16 caches against the fp32 cache (relative L2 error of ctx), and over the emulated (rounded fp32) caches, which must equal the real ones
static int run_check() {
    namespace g = maya::qwen::ling32;
    const int H = 32, R = 512, P = 64, NOPE = 128, W = R + P, QW = NOPE + P, CTX = 1536, NT = 64;
    const float scale = 1.0f / std::sqrt(192.0f);
    std::mt19937 rng(21);
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<float> hckv(static_cast<size_t>(CTX) * W), hln(R), hq(static_cast<size_t>(H) * QW), hqa(static_cast<size_t>(H) * R);
    for (int r = 0; r < CTX; ++r)
        for (int i = 0; i < W; ++i) hckv[static_cast<size_t>(r) * W + i] = nd(rng) * (i < R ? (1.0f + 4.0f * ((i * 37 + r) % 29 == 0)) : 3.0f);   // a few outlier columns
    for (auto& v : hln) v = 0.5f + std::fabs(nd(rng));
    for (auto& v : hq) v = nd(rng) * 2.0f;
    for (auto& v : hqa) v = nd(rng) * 2.0f;
    float *dckv, *dln, *dq, *dq2, *dqa, *dctx[4];
    int* dpos;
    CK(cudaMalloc(&dckv, hckv.size() * 4)); CK(cudaMalloc(&dln, R * 4)); CK(cudaMalloc(&dq, hq.size() * 4)); CK(cudaMalloc(&dq2, hq.size() * 4 * NT)); CK(cudaMalloc(&dqa, hqa.size() * 4));
    for (auto& p : dctx) CK(cudaMalloc(&p, static_cast<size_t>(H) * R * 4));
    CK(cudaMalloc(&dpos, 4));
    CK(cudaMemcpy(dckv, hckv.data(), hckv.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dln, hln.data(), R * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dq, hq.data(), hq.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dqa, hqa.data(), hqa.size() * 4, cudaMemcpyHostToDevice));
    void* cache[4];   // 0 f32, 1 f16, 2 q8, 3 f32 with the Q8 rounding emulated
    const g::LatentFmt fm[4] = {g::LatentFmt::F32, g::LatentFmt::F16, g::LatentFmt::Q8, g::LatentFmt::F32};
    for (int k = 0; k < 4; ++k) CK(cudaMalloc(&cache[k], g::latent_layer_bytes(fm[k], CTX)));
    float* dws;
    CK(cudaMalloc(&dws, 64u << 20));
    // fill the caches: CTX / NT batches of NT tokens, positions in a device scalar
    for (int k = 0; k < 4; ++k) {
        for (int b = 0; b < CTX / NT; ++b) {
            const int p0 = b * NT;
            CK(cudaMemcpy(dpos, &p0, 4, cudaMemcpyHostToDevice));
            CK(cudaMemset(dq2, 0, hq.size() * 4 * NT));   // mla_prep rotates the rope part of the query rows in place; their values are irrelevant here
            g::gpu::mla_prep(dq2, dckv + static_cast<size_t>(p0) * W, W, dln, cache[k], dpos, NT, H, NOPE, P, R, 6.0e6, 1e-6f, fm[k], CTX, k == 3 ? 2 : 0, k == 3 ? 1 : 0, false, 0);
        }
    }
    CK(cudaDeviceSynchronize());
    int bad = 0;
    // 1. the planes against the fp32 rows
    std::vector<float> f32row(static_cast<size_t>(CTX) * W);
    CK(cudaMemcpy(f32row.data(), cache[0], f32row.size() * 4, cudaMemcpyDeviceToHost));
    std::vector<int8_t> q8(static_cast<size_t>(CTX) * R);
    std::vector<uint16_t> sc(static_cast<size_t>(CTX) * (R / 32)), pe(static_cast<size_t>(CTX) * P), h16(static_cast<size_t>(CTX) * W);
    const g::LatentQ8Planes pl = g::latent_q8_planes(cache[2], CTX);
    CK(cudaMemcpy(q8.data(), pl.lat, q8.size(), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(sc.data(), pl.scales, sc.size() * 2, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(pe.data(), pl.pe, pe.size() * 2, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(h16.data(), cache[1], h16.size() * 2, cudaMemcpyDeviceToHost));
    size_t q8_bad = 0, sc_bad = 0, pe_bad = 0, h_bad = 0;
    double max_rel_q8 = 0;
    for (int r = 0; r < CTX; ++r) {
        for (int b = 0; b < R / 32; ++b) {
            float am = 0;
            for (int k = 0; k < 32; ++k) am = std::max(am, std::fabs(f32row[static_cast<size_t>(r) * W + b * 32 + k]));
            const __half sh = __float2half_rn(am / 127.0f);
            const float d = __half2float(sh);
            uint16_t sbits; std::memcpy(&sbits, &sh, 2);
            if (sc[static_cast<size_t>(r) * (R / 32) + b] != sbits) ++sc_bad;
            for (int k = 0; k < 32; ++k) {
                const float x = f32row[static_cast<size_t>(r) * W + b * 32 + k];
                const int qi = d > 0 ? static_cast<int>(std::min(127.0f, std::max(-127.0f, std::nearbyint(x / d)))) : 0;
                if (q8[static_cast<size_t>(r) * R + b * 32 + k] != qi) ++q8_bad;
                if (am > 0) max_rel_q8 = std::max<double>(max_rel_q8, std::fabs(qi * d - x) / am);
            }
        }
        for (int k = 0; k < P; ++k) {
            const __half hh = __float2half_rn(f32row[static_cast<size_t>(r) * W + R + k]);
            uint16_t hb; std::memcpy(&hb, &hh, 2);
            if (pe[static_cast<size_t>(r) * P + k] != hb) ++pe_bad;
        }
        for (int i = 0; i < W; ++i) {
            const __half hh = __float2half_rn(f32row[static_cast<size_t>(r) * W + i]);
            uint16_t hb; std::memcpy(&hb, &hh, 2);
            if (h16[static_cast<size_t>(r) * W + i] != hb) ++h_bad;
        }
    }
    std::printf("cache planes over %d rows: q8 values %zu bad, scales %zu bad, k_pe %zu bad, f16 %zu bad; max |dq - x| / block amax = %.4f (bound 1/254 = %.4f)\n", CTX, q8_bad, sc_bad, pe_bad, h_bad, max_rel_q8, 1.0 / 254);
    bad += (q8_bad || sc_bad || pe_bad || h_bad || max_rel_q8 > 1.0 / 254 * 1.002);
    // 2. attention over the caches (decode of the last token, then a 16-token verify batch)
    for (int mode : {1, 2}) {
        std::vector<float> res[4];
        for (int k = 0; k < 4; ++k) {
            const int p0 = CTX - 1;
            CK(cudaMemcpy(dpos, &p0, 4, cudaMemcpyHostToDevice));
            const size_t ws = g::gpu::mla_attn_fast_workspace(16, H, NOPE, P, R, CTX, fm[k], mode);
            if (ws > (64u << 20)) { std::printf("workspace too small\n"); return 2; }
            g::gpu::mla_attn_fast(dqa, dq, cache[k], dpos, dctx[k], 1, H, NOPE, P, R, scale, fm[k], CTX, mode, dws, 64u << 20, 0);
            CK(cudaDeviceSynchronize());
            res[k].resize(static_cast<size_t>(H) * R);
            CK(cudaMemcpy(res[k].data(), dctx[k], res[k].size() * 4, cudaMemcpyDeviceToHost));
        }
        auto rel = [&](const std::vector<float>& a, const std::vector<float>& b) {
            double n = 0, d = 0;
            for (size_t i = 0; i < a.size(); ++i) { n += (a[i] - b[i]) * (static_cast<double>(a[i]) - b[i]); d += static_cast<double>(b[i]) * b[i]; }
            return std::sqrt(n / d);
        };
        const double e16 = rel(res[1], res[0]), e8 = rel(res[2], res[0]), e8e = rel(res[3], res[0]), e8_vs_emul = rel(res[2], res[3]);
        std::printf("attention (mode %d, decode at ctx %d): rel L2 vs the fp32 cache: f16 %.2e, q8 %.2e, emulated q8 + fp16 k_pe (fp32 cache with those values) %.2e; real q8 vs emulated q8 %.2e\n", mode, CTX, e16, e8, e8e, e8_vs_emul);
        bad += (e8_vs_emul > 1e-5 || e16 > 5e-3 || e8 > 5e-2);
    }
    std::printf("%s\n", bad ? "CHECK FAILED" : "CHECK PASSED");
    return bad ? 1 : 0;
}

int main(int argc, char** argv) {
    for (int i = 1; i < argc; ++i)
        if (std::string(argv[i]) == "--check") return run_check();
    std::vector<int> ctxs = {4096, 16384, 65536, 131072, 262144};
    std::vector<int> splits = {0};
    std::vector<std::string> fmts = {"f32", "f16", "q8"};
    bool tc = false;
    int reps = 50, ntok = 1;   // --ntok N: a verify batch of N tokens (N <= 16), one block per token and head tile like the engine
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--ctx" && i + 1 < argc) ctxs = parse_list(argv[++i]);
        else if (a == "--split" && i + 1 < argc) splits = parse_list(argv[++i]);
        else if (a == "--fmt" && i + 1 < argc) { fmts.clear(); std::string s = argv[++i], t; for (char c : s + ",") { if (c == ',') { if (!t.empty()) fmts.push_back(t); t.clear(); } else t += c; } }
        else if (a == "--mode" && i + 1 < argc) tc = std::string(argv[++i]) == "tc";
        else if (a == "--reps" && i + 1 < argc) reps = std::atoi(argv[++i]);
        else if (a == "--ntok" && i + 1 < argc) ntok = std::max(1, std::min(16, std::atoi(argv[++i])));
    }
    cudaDeviceProp prop;
    CK(cudaGetDeviceProperties(&prop, 0));
    std::printf("device %s (sm_%d%d, %d SMs), mode %s, H=32 R=512 P=64, decode N=1\n", prop.name, prop.major, prop.minor, prop.multiProcessorCount, tc ? "tc-split" : "simt-fp32");
    size_t fr = 0, tot = 0;
    CK(cudaMemGetInfo(&fr, &tot));
    const int H = 32, R = 512, P = 64, NOPE = 128, W = R + P, QW = NOPE + P;
    const float scale = 1.0f / std::sqrt(192.0f);
    const float sq = std::sqrt(10.0f / (scale * std::sqrt(static_cast<float>(W))));
    std::mt19937 rng(11);
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<float> hq(static_cast<size_t>(16) * H * QW), hqa(static_cast<size_t>(16) * H * R);
    for (auto& v : hq) v = nd(rng) * sq;
    for (auto& v : hqa) v = nd(rng) * sq;
    float *dq, *dqa, *dctx, *dws;
    int* dpos;
    CK(cudaMalloc(&dq, hq.size() * 4)); CK(cudaMalloc(&dqa, hqa.size() * 4)); CK(cudaMalloc(&dctx, static_cast<size_t>(16) * H * R * 4));
    CK(cudaMalloc(&dws, 256u << 20)); CK(cudaMalloc(&dpos, 4));
    CK(cudaMemcpy(dq, hq.data(), hq.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dqa, hqa.data(), hqa.size() * 4, cudaMemcpyHostToDevice));
    std::printf("%-8s %-4s %6s %-22s %9s %10s %9s\n", "ctx", "fmt", "split", "plan", "ms/call", "cache MB", "GB/s");
    const int maxctx = *std::max_element(ctxs.begin(), ctxs.end());
    for (const std::string& fmt : fmts) {
        const size_t row_bytes = (fmt == "f32" || fmt == "f16x2") ? W * 4 : fmt == "f16" ? W * 2 : R + (R / 32) * 2 + P * 2;
        std::mt19937 rng(77);   // the same rows for every format: the f16x2 / f16 / q8 caches are built from the fp32 values of the f32 one
        void* dc = nullptr;
        if (cudaMalloc(&dc, row_bytes * maxctx) != cudaSuccess) { std::printf("%s: %zu MB cache does not fit (free %zu MB)\n", fmt.c_str(), row_bytes * maxctx >> 20, fr >> 20); cudaGetLastError(); continue; }
        // fill with scaled gaussians in chunks of 4096 rows
        {
            std::vector<float> rows(static_cast<size_t>(4096) * W);
            for (int r0 = 0; r0 < maxctx; r0 += 4096) {
                const int n = std::min(4096, maxctx - r0);
                for (size_t i = 0; i < static_cast<size_t>(n) * W; ++i) rows[i] = nd(rng) * sq;
                if (fmt == "f32") CK(cudaMemcpy(static_cast<char*>(dc) + static_cast<size_t>(r0) * W * 4, rows.data(), static_cast<size_t>(n) * W * 4, cudaMemcpyHostToDevice));
                else if (fmt == "f16x2") {   // row = [hi[576] | lo[576]], hi = fp16(x), lo = fp16((x - hi) * 2048)
                    std::vector<__half> h(static_cast<size_t>(n) * 2 * W);
                    for (int r = 0; r < n; ++r)
                        for (int i = 0; i < W; ++i) {
                            const float x = rows[static_cast<size_t>(r) * W + i];
                            const __half hi = __float2half_rn(x);
                            h[static_cast<size_t>(r) * 2 * W + i] = hi;
                            h[static_cast<size_t>(r) * 2 * W + W + i] = __float2half_rn((x - __half2float(hi)) * 2048.0f);
                        }
                    CK(cudaMemcpy(static_cast<char*>(dc) + static_cast<size_t>(r0) * W * 4, h.data(), h.size() * 2, cudaMemcpyHostToDevice));
                } else if (fmt == "f16") {
                    std::vector<__half> h(static_cast<size_t>(n) * W);
                    for (size_t i = 0; i < h.size(); ++i) h[i] = __float2half(rows[i]);
                    CK(cudaMemcpy(static_cast<char*>(dc) + static_cast<size_t>(r0) * W * 2, h.data(), h.size() * 2, cudaMemcpyHostToDevice));
                } else {
                    std::vector<int8_t> q(static_cast<size_t>(n) * R);
                    std::vector<__half> sc(static_cast<size_t>(n) * (R / 32)), pe(static_cast<size_t>(n) * P);
                    for (int r = 0; r < n; ++r) {
                        for (int b = 0; b < R / 32; ++b) {
                            float am = 0;
                            for (int k = 0; k < 32; ++k) am = std::max(am, std::fabs(rows[static_cast<size_t>(r) * W + b * 32 + k]));
                            const __half sh = __float2half(am / 127.0f);
                            const float d = __half2float(sh);
                            sc[static_cast<size_t>(r) * (R / 32) + b] = sh;
                            for (int k = 0; k < 32; ++k) q[static_cast<size_t>(r) * R + b * 32 + k] = static_cast<int8_t>(d > 0 ? std::lrint(rows[static_cast<size_t>(r) * W + b * 32 + k] / d) : 0);
                        }
                        for (int k = 0; k < P; ++k) pe[static_cast<size_t>(r) * P + k] = __float2half(rows[static_cast<size_t>(r) * W + R + k]);
                    }
                    char* base = static_cast<char*>(dc);
                    CK(cudaMemcpy(base + static_cast<size_t>(r0) * R, q.data(), q.size(), cudaMemcpyHostToDevice));
                    CK(cudaMemcpy(base + static_cast<size_t>(maxctx) * R + static_cast<size_t>(r0) * (R / 32) * 2, sc.data(), sc.size() * 2, cudaMemcpyHostToDevice));
                    CK(cudaMemcpy(base + static_cast<size_t>(maxctx) * (R + (R / 32) * 2) + static_cast<size_t>(r0) * P * 2, pe.data(), pe.size() * 2, cudaMemcpyHostToDevice));
                }
            }
        }
        for (int ctx : ctxs) {
            for (int ns : splits) {
                MlaLatentArgs a;
                a.n_head = H; a.n_tok = ntok; a.R = R; a.P = P; a.scale = scale;
                a.q_abs = dqa; a.qa_tok = static_cast<int64_t>(H) * R; a.qa_head = R;
                a.q_rope = dq + NOPE; a.qr_tok = static_cast<int64_t>(H) * QW; a.qr_head = QW;
                if (fmt == "q8") {
                    char* base = static_cast<char*>(dc);
                    // the planes are laid out for maxctx rows; the kernel only needs the strides, so any ctx <= maxctx reads the same planes
                    a.lat = base; a.type = MlaCacheType::kQ8_0; a.lat_stride = R;
                    a.lat_scales = base + static_cast<size_t>(maxctx) * R; a.scale_stride = R / 32;
                    a.pe = base + static_cast<size_t>(maxctx) * (R + (R / 32) * 2); a.pe_stride = P;
                } else {
                    a.lat = dc; a.type = fmt == "f32" ? MlaCacheType::kF32 : fmt == "f16x2" ? MlaCacheType::kF16x2 : MlaCacheType::kF16; a.lat_stride = fmt == "f16x2" ? 2 * W : W;
                }
                a.kv_base_dev = dpos; a.max_kv = ctx; a.bit_exact_per_query = true;
                a.out = dctx; a.out_tok = static_cast<int64_t>(H) * R; a.out_head = R;
                a.precision = tc ? MlaPrecision::kTcSplit : MlaPrecision::kSimt;
                a.n_split = ns;
                a.workspace = dws; a.workspace_bytes = 256u << 20;
                MlaLatentPlan p;
                if (mla_latent_plan(a, &p) != cudaSuccess) { std::printf("%-8d %-4s plan failed\n", ctx, fmt.c_str()); continue; }
                const int pos0 = ctx - ntok;   // the last token of the batch sees all ctx slots
                CK(cudaMemcpy(dpos, &pos0, 4, cudaMemcpyHostToDevice));
                CK(cudaMemset(dctx, 0, static_cast<size_t>(16) * H * R * 4));
                cudaEvent_t e0, e1;
                cudaEventCreate(&e0); cudaEventCreate(&e1);
                for (int i = 0; i < 3; ++i) CK(mla_latent_attn(a, 0));
                CK(cudaDeviceSynchronize());
                double best = 1e30, sum = 0;
                for (int r = 0; r < reps; ++r) {   // each call timed on its own after a 256 MB memset that evicts L2 (a decode token streams ~5 GB of weights between two uses of a layer's cache)
                    CK(cudaMemsetAsync(dws + (1 << 20), r & 255, 192u << 20, 0));
                    cudaEventRecord(e0);
                    CK(mla_latent_attn(a, 0));
                    cudaEventRecord(e1);
                    CK(cudaEventSynchronize(e1));
                    float ms = 0;
                    cudaEventElapsedTime(&ms, e0, e1);
                    best = std::min<double>(best, ms);
                    sum += ms;
                }
                char pl[64];
                std::snprintf(pl, sizeof pl, "%s%s", p.name, p.tensor_core ? " (tc)" : "");
                const double mb = static_cast<double>(row_bytes) * ctx / 1e6;
                CK(cudaDeviceSynchronize());
                // independent check of the event timing: 10 back-to-back calls, host clock around a full synchronise
                CK(cudaMemsetAsync(dws + (1 << 20), 1, 192u << 20, 0));
                CK(cudaDeviceSynchronize());
                const auto w0 = std::chrono::steady_clock::now();
                for (int r = 0; r < 10; ++r) CK(mla_latent_attn(a, 0));
                CK(cudaDeviceSynchronize());
                const double wall_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - w0).count() / 10.0;
                std::vector<float> hout(static_cast<size_t>(ntok) * H * R);
                CK(cudaMemcpy(hout.data(), dctx, hout.size() * 4, cudaMemcpyDeviceToHost));
                {   // relative L2 error of every token of the call against the f32 cache of the same data (the f32 row of the same ctx / ntok runs first)
                    static std::vector<std::pair<std::pair<int, int>, std::vector<float>>> refs;
                    const std::pair<int, int> key(ctx, ntok);
                    if (fmt == "f32") { refs.erase(std::remove_if(refs.begin(), refs.end(), [&](const auto& e) { return e.first == key; }), refs.end()); refs.push_back({key, hout}); }
                    else for (const auto& e : refs) if (e.first == key) {
                        double worst = 0;
                        for (int tk = 0; tk < ntok; ++tk) {
                            double n2 = 0, d2 = 0;
                            for (size_t i = 0; i < static_cast<size_t>(H) * R; ++i) { const double dd = hout[tk * H * R + i] - e.second[tk * H * R + i]; n2 += dd * dd; d2 += static_cast<double>(e.second[tk * H * R + i]) * e.second[tk * H * R + i]; }
                            worst = std::max(worst, std::sqrt(n2 / std::max(d2, 1e-30)));
                        }
                        std::printf("          rel L2 error vs the f32 cache (worst token of %d): %.3e\n", ntok, worst);
                    }
                }
                double chk = 0;
                for (size_t i = 0; i < static_cast<size_t>(H) * R; ++i) chk += std::fabs(hout[i]);   // a launch that did nothing leaves the zeros memset below: caught here
                std::printf("%-8d %-4s %6d %-22s %9.4f %10.1f %9.1f   (mean %.4f ms, host wall of 10 calls %.4f ms = %.1f GB/s)  sum|ctx| %.4f\n", ctx, fmt.c_str(), p.n_split, pl, best, mb, mb / best, sum / reps, wall_ms, mb / wall_ms, chk);
                cudaEventDestroy(e0); cudaEventDestroy(e1);
            }
        }
        cudaFree(dc);
    }
    return 0;
}
