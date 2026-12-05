// mla_latent_attn_bench.cu - speed of strata::kernels::mla_latent_attn against Ling's current mla_attn kernel at the real shapes
// (H = 32, R = 512, P = 64, fp32 latent cache [max_ctx][576], position in a device scalar).  Also checks that both agree.
//   mla_latent_attn_bench [ctx ...]
#include "maya/qwen/kernels/mla_latent_attn.hpp"
#include "ling32/ling32_kernels.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <random>
#include <vector>

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { std::printf("CUDA error %s at %d: %s\n", #x, __LINE__, cudaGetErrorString(e_)); std::exit(2); } } while (0)

using namespace maya::qwen::kernels;

template <class F> static double time_ms(F f, int reps) {
    cudaEvent_t a, b;
    cudaEventCreate(&a); cudaEventCreate(&b);
    f();
    CK(cudaDeviceSynchronize());
    cudaEventRecord(a);
    for (int i = 0; i < reps; ++i) f();
    cudaEventRecord(b);
    CK(cudaEventSynchronize(b));
    float ms = 0;
    cudaEventElapsedTime(&ms, a, b);
    return ms / reps;
}

int main(int argc, char** argv) {
    cudaDeviceProp prop;
    CK(cudaGetDeviceProperties(&prop, 0));
    std::printf("device %s (sm_%d%d, %d SMs)\n", prop.name, prop.major, prop.minor, prop.multiProcessorCount);
    const int H = 32, R = 512, P = 64, NOPE = 128, W = R + P, QW = NOPE + P;
    const int max_ctx = 16384 + 512;
    const float scale = 1.0f / std::sqrt(192.0f);
    const float sq = std::sqrt(10.0f / (scale * std::sqrt((float)W)));
    std::mt19937 rng(5);
    std::normal_distribution<float> nd(0.f, 1.f);
    const int NMAX = 4096;
    std::vector<float> hq((size_t)NMAX * H * QW), hqa((size_t)NMAX * H * R), hc((size_t)max_ctx * W);
    for (auto& v : hq) v = nd(rng) * sq;
    for (auto& v : hqa) v = nd(rng) * sq;
    for (auto& v : hc) v = nd(rng) * sq;
    float *dq, *dqa, *dc, *dctx_old, *dctx_new, *ws;
    int* dpos;
    CK(cudaMalloc(&dq, hq.size() * 4)); CK(cudaMalloc(&dqa, hqa.size() * 4)); CK(cudaMalloc(&dc, hc.size() * 4));
    CK(cudaMalloc(&dctx_old, (size_t)NMAX * H * R * 4)); CK(cudaMalloc(&dctx_new, (size_t)NMAX * H * R * 4));
    CK(cudaMalloc(&ws, 512u << 20)); CK(cudaMalloc(&dpos, 4));
    CK(cudaMemcpy(dq, hq.data(), hq.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dqa, hqa.data(), hqa.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dc, hc.data(), hc.size() * 4, cudaMemcpyHostToDevice));

    struct Shape { const char* name; int N, pos0; int reps_old, reps_new; };
    const Shape shapes[] = {
        {"decode  N=1   ctx=4096 ", 1, 4095, 20, 200},   {"decode  N=1   ctx=16384", 1, 16383, 10, 200},
        {"decode  N=1   ctx=1024 ", 1, 1023, 20, 200},   {"verify  N=16  ctx=4096 ", 16, 4080, 5, 100},
        {"verify  N=16  ctx=16384", 16, 16368, 3, 50},   {"prefill N=256 ctx=256  ", 256, 0, 2, 10},
        {"prefill N=256 ctx=4096 ", 256, 3840, 1, 5},
        {"prefill N=256 ctx=16384", 256, 16128, 1, 3},
        {"chunk   N=2048 ctx=2048 ", 2048, 0, 1, 3},    {"chunk   N=2048 ctx=8192 ", 2048, 6144, 1, 3},
        {"chunk   N=2048 ctx=16384", 2048, 14336, 1, 3},
    };
    // fp16 copy of the cache for the fp16 rows
    std::vector<__half> hc16(hc.size());
    for (size_t i = 0; i < hc.size(); ++i) hc16[i] = __float2half(hc[i]);
    __half* dc16;
    CK(cudaMalloc(&dc16, hc16.size() * 2));
    CK(cudaMemcpy(dc16, hc16.data(), hc16.size() * 2, cudaMemcpyHostToDevice));
    const bool has_tc = prop.major >= 8;
    const bool noold = argc > 1 && std::string(argv[1]) == "noold";   // noold [shape-substring]: skip the original kernel (for profilers)
    const char* only = argc > 2 ? argv[2] : nullptr;
    for (const Shape& s : shapes) {
        if (only && !std::strstr(s.name, only)) continue;
        CK(cudaMemcpy(dpos, &s.pos0, 4, cudaMemcpyHostToDevice));
        const int L = s.pos0 + s.N;
        auto old_run = [&] { maya::qwen::ling32::gpu::mla_attn(dqa, dq, dc, dpos, dctx_old, s.N, H, NOPE, P, R, scale, true, 0); };
        const double t_old = noold ? 1.0 : time_ms(old_run, s.reps_old);
        old_run(); CK(cudaDeviceSynchronize());
        std::vector<float> o((size_t)s.N * H * R), n(o.size());
        CK(cudaMemcpy(o.data(), dctx_old, o.size() * 4, cudaMemcpyDeviceToHost));
        std::printf("%s  old(f32) %9.3f ms\n", s.name, t_old);
        struct Mode { const char* n; MlaPrecision p; MlaCacheType ty; };
        std::vector<Mode> modes = {{"f32 simt    ", MlaPrecision::kSimt, MlaCacheType::kF32}};
        if (has_tc) { modes.push_back({"f32 tc-split ", MlaPrecision::kTcSplit, MlaCacheType::kF32}); modes.push_back({"f32 tc-fast  ", MlaPrecision::kTcFast, MlaCacheType::kF32}); }
        modes.push_back({"f16 simt    ", MlaPrecision::kSimt, MlaCacheType::kF16});
        if (has_tc) { modes.push_back({"f16 tc-split ", MlaPrecision::kTcSplit, MlaCacheType::kF16}); modes.push_back({"f16 tc-fast  ", MlaPrecision::kTcFast, MlaCacheType::kF16}); }
        for (const Mode& m : modes) {
            MlaLatentArgs a;
            a.n_head = H; a.n_tok = s.N; a.scale = scale;
            a.q_abs = dqa; a.qa_tok = (int64_t)H * R; a.qa_head = R;
            a.q_rope = dq + NOPE; a.qr_tok = (int64_t)H * QW; a.qr_head = QW;
            a.lat = m.ty == MlaCacheType::kF32 ? (const void*)dc : (const void*)dc16; a.type = m.ty; a.lat_stride = W;
            a.kv_base_dev = dpos; a.max_kv = max_ctx;
            a.out = dctx_new; a.out_tok = (int64_t)H * R; a.out_head = R;
            a.workspace = ws; a.workspace_bytes = 512u << 20;
            a.precision = m.p;
            MlaLatentPlan plan;
            CK(mla_latent_plan(a, &plan));
            auto new_run = [&] { CK(mla_latent_attn(a, 0)); };
            const double t_new = time_ms(new_run, s.reps_new);
            new_run(); CK(cudaDeviceSynchronize());
            CK(cudaMemcpy(n.data(), dctx_new, n.size() * 4, cudaMemcpyDeviceToHost));
            double md = 0, mo = 0;
            for (size_t i = 0; i < o.size(); ++i) { md = std::max(md, (double)std::fabs(o[i] - n[i])); mo = std::max(mo, (double)std::fabs(o[i])); }
            uint32_t hsh = 2166136261u;
            for (size_t i = 0; i < n.size(); ++i) { uint32_t u; std::memcpy(&u, &n[i], 4); hsh = (hsh ^ u) * 16777619u; }
            std::printf("    %s %-9s ns=%-2d  %8.3f ms   x%-6.1f vs old   max|old-new| %.1e  out-hash %08x\n", m.n, plan.name, plan.n_split, t_new, t_old / t_new, md, hsh);
        }
    }
    return 0;
}
