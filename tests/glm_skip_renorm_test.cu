#include "maya/kernels/glm_fast.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace gf = maya::kernels::glmf;

static int g_fail = 0;

static void check(bool ok, const char* msg) {
    if (!ok) {
        std::fprintf(stderr, "glm_skip_renorm_test: FAIL %s\n", msg);
        ++g_fail;
    }
}

int main() {
    int ndev = 0;
    if (cudaGetDeviceCount(&ndev) != cudaSuccess || ndev == 0) {
        std::fprintf(stderr, "glm_skip_renorm_test: no CUDA device - skipped\n");
        return 77;
    }
    const char* env_v = std::getenv("MAYA_GLM_SKIP_RENORM");
    const double alpha = env_v ? std::max(0.0, std::min(1.0, std::atof(env_v))) : 0.0;

    constexpr int E = 64, K = 8, N = 256;
    constexpr float w_scale = 2.5f;
    cudaStream_t s = nullptr;
    if (cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking) != cudaSuccess) return 2;

    void* arena = nullptr;
    if (cudaMalloc(&arena, 1 << 20) != cudaSuccess) return 2;
    cudaMemset(arena, 0, 1 << 20);
    size_t off = 0;
    auto take = [&](size_t bytes) {
        off = (off + 255u) & ~size_t(255u);
        void* p = (char*) arena + off;
        off += bytes;
        return p;
    };

    gf::MoeDev d;
    d.n_keys = E;
    d.tab = (unsigned long long*) take((2 * E + gf::kSpares) * 8);
    d.scratch = (unsigned long long*) take(K * 8);
    d.plan_ptr = (unsigned long long*) take(K * 8);
    d.plan_w = (float*) take(K * 4);
    d.plan_id = (int*) take(K * 4);
    d.fetch_src = (unsigned long long*) take(K * 8);
    d.pf_src = (unsigned long long*) take(K * 8);
    d.pf_dst = (unsigned long long*) take(K * 8);
    d.pf_n = (int*) take(4);
    d.seq = (unsigned int*) take(4);
    d.wait_seq = (unsigned int*) take(4);
    d.cpu_seq = (unsigned int*) take(4);
    d.cpu_flag = (int*) take(4);
    d.cpu_part = (float*) take(N * 4);
    float* logits = (float*) take(E * 4);
    float* bias = (float*) take(E * 4);
    float* input = (float*) take(N * 4);

    gf::MoeRequest* ring = nullptr;
    if (cudaHostAlloc((void**) &ring, sizeof(gf::MoeRequest) * gf::kRingSize + sizeof(int), cudaHostAllocMapped) != cudaSuccess)
        return 2;
    std::memset(ring, 0, sizeof(gf::MoeRequest) * gf::kRingSize + sizeof(int));
    void* mapped = nullptr;
    cudaHostGetDevicePointer(&mapped, ring, 0);
    d.ring = mapped;
    d.route_error = (volatile int*) ((gf::MoeRequest*) d.ring + gf::kRingSize);

    // Deterministic top-8 experts: ids 0..7 with descending scores.
    std::vector<float> h_logits(E, -20.0f), h_bias(E, 0.0f);
    for (int i = 0; i < K; ++i) {
        h_logits[i] = 2.0f - 0.35f * (float) i;
        h_bias[i] = 1.0f - 0.1f * (float) i;
    }
    cudaMemcpyAsync(logits, h_logits.data(), E * 4, cudaMemcpyHostToDevice, s);
    cudaMemcpyAsync(bias, h_bias.data(), E * 4, cudaMemcpyHostToDevice, s);

    double sig[K];
    double sum_all = 0.0;
    for (int i = 0; i < K; ++i) {
        sig[i] = 1.0 / (1.0 + std::exp(-(double) h_logits[i]));
        sum_all += sig[i];
    }

    // Top-4 resident in VRAM, ranks 4..7 on disk and skipped via disk_skip_from=4.
    std::vector<unsigned long long> tab(2 * E + gf::kSpares, 0ull);
    for (int i = 0; i < 4; ++i) tab[i] = 0x200000000ull + (unsigned long long) i * 4096ull;
    cudaMemcpyAsync(d.tab, tab.data(), tab.size() * 8, cudaMemcpyHostToDevice, s);
    gf::moe_route(logits, bias, E, K, w_scale, true, 0, input, N, d, nullptr, nullptr, 1.0f, 0, nullptr, s,
                  nullptr, nullptr, 0, nullptr, nullptr, 0, K, 0ull, 0, 0, 0, 0, nullptr, 0, 4, 0.0f);
    check(cudaStreamSynchronize(s) == cudaSuccess, "case1: sync");

    float got_w[K] = {};
    int got_id[K] = {};
    check(cudaMemcpy(got_w, d.plan_w, K * 4, cudaMemcpyDeviceToHost) == cudaSuccess, "case1: copy w");
    check(cudaMemcpy(got_id, d.plan_id, K * 4, cudaMemcpyDeviceToHost) == cudaSuccess, "case1: copy id");

    double sum_exec = 0.0;
    for (int i = 0; i < 4; ++i) sum_exec += sig[i];
    const double ratio = std::min(sum_all / sum_exec, 2.0);
    const double scale = 1.0 + alpha * (ratio - 1.0);
    for (int i = 0; i < K; ++i) {
        check(got_id[i] == i, "case1: expected expert rank order 0..7");
        const float base_w = (float) (sig[i] / sum_all * (double) w_scale);
        const float want = i < 4 ? (float) ((double) base_w * scale) : (alpha > 0.0 ? 0.0f : base_w);
        check(std::fabs(got_w[i] - want) < 1e-5f, "case1: weight matches renorm formula");
    }

    // Only rank 0 resident, ranks 1..7 skipped -> sum_all/sum_exec > 2.0 must cap ratio at 2.0.
    std::fill(tab.begin(), tab.end(), 0ull);
    tab[0] = 0x200000000ull;
    cudaMemcpyAsync(d.tab, tab.data(), tab.size() * 8, cudaMemcpyHostToDevice, s);
    gf::moe_route(logits, bias, E, K, w_scale, true, 0, input, N, d, nullptr, nullptr, 1.0f, 0, nullptr, s,
                  nullptr, nullptr, 0, nullptr, nullptr, 0, K, 0ull, 0, 0, 0, 0, nullptr, 0, 1, 0.0f);
    check(cudaStreamSynchronize(s) == cudaSuccess, "case2: sync");
    check(cudaMemcpy(got_w, d.plan_w, K * 4, cudaMemcpyDeviceToHost) == cudaSuccess, "case2: copy w");
    const double cap_scale = 1.0 + alpha * (std::min(sum_all / sig[0], 2.0) - 1.0);
    const float base0 = (float) (sig[0] / sum_all * (double) w_scale);
    check(std::fabs(got_w[0] - (float) ((double) base0 * cap_scale)) < 1e-5f, "case2: ratio capped at 2.0");
    if (alpha > 0.0) {
        for (int i = 1; i < K; ++i) check(got_w[i] == 0.0f, "case2: skipped weights zeroed");
    }

    // All 8 resident -> tier_skipped is false, weights identical regardless of alpha.
    for (int i = 0; i < K; ++i) tab[i] = 0x200000000ull + (unsigned long long) i * 4096ull;
    cudaMemcpyAsync(d.tab, tab.data(), tab.size() * 8, cudaMemcpyHostToDevice, s);
    gf::moe_route(logits, bias, E, K, w_scale, true, 0, input, N, d, nullptr, nullptr, 1.0f, 0, nullptr, s,
                  nullptr, nullptr, 0, nullptr, nullptr, 0, K, 0ull, 0, 0, 0, 0, nullptr, 0, 4, 0.0f);
    check(cudaStreamSynchronize(s) == cudaSuccess, "case3: sync");
    check(cudaMemcpy(got_w, d.plan_w, K * 4, cudaMemcpyDeviceToHost) == cudaSuccess, "case3: copy w");
    for (int i = 0; i < K; ++i) {
        const float base_w = (float) (sig[i] / sum_all * (double) w_scale);
        check(std::fabs(got_w[i] - base_w) < 1e-6f, "case3: resident-only weights unchanged");
    }

    cudaFreeHost(ring);
    cudaFree(arena);
    cudaStreamDestroy(s);
    if (g_fail != 0) return 1;
    std::printf("glm_skip_renorm_test (alpha=%.2f): ok\n", alpha);
    return 0;
}
