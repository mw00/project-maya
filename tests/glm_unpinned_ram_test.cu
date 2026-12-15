// Regression test for Windows two-zone unpinned CPU-only RAM routing (kRtabCpuOnly)
// and host-mapped copy_f32 compute transfer.

#include "maya/kernels/glm_fast.hpp"

#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace {

namespace gf = maya::kernels::glmf;

#define CK(x)                                                                                               \
    do {                                                                                                    \
        const cudaError_t e_ = (x);                                                                         \
        if (e_ != cudaSuccess) {                                                                            \
            std::fprintf(stderr, "%s:%d %s: %s\n", __FILE__, __LINE__, #x, cudaGetErrorString(e_));         \
            std::exit(2);                                                                                   \
        }                                                                                                   \
    } while (0)

template <typename T>
T* dev_copy(const std::vector<T>& v) {
    T* d = nullptr;
    CK(cudaMalloc(&d, v.size() * sizeof(T) + 16));
    CK(cudaMemcpy(d, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice));
    return d;
}

template <typename T>
std::vector<T> host_copy(const T* d, size_t n) {
    std::vector<T> v(n);
    CK(cudaMemcpy(v.data(), d, n * sizeof(T), cudaMemcpyDeviceToHost));
    return v;
}

int popcnt_u32(unsigned int x) {
    int n = 0;
    while (x != 0u) { x &= x - 1u; ++n; }
    return n;
}

int test_copy_f32_mapped() {
    const int n = 6144;
    float* h_src = nullptr;
    CK(cudaHostAlloc(&h_src, (size_t) n * sizeof(float), cudaHostAllocMapped));
    for (int i = 0; i < n; ++i) h_src[i] = (float) ((i * 37) % 1009 - 504) * 0.015625f;

    void* d_alias = nullptr;
    CK(cudaHostGetDevicePointer(&d_alias, h_src, 0));
    float* d_dst = nullptr;
    CK(cudaMalloc(&d_dst, (size_t) n * sizeof(float)));
    CK(cudaMemset(d_dst, 0x5a, (size_t) n * sizeof(float)));

    gf::copy_f32(d_dst, (const float*) d_alias, n, 0);
    CK(cudaDeviceSynchronize());

    const auto got = host_copy(d_dst, (size_t) n);
    if (std::memcmp(got.data(), h_src, (size_t) n * sizeof(float)) != 0) {
        std::fprintf(stderr, "FAIL: copy_f32 output differs from mapped host source\n");
        return 1;
    }
    cudaFree(d_dst);
    cudaFreeHost(h_src);
    return 0;
}

int test_krtab_cpu_only_routing() {
    const int n_exp = 32, k = 8, n_embd = 64, n_sh = 32;
    std::vector<float> logits((size_t) n_exp, -2.0f);
    std::vector<float> bias((size_t) n_exp, 0.0f);
    for (int i = 0; i < k; ++i) logits[(size_t) i] = 3.0f - 0.1f * (float) i;

    std::vector<unsigned long long> tab((size_t) (2 * n_exp + gf::kSpares), 0ull);
    tab[0] = 0x80000000ull;
    tab[1] = 0x80010000ull;
    const unsigned long long pin2 = 0x20000000ull;
    const unsigned long long pin3 = 0x20010000ull;
    const unsigned long long unpin4 = 0x30000000ull;
    const unsigned long long unpin5 = 0x30010000ull;
    tab[(size_t) (n_exp + 2)] = pin2;
    tab[(size_t) (n_exp + 3)] = pin3;
    tab[(size_t) (n_exp + 4)] = unpin4 | gf::kRtabCpuOnly;
    tab[(size_t) (n_exp + 5)] = unpin5 | gf::kRtabCpuOnly;

    std::vector<unsigned long long> scratch_ptrs(8, 0ull);
    for (int s = 0; s < 8; ++s) scratch_ptrs[(size_t) s] = 0x60000000ull + (unsigned long long) (s + 1) * 0x10000ull;

    gf::MoeDev d{};
    d.n_keys = n_exp;
    d.tab = dev_copy(tab);
    d.scratch = dev_copy(scratch_ptrs);
    CK(cudaMalloc(&d.plan_ptr, 8 * sizeof(unsigned long long)));
    CK(cudaMalloc(&d.plan_w, 8 * sizeof(float)));
    CK(cudaMalloc(&d.plan_id, 8 * sizeof(int)));
    CK(cudaMalloc(&d.fetch_src, 8 * sizeof(unsigned long long)));
    CK(cudaMalloc(&d.pf_src, 8 * sizeof(unsigned long long)));
    CK(cudaMalloc(&d.pf_dst, 8 * sizeof(unsigned long long)));
    CK(cudaMalloc(&d.pf_n, sizeof(int)));
    CK(cudaMalloc(&d.seq, sizeof(unsigned int)));
    CK(cudaMalloc(&d.wait_seq, sizeof(unsigned int)));
    CK(cudaMalloc(&d.cpu_part, (size_t) n_embd * sizeof(float)));
    CK(cudaMalloc(&d.cpu_flag, sizeof(int)));
    CK(cudaMalloc(&d.cpu_seq, sizeof(unsigned int)));
    CK(cudaMalloc(&d.dcnt, (size_t) n_exp * sizeof(unsigned int)));
    CK(cudaMemset(d.dcnt, 0, (size_t) n_exp * sizeof(unsigned int)));
    CK(cudaMemset(d.seq, 0, sizeof(unsigned int)));
    CK(cudaMemset(d.wait_seq, 0, sizeof(unsigned int)));
    CK(cudaMemset(d.cpu_seq, 0, sizeof(unsigned int)));

    gf::MoeRequest* ring_h = nullptr;
    CK(cudaHostAlloc(&ring_h, (size_t) gf::kRingSize * sizeof(gf::MoeRequest), cudaHostAllocMapped));
    std::memset(ring_h, 0, (size_t) gf::kRingSize * sizeof(gf::MoeRequest));
    CK(cudaHostGetDevicePointer(&d.ring, ring_h, 0));

    std::vector<float> x((size_t) n_embd, 0.25f), sh_g((size_t) n_sh, 0.1f), sh_u((size_t) n_sh, 0.1f);
    float* d_logits = dev_copy(logits);
    float* d_bias = dev_copy(bias);
    float* d_x = dev_copy(x);
    float* d_shg = dev_copy(sh_g);
    float* d_shu = dev_copy(sh_u);
    void* d_shhq = nullptr;
    CK(cudaMalloc(&d_shhq, (size_t) (n_sh / 32) * 36 + 64));

    gf::moe_route(d_logits, d_bias, n_exp, k, 1.0f, true, 0, d_x, n_embd, d, d_shg, d_shu, 0.0f, n_sh, d_shhq,
                  0, nullptr, nullptr, 0, nullptr, nullptr, 0, 8, 0ull, 999999);
    CK(cudaDeviceSynchronize());
    {
        const unsigned int seq = host_copy(d.seq, 1)[0];
        const auto& rq = ring_h[seq & (gf::kRingSize - 1)];
        const auto plan = host_copy(d.plan_ptr, (size_t) k);
        const auto fsrc = host_copy(d.fetch_src, (size_t) k);
        if (rq.cpu_mask != ((1u << 4) | (1u << 5))) {
            std::fprintf(stderr, "FAIL Case1: cpu_mask=0x%x (expected 0x30)\n", rq.cpu_mask);
            return 1;
        }
        if (rq.cpu_src[4] != unpin4 || rq.cpu_src[5] != unpin5) {
            std::fprintf(stderr, "FAIL Case1: unmasked cpu_src mismatch (0x%llx, 0x%llx)\n", rq.cpu_src[4], rq.cpu_src[5]);
            return 1;
        }
        if (rq.fetch_mask != ((1u << 2) | (1u << 3))) {
            std::fprintf(stderr, "FAIL Case1: fetch_mask=0x%x (expected 0x0c)\n", rq.fetch_mask);
            return 1;
        }
        if (rq.miss_mask != ((1u << 6) | (1u << 7))) {
            std::fprintf(stderr, "FAIL Case1: miss_mask=0x%x (expected 0xc0)\n", rq.miss_mask);
            return 1;
        }
        if (plan[4] != 0ull || plan[5] != 0ull || fsrc[4] != 0ull || fsrc[5] != 0ull) {
            std::fprintf(stderr, "FAIL Case1: unpinned entries must have null plan_ptr and fetch_src\n");
            return 1;
        }
        if (fsrc[2] != pin2 || fsrc[3] != pin3) {
            std::fprintf(stderr, "FAIL Case1: pinned entries must fetch from exact pinned addresses\n");
            return 1;
        }
    }

    const unsigned long long plan_3_of_4 = 3ull << (4 * 4);
    gf::moe_route(d_logits, d_bias, n_exp, k, 1.0f, true, 0, d_x, n_embd, d, d_shg, d_shu, 0.0f, n_sh, d_shhq,
                  0, nullptr, nullptr, 0, nullptr, nullptr, 0, 8, plan_3_of_4, 999999);
    CK(cudaDeviceSynchronize());
    {
        const unsigned int seq = host_copy(d.seq, 1)[0];
        const auto& rq = ring_h[seq & (gf::kRingSize - 1)];
        const int n_cpu = popcnt_u32(rq.cpu_mask);
        const int n_fetch = popcnt_u32(rq.fetch_mask);
        if ((rq.cpu_mask & ((1u << 4) | (1u << 5))) != ((1u << 4) | (1u << 5)) || n_cpu != 3 || n_fetch != 1) {
            std::fprintf(stderr, "FAIL Case2: cpu_mask=0x%x fetch_mask=0x%x (expected 3 cpu incl 4&5, 1 fetch)\n",
                         rq.cpu_mask, rq.fetch_mask);
            return 1;
        }
    }

    gf::MoeDev d_nocpu = d;
    d_nocpu.cpu_seq = nullptr;
    gf::moe_route(d_logits, d_bias, n_exp, k, 1.0f, true, 0, d_x, n_embd, d_nocpu, d_shg, d_shu, 0.0f, n_sh, d_shhq,
                  0, nullptr, nullptr, 0, nullptr, nullptr, 0, 8, 0ull, 999999);
    CK(cudaDeviceSynchronize());
    {
        const unsigned int seq = host_copy(d.seq, 1)[0];
        const auto& rq = ring_h[seq & (gf::kRingSize - 1)];
        const auto fsrc = host_copy(d.fetch_src, (size_t) k);
        if (rq.cpu_mask != 0u || rq.fetch_mask != ((1u << 2) | (1u << 3)) ||
            rq.miss_mask != ((1u << 4) | (1u << 5) | (1u << 6) | (1u << 7)) ||
            fsrc[4] != 0ull || fsrc[5] != 0ull) {
            std::fprintf(stderr, "FAIL Case3: cpu_seq=null leaked unpinned entry into fetch/cpu (cpu=0x%x fetch=0x%x miss=0x%x)\n",
                         rq.cpu_mask, rq.fetch_mask, rq.miss_mask);
            return 1;
        }
    }

    cudaFree(d_shhq);
    cudaFree(d_shu);
    cudaFree(d_shg);
    cudaFree(d_x);
    cudaFree(d_bias);
    cudaFree(d_logits);
    cudaFreeHost(ring_h);
    cudaFree(d.dcnt);
    cudaFree(d.cpu_seq);
    cudaFree(d.cpu_flag);
    cudaFree(d.cpu_part);
    cudaFree(d.wait_seq);
    cudaFree(d.seq);
    cudaFree(d.pf_n);
    cudaFree(d.pf_dst);
    cudaFree(d.pf_src);
    cudaFree(d.fetch_src);
    cudaFree(d.plan_id);
    cudaFree(d.plan_w);
    cudaFree(d.plan_ptr);
    cudaFree(d.scratch);
    cudaFree(d.tab);
    return 0;
}

}  // namespace

int main() {
    int ndev = 0;
    if (cudaGetDeviceCount(&ndev) != cudaSuccess || ndev <= 0) return 77;
    if (test_copy_f32_mapped() != 0) return 1;
    if (test_krtab_cpu_only_routing() != 0) return 1;
    std::printf("glm_unpinned_ram_test PASS\n");
    return 0;
}
