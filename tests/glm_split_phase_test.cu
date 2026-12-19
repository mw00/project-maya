// Regression test for EXL3 split-phase MoE overlap (bit-exact parity against phase=0)
// and configurable verify-window scratch slots / staggered group ownership masks.

#include "maya/kernels/exl3.hpp"
#include "maya/kernels/glm_fast.hpp"

#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace {

namespace ex = maya::kernels::exl3;
namespace gf = maya::kernels::glmf;

#define CK(x)                                                                                               \
    do {                                                                                                    \
        const cudaError_t e_ = (x);                                                                         \
        if (e_ != cudaSuccess) {                                                                            \
            std::fprintf(stderr, "%s:%d %s: %s\n", __FILE__, __LINE__, #x, cudaGetErrorString(e_));         \
            std::exit(2);                                                                                   \
        }                                                                                                   \
    } while (0)

uint16_t f16_from_f32(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, 4);
    const uint32_t s = (u >> 16) & 0x8000u;
    int e = (int) ((u >> 23) & 0xffu) - 127 + 15;
    uint32_t m = u & 0x7fffffu;
    if (e <= 0) return (uint16_t) s;
    if (e >= 31) return (uint16_t) (s | 0x7c00u);
    return (uint16_t) (s | ((uint32_t) e << 10) | (m >> 13));
}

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

void set_env_var(const char* name, const char* val) {
#if defined(_WIN32)
    _putenv_s(name, val ? val : "");
#else
    if (val && val[0] != '\0') setenv(name, val, 1);
    else unsetenv(name);
#endif
}

int test_win_scratch_policy() {
    set_env_var("MAYA_GLM_WIN_SCRATCH", nullptr);
    set_env_var("MAYA_GLM_WIN_SCRATCH_16", nullptr);
    if (gf::win_scratch_slots(false) != 8) {
        std::fprintf(stderr, "FAIL: default non-dflash scratch=%d (expected 8)\n", gf::win_scratch_slots(false));
        return 1;
    }
    if (gf::win_scratch_slots(true) != 24) {
        std::fprintf(stderr, "FAIL: default dflash scratch=%d (expected 24)\n", gf::win_scratch_slots(true));
        return 1;
    }
    set_env_var("MAYA_GLM_WIN_SCRATCH_16", "1");
    if (gf::win_scratch_slots(false) != 16 || gf::win_scratch_slots(true) != 16) {
        std::fprintf(stderr, "FAIL: WIN_SCRATCH_16 override mismatch\n");
        return 1;
    }
    set_env_var("MAYA_GLM_WIN_SCRATCH", "4");
    if (gf::win_scratch_slots(false) != 8) {
        std::fprintf(stderr, "FAIL: low clamp failed (%d)\n", gf::win_scratch_slots(false));
        return 1;
    }
    set_env_var("MAYA_GLM_WIN_SCRATCH", "99");
    if (gf::win_scratch_slots(false) != gf::kWinScratchMax) {
        std::fprintf(stderr, "FAIL: high clamp failed (%d)\n", gf::win_scratch_slots(false));
        return 1;
    }
    set_env_var("MAYA_GLM_WIN_SCRATCH", "20");
    if (gf::win_scratch_slots(false) != 20) {
        std::fprintf(stderr, "FAIL: explicit 20 failed (%d)\n", gf::win_scratch_slots(false));
        return 1;
    }
    set_env_var("MAYA_GLM_WIN_SCRATCH", nullptr);
    set_env_var("MAYA_GLM_WIN_SCRATCH_16", nullptr);
    return 0;
}

int test_split_phase_parity() {
    std::mt19937_64 rng(20261215ull);
    // E > 4096 guarantees split_phase_ok() on all CUDA GPUs regardless of legacy-kernel settings.
    const int E = 4608, F = 256, k = 6, k2 = 6, cb = 2;
    ex::ExpertLayout lay;
    lay.cb = cb;

    std::vector<std::vector<uint8_t>> blobs((size_t) k);
    std::uniform_real_distribution<float> sc_dist(0.25f, 1.5f);
    for (int e = 0; e < k; ++e) {
        auto& b = blobs[(size_t) e];
        size_t at = 0;
        const int rows[3] = {E, E, F};
        const int cols[3] = {F, F, E};
        for (int r = 0; r < 3; ++r) {
            const int rk = rows[r], rn = cols[r];
            std::vector<uint16_t> suh((size_t) rk), svh((size_t) rn);
            for (auto& v : suh) v = f16_from_f32((rng() & 1) ? sc_dist(rng) : -sc_dist(rng));
            for (auto& v : svh) v = f16_from_f32((rng() & 1) ? sc_dist(rng) : -sc_dist(rng));
            std::vector<uint32_t> tr((size_t) (rk / 16) * (rn / 16) * 4 * k2);
            for (auto& w : tr) w = (uint32_t) rng();
            const size_t o_suh = at;
            const size_t o_svh = o_suh + suh.size() * 2;
            const size_t o_tr = o_svh + svh.size() * 2 + 4;
            at = o_tr + tr.size() * 4;
            b.resize(at);
            std::memcpy(&b[o_suh], suh.data(), suh.size() * 2);
            std::memcpy(&b[o_svh], svh.data(), svh.size() * 2);
            std::memcpy(&b[o_tr], tr.data(), tr.size() * 4);
            lay.suh[r] = o_suh;
            lay.svh[r] = o_svh;
            lay.trellis[r] = o_tr;
            lay.k2[r] = k2;
        }
    }

    std::vector<uint8_t*> d_blobs((size_t) k, nullptr);
    for (int e = 0; e < k; ++e) d_blobs[(size_t) e] = dev_copy(blobs[(size_t) e]);

    // Mix live experts and null (skipped/CPU-lane) slots.
    std::vector<unsigned long long> plan = {
        (unsigned long long) d_blobs[0],
        (unsigned long long) d_blobs[1],
        0ull,
        (unsigned long long) d_blobs[3],
        (unsigned long long) d_blobs[4],
        0ull,
    };
    std::vector<float> pw = {0.28f, 0.22f, 0.10f, 0.18f, 0.14f, 0.08f};
    std::normal_distribution<float> nd(0.0f, 0.5f);
    std::vector<float> x((size_t) E), cpu_part((size_t) E), sh((size_t) E);
    for (int i = 0; i < E; ++i) {
        x[(size_t) i] = nd(rng);
        cpu_part[(size_t) i] = nd(rng);
        sh[(size_t) i] = nd(rng);
    }
    std::vector<int> flag = {1};

    auto* d_plan = dev_copy(plan);
    float* d_pw = dev_copy(pw);
    float* d_x = dev_copy(x);
    float* d_cpu = dev_copy(cpu_part);
    float* d_sh = dev_copy(sh);
    int* d_flag = dev_copy(flag);
    float* d_ref = nullptr;
    float* d_got = nullptr;
    unsigned int* d_mask = nullptr;
    CK(cudaMalloc(&d_ref, (size_t) E * sizeof(float)));
    CK(cudaMalloc(&d_got, (size_t) E * sizeof(float)));
    CK(cudaMalloc(&d_mask, sizeof(unsigned int)));

    ex::MoeArgs a;
    a.plan_ptr = d_plan;
    a.plan_w = d_pw;
    a.cpu_part = d_cpu;
    a.cpu_flag = d_flag;
    a.lay = lay;
    a.k = k;
    a.n_embd = E;
    a.n_ff = F;
    a.limit = 1.5f;

    ex::MoeArgs bad_k2 = a;
    bad_k2.lay.k2[1] = k2 + 1;
    if (ex::split_phase_ok(bad_k2)) {
        std::fprintf(stderr, "FAIL: split_phase_ok should reject k2[0] != k2[1]\n");
        return 1;
    }
    ex::MoeArgs bad_mix = a;
    bad_mix.mix.n = 2;
    if (ex::split_phase_ok(bad_mix)) {
        std::fprintf(stderr, "FAIL: split_phase_ok should reject mixed layouts\n");
        return 1;
    }
    ex::MoeArgs bad_k = a;
    bad_k.k = 9;
    if (ex::split_phase_ok(bad_k)) {
        std::fprintf(stderr, "FAIL: split_phase_ok should reject k > 8\n");
        return 1;
    }

#if !defined(MAYA_USE_HIP)
    if (!ex::split_phase_ok(a)) {
        std::fprintf(stderr, "FAIL: split_phase_ok expected true for E=%d F=%d k=%d\n", E, F, k);
        return 1;
    }
    CK(ex::prepare(0) ? cudaSuccess : cudaErrorUnknown);
    CK(cudaMemset(d_ref, 0x5a, (size_t) E * sizeof(float)));
    ex::moe_gate_up(a, d_x, nullptr, 0);
    ex::moe_down(a, nullptr, d_sh, d_ref, 0);
    CK(cudaDeviceSynchronize());
    const auto ref = host_copy(d_ref, (size_t) E);

    const unsigned int masks[] = {
        0xffffffffu,  // all resident (phase 1 combines directly, phase 2 early-returns)
        0x00000000u,  // none resident (phase 1 skips all, phase 2 computes all + combines)
        0x0000003fu,  // exact full_mask for k=6
        0x00000015u,  // alternating resident/fetched
        0x0000002au,  // inverse alternating
        0x00000001u,  // single resident expert
        0x0000003eu,  // single fetched expert
        0x00000024u,  // only null entries marked resident
    };
    for (unsigned int m : masks) {
        CK(cudaMemcpy(d_mask, &m, sizeof(unsigned int), cudaMemcpyHostToDevice));
        CK(cudaMemset(d_got, 0xa5, (size_t) E * sizeof(float)));
        ex::MoeArgs p1 = a;
        p1.res_mask = d_mask;
        p1.phase = 1;
        ex::moe_gate_up(p1, d_x, nullptr, 0);
        ex::moe_down(p1, nullptr, d_sh, d_got, 0);
        ex::MoeArgs p2 = p1;
        p2.phase = 2;
        ex::moe_gate_up(p2, d_x, nullptr, 0);
        ex::moe_down(p2, nullptr, d_sh, d_got, 0);
        CK(cudaDeviceSynchronize());
        const auto got = host_copy(d_got, (size_t) E);
        if (std::memcmp(got.data(), ref.data(), ref.size() * sizeof(float)) != 0) {
            for (int i = 0; i < E; ++i) {
                if (got[(size_t) i] != ref[(size_t) i]) {
                    std::fprintf(stderr, "FAIL: mask=0x%08x mismatch at %d: got=%.9g ref=%.9g\n",
                                 m, i, got[(size_t) i], ref[(size_t) i]);
                    return 1;
                }
            }
        }
    }
#endif

    for (auto* p : d_blobs) cudaFree(p);
    cudaFree(d_plan);
    cudaFree(d_pw);
    cudaFree(d_x);
    cudaFree(d_cpu);
    cudaFree(d_sh);
    cudaFree(d_flag);
    cudaFree(d_ref);
    cudaFree(d_got);
    cudaFree(d_mask);
    return 0;
}

int test_staggered_scratch_ownership() {
    // Verify moe_route with scr_cap=24 and disjoint staggered group masks own0/own1:
    // after a group exhausts its 12 slots, clash fallback must reuse only slots in its own mask.
    const int n_exp = 32, k = 8, n_embd = 64, n_sh = 32;
    const int n_scr = 24;
    const uint32_t all_mask = (1u << n_scr) - 1u;
    const uint32_t own0 = (1u << 12) - 1u;
    const uint32_t own1 = all_mask ^ own0;

    std::vector<float> logits((size_t) n_exp, -1.0f);
    std::vector<float> bias((size_t) n_exp, 0.0f);
    for (int i = 0; i < k; ++i) logits[(size_t) i] = 2.0f - 0.1f * (float) i;

    std::vector<unsigned long long> tab((size_t) (2 * n_exp + gf::kSpares), 0ull);
    // Mark experts 0..7 as RAM-resident (rtab != 0, tab == 0) so all 8 miss VRAM and claim scratch slots.
    for (int i = 0; i < k; ++i) tab[(size_t) (n_exp + i)] = 0x100000ull + (unsigned long long) i * 0x1000ull;

    std::vector<unsigned long long> scratch_ptrs((size_t) gf::kWinScratchMax, 0ull);
    for (int s = 0; s < n_scr; ++s) scratch_ptrs[(size_t) s] = 0x50000000ull + (unsigned long long) (s + 1) * 0x10000ull;

    gf::MoeDev d{};
    d.n_keys = n_exp;
    d.tab = dev_copy(tab);
    d.scratch = dev_copy(scratch_ptrs);
    CK(cudaMalloc(&d.plan_ptr, 8 * sizeof(unsigned long long)));
    CK(cudaMalloc(&d.plan_w, 8 * sizeof(float)));
    CK(cudaMalloc(&d.plan_id, 8 * sizeof(int)));
    CK(cudaMalloc(&d.fetch_src, 8 * sizeof(unsigned long long)));
    CK(cudaMalloc(&d.seq, sizeof(unsigned int)));
    CK(cudaMalloc(&d.wait_seq, sizeof(unsigned int)));
    CK(cudaMalloc(&d.res_mask, sizeof(unsigned int)));
    CK(cudaMalloc(&d.cpu_part, (size_t) n_embd * sizeof(float)));
    CK(cudaMalloc(&d.cpu_flag, sizeof(int)));
    CK(cudaMalloc(&d.pf_src, 8 * sizeof(unsigned long long)));
    CK(cudaMalloc(&d.pf_dst, 8 * sizeof(unsigned long long)));
    CK(cudaMalloc(&d.pf_n, sizeof(int)));
    CK(cudaMalloc(&d.dcnt, (size_t) n_exp * sizeof(unsigned int)));
    CK(cudaMemset(d.dcnt, 0, (size_t) n_exp * sizeof(unsigned int)));
    CK(cudaMemset(d.seq, 0, sizeof(unsigned int)));
    CK(cudaMemset(d.wait_seq, 0, sizeof(unsigned int)));
    CK(cudaMemset(d.res_mask, 0, sizeof(unsigned int)));

    gf::MoeRequest* ring_h = nullptr;
    CK(cudaHostAlloc(&ring_h, (size_t) gf::kRingSize * sizeof(gf::MoeRequest), cudaHostAllocMapped));
    std::memset(ring_h, 0, (size_t) gf::kRingSize * sizeof(gf::MoeRequest));
    CK(cudaHostGetDevicePointer(&d.ring, ring_h, 0));

    std::vector<float> x((size_t) n_embd, 0.1f), sh_g((size_t) n_sh, 0.1f), sh_u((size_t) n_sh, 0.1f);
    float* d_logits = dev_copy(logits);
    float* d_bias = dev_copy(bias);
    float* d_x = dev_copy(x);
    float* d_shg = dev_copy(sh_g);
    float* d_shu = dev_copy(sh_u);
    void* d_shhq = nullptr;
    CK(cudaMalloc(&d_shhq, (size_t) (n_sh / 32) * 36 + 64));

    unsigned int* d_scr = nullptr;
    CK(cudaMalloc(&d_scr, 4 * sizeof(unsigned int)));

    for (int gid = 0; gid < 2; ++gid) {
        const uint32_t own = gid == 0 ? own0 : own1;
        const unsigned int init_scr[2] = {all_mask & ~own, 0u};
        CK(cudaMemcpy(d_scr, init_scr, 2 * sizeof(unsigned int), cudaMemcpyHostToDevice));
        // Two routes of 8 misses each (16 misses > 12 slots in own): second route forces 4 clash fallbacks.
        for (int tok = 0; tok < 2; ++tok) {
            gf::moe_route(d_logits, d_bias, n_exp, k, 1.0f, true, 0, d_x, n_embd, d, d_shg, d_shu, 0.0f, n_sh, d_shhq,
                          0, nullptr, nullptr, 0, nullptr, nullptr, 0, 8, 0ull, 999999, 0, 0, tok, d_scr, 2, 8, 0.0f,
                          0.0f, 0, true, gf::kRouteNormClamp, n_scr, nullptr, 0, own);
            CK(cudaDeviceSynchronize());
            const auto plan = host_copy(d.plan_ptr, (size_t) k);
            const auto resm = host_copy(d.res_mask, 1);
            if ((resm[0] & ((1u << k) - 1u)) != 0u) {
                std::fprintf(stderr, "FAIL: gid=%d tok=%d expected res_mask low %d bits == 0, got 0x%08x\n",
                             gid, tok, k, resm[0]);
                return 1;
            }
            for (int i = 0; i < k; ++i) {
                int slot = -1;
                for (int s = 0; s < n_scr; ++s) {
                    if (plan[(size_t) i] == scratch_ptrs[(size_t) s]) { slot = s; break; }
                }
                if (slot < 0 || ((own >> slot) & 1u) == 0u) {
                    std::fprintf(stderr, "FAIL: gid=%d tok=%d entry %d mapped to slot %d outside own=0x%08x\n",
                                 gid, tok, i, slot, own);
                    return 1;
                }
            }
        }
        const auto scr_after = host_copy(d_scr, 2);
        if ((scr_after[1] & 0x80000000u) == 0u) {
            std::fprintf(stderr, "FAIL: gid=%d expected sticky clash flag in scr[1], got 0x%08x\n", gid, scr_after[1]);
            return 1;
        }
    }

    cudaFree(d_scr);
    cudaFree(d_shhq);
    cudaFree(d_shu);
    cudaFree(d_shg);
    cudaFree(d_x);
    cudaFree(d_bias);
    cudaFree(d_logits);
    cudaFreeHost(ring_h);
    cudaFree(d.dcnt);
    cudaFree(d.pf_n);
    cudaFree(d.pf_dst);
    cudaFree(d.pf_src);
    cudaFree(d.cpu_flag);
    cudaFree(d.cpu_part);
    cudaFree(d.res_mask);
    cudaFree(d.wait_seq);
    cudaFree(d.seq);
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
    if (test_win_scratch_policy() != 0) return 1;
    if (test_split_phase_parity() != 0) return 1;
    if (test_staggered_scratch_ownership() != 0) return 1;
    std::printf("glm_split_phase_test PASS\n");
    return 0;
}
