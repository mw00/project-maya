// tests/hip/glm_peer_mailbox.cpp - Single-GPU two-stream test for GLM HIP peer mailbox lockstep.
// Verifies pne==0 (all-VRAM) and mixed pne==0/pne>0 layers across T=1 and T=3 with a captured
// peer graph on a second non-blocking stream, ensuring no mailbox overwrite deadlock and exact output.

#include "maya/kernels/glm_hip_mailbox.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cuda_runtime.h>
#include <vector>

namespace mb = maya::kernels::glm_hip_mb;
namespace gf = maya::kernels::glmf;

#define CK(x) do { \
    cudaError_t _e = (x); \
    if (_e != cudaSuccess) { \
        std::fprintf(stderr, "HIP error %d (%s) at %s:%d\n", (int) _e, cudaGetErrorString(_e), __FILE__, __LINE__); \
        return 1; \
    } \
} while (0)

static int run_case(int T, int n_layers, int n_iters, bool all_zero_pne, bool mixed_pne) {
    constexpr int E = 256;          // n_embd (multiple of 32)
    constexpr int NE = 32;          // n_expert (<= 512)
    constexpr int K = 8;            // k experts used
    const int xq_bytes = (E / 32) * 36;

    cudaStream_t lead_s = nullptr, peer_s = nullptr;
    CK(cudaStreamCreateWithFlags(&lead_s, cudaStreamNonBlocking));
    CK(cudaStreamCreateWithFlags(&peer_s, cudaStreamNonBlocking));

    void* mb_host_p = nullptr;
    if (hipHostMalloc(&mb_host_p, sizeof(mb::PeerMailbox),
                      hipHostMallocPortable | hipHostMallocMapped | hipHostMallocCoherent) != hipSuccess) {
        std::fprintf(stderr, "hipHostMalloc PeerMailbox failed\n");
        return 1;
    }
    std::memset(mb_host_p, 0, sizeof(mb::PeerMailbox));
    auto* mb_h = (mb::PeerMailbox*) mb_host_p;
    void* mb_dev_p = nullptr;
    CK(cudaHostGetDevicePointer(&mb_dev_p, mb_host_p, 0));
    auto* mb_d = (mb::PeerMailbox*) mb_dev_p;

    // Seed ans[t].part with poison sentinel to verify pne==0 never adds ans->part into out.
    for (int t = 0; t < T; ++t)
        for (int i = 0; i < E; ++i)
            mb_h->ans[t].part[i] = 999.0f;

    uint32_t *lead_base_d = nullptr, *peer_base_d = nullptr;
    float *logits_d = nullptr, *out_lead_d = nullptr, *out_peer_d = nullptr, *plan_w_d = nullptr, *peer_w_d = nullptr;
    uint8_t *xq_lead_d = nullptr, *xq_peer_d = nullptr;
    unsigned long long *tab_d = nullptr, *hptr_d = nullptr, *plan_ptr_d = nullptr;
    uint64_t* peer_ptr_d = nullptr;
    int *plan_id_d = nullptr, *skip_d = nullptr;
    unsigned int* cpu_seq_d = nullptr;

    CK(cudaMalloc(&lead_base_d, sizeof(uint32_t)));
    CK(cudaMalloc(&peer_base_d, sizeof(uint32_t)));
    CK(cudaMalloc(&logits_d, (size_t) T * NE * sizeof(float)));
    CK(cudaMalloc(&out_lead_d, (size_t) T * E * sizeof(float)));
    CK(cudaMalloc(&out_peer_d, (size_t) T * E * sizeof(float)));
    CK(cudaMalloc(&xq_lead_d, (size_t) T * xq_bytes));
    CK(cudaMalloc(&xq_peer_d, (size_t) T * xq_bytes));
    CK(cudaMalloc(&tab_d, (size_t) n_layers * NE * sizeof(unsigned long long)));
    CK(cudaMalloc(&hptr_d, (size_t) n_layers * NE * sizeof(unsigned long long)));
    CK(cudaMalloc(&plan_ptr_d, (size_t) T * 8 * sizeof(unsigned long long)));
    CK(cudaMalloc(&plan_w_d, (size_t) T * 8 * sizeof(float)));
    CK(cudaMalloc(&plan_id_d, (size_t) T * 8 * sizeof(int)));
    CK(cudaMalloc(&peer_ptr_d, (size_t) T * 8 * sizeof(uint64_t)));
    CK(cudaMalloc(&peer_w_d, (size_t) T * 8 * sizeof(float)));
    CK(cudaMalloc(&skip_d, sizeof(int)));
    CK(cudaMalloc(&cpu_seq_d, (size_t) T * sizeof(unsigned int)));

    // Routing logits: token t selects experts [t*K .. t*K + K - 1]
    std::vector<float> logits_h((size_t) T * NE, -10.0f);
    for (int t = 0; t < T; ++t)
        for (int j = 0; j < K; ++j)
            logits_h[(size_t) t * NE + (t * K + j) % NE] = 5.0f - 0.1f * (float) j;
    CK(cudaMemcpy(logits_d, logits_h.data(), logits_h.size() * sizeof(float), cudaMemcpyHostToDevice));

    // Table setup:
    // - all_zero_pne: every expert in tab (VRAM), so pne == 0 for every layer & token
    // - mixed_pne: even layers all VRAM (pne==0); odd layers token 1 on helper (pne>0), tokens 0 & 2 in VRAM (pne==0)
    std::vector<unsigned long long> tab_h((size_t) n_layers * NE, 0x1000ull);
    std::vector<unsigned long long> hptr_h((size_t) n_layers * NE, 0x2000ull);
    if (!all_zero_pne) {
        for (int l = 0; l < n_layers; ++l) {
            if (mixed_pne && (l & 1) == 0) continue;
            const int target_t = (mixed_pne && T > 1) ? 1 : 0;
            for (int j = 0; j < K; ++j) {
                const int e = (target_t * K + j) % NE;
                tab_h[(size_t) l * NE + e] = 0ull; // routed to helper
            }
        }
    }
    CK(cudaMemcpy(tab_d, tab_h.data(), tab_h.size() * sizeof(unsigned long long), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(hptr_d, hptr_h.data(), hptr_h.size() * sizeof(unsigned long long), cudaMemcpyHostToDevice));

    std::vector<float> peer_out_h((size_t) T * E);
    for (int t = 0; t < T; ++t)
        for (int i = 0; i < E; ++i)
            peer_out_h[(size_t) t * E + i] = (float) (t + 1) * 0.5f;
    CK(cudaMemcpy(out_peer_d, peer_out_h.data(), peer_out_h.size() * sizeof(float), cudaMemcpyHostToDevice));
    CK(cudaMemset(xq_lead_d, 0, (size_t) T * xq_bytes));
    CK(cudaMemset(out_lead_d, 0, (size_t) T * E * sizeof(float)));

    // Capture a n_layers-layer peer graph on peer_s (same pattern as GlmExpertHelper::peer_launch)
    cudaGraph_t pgraph = nullptr;
    cudaGraphExec_t pexec = nullptr;
    CK(cudaStreamBeginCapture(peer_s, cudaStreamCaptureModeThreadLocal));
    for (int l = 0; l < n_layers; ++l) {
        mb::launch_wait_setup(mb_d, peer_base_d, l, T, xq_bytes, peer_ptr_d, peer_w_d, xq_peer_d, skip_d, peer_s);
        mb::launch_signal_done(mb_d, peer_base_d, l, T, out_peer_d, E, peer_s);
    }
    CK(cudaStreamEndCapture(peer_s, &pgraph));
    CK(cudaGraphInstantiate(&pexec, pgraph, nullptr, nullptr, 0));
    CK(cudaGraphDestroy(pgraph));

    uint32_t seq_h = 0;
    for (int it = 0; it < n_iters; ++it) {
        const uint32_t base_seq = seq_h + 1u;
        seq_h += (uint32_t) (n_layers * T);
        mb::launch_set_base(peer_base_d, base_seq, peer_s);
        CK(cudaGraphLaunch(pexec, peer_s));

        mb::launch_set_base(lead_base_d, base_seq, lead_s);
        for (int l = 0; l < n_layers; ++l) {
            mb::PeerRouteArgs pa{};
            pa.mb_lead = mb_d;
            pa.base_seq_d = lead_base_d;
            pa.layer = l;
            pa.layer_idx = l;
            pa.T = T;
            pa.n_expert = NE;
            pa.k = K;
            pa.n_embd = E;
            pa.n_ff_sh = 0;
            pa.norm_w = 1;
            pa.norm_hf = 1;
            pa.w_scale = 1.0f;
            pa.logits = logits_d;
            pa.xq = xq_lead_d;
            pa.xq_bytes = xq_bytes;
            pa.tab = tab_d;
            pa.helper_ptr = hptr_d;
            pa.plan_ptr = plan_ptr_d;
            pa.plan_w = plan_w_d;
            pa.plan_id = plan_id_d;
            for (int t = 0; t < T; ++t) pa.cpu_seq[t] = cpu_seq_d + t;
            mb::launch_peer_route(pa, lead_s);
            if (T == 1) {
                mb::launch_wait_add_one(cpu_seq_d, &mb_d->ans[0], out_lead_d, E, lead_s);
            } else {
                gf::CpuWaitRows cw{};
                for (int t = 0; t < T; ++t) {
                    cw.seq[t] = cpu_seq_d + t;
                    cw.ans[t] = &mb_d->ans[t];
                    cw.out[t] = out_lead_d + (size_t) t * E;
                }
                mb::launch_wait_add_rows(cw, T, E, lead_s);
            }
        }
    }

    CK(cudaStreamSynchronize(lead_s));
    CK(cudaStreamSynchronize(peer_s));

    std::vector<float> got((size_t) T * E);
    CK(cudaMemcpy(got.data(), out_lead_d, got.size() * sizeof(float), cudaMemcpyDeviceToHost));

    int active_layers = 0;
    for (int l = 0; l < n_layers; ++l) {
        if (!all_zero_pne && (!mixed_pne || (l & 1) == 1)) ++active_layers;
    }
    const int active_tok = (mixed_pne && T > 1) ? 1 : 0;
    int bad = 0;
    for (int t = 0; t < T; ++t) {
        const float want = (!all_zero_pne && t == active_tok)
                               ? (float) (n_iters * active_layers) * ((float) (t + 1) * 0.5f)
                               : 0.0f;
        for (int i = 0; i < E; ++i) {
            if (std::fabs(got[(size_t) t * E + i] - want) > 1e-4f) {
                if (bad < 4)
                    std::fprintf(stderr, "MISMATCH T=%d all0=%d mixed=%d tok=%d i=%d got=%.4f want=%.4f\n",
                                 T, (int) all_zero_pne, (int) mixed_pne, t, i, got[(size_t) t * E + i], want);
                ++bad;
            }
        }
    }

    CK(cudaGraphExecDestroy(pexec));
    cudaFree(lead_base_d); cudaFree(peer_base_d); cudaFree(logits_d);
    cudaFree(out_lead_d); cudaFree(out_peer_d); cudaFree(xq_lead_d); cudaFree(xq_peer_d);
    cudaFree(tab_d); cudaFree(hptr_d); cudaFree(plan_ptr_d); cudaFree(plan_w_d);
    cudaFree(plan_id_d); cudaFree(peer_ptr_d); cudaFree(peer_w_d); cudaFree(skip_d); cudaFree(cpu_seq_d);
    cudaFreeHost(mb_host_p);
    cudaStreamDestroy(lead_s); cudaStreamDestroy(peer_s);

    std::printf("PASS T=%d layers=%d iters=%d all_zero=%d mixed=%d (bad=%d)\n",
                T, n_layers, n_iters, (int) all_zero_pne, (int) mixed_pne, bad);
    return bad == 0 ? 0 : 1;
}

int main() {
    if (run_case(1, 42, 20, true, false) != 0) return 1;
    if (run_case(1, 42, 20, false, true) != 0) return 1;
    if (run_case(3, 42, 20, true, false) != 0) return 1;
    if (run_case(3, 42, 20, false, true) != 0) return 1;
    std::printf("ALL GLM PEER MAILBOX TESTS PASSED\n");
    return 0;
}
