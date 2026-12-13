// include/maya/kernels/glm_hip_mailbox.hpp - Direct GPU-to-GPU coherent peer mailbox for HIP lead+helper decode.
#pragma once

#define DPCT_PROFILING_ENABLED
#include <sycl/sycl.hpp>
#include <dpct/dpct.hpp>
#include "maya/kernels/glm_fast.hpp"

#include <cstdint>

namespace maya::kernels::glm_hip_mb {

constexpr int kMaxTok = 8;
constexpr int kMaxXqBytes = (glmf::kMaxEmbd / 32) * 36;  // 9216 bytes (4608 used for E=4096)
constexpr uint32_t kSeqNoAddBit = 0x80000000u;           // wait for helper ack without adding ans->part (pne == 0)

struct alignas(64) PeerReq {
    volatile uint32_t seq;           // written LAST by lead GPU after __threadfence_system()
    int32_t ne;                      // 0..8 helper experts (0 => skip this token)
    uint64_t ptr[8];                 // helper device pointers to expert blobs (0-padded)
    float w[8];                      // routing weights (0-padded)
    alignas(16) uint8_t xq[kMaxXqBytes]; // block_q8_1 activations copied directly from lead GPU
};

struct alignas(64) PeerMailbox {
    PeerReq req[kMaxTok];
    glmf::CpuAnswer ans[kMaxTok];    // identical layout to CpuAnswer so moe_cpu_wait reads directly
    volatile uint32_t abort_flag;    // set to 1 on shutdown/error so helper spin exits immediately
    uint32_t pad_[15];
};

struct PeerLayerDesc {
    int gu_type = 0;
    int d_type = 0;
    size_t down_off = 0;
    int n_ff = 0;
    float limit = 0.0f;
};

struct PeerRouteArgs {
    PeerMailbox* mb_lead = nullptr;
    const uint32_t* base_seq_d = nullptr;
    int layer = 0;
    int layer_idx = 0;
    int T = 1;
    int n_expert = 0;
    int k = 8;
    int n_embd = 0;
    int n_ff_sh = 0;
    int norm_w = 1;
    int norm_hf = 0;
    float w_scale = 1.0f;
    float sh_limit = 0.0f;
    const float* logits = nullptr;        // [T, n_expert]
    const float* bias = nullptr;          // [n_expert] or nullptr
    const uint8_t* xq = nullptr;          // [T, xq_bytes]
    int xq_bytes = 0;
    const unsigned long long* tab = nullptr;        // [n_keys] VRAM table
    const unsigned long long* helper_ptr = nullptr; // [n_keys] helper device pointers
    unsigned long long* plan_ptr = nullptr;         // [T, 8]
    float* plan_w = nullptr;                        // [T, 8]
    int* plan_id = nullptr;                         // [T, 8]
    unsigned int* cpu_seq[kMaxTok] = {};            // per-token lead wait_add seq slot
    int* cpu_flag = nullptr;                        // [T]
    volatile int* route_error = nullptr;
    int* route_err_d = nullptr;
    const float* sh_gate = nullptr;       // [T, n_ff_sh]
    const float* sh_up = nullptr;         // [T, n_ff_sh]
    uint8_t* sh_hq = nullptr;             // [T, sh_hq_bytes]
    int sh_hq_bytes = 0;
};

#if defined(MAYA_USE_HIP)
bool enabled();
bool route_enabled();
void launch_set_base(uint32_t* base_seq_d, uint32_t base_seq, cudaStream_t s);
void launch_peer_route(const PeerRouteArgs& a, cudaStream_t s);
void launch_sh_swiglu_q8(const float* sh_gate, const float* sh_up, uint8_t* sh_hq,
                         int n_ff_sh, int sh_hq_bytes, float sh_limit, int T, cudaStream_t s);
void launch_wait_setup(const PeerMailbox* mb_hlp, const uint32_t* base_seq_d,
                       int layer_idx, int T, int xq_bytes,
                       uint64_t* plan_ptr_d, float* plan_w_d,
                       uint8_t* xq_dst_d, int* skip_d, cudaStream_t s);
void launch_signal_done(PeerMailbox* mb_hlp, const uint32_t* base_seq_d,
                        int layer_idx, int T, const float* out_src_d, int n_embd, cudaStream_t s);
void launch_wait_add_one(const unsigned int* seq_d, const glmf::CpuAnswer* ans,
                         float* out, int n_embd, cudaStream_t s);
void launch_wait_add_rows(const glmf::CpuWaitRows& w, int T, int n_embd, cudaStream_t s);
#endif

} // namespace maya::kernels::glm_hip_mb
