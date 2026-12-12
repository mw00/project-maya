// include/maya/kernels/glm_hip_mailbox.hpp - Direct GPU-to-GPU coherent peer mailbox for HIP lead+helper decode.
#pragma once

#include "maya/kernels/glm_fast.hpp"

#include <cstdint>
#include <cuda_runtime.h>

namespace maya::kernels::glm_hip_mb {

constexpr int kMaxTok = 8;
constexpr int kMaxXqBytes = (glmf::kMaxEmbd / 32) * 36;  // 9216 bytes (4608 used for E=4096)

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

#if defined(MAYA_USE_HIP)
bool enabled();
void launch_set_base(uint32_t* base_seq_d, uint32_t base_seq, cudaStream_t s);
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
