// src/kernels/cuda/glm_hip_mailbox.cu - HIP-only GPU-to-GPU coherent peer mailbox kernels.
// Compiled only when MAYA_ENABLE_HIP=ON.
#if defined(MAYA_USE_HIP)

#include "maya/kernels/glm_hip_mailbox.hpp"

#include <cstdlib>

namespace maya::kernels::glm_hip_mb {
namespace {

__global__ void peer_set_base_kernel(uint32_t* base_seq_d, uint32_t base_seq) {
    if (threadIdx.x == 0) *base_seq_d = base_seq;
}

__global__ void __launch_bounds__(256)
peer_wait_setup_kernel(const PeerMailbox* __restrict__ mb, const uint32_t* __restrict__ base_seq_d,
                       int layer_idx, int T, int xq_bytes,
                       uint64_t* __restrict__ plan_ptr_d, float* __restrict__ plan_w_d,
                       uint8_t* __restrict__ xq_dst_d, int* __restrict__ skip_d) {
    __shared__ uint32_t s_base;
    __shared__ int32_t s_ne[kMaxTok];
    __shared__ int s_abort;
    const int tid = threadIdx.x;
    if (tid == 0) {
        s_base = *base_seq_d + (uint32_t) (layer_idx * T);
        s_abort = 0;
        const long long t0 = clock64();
        for (int t = 0; t < T; ++t) {
            const uint32_t need = s_base + (uint32_t) t;
            const volatile PeerReq* r = &mb->req[t];
            while (r->seq != need) {
                if (mb->abort_flag != 0u || (clock64() - t0) > (1ll << 35)) {
                    s_abort = 1;
                    break;
                }
            }
            if (s_abort) break;
        }
        __threadfence_system();
        int total_ne = 0;
        for (int t = 0; t < T; ++t) {
            const int32_t ne = s_abort ? 0 : ((const volatile PeerReq*) &mb->req[t])->ne;
            s_ne[t] = (ne > 0 && ne <= 8) ? ne : 0;
            total_ne += s_ne[t];
        }
        *skip_d = (total_ne == 0) ? 1 : 0;
    }
    __syncthreads();
    if (s_abort) return;

    // Copy plan_ptr and plan_w for all T tokens into Halo's L2-cached device plan arrays (0-padded).
    if (tid < T * 8) {
        const int t = tid >> 3;
        const int i = tid & 7;
        const int ne = s_ne[t];
        const volatile PeerReq* r = &mb->req[t];
        plan_ptr_d[tid] = (i < ne) ? r->ptr[i] : 0ull;
        plan_w_d[tid] = (i < ne) ? r->w[i] : 0.0f;
    }

    // Stage block_q8_1 activations from coherent system memory into L2-cached Halo VRAM
    // so moe_gate_up reads xq from L2 instead of uncached system memory.
    const int nwords = xq_bytes >> 2;
    for (int t = 0; t < T; ++t) {
        if (s_ne[t] == 0) continue;
        const uint32_t* src = (const uint32_t*) mb->req[t].xq;
        uint32_t* dst = (uint32_t*) (xq_dst_d + (size_t) t * (size_t) xq_bytes);
        for (int w = tid; w < nwords; w += blockDim.x) dst[w] = src[w];
    }
}

__global__ void __launch_bounds__(32)
peer_signal_done_kernel(PeerMailbox* __restrict__ mb, const uint32_t* __restrict__ base_seq_d,
                        int layer_idx, int T) {
    if (threadIdx.x != 0) return;
    const uint32_t base = *base_seq_d + (uint32_t) (layer_idx * T);
    __threadfence_system();
    for (int t = 0; t < T; ++t) {
        if (((const volatile PeerReq*) &mb->req[t])->ne > 0) {
            mb->ans[t].seq = base + (uint32_t) t;
        }
    }
    __threadfence_system();
}

} // namespace

bool enabled() {
    static const bool on = [] {
        const char* v = std::getenv("MAYA_GLM_PEER_MB");
        return v == nullptr || std::atoi(v) != 0;
    }();
    return on;
}

void launch_set_base(uint32_t* base_seq_d, uint32_t base_seq, cudaStream_t s) {
    peer_set_base_kernel<<<1, 1, 0, s>>>(base_seq_d, base_seq);
}

void launch_wait_setup(const PeerMailbox* mb_hlp, const uint32_t* base_seq_d,
                       int layer_idx, int T, int xq_bytes,
                       uint64_t* plan_ptr_d, float* plan_w_d,
                       uint8_t* xq_dst_d, int* skip_d, cudaStream_t s) {
    peer_wait_setup_kernel<<<1, 256, 0, s>>>(mb_hlp, base_seq_d, layer_idx, T, xq_bytes,
                                             plan_ptr_d, plan_w_d, xq_dst_d, skip_d);
}

void launch_signal_done(PeerMailbox* mb_hlp, const uint32_t* base_seq_d,
                        int layer_idx, int T, cudaStream_t s) {
    peer_signal_done_kernel<<<1, 32, 0, s>>>(mb_hlp, base_seq_d, layer_idx, T);
}

} // namespace maya::kernels::glm_hip_mb

#endif // MAYA_USE_HIP
