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

    // Stage block_q8_1 activations from coherent system memory into L2-cached Halo VRAM.
    // Use volatile 128-bit loads (flat_load_dwordx4 glc) when 16B-aligned so wavefronts bypass L0/L1.
    using v4u = uint32_t __attribute__((vector_size(16)));
    if ((xq_bytes & 15) == 0) {
        const int n4 = xq_bytes >> 4;
        for (int t = 0; t < T; ++t) {
            if (s_ne[t] == 0) continue;
            const volatile v4u* src = (const volatile v4u*) mb->req[t].xq;
            v4u* dst = (v4u*) (xq_dst_d + (size_t) t * (size_t) xq_bytes);
            for (int w = tid; w < n4; w += blockDim.x) dst[w] = src[w];
        }
    } else {
        const int nq = xq_bytes >> 3;
        for (int t = 0; t < T; ++t) {
            if (s_ne[t] == 0) continue;
            const volatile uint64_t* src = (const volatile uint64_t*) mb->req[t].xq;
            uint64_t* dst = (uint64_t*) (xq_dst_d + (size_t) t * (size_t) xq_bytes);
            for (int w = tid; w < nq; w += blockDim.x) dst[w] = src[w];
        }
    }
}

using v4f = float __attribute__((vector_size(16)));

// One block per token: copy L2-cached Halo output -> coherent mailbox ans[t].part in coalesced float4 bursts,
// then system-fence and publish ans[t].seq.
__global__ void __launch_bounds__(256)
peer_signal_done_kernel(PeerMailbox* __restrict__ mb, const uint32_t* __restrict__ base_seq_d,
                        int layer_idx, int T, const float* __restrict__ out_src_d, int n_embd) {
    const int t = blockIdx.x;
    const int tid = threadIdx.x;
    if (t >= T) return;
    __shared__ int32_t s_ne;
    __shared__ uint32_t s_seq;
    if (tid == 0) {
        s_ne = ((const volatile PeerReq*) &mb->req[t])->ne;
        s_seq = *base_seq_d + (uint32_t) (layer_idx * T + t);
    }
    __syncthreads();
    if (s_ne <= 0) return;

    const int n4 = n_embd >> 2;
    const v4f* src = (const v4f*) (out_src_d + (size_t) t * (size_t) n_embd);
    volatile v4f* dst = (volatile v4f*) mb->ans[t].part;
    for (int i = tid; i < n4; i += blockDim.x) dst[i] = src[i];
    __threadfence_system();
    __syncthreads();
    if (tid == 0) {
        mb->ans[t].seq = s_seq;
        __threadfence_system();
    }
}

// Lead GPU wait + vectorized uncached (glc) float4 add (1024 threads => 1 coalesced 16-byte TB5 read/thread).
__global__ void __launch_bounds__(1024)
peer_wait_add_one_kernel(const unsigned int* __restrict__ seq_d, const glmf::CpuAnswer* __restrict__ r,
                         float* __restrict__ out, int n_embd) {
    __shared__ unsigned int s_need;
    const int tid = threadIdx.x;
    if (tid == 0) s_need = *seq_d;
    __syncthreads();
    if (s_need == 0u) return;
    if (tid == 0) {
        const long long t0 = clock64();
        while (r->seq != s_need) {
            if ((clock64() - t0) > (1ll << 36)) break;
        }
        __threadfence_system();
    }
    __syncthreads();
    const int n4 = n_embd >> 2;
    const volatile v4f* src = (const volatile v4f*) r->part;
    v4f* dst = (v4f*) out;
    for (int i = tid; i < n4; i += blockDim.x) {
        const v4f a = src[i];
        dst[i] = dst[i] + a;
    }
}

__global__ void __launch_bounds__(1024)
peer_wait_add_rows_kernel(glmf::CpuWaitRows w, int n_embd) {
    __shared__ unsigned int s_need;
    const int r = blockIdx.x, tid = threadIdx.x;
    if (tid == 0) s_need = *w.seq[r];
    __syncthreads();
    if (s_need == 0u) return;
    const glmf::CpuAnswer* a = (const glmf::CpuAnswer*) w.ans[r];
    if (tid == 0) {
        const long long t0 = clock64();
        while (a->seq != s_need) {
            if ((clock64() - t0) > (1ll << 36)) break;
        }
        __threadfence_system();
    }
    __syncthreads();
    const int n4 = n_embd >> 2;
    const volatile v4f* src = (const volatile v4f*) a->part;
    v4f* dst = (v4f*) w.out[r];
    for (int i = tid; i < n4; i += blockDim.x) {
        const v4f v = src[i];
        dst[i] = dst[i] + v;
    }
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
                        int layer_idx, int T, const float* out_src_d, int n_embd, cudaStream_t s) {
    peer_signal_done_kernel<<<(unsigned) T, 256, 0, s>>>(mb_hlp, base_seq_d, layer_idx, T, out_src_d, n_embd);
}

void launch_wait_add_one(const unsigned int* seq_d, const glmf::CpuAnswer* ans,
                         float* out, int n_embd, cudaStream_t s) {
    peer_wait_add_one_kernel<<<1, 1024, 0, s>>>(seq_d, ans, out, n_embd);
}

void launch_wait_add_rows(const glmf::CpuWaitRows& w, int T, int n_embd, cudaStream_t s) {
    if (T < 1 || T > glmf::kMaxMvNt) return;
    peer_wait_add_rows_kernel<<<(unsigned) T, 1024, 0, s>>>(w, n_embd);
}

} // namespace maya::kernels::glm_hip_mb

#endif // MAYA_USE_HIP
