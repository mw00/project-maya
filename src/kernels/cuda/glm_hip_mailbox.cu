// src/kernels/cuda/glm_hip_mailbox.cu - HIP-only GPU-to-GPU coherent peer mailbox kernels.
// Compiled only when MAYA_ENABLE_HIP=ON.
#if defined(MAYA_USE_HIP)

#include "maya/kernels/glm_hip_mailbox.hpp"

#include <cmath>
#include <cstdlib>
#include <cuda_fp16.h>

#define GGML_COMMON_DECL_CUDA
#define GGML_COMMON_IMPL_CUDA
#include "ggml-common.h"

namespace maya::kernels::glm_hip_mb {
namespace {

__device__ __forceinline__ float mb_warp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

__device__ __forceinline__ float mb_warp_max(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}

__device__ __forceinline__ void mb_q8_1_store_warp(float v, block_q8_1* dst, int lane) {
    const float amax = mb_warp_max(fabsf(v));
    const float sum = mb_warp_sum(v);
    const float d = fminf(amax / 127.0f, 65504.0f);
    const int8_t q = amax == 0.0f ? 0 : (int8_t) fmaxf(-127.0f, fminf(127.0f, roundf(v / d)));
    dst->qs[lane] = q;
    if (lane == 0) dst->ds = make_half2(d, fmaxf(-65504.0f, fminf(65504.0f, sum)));
}

__global__ void peer_set_base_kernel(uint32_t* base_seq_d, uint32_t base_seq) {
    if (threadIdx.x == 0) *base_seq_d = base_seq;
}

// Parallel T-token zero-overhead peer router + shared-expert SwiGLU (grid = (1 + ceil(n_ff_sh/256), T), block = 256).
// 0-ULP identical to moe_route_kernel (same sigmoid, exact topk_warp tie-break, exact double-precision norm, same SwiGLU),
// with zero MoeRequest PCIe writes, zero fast_service wakeups, and one system fence pair per token.
__global__ void __launch_bounds__(256)
peer_route_multi_kernel(const PeerRouteArgs a) {
    const int t = (int) blockIdx.y;
    const int tid = (int) threadIdx.x;
    const int lane = tid & 31;
    if (t >= a.T) return;

    if (blockIdx.x > 0) {
        const int i = ((int) blockIdx.x - 1) * 256 + tid;
        if (i >= a.n_ff_sh) return;
        const float g = fminf(a.sh_gate[(size_t) t * a.n_ff_sh + i], a.sh_limit);
        const float u = fminf(fmaxf(a.sh_up[(size_t) t * a.n_ff_sh + i], -a.sh_limit), a.sh_limit);
        block_q8_1* dst = (block_q8_1*) (a.sh_hq + (size_t) t * a.sh_hq_bytes) + (i >> 5);
        mb_q8_1_store_warp((g / (1.0f + expf(-g))) * u, dst, lane);
        return;
    }

    const int E = a.n_expert;
    const int k = a.k;
    PeerReq* pr = &a.mb_lead->req[t];
    const uint8_t* xq_t = a.xq + (size_t) t * a.xq_bytes;

    // 1. Overlap coalesced 128-bit PCIe write of compact q8_1 activations into peer mailbox req[t].xq
    if ((a.xq_bytes & 15) == 0 && ((((uintptr_t) xq_t) | ((uintptr_t) pr->xq)) & 15u) == 0u) {
        const int n4 = a.xq_bytes >> 4;
        const uint4* src4 = (const uint4*) xq_t;
        uint4* dst4 = (uint4*) pr->xq;
        for (int w = tid; w < n4; w += 256) dst4[w] = src4[w];
    } else {
        const int nwords = a.xq_bytes >> 2;
        const unsigned int* src = (const unsigned int*) xq_t;
        unsigned int* dst = (unsigned int*) pr->xq;
        for (int w = tid; w < nwords; w += 256) dst[w] = src[w];
    }

    __shared__ float s_p[512];
    __shared__ float s_sel[512];
    __shared__ int s_ids[8];
    __shared__ unsigned long long s_tab[8];
    __shared__ unsigned long long s_hptr[8];
    __shared__ int s_bad;

    if (tid == 0) {
        s_bad = (a.route_err_d != nullptr && *a.route_err_d != 0) ? 1 : 0;
    }
    __syncthreads();

    // 2. Sigmoid + bias (exact moe_route_kernel math)
    const float* lg = a.logits + (size_t) t * E;
    for (int e = tid; e < E; e += 256) {
        const float lv = lg[e];
        const float p = 1.0f / (1.0f + expf(-lv));
        const float sel = a.bias != nullptr ? p + a.bias[e] : p;
        s_p[e] = p;
        s_sel[e] = sel;
        if (!isfinite(lv) || !isfinite(sel)) atomicMax(&s_bad, 1);
    }
    __syncthreads();

    // 3. Exact warp top-k (tie-break: smaller expert index wins, matching topk_warp)
    if (tid < 32) {
        float v[16];
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            const int e = lane + 32 * j;
            v[j] = e < E ? s_sel[e] : -INFINITY;
        }
        for (int r = 0; r < k; ++r) {
            float bv = -INFINITY;
            int bi = 0x7fffffff;
#pragma unroll
            for (int j = 0; j < 16; ++j) {
                const int e = lane + 32 * j;
                if (e < E && (v[j] > bv || (v[j] == bv && e < bi))) {
                    bv = v[j];
                    bi = e;
                }
            }
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) {
                const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
                const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
                if (ov > bv || (ov == bv && oi < bi)) {
                    bv = ov;
                    bi = oi;
                }
            }
#pragma unroll
            for (int j = 0; j < 16; ++j) {
                if (lane + 32 * j == bi) v[j] = -INFINITY;
            }
            if (lane == 0) {
                s_ids[r] = bi;
                if (bi < 0 || bi >= E) atomicMax(&s_bad, 1);
            }
        }
    }
    __syncthreads();

    // 4. Parallel table lookup (VRAM + Halo helper pointers)
    if (tid < k) {
        const int e = s_ids[tid];
        const size_t key = (size_t) a.layer * E + (size_t) (e >= 0 && e < E ? e : 0);
        s_tab[tid] = a.tab[key];
        s_hptr[tid] = a.helper_ptr[key];
    }
    __syncthreads();

    // 5. Weight normalization, plan emit, and peer mailbox publish
    if (tid == 0) {
        const uint32_t s_seq = *a.base_seq_d + (uint32_t) (a.layer_idx * a.T + t);
        unsigned long long* pp = a.plan_ptr + 8 * t;
        float* pw = a.plan_w + 8 * t;
        int* pid = a.plan_id + 8 * t;
        if (a.cpu_flag != nullptr) a.cpu_flag[t] = 0;
        if (s_bad != 0) {
            if (a.route_error != nullptr && *a.route_error == 0) *a.route_error = 4 * a.layer + s_bad;
            if (a.route_err_d != nullptr && *a.route_err_d == 0) *a.route_err_d = 4 * a.layer + s_bad;
            for (int i = 0; i < 8; ++i) {
                pp[i] = 0ull;
                pw[i] = 0.0f;
                pid[i] = -1;
            }
            if (a.cpu_seq[t] != nullptr) *a.cpu_seq[t] = s_seq | kSeqNoAddBit;
            pr->ne = 0;
        } else {
            double sum = 0.0;
            for (int i = 0; i < k; ++i) sum += (double) s_p[s_ids[i]];
            const float inv = (float) (!a.norm_w ? 1.0
                                       : a.norm_hf ? 1.0 / (sum + 1e-20)
                                                   : 1.0 / fmax(sum, 6.103515625e-5));
            int pne = 0;
            for (int i = 0; i < k; ++i) {
                const float w = (float) ((double) s_p[s_ids[i]] * inv * a.w_scale);
                const unsigned long long vptr = s_tab[i];
                pw[i] = w;
                pid[i] = s_ids[i];
                if (vptr != 0ull) {
                    pp[i] = vptr;
                } else {
                    pp[i] = 0ull;
                    const unsigned long long hptr = s_hptr[i];
                    if (hptr != 0ull) {
                        pr->ptr[pne] = hptr;
                        pr->w[pne] = w;
                        ++pne;
                    } else {
                        if (a.route_error != nullptr && *a.route_error == 0) *a.route_error = 4 * a.layer + 1;
                        if (a.route_err_d != nullptr && *a.route_err_d == 0) *a.route_err_d = 4 * a.layer + 1;
                    }
                }
            }
            for (int i = pne; i < 8; ++i) {
                pr->ptr[i] = 0ull;
                pr->w[i] = 0.0f;
            }
            pr->ne = pne;
            if (a.cpu_seq[t] != nullptr) *a.cpu_seq[t] = pne > 0 ? s_seq : (s_seq | kSeqNoAddBit);
        }
        __threadfence_system();
        pr->seq = s_seq;
        __threadfence_system();
    }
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
// then single warp-0 system-fence and publish ans[t].seq.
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
    if (s_ne > 0) {
        const int n4 = n_embd >> 2;
        const v4f* src = (const v4f*) (out_src_d + (size_t) t * (size_t) n_embd);
        volatile v4f* dst = (volatile v4f*) mb->ans[t].part;
        for (int i = tid; i < n4; i += blockDim.x) dst[i] = src[i];
        __syncthreads();
    }
    if (tid == 0) {
        __threadfence_system();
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
    const uint32_t need = s_need & ~kSeqNoAddBit;
    const bool do_add = (s_need & kSeqNoAddBit) == 0u;
    if (need == 0u) return;
    if (tid == 0) {
        const long long t0 = clock64();
        while (r->seq != need) {
            if ((clock64() - t0) > (1ll << 36)) break;
        }
        __threadfence_system();
    }
    __syncthreads();
    if (!do_add) return;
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
    const uint32_t need = s_need & ~kSeqNoAddBit;
    const bool do_add = (s_need & kSeqNoAddBit) == 0u;
    if (need == 0u) return;
    const glmf::CpuAnswer* a = (const glmf::CpuAnswer*) w.ans[r];
    if (tid == 0) {
        const long long t0 = clock64();
        while (a->seq != need) {
            if ((clock64() - t0) > (1ll << 36)) break;
        }
        __threadfence_system();
    }
    __syncthreads();
    if (!do_add) return;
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

bool route_enabled() {
    static const bool on = [] {
        const char* v = std::getenv("MAYA_GLM_PEER_ROUTE");
        return v == nullptr || std::atoi(v) != 0;
    }();
    return on;
}

__global__ void __launch_bounds__(256)
peer_sh_swiglu_q8_kernel(const float* __restrict__ sh_gate, const float* __restrict__ sh_up,
                         uint8_t* __restrict__ sh_hq, int n_ff_sh, int sh_hq_bytes, float sh_limit, int T) {
    const int t = (int) blockIdx.y;
    const int tid = (int) threadIdx.x;
    const int i = (int) blockIdx.x * 256 + tid;
    if (t >= T || i >= n_ff_sh) return;
    const float g = fminf(sh_gate[(size_t) t * n_ff_sh + i], sh_limit);
    const float u = fminf(fmaxf(sh_up[(size_t) t * n_ff_sh + i], -sh_limit), sh_limit);
    block_q8_1* dst = (block_q8_1*) (sh_hq + (size_t) t * sh_hq_bytes) + (i >> 5);
    mb_q8_1_store_warp((g / (1.0f + expf(-g))) * u, dst, tid & 31);
}

void launch_set_base(uint32_t* base_seq_d, uint32_t base_seq, cudaStream_t s) {
    peer_set_base_kernel<<<1, 1, 0, s>>>(base_seq_d, base_seq);
}

void launch_peer_route(const PeerRouteArgs& a, cudaStream_t s) {
    if (a.T < 1 || a.T > kMaxTok) return;
    const unsigned sh_bx = (a.sh_gate != nullptr && a.sh_up != nullptr && a.sh_hq != nullptr && a.n_ff_sh > 0)
                               ? (unsigned) ((a.n_ff_sh + 255) / 256)
                               : 0u;
    peer_route_multi_kernel<<<dim3(1u + sh_bx, (unsigned) a.T), 256, 0, s>>>(a);
}

void launch_sh_swiglu_q8(const float* sh_gate, const float* sh_up, uint8_t* sh_hq,
                         int n_ff_sh, int sh_hq_bytes, float sh_limit, int T, cudaStream_t s) {
    if (T < 1 || T > kMaxTok || n_ff_sh <= 0) return;
    const unsigned bx = (unsigned) ((n_ff_sh + 255) / 256);
    peer_sh_swiglu_q8_kernel<<<dim3(bx, (unsigned) T), 256, 0, s>>>(sh_gate, sh_up, sh_hq, n_ff_sh, sh_hq_bytes,
                                                                     sh_limit, T);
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
