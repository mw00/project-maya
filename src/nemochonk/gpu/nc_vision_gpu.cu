// Project Maya - nemochonk
//
// On-demand GPU vision tower for NemoChonk (Pixtral 30-layer ViT + 2D RoPE + SwiGLU + pre-proj norm + 2x2 channel-major
// patch merger + GELU-tanh adapter). Single-source CUDA / HIP / Intel SYCL using the same compat idioms as
// nc_gpu_backend.cu. Allocates transient GPU buffers only while encoding an image and releases all GPU memory before
// returning (zero persistent VRAM).
//
// PRECISION INVARIANT (DO NOT RELAX IN HIP/SYCL PORTS):
// Late ViT layers (layer 29, channel 484) carry a trained attention sink reaching ~+339,387 (5x above FP16 max 65,504),
// attenuated 315x by pre_mm_projector_norm. FP16 activations, residuals, OR FP16-quantized GEMMs (even row-max scaled!)
// lose dynamic range / subnormal precision on dark patches and fail cosine similarity. Therefore ALL residual streams,
// norms, Q/K/V, attention, FFN intermediates, and BF16-weight GEMMs run strictly in FP32 on every backend (CUDA, HIP,
// and SYCL). Do NOT convert vis_gemm_bf16_f32_tiled_kernel to FP16 WMMA / oneMKL FP16.
#include "nc_vision.h"
#include "nc_model.h"
#include "nc_quant.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

namespace nc {
namespace {

static int vis_grid_for(int n, int block) { return (n + block - 1) / block; }

__device__ __forceinline__ float vis_load_bf16(uint16_t u) {
    return __uint_as_float((uint32_t) u << 16);
}

// 32-lane xor reduction: identical on CUDA, HIP wave32, HIP wave64 (each 32-lane half stays independent), and SYCL.
__device__ __forceinline__ float vis_warp_sum(float v) {
    for (int off = 16; off > 0; off >>= 1) { v += __shfl_xor_sync(0xffffffffu, v, off); }
    return v;
}

__device__ __forceinline__ float vis_block_sum(float v, float * red) {
    const int lane = (int) threadIdx.x & 31;
    const int wid  = (int) threadIdx.x >> 5;
    const int nw   = (int) blockDim.x >> 5;
    v = vis_warp_sum(v);
    if (lane == 0) { red[wid] = v; }
    __syncthreads();
    if (wid == 0) {
        float w = (lane < nw) ? red[lane] : 0.0f;
        w = vis_warp_sum(w);
        if (lane == 0) { red[0] = w; }
    }
    __syncthreads();
    return red[0];
}

// Pack CHW [3, H, W] into [N, 3 * ps * ps] row-major patches in (C, ky, kx) order.
__global__ void vis_pack_patches_kernel(const float * __restrict__ chw, float * __restrict__ patches,
                                        int width, int height, int pw, int ps) {
    const int p        = (int) blockIdx.x;
    const int pr       = p / pw;
    const int pc       = p % pw;
    const int ps2      = ps * ps;
    const int patch_in = 3 * ps2;
    const size_t plane = (size_t) height * (size_t) width;
    float * dst        = patches + (size_t) p * (size_t) patch_in;
    for (int i = (int) threadIdx.x; i < patch_in; i += (int) blockDim.x) {
        const int c  = i / ps2;
        const int r  = i % ps2;
        const int ky = r / ps;
        const int kx = r % ps;
        const int y  = pr * ps + ky;
        const int x  = pc * ps + kx;
        dst[i] = chw[(size_t) c * plane + (size_t) y * (size_t) width + (size_t) x];
    }
}

__global__ void vis_rmsnorm_kernel(const float * __restrict__ x, const float * __restrict__ w,
                                   float * __restrict__ y, int dim, float eps) {
    __shared__ float red[8];
    const int row   = (int) blockIdx.x;
    const float * xr = x + (size_t) row * (size_t) dim;
    float *       yr = y + (size_t) row * (size_t) dim;
    float ss = 0.0f;
    for (int i = (int) threadIdx.x; i < dim; i += (int) blockDim.x) {
        const float v = xr[i];
        ss += v * v;
    }
    ss = vis_block_sum(ss, red);
    const float inv = rsqrtf(ss / (float) dim + eps);
    for (int i = (int) threadIdx.x; i < dim; i += (int) blockDim.x) {
        yr[i] = (xr[i] * inv) * w[i];
    }
}

// 2D interleaved RoPE on Q and K ([N, H, hd]) using precomputed [N, hd/2] cos/sin tables.
__global__ void vis_rope2d_kernel(float * __restrict__ q, float * __restrict__ k,
                                  const float * __restrict__ cos_tab, const float * __restrict__ sin_tab,
                                  int n_heads, int hd) {
    const int p    = (int) blockIdx.x;
    const int half = hd >> 1;
    const int D    = n_heads * hd;
    const float * cs = cos_tab + (size_t) p * (size_t) half;
    const float * sn = sin_tab + (size_t) p * (size_t) half;
    float * qp = q + (size_t) p * (size_t) D;
    float * kp = k + (size_t) p * (size_t) D;
    const int total = n_heads * half;
    for (int idx = (int) threadIdx.x; idx < total; idx += (int) blockDim.x) {
        const int hi = idx / half;
        const int j  = idx % half;
        const float c = cs[j];
        const float s = sn[j];
        const int off = hi * hd + 2 * j;
        {
            const float x0 = qp[off + 0];
            const float x1 = qp[off + 1];
            qp[off + 0] = x0 * c - x1 * s;
            qp[off + 1] = x0 * s + x1 * c;
        }
        {
            const float x0 = kp[off + 0];
            const float x1 = kp[off + 1];
            kp[off + 0] = x0 * c - x1 * s;
            kp[off + 1] = x0 * s + x1 * c;
        }
    }
}

// Tiled online-softmax FlashAttention for hd == 128 (full bidirectional attention over all N patches).
// 8 warps per block (256 threads) -> 8 queries per block; BK = 16 keys per tile; 16 KB static shared memory.
__global__ void vis_flash_attn_hd128_kernel(const float * __restrict__ Q, const float * __restrict__ K,
                                            const float * __restrict__ V, float * __restrict__ O,
                                            int N, int D, float scale) {
    __shared__ float sm_K[16 * 128];
    __shared__ float sm_V[16 * 128];

    const int tid  = (int) threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int hi   = (int) blockIdx.y;
    const int qi   = (int) blockIdx.x * 8 + warp;
    const int h_off = hi * 128;

    float q0 = 0.0f, q1 = 0.0f, q2 = 0.0f, q3 = 0.0f;
    if (qi < N) {
        const float * qr = Q + (size_t) qi * (size_t) D + h_off;
        q0 = qr[lane + 0];
        q1 = qr[lane + 32];
        q2 = qr[lane + 64];
        q3 = qr[lane + 96];
    }

    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
    float m_i = -3.402823466e+38f;
    float l_i = 0.0f;

    for (int k0 = 0; k0 < N; k0 += 16) {
        const int bk = (k0 + 16 <= N) ? 16 : (N - k0);
        // Cooperatively load bk x 128 K and V rows into shared memory (256 threads, 8 elems/thread max)
        for (int e = tid; e < bk * 128; e += 256) {
            const int j = e >> 7;
            const int d = e & 127;
            const size_t src = (size_t) (k0 + j) * (size_t) D + (size_t) (h_off + d);
            sm_K[e] = K[src];
            sm_V[e] = V[src];
        }
        __syncthreads();

        if (qi < N) {
            for (int j = 0; j < bk; ++j) {
                const float * kj = sm_K + j * 128;
                const float * vj = sm_V + j * 128;
                float dot = q0 * kj[lane + 0] + q1 * kj[lane + 32] +
                            q2 * kj[lane + 64] + q3 * kj[lane + 96];
                dot = vis_warp_sum(dot) * scale;
                const float m_new = fmaxf(m_i, dot);
                const float alpha = expf(m_i - m_new);
                const float p     = expf(dot - m_new);
                l_i = l_i * alpha + p;
                o0  = o0 * alpha + p * vj[lane + 0];
                o1  = o1 * alpha + p * vj[lane + 32];
                o2  = o2 * alpha + p * vj[lane + 64];
                o3  = o3 * alpha + p * vj[lane + 96];
                m_i = m_new;
            }
        }
        __syncthreads();
    }

    if (qi < N) {
        const float inv_l = l_i > 0.0f ? (1.0f / l_i) : 0.0f;
        float * orow = O + (size_t) qi * (size_t) D + h_off;
        orow[lane + 0]  = o0 * inv_l;
        orow[lane + 32] = o1 * inv_l;
        orow[lane + 64] = o2 * inv_l;
        orow[lane + 96] = o3 * inv_l;
    }
}

// Generic online-softmax FlashAttention fallback for arbitrary hd (1 warp per query).
__global__ void vis_flash_attn_generic_kernel(const float * __restrict__ Q, const float * __restrict__ K,
                                              const float * __restrict__ V, float * __restrict__ O,
                                              int N, int D, int hd, float scale) {
    const int tid   = (int) threadIdx.x;
    const int warp  = tid >> 5;
    const int lane  = tid & 31;
    const int hi    = (int) blockIdx.y;
    const int qi    = (int) blockIdx.x * 8 + warp;
    if (qi >= N) { return; }
    const int h_off = hi * hd;
    const float * qr = Q + (size_t) qi * (size_t) D + h_off;
    float *       orow = O + (size_t) qi * (size_t) D + h_off;

    for (int d = lane; d < hd; d += 32) { orow[d] = 0.0f; }
    float m_i = -3.402823466e+38f;
    float l_i = 0.0f;
    for (int ki = 0; ki < N; ++ki) {
        const float * kr = K + (size_t) ki * (size_t) D + h_off;
        const float * vr = V + (size_t) ki * (size_t) D + h_off;
        float dot = 0.0f;
        for (int d = lane; d < hd; d += 32) { dot += qr[d] * kr[d]; }
        dot = vis_warp_sum(dot) * scale;
        const float m_new = fmaxf(m_i, dot);
        const float alpha = expf(m_i - m_new);
        const float p     = expf(dot - m_new);
        l_i = l_i * alpha + p;
        for (int d = lane; d < hd; d += 32) { orow[d] = orow[d] * alpha + p * vr[d]; }
        m_i = m_new;
    }
    const float inv_l = l_i > 0.0f ? (1.0f / l_i) : 0.0f;
    for (int d = lane; d < hd; d += 32) { orow[d] *= inv_l; }
}

__global__ void vis_add_kernel(float * __restrict__ dst, const float * __restrict__ src, int n) {
    const int i = (int) blockIdx.x * (int) blockDim.x + (int) threadIdx.x;
    if (i < n) { dst[i] += src[i]; }
}

__global__ void vis_silu_mul_kernel(float * __restrict__ gate, const float * __restrict__ up, int n) {
    const int i = (int) blockIdx.x * (int) blockDim.x + (int) threadIdx.x;
    if (i < n) {
        const float g = gate[i];
        const float s = (g >= 0.0f) ? (g / (1.0f + expf(-g))) : (g * (expf(g) / (1.0f + expf(g))));
        gate[i] = s * up[i];
    }
}

// Channel-major spatial patch merger unfold: [ph * pw, D] -> [ny * nx, D * m * m]
__global__ void vis_patch_merge_kernel(const float * __restrict__ x, float * __restrict__ merged,
                                       int pw, int nx, int D, int m) {
    const int mi = (int) blockIdx.x;
    const int rm = mi / nx;
    const int cm = mi % nx;
    const int m2 = m * m;
    const int row_w = D * m2;
    float * dst = merged + (size_t) mi * (size_t) row_w;
    for (int i = (int) threadIdx.x; i < row_w; i += (int) blockDim.x) {
        const int d  = i / m2;
        const int r  = i % m2;
        const int dr = r / m;
        const int dc = r % m;
        const int p  = (rm * m + dr) * pw + (cm * m + dc);
        dst[i] = x[(size_t) p * (size_t) D + (size_t) d];
    }
}

__global__ void vis_gelu_bias_kernel(float * __restrict__ x, const float * __restrict__ bias,
                                     int n_rows, int dim, int use_tanh) {
    const int idx = (int) blockIdx.x * (int) blockDim.x + (int) threadIdx.x;
    const int tot = n_rows * dim;
    if (idx >= tot) { return; }
    float v = x[idx];
    if (bias != nullptr) { v += bias[idx % dim]; }
    if (use_tanh) {
        v = 0.5f * v * (1.0f + tanhf(0.7978845608f * (v + 0.044715f * v * v * v)));
    } else {
        v = 0.5f * v * (1.0f + erff(v * 0.7071067812f));
    }
    x[idx] = v;
}

__global__ void vis_add_bias_kernel(float * __restrict__ x, const float * __restrict__ bias, int n_rows, int dim) {
    const int idx = (int) blockIdx.x * (int) blockDim.x + (int) threadIdx.x;
    if (idx < n_rows * dim) { x[idx] += bias[idx % dim]; }
}

// ---- Pure-FP32 BF16-weight GEMM kernels (identical single-source across CUDA, HIP, and SYCL) --------------------
// CRITICAL: Keep strictly FP32 (never FP16) so channel-484 +339k activations never overflow or lose dynamic range.

template <int NT>
__global__ void vis_gemm_bf16_tile_kernel(const uint16_t * __restrict__ W, const float * __restrict__ x, int x_stride,
                                          float * __restrict__ y, int y_stride, int n_out, int n_in, int T) {
    const int warp = (int) threadIdx.x >> 5;
    const int lane = (int) threadIdx.x & 31;
    const int row  = (int) blockIdx.x * ((int) blockDim.x >> 5) + warp;
    if (row >= n_out) { return; }
    const uint16_t * r = W + (size_t) row * (size_t) n_in;
    float acc[NT];
    #pragma unroll
    for (int t = 0; t < NT; ++t) { acc[t] = 0.0f; }
    if ((n_in & 3) == 0 && (x_stride & 3) == 0) {
        const int n4  = n_in >> 2;
        const int xs4 = x_stride >> 2;
        const uint2 *  r4 = reinterpret_cast<const uint2 *>(r);
        const float4 * x4 = reinterpret_cast<const float4 *>(x);
        for (int i = lane; i < n4; i += 32) {
            const uint2 wu = __ldg(&r4[i]);
            const float w0 = vis_load_bf16((uint16_t) (wu.x & 0xffffu));
            const float w1 = vis_load_bf16((uint16_t) (wu.x >> 16));
            const float w2 = vis_load_bf16((uint16_t) (wu.y & 0xffffu));
            const float w3 = vis_load_bf16((uint16_t) (wu.y >> 16));
            #pragma unroll
            for (int t = 0; t < NT; ++t) {
                if (t < T) {
                    const float4 xv = __ldg(&x4[(size_t) t * (size_t) xs4 + (size_t) i]);
                    acc[t] += w0 * xv.x + w1 * xv.y + w2 * xv.z + w3 * xv.w;
                }
            }
        }
    } else {
        for (int i = lane; i < n_in; i += 32) {
            const float wv = vis_load_bf16(__ldg(&r[i]));
            for (int t = 0; t < T; ++t) { acc[t] += wv * x[(size_t) t * (size_t) x_stride + (size_t) i]; }
        }
    }
    for (int t = 0; t < T; ++t) {
        const float s = vis_warp_sum(acc[t]);
        if (lane == 0) { y[(size_t) t * (size_t) y_stride + (size_t) row] = s; }
    }
}

// 64x64x16 shared-memory tiled pure-FP32 GEMM: Y[T, n_out] = X[T, n_in] @ W[n_out, n_in]^T.
// Uses 8.1 KiB static shared memory, 100% coalesced loads/stores, zero bank conflicts, and zero FP16 arithmetic.
// Works identically on CUDA, HIP (wave32 & wave64), and Intel SYCL without backend #ifdefs.
__global__ void vis_gemm_bf16_f32_tiled_kernel(const uint16_t * __restrict__ W, const float * __restrict__ X,
                                               int x_stride, float * __restrict__ Y, int y_stride,
                                               int n_out, int n_in, int T) {
    __shared__ float sW[16][65];
    __shared__ float sX[16][65];

    const int tid  = (int) threadIdx.x;
    const int tx   = tid & 15;
    const int ty   = tid >> 4;
    const int row0 = (int) blockIdx.x * 64;
    const int col0 = (int) blockIdx.y * 64;

    float acc[4][4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            acc[i][j] = 0.0f;
        }
    }

    const int kk_ld = tid & 15;
    const int r_ld0 = tid >> 4;

    for (int k0 = 0; k0 < n_in; k0 += 16) {
        const int k = k0 + kk_ld;
        #pragma unroll
        for (int u = 0; u < 4; ++u) {
            const int m   = r_ld0 + u * 16;
            const int row = row0 + m;
            sW[kk_ld][m] = (row < n_out && k < n_in)
                               ? vis_load_bf16(__ldg(&W[(size_t) row * (size_t) n_in + (size_t) k]))
                               : 0.0f;
            const int tok = col0 + m;
            sX[kk_ld][m] = (tok < T && k < n_in)
                               ? __ldg(&X[(size_t) tok * (size_t) x_stride + (size_t) k])
                               : 0.0f;
        }
        __syncthreads();

        #pragma unroll
        for (int kk = 0; kk < 16; ++kk) {
            float wv[4];
            float xv[4];
            #pragma unroll
            for (int i = 0; i < 4; ++i) { wv[i] = sW[kk][tx + i * 16]; }
            #pragma unroll
            for (int j = 0; j < 4; ++j) { xv[j] = sX[kk][ty + j * 16]; }
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    acc[i][j] += wv[i] * xv[j];
                }
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int tok = col0 + ty + j * 16;
        if (tok < T) {
            float * yr = Y + (size_t) tok * (size_t) y_stride;
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int row = row0 + tx + i * 16;
                if (row < n_out) { yr[row] = acc[i][j]; }
            }
        }
    }
}

// ---- RAII transient GPU arena (zero VRAM kept after encode returns) ------------------------------------------

struct VisGpuArena {
    int                   dev = 0;
    cudaStream_t          stream = nullptr;
    bool                  launched = false;
    uint8_t *             shared_base = nullptr;
    size_t                shared_bytes = 0;
    size_t                shared_off = 0;
    std::vector<void *>   allocs;

    explicit VisGpuArena(int d, void * shared = nullptr, size_t sbytes = 0)
        : dev(d), shared_base(static_cast<uint8_t *>(shared)), shared_bytes(sbytes) {}

    ~VisGpuArena() noexcept {
        try { (void) cudaSetDevice(dev); } catch (...) {}
        if (stream && launched) {
            try { (void) cudaStreamSynchronize(stream); } catch (...) {}
        }
        for (void * p : allocs) {
            try { (void) cudaFree(p); } catch (...) {}
        }
        if (stream) {
            try { (void) cudaStreamDestroy(stream); } catch (...) {}
        }
        try { (void) cudaGetLastError(); } catch (...) {}
    }

    template <typename T>
    bool alloc(T *& ptr, size_t count, std::string & err) {
        ptr = nullptr;
        if (count == 0) { return true; }
        if (count > std::numeric_limits<size_t>::max() / sizeof(T)) {
            err = "cudaMalloc: allocation size overflow";
            return false;
        }
        const size_t bytes = count * sizeof(T);
        if (shared_base != nullptr) {
            const size_t aligned_off = (shared_off + 255u) & ~size_t(255u);
            if (aligned_off <= shared_bytes && bytes <= shared_bytes - aligned_off) {
                ptr = reinterpret_cast<T *>(shared_base + aligned_off);
                shared_off = aligned_off + bytes;
                return true;
            }
        }
        try {
            allocs.reserve(allocs.size() + 1u);
        } catch (...) {
            err = "VisGpuArena: host OOM reserving allocation tracker";
            return false;
        }
        void * p = nullptr;
        const cudaError_t e = cudaMalloc(&p, bytes);
        if (e != cudaSuccess) {
            (void) cudaGetLastError();
            err = std::string("cudaMalloc(") + std::to_string(bytes) + "): " + cudaGetErrorString(e);
            return false;
        }
        try {
            allocs.push_back(p);
        } catch (...) {
            try { (void) cudaFree(p); } catch (...) {}
            (void) cudaGetLastError();
            err = "VisGpuArena: host OOM recording allocation";
            return false;
        }
        ptr = static_cast<T *>(p);
        return true;
    }
};

uint16_t f32_to_bf16_rn(float v) {
    uint32_t u = 0;
    std::memcpy(&u, &v, 4);
    const uint32_t lsb = (u >> 16) & 1u;
    u += 0x7fffu + lsb;
    return (uint16_t) (u >> 16);
}

bool upload_weight_bf16(const gguf_tensor & t, uint16_t * d_buf, std::vector<uint16_t> & h_tmp,
                        cudaStream_t st, std::string & err) {
    if (t.type == T_BF16) {
        const cudaError_t e = cudaMemcpyAsync(d_buf, t.data, (size_t) t.nbytes, cudaMemcpyHostToDevice, st);
        if (e != cudaSuccess) { err = std::string("cudaMemcpyAsync(bf16): ") + cudaGetErrorString(e); return false; }
        return true;
    }
    const std::vector<float> f = tensor_f32(t);
    h_tmp.resize(f.size());
    for (size_t i = 0; i < f.size(); ++i) { h_tmp[i] = f32_to_bf16_rn(f[i]); }
    const cudaError_t e = cudaMemcpyAsync(d_buf, h_tmp.data(), h_tmp.size() * sizeof(uint16_t),
                                          cudaMemcpyHostToDevice, st);
    if (e != cudaSuccess) { err = std::string("cudaMemcpyAsync(conv->bf16): ") + cudaGetErrorString(e); return false; }
    // Wait before h_tmp might be reused on next non-BF16 tensor
    const cudaError_t se = cudaStreamSynchronize(st);
    if (se != cudaSuccess) { err = std::string("cudaStreamSynchronize(conv->bf16): ") + cudaGetErrorString(se); return false; }
    return true;
}

bool upload_vec_f32(const gguf_tensor & t, float * d_buf, cudaStream_t st, std::string & err) {
    const std::vector<float> f = tensor_f32(t);
    const cudaError_t e = cudaMemcpyAsync(d_buf, f.data(), f.size() * sizeof(float), cudaMemcpyHostToDevice, st);
    if (e != cudaSuccess) { err = std::string("cudaMemcpyAsync(vec): ") + cudaGetErrorString(e); return false; }
    const cudaError_t se = cudaStreamSynchronize(st);
    if (se != cudaSuccess) { err = std::string("cudaStreamSynchronize(vec): ") + cudaGetErrorString(se); return false; }
    return true;
}

bool run_bf16_gemm(const uint16_t * d_W, const float * d_X, int x_stride, float * d_Y, int y_stride,
                   int n_out, int n_in, int T, cudaStream_t st, std::string & err) {
    if (T > 8) {
        const dim3 grid((unsigned) vis_grid_for(n_out, 64), (unsigned) vis_grid_for(T, 64), 1u);
        vis_gemm_bf16_f32_tiled_kernel<<<grid, 256, 0, st>>>(d_W, d_X, x_stride, d_Y, y_stride, n_out, n_in, T);
        const cudaError_t e = cudaGetLastError();
        if (e != cudaSuccess) { err = std::string("vis_gemm_bf16_f32_tiled: ") + cudaGetErrorString(e); return false; }
        return true;
    }
    const int blocks = vis_grid_for(n_out, 8);
    if (T == 1)      { vis_gemm_bf16_tile_kernel<1><<<blocks, 256, 0, st>>>(d_W, d_X, x_stride, d_Y, y_stride, n_out, n_in, 1); }
    else if (T == 2) { vis_gemm_bf16_tile_kernel<2><<<blocks, 256, 0, st>>>(d_W, d_X, x_stride, d_Y, y_stride, n_out, n_in, 2); }
    else if (T == 4) { vis_gemm_bf16_tile_kernel<4><<<blocks, 256, 0, st>>>(d_W, d_X, x_stride, d_Y, y_stride, n_out, n_in, 4); }
    else             { vis_gemm_bf16_tile_kernel<8><<<blocks, 256, 0, st>>>(d_W, d_X, x_stride, d_Y, y_stride, n_out, n_in, T); }
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) { err = std::string("vis_gemm_bf16_tile: ") + cudaGetErrorString(e); return false; }
    return true;
}

}  // namespace

bool nc_vision_encode_gpu(const mmproj & mp, const float * chw, int32_t width, int32_t height, int gpu_device,
                          std::vector<float> & out_embd, std::string & err,
                          const vision_hooks * hooks, bool * cancelled) {
    if (cancelled) { *cancelled = false; }
    auto check_cancel = [&]() -> bool {
        if (hooks && hooks->cancel && hooks->cancel()) {
            if (cancelled) { *cancelled = true; }
            err = "cancelled";
            return true;
        }
        return false;
    };
    if (check_cancel()) { return false; }
    const mmproj_hparams & hp = mp.hp();
    const mmproj_tensors & w  = mp.w();
    const int ps     = (int) hp.patch_size;
    const int merge  = (int) hp.spatial_merge_size;
    const int factor = (int) hp.factor();
    if (width <= 0 || height <= 0 || width > (int32_t) hp.image_size || height > (int32_t) hp.image_size ||
        (width % factor) != 0 || (height % factor) != 0) {
        err = "invalid image dimensions";
        return false;
    }
    const int64_t ph64 = (int64_t) height / ps;
    const int64_t pw64 = (int64_t) width / ps;
    const int64_t N64  = ph64 * pw64;
    if (N64 <= 0 || N64 > (int64_t) std::numeric_limits<int>::max() ||
        N64 * (int64_t) hp.n_embd > (int64_t) std::numeric_limits<int>::max() ||
        N64 * (int64_t) hp.n_ff > (int64_t) std::numeric_limits<int>::max() ||
        N64 * (int64_t) hp.n_out > (int64_t) std::numeric_limits<int>::max()) {
        err = "image patch count exceeds GPU kernel index limit";
        return false;
    }
    const int ph       = (int) ph64;
    const int pw       = (int) pw64;
    const int N        = (int) N64;
    const int D        = (int) hp.n_embd;
    const int F        = (int) hp.n_ff;
    const int H        = (int) hp.n_head;
    const int hd       = (int) hp.d_head;
    const int n_out    = (int) hp.n_out;
    const int patch_in = 3 * ps * ps;
    const int m2       = merge * merge;
    const int ny       = ph / merge;
    const int nx       = pw / merge;
    const int N_m      = ny * nx;

    cudaError_t ce = cudaSetDevice(gpu_device);
    if (ce != cudaSuccess) {
        (void) cudaGetLastError();
        err = std::string("cudaSetDevice: ") + cudaGetErrorString(ce);
        return false;
    }

    // Reusable buffers sized for one image + streaming one block's weights (no PCIe re-uploads)
    const int ffn_chunk  = std::min(N, 512);
    const size_t ffn_w_elems = (size_t) D * (size_t) F;
    const size_t max_w_elems = std::max<size_t>({
        (size_t) D * (size_t) patch_in,
        (size_t) D * (size_t) D,
        (size_t) 3u * ffn_w_elems,
        (size_t) D * (size_t) m2 * (size_t) D,
        (size_t) n_out * (size_t) n_out,
    });
    const int half = hd / 2;

    // Alias strictly disjoint activation buffers (CHW/patches, Q/K/V, attn_out, FFN gate/up/out, adapter mid/out)
    // into 5 reusable FP32 slots (~551 MiB total for 1540x1540 instead of ~794 MiB) and borrow the text backend's
    // idle workspace slab when available so GPU vision needs minimal or zero extra free VRAM.
    const size_t slot_elems = std::max<size_t>({
        (size_t) N * (size_t) D,
        (size_t) N * (size_t) patch_in,
        (size_t) 3u * (size_t) height * (size_t) width,
        (size_t) ffn_chunk * (size_t) F,
        (size_t) N_m * (size_t) n_out,
    });
    auto align256 = [](size_t b) -> size_t { return (b + 255u) & ~size_t(255u); };

    void * shared_ptr   = nullptr;
    size_t shared_bytes = 0u;
    (void) vision_get_shared_scratch(gpu_device, shared_ptr, shared_bytes);

    // Declare BEFORE VisGpuArena so C++ reverse destruction guarantees ~VisGpuArena() syncs the vision
    // stream and frees 100% of transient vision VRAM before ~vision_vram_lease() restores MoE experts.
    vision_vram_lease vram_lease;

    // Decide GPU vs CPU up front from free VRAM (accounting for borrowed shared scratch and on-demand VRAM lend).
    {
        const size_t req_sizes[10] = {
            slot_elems * sizeof(float),
            slot_elems * sizeof(float),
            slot_elems * sizeof(float),
            slot_elems * sizeof(float),
            slot_elems * sizeof(float),
            max_w_elems * sizeof(uint16_t),
            (size_t) N * (size_t) half * sizeof(float),
            (size_t) N * (size_t) half * sizeof(float),
            (size_t) D * sizeof(float),
            (size_t) n_out * sizeof(float),
        };
        size_t sim_off = 0u;
        size_t overflow_bytes = 0u;
        for (size_t sz : req_sizes) {
            if (shared_ptr != nullptr) {
                const size_t aoff = align256(sim_off);
                if (aoff <= shared_bytes && sz <= shared_bytes - aoff) {
                    sim_off = aoff + sz;
                    continue;
                }
            }
            overflow_bytes += sz;
        }
        if (overflow_bytes > 0u) {
            const size_t headroom = (size_t) 32u << 20;
            const size_t required = overflow_bytes + headroom;
            size_t free_b = 0, total_b = 0;
            cudaError_t me = cudaMemGetInfo(&free_b, &total_b);
            if (me == cudaSuccess && total_b > 0 && free_b < required) {
                const size_t deficit = required - free_b;
                if (vram_lease.acquire(gpu_device, deficit)) {
                    me = cudaMemGetInfo(&free_b, &total_b);
                }
            }
            if (me == cudaSuccess && total_b > 0 && free_b < required) {
                (void) cudaGetLastError();
                err = "insufficient free VRAM (" + std::to_string(free_b >> 20) + " MiB free, need " +
                      std::to_string((required + ((size_t) 1u << 20) - 1u) >> 20) + " MiB)";
                return false;
            }
            if (me != cudaSuccess) {
                (void) cudaGetLastError();
            }
        }
    }

    if (shared_ptr != nullptr) {
        // Guarantee any prior text-inference stream work touching the shared workspace slab has completed.
        ce = cudaDeviceSynchronize();
        if (ce != cudaSuccess) {
            (void) cudaGetLastError();
            err = std::string("cudaDeviceSynchronize(vision_shared): ") + cudaGetErrorString(ce);
            return false;
        }
    }

    VisGpuArena arena(gpu_device, shared_ptr, shared_bytes);
    ce = cudaStreamCreateWithFlags(&arena.stream, cudaStreamNonBlocking);
    if (ce != cudaSuccess) {
        (void) cudaGetLastError();
        err = std::string("cudaStreamCreate: ") + cudaGetErrorString(ce);
        return false;
    }
    cudaStream_t st = arena.stream;

    float *    d_x         = nullptr;
    float *    d_h         = nullptr;
    float *    d_s0        = nullptr;
    float *    d_s1        = nullptr;
    float *    d_s2        = nullptr;
    float *    d_cos       = nullptr;
    float *    d_sin       = nullptr;
    float *    d_norm_w    = nullptr;
    float *    d_bias_w    = nullptr;
    uint16_t * d_w_buf     = nullptr;

    if (!arena.alloc(d_x, slot_elems, err) ||
        !arena.alloc(d_h, slot_elems, err) ||
        !arena.alloc(d_s0, slot_elems, err) ||
        !arena.alloc(d_s1, slot_elems, err) ||
        !arena.alloc(d_s2, slot_elems, err) ||
        !arena.alloc(d_w_buf, max_w_elems, err) ||
        !arena.alloc(d_cos, (size_t) N * (size_t) half, err) ||
        !arena.alloc(d_sin, (size_t) N * (size_t) half, err) ||
        !arena.alloc(d_norm_w, (size_t) D, err) ||
        !arena.alloc(d_bias_w, (size_t) n_out, err)) {
        return false;
    }

    // Disjoint-lifetime aliases into d_s0 / d_s1 / d_s2 / d_h:
    //   Stage 0 (patch pack):  d_chw=d_s0, d_patches=d_s1 -> patch_conv -> d_h -> ln_pre -> d_x
    //   Stage 1 (attention):   d_h=rmsnorm(d_x) -> d_q=d_s0, d_k=d_s1, d_v=d_s2 -> attn_out=d_h -> wo -> d_s0 -> +d_x
    //   Stage 2 (SwiGLU FFN):  d_h=rmsnorm(d_x) -> gate=d_s1, up=d_s2 -> w2 -> d_s0 -> +d_x
    //   Stage 4 (merger):      d_x -> unfold d_s0 -> merger -> d_h
    //   Stage 5 (adapter):     d_adapter_in (d_h or d_x) -> d_mid=d_s1 -> d_out=d_s2
    float * d_chw      = d_s0;
    float * d_patches  = d_s1;
    float * d_q        = d_s0;
    float * d_k        = d_s1;
    float * d_v        = d_s2;
    float * d_ffn_gate = d_s1;
    float * d_ffn_up   = d_s2;
    float * d_mid      = d_s1;
    float * d_out      = d_s2;

    // Upload CHW image and precompute 2D RoPE cos/sin on host (double precision -> float, zero FP64 on GPU)
    arena.launched = true;
    ce = cudaMemcpyAsync(d_chw, chw, (size_t) 3u * (size_t) height * (size_t) width * sizeof(float),
                         cudaMemcpyHostToDevice, st);
    if (ce != cudaSuccess) { err = std::string("cudaMemcpyAsync(chw): ") + cudaGetErrorString(ce); return false; }

    {
        const int quarter = half / 2;
        std::vector<double> freqs((size_t) half);
        for (int j = 0; j < half; ++j) {
            freqs[(size_t) j] = 1.0 / std::pow((double) hp.rope_theta, (double) (2 * j) / (double) hd);
        }
        std::vector<float> h_cos((size_t) N * (size_t) half);
        std::vector<float> h_sin((size_t) N * (size_t) half);
        for (int pr = 0; pr < ph; ++pr) {
            for (int pc = 0; pc < pw; ++pc) {
                const int p = pr * pw + pc;
                float * cs = h_cos.data() + (size_t) p * (size_t) half;
                float * sn = h_sin.data() + (size_t) p * (size_t) half;
                for (int k = 0; k < quarter; ++k) {
                    const double ah = (double) pr * freqs[(size_t) (2 * k)];
                    cs[k] = (float) std::cos(ah);
                    sn[k] = (float) std::sin(ah);
                    const double aw = (double) pc * freqs[(size_t) (2 * k + 1)];
                    cs[quarter + k] = (float) std::cos(aw);
                    sn[quarter + k] = (float) std::sin(aw);
                }
            }
        }
        ce = cudaMemcpyAsync(d_cos, h_cos.data(), h_cos.size() * sizeof(float), cudaMemcpyHostToDevice, st);
        if (ce == cudaSuccess) {
            ce = cudaMemcpyAsync(d_sin, h_sin.data(), h_sin.size() * sizeof(float), cudaMemcpyHostToDevice, st);
        }
        if (ce != cudaSuccess) { err = std::string("cudaMemcpyAsync(rope): ") + cudaGetErrorString(ce); return false; }
        ce = cudaStreamSynchronize(st);
        if (ce != cudaSuccess) { err = std::string("cudaStreamSynchronize(rope): ") + cudaGetErrorString(ce); return false; }
    }

    std::vector<uint16_t> h_wtmp;
    auto do_gemm = [&](const gguf_tensor & W, const float * X, int x_stride, float * Y, int y_stride,
                       int n_o, int n_i, int T_rows) -> bool {
        if (!upload_weight_bf16(W, d_w_buf, h_wtmp, st, err)) { return false; }
        return run_bf16_gemm(d_w_buf, X, x_stride, Y, y_stride, n_o, n_i, T_rows, st, err);
    };

    // 1. Pack patches + patch_conv + ln_pre
    vis_pack_patches_kernel<<<N, 256, 0, st>>>(d_chw, d_patches, width, height, pw, ps);
    ce = cudaGetLastError();
    if (ce != cudaSuccess) { err = std::string("vis_pack_patches: ") + cudaGetErrorString(ce); return false; }

    if (!do_gemm(*w.patch_conv, d_patches, patch_in, d_h, D, D, patch_in, N)) { return false; }
    if (!upload_vec_f32(*w.ln_pre, d_norm_w, st, err)) { return false; }
    vis_rmsnorm_kernel<<<N, 256, 0, st>>>(d_h, d_norm_w, d_x, D, hp.eps);
    ce = cudaGetLastError();
    if (ce != cudaSuccess) { err = std::string("vis_ln_pre: ") + cudaGetErrorString(ce); return false; }

    // 2. 30 Transformer blocks (streaming weights one tensor at a time)
    const float attn_scale = 1.0f / std::sqrt((float) hd);
    for (uint32_t il = 0; il < hp.n_layer; ++il) {
        if (check_cancel()) { return false; }
        const mmproj_layer & l = w.layers[il];

        if (!upload_vec_f32(*l.attn_norm, d_norm_w, st, err)) { return false; }
        vis_rmsnorm_kernel<<<N, 256, 0, st>>>(d_x, d_norm_w, d_h, D, hp.eps);

        if (!do_gemm(*l.wq, d_h, D, d_q, D, D, D, N)) { return false; }
        if (!do_gemm(*l.wk, d_h, D, d_k, D, D, D, N)) { return false; }
        if (!do_gemm(*l.wv, d_h, D, d_v, D, D, D, N)) { return false; }

        vis_rope2d_kernel<<<N, 256, 0, st>>>(d_q, d_k, d_cos, d_sin, H, hd);
        if (hd == 128) {
            vis_flash_attn_hd128_kernel<<<dim3((unsigned) vis_grid_for(N, 8), (unsigned) H, 1u), 256, 0, st>>>(
                d_q, d_k, d_v, d_h, N, D, attn_scale);
        } else {
            vis_flash_attn_generic_kernel<<<dim3((unsigned) vis_grid_for(N, 8), (unsigned) H, 1u), 256, 0, st>>>(
                d_q, d_k, d_v, d_h, N, D, hd, attn_scale);
        }
        ce = cudaGetLastError();
        if (ce != cudaSuccess) { err = std::string("vis_attn: ") + cudaGetErrorString(ce); return false; }

        if (!do_gemm(*l.wo, d_h, D, d_s0, D, D, D, N)) { return false; }
        vis_add_kernel<<<vis_grid_for(N * D, 256), 256, 0, st>>>(d_x, d_s0, N * D);

        // Pre-FFN RMSNorm + chunked SwiGLU FFN (upload w1, w3, w2 once per layer; chunk activations to ~24 MiB)
        if (!upload_vec_f32(*l.ffn_norm, d_norm_w, st, err)) { return false; }
        vis_rmsnorm_kernel<<<N, 256, 0, st>>>(d_x, d_norm_w, d_h, D, hp.eps);

        uint16_t * d_w1 = d_w_buf;
        uint16_t * d_w3 = d_w_buf + ffn_w_elems;
        uint16_t * d_w2 = d_w_buf + 2u * ffn_w_elems;
        if (!upload_weight_bf16(*l.w1, d_w1, h_wtmp, st, err) ||
            !upload_weight_bf16(*l.w3, d_w3, h_wtmp, st, err) ||
            !upload_weight_bf16(*l.w2, d_w2, h_wtmp, st, err)) {
            return false;
        }
        for (int t0 = 0; t0 < N; t0 += ffn_chunk) {
            const int tb = std::min(ffn_chunk, N - t0);
            const float * hb = d_h + (size_t) t0 * (size_t) D;
            float *       ob = d_s0 + (size_t) t0 * (size_t) D;
            if (!run_bf16_gemm(d_w1, hb, D, d_ffn_gate, F, F, D, tb, st, err)) { return false; }
            if (!run_bf16_gemm(d_w3, hb, D, d_ffn_up, F, F, D, tb, st, err)) { return false; }
            vis_silu_mul_kernel<<<vis_grid_for(tb * F, 256), 256, 0, st>>>(d_ffn_gate, d_ffn_up, tb * F);
            if (!run_bf16_gemm(d_w2, d_ffn_gate, F, ob, D, D, F, tb, st, err)) { return false; }
        }
        vis_add_kernel<<<vis_grid_for(N * D, 256), 256, 0, st>>>(d_x, d_s0, N * D);
        ce = cudaGetLastError();
        if (ce != cudaSuccess) { err = std::string("vis_ffn: ") + cudaGetErrorString(ce); return false; }
        if (hooks && hooks->progress) {
            hooks->progress((int32_t) (il + 1u), (int32_t) hp.n_layer, "GPU");
        }
    }
    if (check_cancel()) { return false; }

    // 3. Pre-MM-projector RMSNorm
    if (w.pre_proj_norm) {
        if (!upload_vec_f32(*w.pre_proj_norm, d_norm_w, st, err)) { return false; }
        vis_rmsnorm_kernel<<<N, 256, 0, st>>>(d_x, d_norm_w, d_h, D, hp.eps);
        std::swap(d_x, d_h);
    }

    // 4. Patch merger (channel-major 2x2 unfold -> [N_m, D])
    const float * d_adapter_in = d_x;
    if (merge > 1 && w.patch_merger) {
        // Reuse d_q (N * D floats = N_m * m2 * D floats!) as merged unfold buffer, d_h as merger output
        vis_patch_merge_kernel<<<N_m, 256, 0, st>>>(d_x, d_q, pw, nx, D, merge);
        ce = cudaGetLastError();
        if (ce != cudaSuccess) { err = std::string("vis_patch_merge: ") + cudaGetErrorString(ce); return false; }
        if (!do_gemm(*w.patch_merger, d_q, D * m2, d_h, D, D, D * m2, N_m)) { return false; }
        d_adapter_in = d_h;
    }

    // 5. Vision-language adapter: w_in -> GELU -> w_out (d_mid/d_out already allocated up front)
    if (!do_gemm(*w.adapter_w_in, d_adapter_in, D, d_mid, n_out, n_out, D, N_m)) { return false; }
    const float * b_in_ptr = nullptr;
    if (w.adapter_b_in) {
        if (!upload_vec_f32(*w.adapter_b_in, d_bias_w, st, err)) { return false; }
        b_in_ptr = d_bias_w;
    }
    vis_gelu_bias_kernel<<<vis_grid_for(N_m * n_out, 256), 256, 0, st>>>(
        d_mid, b_in_ptr, N_m, n_out, hp.gelu_tanh ? 1 : 0);
    if (!do_gemm(*w.adapter_w_out, d_mid, n_out, d_out, n_out, n_out, n_out, N_m)) { return false; }
    if (w.adapter_b_out) {
        if (!upload_vec_f32(*w.adapter_b_out, d_bias_w, st, err)) { return false; }
        vis_add_bias_kernel<<<vis_grid_for(N_m * n_out, 256), 256, 0, st>>>(d_out, d_bias_w, N_m, n_out);
    }

    out_embd.resize((size_t) N_m * (size_t) n_out);
    ce = cudaMemcpyAsync(out_embd.data(), d_out, out_embd.size() * sizeof(float), cudaMemcpyDeviceToHost, st);
    if (ce != cudaSuccess) { err = std::string("cudaMemcpyAsync(out): ") + cudaGetErrorString(ce); return false; }
    ce = cudaStreamSynchronize(st);
    if (ce != cudaSuccess) { err = std::string("cudaStreamSynchronize: ") + cudaGetErrorString(ce); return false; }
    return true;
}

}  // namespace nc
