// Project Maya - nemochonk
//
// gpu/nc_kernels.cu - NemoChonk's own kernels (gpu/nc_kernels.h), HIP. Plain and correct first: one work-group per
// row or head, FP32 throughout.

#include "nc_kernels.h"

#include <hip/hip_runtime.h>

#include <cmath>
#include <stdexcept>
#include <string>

namespace nc {
namespace gpu {
namespace {

#define NC_CHECK(x)                                                                                    \
    do {                                                                                               \
        const hipError_t e_ = (x);                                                                     \
        if (e_ != hipSuccess) {                                                                        \
            throw std::runtime_error(std::string("nemochonk gpu: ") + #x + ": " + hipGetErrorString(e_)); \
        }                                                                                              \
    } while (0)

#define NC_LAUNCH(kern, grid, block, ...)                                                                \
    do {                                                                                                 \
        hipLaunchKernelGGL(kern, grid, block, 0, (hipStream_t) st, __VA_ARGS__);                         \
        NC_CHECK(hipGetLastError());                                                                     \
    } while (0)

__device__ __forceinline__ float warp_sum(float v) {
    for (int o = warpSize / 2; o > 0; o >>= 1) {
        v += __shfl_xor(v, o);
    }
    return v;
}

// a block-wide sum (blockDim.x a multiple of warpSize, at most 1024); every thread gets it
__device__ float block_sum(float v) {
    __shared__ float part[32];
    __shared__ float total;
    const int lane = threadIdx.x % warpSize, w = threadIdx.x / warpSize, nw = blockDim.x / warpSize;
    v = warp_sum(v);
    if (lane == 0) {
        part[w] = v;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        float s = 0.0f;
        for (int i = 0; i < nw; ++i) {
            s += part[i];
        }
        total = s;
    }
    __syncthreads();
    const float r = total;
    __syncthreads();
    return r;
}

__device__ __forceinline__ float d_silu(float x) { return x / (1.0f + expf(-x)); }
__device__ __forceinline__ float d_sigmoid(float x) { return 1.0f / (1.0f + expf(-x)); }
__device__ __forceinline__ float d_softplus(float x) { return x > 20.0f ? x : log1pf(expf(x)); }

// ---- hyper-connections

__global__ void k_hc_read(const float * S, int hc, int E, const float * w, const float * norm, float eps, float * x) {
    const int t = blockIdx.x;
    const float * s = S + (size_t) t * hc * E;
    float * xo = x + (size_t) t * E;
    float ss = 0.0f;
    for (int e = threadIdx.x; e < E; e += blockDim.x) {
        float a = 0.0f;
        for (int k = 0; k < hc; ++k) {
            a += w[k] * s[k * E + e];
        }
        xo[e] = a;
        ss += a * a;
    }
    const float k = rsqrtf(block_sum(ss) / (float) E + eps);
    for (int e = threadIdx.x; e < E; e += blockDim.x) {
        xo[e] = xo[e] * k * norm[e];
    }
}

__global__ void k_hc_write(float * S, int T, int hc, int E, const float * mix, const float * w, const float * u) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (int64_t) T * E) {
        return;
    }
    const int t = (int) (i / E), e = (int) (i % E);
    float * s = S + (size_t) t * hc * E;
    float old[4];
    for (int k = 0; k < hc; ++k) {
        old[k] = s[k * E + e];
    }
    const float uv = u[i];
    for (int j = 0; j < hc; ++j) {
        float a = 0.0f;
        for (int k = 0; k < hc; ++k) {
            a += mix[k + hc * j] * old[k];
        }
        s[j * E + e] = a + w[j] * uv;
    }
}

__global__ void k_hc_fill(float * S, int T, int hc, int E, const float * e) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (int64_t) T * E) {
        return;
    }
    const int t = (int) (i / E), c = (int) (i % E);
    for (int k = 0; k < hc; ++k) {
        S[((size_t) t * hc + k) * E + c] = e[i];
    }
}

// ---- recurrent layers

__global__ void k_conv_silu(const float * x, int T, int C, int K, float * state, const float * w, float * out) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) {
        return;
    }
    float win[8];  // K <= 8: the last K - 1 inputs
    for (int k = 0; k < K - 1; ++k) {
        win[k] = state[(size_t) k * C + c];
    }
    float wc[8];
    for (int k = 0; k < K; ++k) {
        wc[k] = w[(size_t) c * K + k];
    }
    for (int t = 0; t < T; ++t) {
        const float xv = x[(size_t) t * C + c];
        float a = 0.0f;
        for (int k = 0; k < K - 1; ++k) {
            a += win[k] * wc[k];
        }
        a += xv * wc[K - 1];
        out[(size_t) t * C + c] = d_silu(a);
        for (int k = 0; k + 1 < K - 1; ++k) {
            win[k] = win[k + 1];
        }
        if (K > 1) {
            win[K - 2] = xv;
        }
    }
    for (int k = 0; k < K - 1; ++k) {
        state[(size_t) k * C + c] = win[k];
    }
}

// One work-group per head, D (= the key / padded value width, 128) threads: thread j keeps column j of the state
// (S[i][j] for every key index i) in registers across the T inputs.
template <int D>
__global__ void k_gdp_scan(const float * mixed, int T, int C, int h, int v, int r, const float * beta_raw,
                           const float * alpha_raw, const float * dt_b, const float * ssm_a, float decay_min,
                           float * S, float * out) {
    const int hd = blockIdx.x, j = threadIdx.x;
    __shared__ float vec[D];
    float s[D];
    float * Sh = S + (size_t) hd * D * D;
#pragma unroll
    for (int i = 0; i < D; ++i) {
        s[i] = Sh[(size_t) i * D + j];
    }
    const int nq = h * D, nk = h * D * r;
    const float scale = rsqrtf((float) D);
    for (int t = 0; t < T; ++t) {
        const float * mt = mixed + (size_t) t * C;
        float g = d_softplus(alpha_raw[(size_t) t * h + hd] + dt_b[hd]) * ssm_a[hd];
        if (decay_min < 0.0f) {
            g = fminf(0.0f, fmaxf(decay_min, g));
        }
        for (int st = 0; st < r; ++st) {
            const float kv = mt[nq + (st * h + hd) * D + j];
            const float kn = rsqrtf(block_sum(kv * kv) + 1e-6f);
            vec[j] = kv * kn;
            __syncthreads();
            const float vv = j < v ? mt[nq + nk + (st * h + hd) * v + j] : 0.0f;
            const float bt = d_sigmoid(beta_raw[(size_t) t * h * r + st * h + hd]);
            if (st == 0) {
                const float e = expf(g);
#pragma unroll
                for (int i = 0; i < D; ++i) {
                    s[i] *= e;
                }
            }
            float a = 0.0f;
#pragma unroll
            for (int i = 0; i < D; ++i) {
                a += s[i] * vec[i];
            }
            const float delta = (vv - a) * bt;
#pragma unroll
            for (int i = 0; i < D; ++i) {
                s[i] += vec[i] * delta;
            }
            __syncthreads();
        }
        const float qv = mt[hd * D + j];
        const float qn = rsqrtf(block_sum(qv * qv) + 1e-6f);
        vec[j] = qv * qn;
        __syncthreads();
        float a = 0.0f;
#pragma unroll
        for (int i = 0; i < D; ++i) {
            a += s[i] * vec[i];
        }
        if (j < v) {
            out[((size_t) t * h + hd) * v + j] = a * scale;
        }
        __syncthreads();
    }
#pragma unroll
    for (int i = 0; i < D; ++i) {
        Sh[(size_t) i * D + j] = s[i];
    }
}

__global__ void k_gate_norm(float * o, const float * gate, int h, int v, const float * norm, float eps) {
    const int row = blockIdx.x;  // t * h + head
    const int hd = row % h;
    float * p = o + (size_t) row * v;
    const float * g = gate + (size_t) row * v;
    float ss = 0.0f;
    for (int c = threadIdx.x; c < v; c += blockDim.x) {
        const float a = p[c] * d_silu(g[c]);
        p[c] = a;
        ss += a * a;
    }
    const float k = rsqrtf(block_sum(ss) / (float) v + eps);
    for (int c = threadIdx.x; c < v; c += blockDim.x) {
        p[c] = p[c] * k * norm[hd * v + c];
    }
}

__global__ void k_layer_norm(const float * x, int ldx, float * y, int n, const float * w, const float * b, float eps) {
    const int t = blockIdx.x;
    const float * xr = x + (size_t) t * ldx;
    float * yr = y + (size_t) t * n;
    float s = 0.0f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        s += xr[i];
    }
    const float m = block_sum(s) / (float) n;
    float q = 0.0f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        const float d = xr[i] - m;
        q += d * d;
    }
    const float k = rsqrtf(block_sum(q) / (float) n + eps);
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        yr[i] = (xr[i] - m) * k * w[i] + b[i];
    }
}

__global__ void k_relu2(float * u, int64_t n, float c) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        const float t = c > 0.0f ? c * tanhf(u[i] / c) : u[i];
        const float r = fmaxf(t, 0.0f);
        u[i] = r * r;
    }
}

__global__ void k_add(float * y, const float * a, int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        y[i] += a[i];
    }
}

// ---- attention

// one work-group per (block of 128 keys, input t): the G query rows of t in group memory, a thread a key
__global__ void k_attn_qk(const float * q, int G, int Dm, const float * K, int n0, float * sc, int ldsc) {
    extern __shared__ float qs[];
    const int t = blockIdx.y;
    for (int i = threadIdx.x; i < G * Dm; i += blockDim.x) {
        qs[i] = q[(size_t) t * G * Dm + i];
    }
    __syncthreads();
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= n0 + t + 1) {
        return;
    }
    const float4 * kr = (const float4 *) (K + (size_t) j * Dm);
    float acc[16];
    for (int g = 0; g < G; ++g) {
        acc[g] = 0.0f;
    }
    for (int i = 0; i < Dm / 4; ++i) {
        const float4 kv = kr[i];
        for (int g = 0; g < G; ++g) {
            const float * qq = qs + g * Dm + 4 * i;
            acc[g] += qq[0] * kv.x + qq[1] * kv.y + qq[2] * kv.z + qq[3] * kv.w;
        }
    }
    for (int g = 0; g < G; ++g) {
        sc[((size_t) t * G + g) * ldsc + j] = acc[g];
    }
}

__global__ void k_attn_softmax(float * sc, int H, int ldsc, int n0, float scale, const uint8_t * keep, int ldk) {
    const int t = blockIdx.x / H;
    float * row = sc + (size_t) blockIdx.x * ldsc;
    const int nt = n0 + t + 1;
    const uint8_t * kp = keep ? keep + (size_t) t * ldk : nullptr;
    float mx = -INFINITY;
    for (int j = threadIdx.x; j < nt; j += blockDim.x) {
        if (!kp || kp[j]) {
            mx = fmaxf(mx, row[j] * scale);
        }
    }
    __shared__ float part[32];
    __shared__ float bm;
    {
        float v = mx;
        for (int o = warpSize / 2; o > 0; o >>= 1) {
            v = fmaxf(v, __shfl_xor(v, o));
        }
        if (threadIdx.x % warpSize == 0) {
            part[threadIdx.x / warpSize] = v;
        }
        __syncthreads();
        if (threadIdx.x == 0) {
            float m = -INFINITY;
            for (int i = 0; i < (int) (blockDim.x / warpSize); ++i) {
                m = fmaxf(m, part[i]);
            }
            bm = m;
        }
        __syncthreads();
    }
    const float m = bm;
    float s = 0.0f;
    for (int j = threadIdx.x; j < nt; j += blockDim.x) {
        const float e = (!kp || kp[j]) ? expf(row[j] * scale - m) : 0.0f;
        row[j] = e;
        s += e;
    }
    const float inv = 1.0f / block_sum(s);
    for (int j = threadIdx.x; j < nt; j += blockDim.x) {
        row[j] *= inv;
    }
}

// one work-group per input t, a thread per value index d (blockDim == D), every head in registers: V read once
__global__ void k_attn_pv(const float * p, int H, int ldsc, int n0, const float * V, int D, float * out) {
    const int t = blockIdx.x, d = threadIdx.x;
    const int nt = n0 + t + 1;
    float acc[16];
    for (int h = 0; h < H; ++h) {
        acc[h] = 0.0f;
    }
    const float * pr = p + (size_t) t * H * ldsc;
    for (int j = 0; j < nt; ++j) {
        const float vv = V[(size_t) j * D + d];
        for (int h = 0; h < H; ++h) {
            acc[h] += pr[(size_t) h * ldsc + j] * vv;
        }
    }
    for (int h = 0; h < H; ++h) {
        out[((size_t) t * H + h) * D + d] = acc[h];
    }
}

__global__ void k_idx_score(const float * q, const float * w, int IH, int ID, const float * ik, int n0, float scale,
                            float * sc, int ldsc) {
    extern __shared__ float qs[];
    const int t = blockIdx.y;
    for (int i = threadIdx.x; i < IH * ID; i += blockDim.x) {
        qs[i] = q[(size_t) t * IH * ID + i];
    }
    __syncthreads();
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= n0 + t + 1) {
        return;
    }
    const float * kr = ik + (size_t) j * ID;
    float s = 0.0f;
    for (int h = 0; h < IH; ++h) {
        float a = 0.0f;
        for (int i = 0; i < ID; ++i) {
            a += qs[h * ID + i] * kr[i];
        }
        s += fmaxf(a, 0.0f) * w[t * IH + h];
    }
    sc[(size_t) t * ldsc + j] = s * scale;
}

__global__ void k_gather_rows(const float * x, const int32_t * rows, int n, float * g) {
    const int i = blockIdx.x;
    const float * src = x + (size_t) rows[i] * n;
    for (int c = threadIdx.x; c < n; c += blockDim.x) {
        g[(size_t) i * n + c] = src[c];
    }
}

__global__ void k_combine_rows(const float * o, const int32_t * pos, const float * w, int k_, int n, float * y) {
    const int t = blockIdx.x;
    for (int c = threadIdx.x; c < n; c += blockDim.x) {
        float a = 0.0f;
        for (int k = 0; k < k_; ++k) {
            a += w[t * k_ + k] * o[(size_t) pos[t * k_ + k] * n + c];
        }
        y[(size_t) t * n + c] = a;
    }
}

unsigned blocks(int64_t n, int b) { return (unsigned) ((n + b - 1) / b); }

}  // namespace

void hc_read(void * st, const float * S, int T, int hc, int E, const float * w, const float * norm, float eps,
             float * x) {
    NC_LAUNCH(k_hc_read, dim3(T), dim3(256), S, hc, E, w, norm, eps, x);
}
void hc_write(void * st, float * S, int T, int hc, int E, const float * mix, const float * w, const float * u) {
    NC_LAUNCH(k_hc_write, dim3(blocks((int64_t) T * E, 256)), dim3(256), S, T, hc, E, mix, w, u);
}
void hc_fill(void * st, float * S, int T, int hc, int E, const float * e) {
    NC_LAUNCH(k_hc_fill, dim3(blocks((int64_t) T * E, 256)), dim3(256), S, T, hc, E, e);
}
void conv_silu(void * st, const float * x, int T, int C, int K, float * state, const float * w, float * out) {
    if (K < 2 || K > 8) {
        throw std::runtime_error("nemochonk gpu: conv_silu takes kernels of 2 to 8");
    }
    NC_LAUNCH(k_conv_silu, dim3(blocks(C, 256)), dim3(256), x, T, C, K, state, w, out);
}
void gdp_scan(void * st, const float * mixed, int T, int C, int h, int d, int v, int r, const float * beta_raw,
              const float * alpha_raw, const float * dt_b, const float * ssm_a, float decay_min, float * S, float * out) {
    if (d != 128) {
        throw std::runtime_error("nemochonk gpu: gdp_scan is built for a state of 128");
    }
    NC_LAUNCH(k_gdp_scan<128>, dim3(h), dim3(128), mixed, T, C, h, v, r, beta_raw, alpha_raw, dt_b, ssm_a, decay_min,
              S, out);
}
void gate_norm(void * st, float * o, const float * gate, int T, int h, int v, const float * norm, float eps) {
    NC_LAUNCH(k_gate_norm, dim3(T * h), dim3(64), o, gate, h, v, norm, eps);
}
void layer_norm(void * st, const float * x, int ldx, float * y, int T, int n, const float * w, const float * b,
                float eps) {
    NC_LAUNCH(k_layer_norm, dim3(T), dim3(256), x, ldx, y, n, w, b, eps);
}
void relu2(void * st, float * u, int64_t n, float c) {
    NC_LAUNCH(k_relu2, dim3(blocks(n, 256)), dim3(256), u, n, c);
}
void add(void * st, float * y, const float * a, int64_t n) {
    NC_LAUNCH(k_add, dim3(blocks(n, 256)), dim3(256), y, a, n);
}
void attn_qk(void * st, const float * q, int T, int G, int Dm, const float * K, int n0, float * sc, int ldsc) {
    if (G > 16 || G * Dm > 4096 || Dm % 4 != 0) {
        throw std::runtime_error("nemochonk gpu: attn_qk takes at most 16 heads of 4096 values");
    }
    hipLaunchKernelGGL(k_attn_qk, dim3(blocks(n0 + T, 128), T), dim3(128), (size_t) G * Dm * 4, (hipStream_t) st, q, G,
                       Dm, K, n0, sc, ldsc);
    NC_CHECK(hipGetLastError());
}
void attn_softmax(void * st, float * sc, int T, int H, int ldsc, int n0, float scale, const uint8_t * keep, int ldk) {
    NC_LAUNCH(k_attn_softmax, dim3(T * H), dim3(256), sc, H, ldsc, n0, scale, keep, ldk);
}
void attn_pv(void * st, const float * p, int T, int H, int ldsc, int n0, const float * V, int D, float * out) {
    if (H > 16 || D > 1024 || D % 32 != 0) {
        throw std::runtime_error("nemochonk gpu: attn_pv takes at most 16 heads");
    }
    NC_LAUNCH(k_attn_pv, dim3(T), dim3(D), p, H, ldsc, n0, V, D, out);
}
void idx_score(void * st, const float * q, const float * w, int T, int IH, int ID, const float * ik, int n0,
               float scale, float * sc, int ldsc) {
    hipLaunchKernelGGL(k_idx_score, dim3(blocks(n0 + T, 128), T), dim3(128), (size_t) IH * ID * 4, (hipStream_t) st,
                       q, w, IH, ID, ik, n0, scale, sc, ldsc);
    NC_CHECK(hipGetLastError());
}
void gather_rows(void * st, const float * x, const int32_t * rows, int n_rows, int n, float * g) {
    if (n_rows > 0) {
        NC_LAUNCH(k_gather_rows, dim3(n_rows), dim3(256), x, rows, n, g);
    }
}
void combine_rows(void * st, const float * o, const int32_t * pos, const float * w, int T, int k_, int n, float * y) {
    NC_LAUNCH(k_combine_rows, dim3(T), dim3(256), o, pos, w, k_, n, y);
}

}  // namespace gpu
}  // namespace nc
