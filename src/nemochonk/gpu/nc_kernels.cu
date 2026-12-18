// Project Maya - nemochonk
//
// gpu/nc_kernels.cu - NemoChonk's own kernels (gpu/nc_kernels.h), HIP. Plain and correct first: one work-group per
// row or head, FP32 throughout.

#include "nc_kernels.h"

#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>

#include "q4k_decode.h"  // maya-qwen4moe's block decoders (q4d<TYPE>)
#include "q4k_gemvf.h"   // and its fast GEMV's MoE pass (q4a_moevf), for the down products

// maya-qwen4moe's launchers (gpu/q4g_gemvf.cu)
void q4g_quant_fast(hipStream_t s, const q4a_mm & a, int prec);
void q4g_moevf_down(hipStream_t s, const q4a_moevf & a, int prec);
bool q4g_moevf_supported(uint32_t type, uint64_t row_bytes);

#include <algorithm>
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

// The recurrence again, column-parallel: a column j of a head's state (S[:, j]) depends on the keys, its own value
// and the decay only, and only the columns j < v reach the output (the rest are the value's padding), so a
// work-group of one wave takes 32 of those columns of one head and computes the normalised q and k itself.
template <int D>
__global__ void __launch_bounds__(64) k_gdp_scan2(const float * mixed, int T, int C, int h, int v, int r,
                                                  const float * beta_raw, const float * alpha_raw, const float * dt_b,
                                                  const float * ssm_a, float decay_min, float * S, float * out) {
    const int hd = blockIdx.x, lane = threadIdx.x, j = blockIdx.y * blockDim.x + lane;
    __shared__ float vec[D];
    float s[D];
    float * Sh = S + (size_t) hd * D * D;
    const bool live = j < v;
#pragma unroll
    for (int i = 0; i < D; ++i) {
        s[i] = live ? Sh[(size_t) i * D + j] : 0.0f;
    }
    const int nq = h * D, nk = h * D * r;
    const float scale = rsqrtf((float) D);
    constexpr int PER = D / 32;  // key values a lane normalises
    for (int t = 0; t < T; ++t) {
        const float * mt = mixed + (size_t) t * C;
        float g = d_softplus(alpha_raw[(size_t) t * h + hd] + dt_b[hd]) * ssm_a[hd];
        if (decay_min < 0.0f) {
            g = fminf(0.0f, fmaxf(decay_min, g));
        }
        for (int st = 0; st < r; ++st) {
            const float * kp = mt + nq + (st * h + hd) * D;
            float kv[PER], ss = 0.0f;
#pragma unroll
            for (int p = 0; p < PER; ++p) {
                kv[p] = kp[lane + 32 * p];
                ss += kv[p] * kv[p];
            }
            for (int o = 16; o > 0; o >>= 1) {
                ss += __shfl_xor(ss, o, 32);
            }
            const float kn = rsqrtf(ss + 1e-6f);
            __syncthreads();
#pragma unroll
            for (int p = 0; p < PER; ++p) {
                vec[lane + 32 * p] = kv[p] * kn;
            }
            __syncthreads();
            const float vv = live ? mt[nq + nk + (st * h + hd) * v + j] : 0.0f;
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
        }
        const float * qp = mt + hd * D;
        float qv[PER], ss = 0.0f;
#pragma unroll
        for (int p = 0; p < PER; ++p) {
            qv[p] = qp[lane + 32 * p];
            ss += qv[p] * qv[p];
        }
        for (int o = 16; o > 0; o >>= 1) {
            ss += __shfl_xor(ss, o, 32);
        }
        const float qn = rsqrtf(ss + 1e-6f);
        __syncthreads();
#pragma unroll
        for (int p = 0; p < PER; ++p) {
            vec[lane + 32 * p] = qv[p] * qn;
        }
        __syncthreads();
        float a = 0.0f;
#pragma unroll
        for (int i = 0; i < D; ++i) {
            a += s[i] * vec[i];
        }
        if (live) {
            out[((size_t) t * h + hd) * v + j] = a * scale;
        }
    }
    if (live) {
#pragma unroll
        for (int i = 0; i < D; ++i) {
            Sh[(size_t) i * D + j] = s[i];
        }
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
__global__ void k_attn_qk(const float * q, int G, int Dm, const int8_t * K, const float * ks, int n0, float * sc,
                          int ldsc, const int32_t * dpos) {
    if (dpos) {
        n0 = *dpos;
    }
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
    const char4 * kr = (const char4 *) (K + (size_t) j * Dm);
    float acc[16];
    for (int g = 0; g < G; ++g) {
        acc[g] = 0.0f;
    }
    for (int i = 0; i < Dm / 4; ++i) {
        const char4 kq = kr[i];
        const float k0 = (float) kq.x, k1 = (float) kq.y, k2 = (float) kq.z, k3 = (float) kq.w;
        for (int g = 0; g < G; ++g) {
            const float * qq = qs + g * Dm + 4 * i;
            acc[g] += qq[0] * k0 + qq[1] * k1 + qq[2] * k2 + qq[3] * k3;
        }
    }
    const float sj = ks[j];
    for (int g = 0; g < G; ++g) {
        sc[((size_t) t * G + g) * ldsc + j] = acc[g] * sj;
    }
}

__global__ void k_attn_softmax(float * sc, int H, int ldsc, int n0, float scale, const uint8_t * keep, int ldk,
                               const int32_t * dpos) {
    if (dpos) {
        n0 = *dpos;
    }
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

// one work-group per (input t, key split): a thread per value index d (blockDim == D), every head in registers, V
// read once a split; the splits' sums go to part[t][split][H][D] (out itself when there is one split)
__global__ void k_attn_pv(const float * p, int H, int ldsc, int n0, const int8_t * V, const float * vs, int D,
                          int kspl, float * out, const int32_t * dpos) {
    if (dpos) {
        n0 = *dpos;
    }
    const int t = blockIdx.x, d = threadIdx.x, sp = blockIdx.y, nsp = gridDim.y;
    const int nt = n0 + t + 1;
    const int j0 = sp * kspl, j1 = min(nt, j0 + kspl);
    float acc[16];
    for (int h = 0; h < H; ++h) {
        acc[h] = 0.0f;
    }
    const float * pr = p + (size_t) t * H * ldsc;
    for (int j = j0; j < j1; ++j) {
        const float vv = (float) V[(size_t) j * D + d] * vs[j];
        for (int h = 0; h < H; ++h) {
            acc[h] += pr[(size_t) h * ldsc + j] * vv;
        }
    }
    float * o = out + ((size_t) t * nsp + sp) * H * D;
    for (int h = 0; h < H; ++h) {
        o[(size_t) h * D + d] = acc[h];
    }
}

// out[t][i] = sum over the splits of part[t][split][i]
__global__ void k_split_sum(const float * part, int nsp, int n, float * out) {
    const int t = blockIdx.y;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float a = 0.0f;
        for (int s2 = 0; s2 < nsp; ++s2) {
            a += part[((size_t) t * nsp + s2) * n + i];
        }
        out[(size_t) t * n + i] = a;
    }
}

__global__ void k_idx_score(const float * q, const float * w, int IH, int ID, const int8_t * ik, const float * iks,
                            int n0, float scale, float * sc, int ldsc, const int32_t * dpos) {
    if (dpos) {
        n0 = *dpos;
    }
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
    const int8_t * kr = ik + (size_t) j * ID;
    const float sj = iks[j];
    float s = 0.0f;
    for (int h = 0; h < IH; ++h) {
        float a = 0.0f;
        for (int i = 0; i < ID; ++i) {
            a += qs[h * ID + i] * (float) kr[i];
        }
        s += fmaxf(a * sj, 0.0f) * w[t * IH + h];
    }
    sc[(size_t) t * ldsc + j] = s * scale;
}

__global__ void k_quant_rows(const float * x, int n, int8_t * q, float * s, int n0, const int32_t * dpos) {
    const int t = blockIdx.x;
    const int row = (dpos ? *dpos : n0) + t;
    q += (size_t) row * n - (size_t) t * n;  // row t of the call lands at cache row n0 + t
    s += row - t;
    const float * xr = x + (size_t) t * n;
    float m = 0.0f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        m = fmaxf(m, fabsf(xr[i]));
    }
    __shared__ float part[32];
    __shared__ float bm;
    for (int o = warpSize / 2; o > 0; o >>= 1) {
        m = fmaxf(m, __shfl_xor(m, o));
    }
    if (threadIdx.x % warpSize == 0) {
        part[threadIdx.x / warpSize] = m;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        float v = 0.0f;
        for (int i = 0; i < (int) (blockDim.x / warpSize); ++i) {
            v = fmaxf(v, part[i]);
        }
        bm = v;
        s[t] = v / 127.0f;
    }
    __syncthreads();
    const float inv = bm > 0.0f ? 127.0f / bm : 0.0f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        q[(size_t) t * n + i] = (int8_t) __float2int_rn(xr[i] * inv);
    }
}

// The indexer's top-k as a mask: for input t (keys j < nt = n0 + t + 1), keep[t][j] = 1 for the K best scores
// (every key when nt <= K; ties at the K-th score go to the lower keys), 0 elsewhere up to ld. One work-group of
// 1024 threads a row: a radix select over the scores' ordered bits (4 passes of 8 bits), then a pass that writes the
// mask with a prefix count of the ties.
__device__ __forceinline__ uint32_t f2key(float f) {
    const uint32_t u = __float_as_uint(f);
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}
__global__ void __launch_bounds__(1024) k_topk_mask(const float * sc, int ldsc, int n0, int K, uint8_t * keep, int ldk,
                                                    const int32_t * dpos) {
    if (dpos) {
        n0 = *dpos;
    }
    const int t = blockIdx.x, nt = n0 + t + 1;
    const float * row = sc + (size_t) t * ldsc;
    uint8_t * kp = keep + (size_t) t * ldk;
    if (nt <= K) {
        for (int j = threadIdx.x; j < ldk; j += blockDim.x) {
            kp[j] = j < nt ? 1 : 0;
        }
        return;
    }
    __shared__ uint32_t hist[256];
    __shared__ uint32_t prefix, mask_hi, want;
    __shared__ uint32_t wsums[32];
    if (threadIdx.x == 0) {
        prefix = 0;
        mask_hi = 0;
        want = (uint32_t) K;  // the rank (from the top) still to find inside the current prefix
    }
    for (int pass = 0; pass < 4; ++pass) {
        const int shift = 24 - 8 * pass;
        for (int i = threadIdx.x; i < 256; i += blockDim.x) {
            hist[i] = 0;
        }
        __syncthreads();
        const uint32_t pf = prefix, mh = mask_hi;
        for (int j = threadIdx.x; j < nt; j += blockDim.x) {
            const uint32_t k = f2key(row[j]);
            if ((k & mh) == pf) {
                atomicAdd(&hist[(k >> shift) & 255], 1u);
            }
        }
        __syncthreads();
        if (threadIdx.x == 0) {
            uint32_t acc = 0, w = want;
            int b = 255;
            for (; b > 0; --b) {
                if (acc + hist[b] >= w) {
                    break;
                }
                acc += hist[b];
            }
            want = w - acc;
            prefix = pf | ((uint32_t) b << shift);
            mask_hi = mh | (255u << shift);
        }
        __syncthreads();
    }
    // prefix is the K-th best key; `want` of the keys equal to it are kept, the lowest first
    const uint32_t thr = prefix, need = want;
    uint32_t base = 0;
    const int lane = threadIdx.x % warpSize, wv = threadIdx.x / warpSize, nw = blockDim.x / warpSize;
    for (int j0 = 0; j0 < ldk; j0 += blockDim.x) {
        const int j = j0 + threadIdx.x;
        uint32_t k = 0;
        bool eq = false, gt = false;
        if (j < nt) {
            k = f2key(row[j]);
            gt = k > thr;
            eq = k == thr;
        }
        // the ties' exclusive prefix count inside this chunk
        uint32_t c = eq ? 1u : 0u;
        uint32_t incl = c;
        for (int o = 1; o < warpSize; o <<= 1) {
            const uint32_t v = __shfl_up(incl, o);
            if (lane >= o) {
                incl += v;
            }
        }
        if (lane == warpSize - 1) {
            wsums[wv] = incl;
        }
        __syncthreads();
        uint32_t before = 0;
        for (int w2 = 0; w2 < wv; ++w2) {
            before += wsums[w2];
        }
        uint32_t chunk = 0;
        for (int w2 = 0; w2 < nw; ++w2) {
            chunk += wsums[w2];
        }
        const uint32_t rank = base + before + incl - c;
        if (j < ldk) {
            kp[j] = (gt || (eq && rank < need)) ? 1 : 0;
        }
        base += chunk;
        __syncthreads();
    }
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

// ---- the routed experts at decode

__global__ void k_route_topk(const float * logits, int NE, int NU, const float * bias, int bias_on_logits, int norm,
                             float scale, int32_t * sel, float * wts) {
    const int t = blockIdx.x;
    __shared__ float sv[1024], pv[1024];
    __shared__ float rv[32];
    __shared__ int   ri[32];
    __shared__ int   pick[64];
    const float * lg = logits + (size_t) t * NE;
    for (int e = threadIdx.x; e < NE; e += blockDim.x) {
        const float p = d_sigmoid(lg[e]);
        pv[e] = p;
        sv[e] = (bias_on_logits ? lg[e] : p) + bias[e];
    }
    __syncthreads();
    for (int k = 0; k < NU; ++k) {
        float bv = -INFINITY;
        int   bi = 0x7fffffff;
        for (int e = threadIdx.x; e < NE; e += blockDim.x) {
            const float v = sv[e];
            if (v > bv || (v == bv && e < bi)) {
                bv = v;
                bi = e;
            }
        }
        for (int o = warpSize / 2; o > 0; o >>= 1) {
            const float ov = __shfl_xor(bv, o);
            const int   oi = __shfl_xor(bi, o);
            if (ov > bv || (ov == bv && oi < bi)) {
                bv = ov;
                bi = oi;
            }
        }
        if (threadIdx.x % warpSize == 0) {
            rv[threadIdx.x / warpSize] = bv;
            ri[threadIdx.x / warpSize] = bi;
        }
        __syncthreads();
        if (threadIdx.x == 0) {
            float v = rv[0];
            int   i = ri[0];
            for (int w = 1; w < (int) (blockDim.x / warpSize); ++w) {
                if (rv[w] > v || (rv[w] == v && ri[w] < i)) {
                    v = rv[w];
                    i = ri[w];
                }
            }
            pick[k] = i;
            sv[i]   = -INFINITY;
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        float wsum = 0.0f;  // in selection order, as the reference
        for (int k = 0; k < NU; ++k) {
            wsum += pv[pick[k]];
        }
        wsum = fmaxf(wsum, 6.103515625e-5f);
        // ascending expert order (the order the reference sums the experts in)
        for (int a = 1; a < NU; ++a) {
            const int v = pick[a];
            int       b = a - 1;
            while (b >= 0 && pick[b] > v) {
                pick[b + 1] = pick[b];
                --b;
            }
            pick[b + 1] = v;
        }
        for (int k = 0; k < NU; ++k) {
            const int e = pick[k];
            float     w = pv[e];
            if (norm) {
                w = w / wsum;
            }
            sel[t * NU + k] = e;
            wts[t * NU + k] = w * scale;
        }
    }
}

// one wave a row: its lanes take 16-value segments of the row in turn, x staged in group memory
template <uint32_t TYPE>
__device__ __forceinline__ float row_dot(const uint8_t * row, const float * xs, int n_in) {
    using D = q4d<TYPE>;
    constexpr int SEGS = D::QK / 16;
    const int lane = threadIdx.x % warpSize;
    float acc = 0.0f;
    for (int sg = lane; sg < n_in / 16; sg += warpSize) {
        const int blk = sg / SEGS, i0 = (sg % SEGS) * 16;
        float v[16];
        D::template run<16>(row + (size_t) blk * D::BYTES, i0, v);
        const float * xx = xs + sg * 16;
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            acc += v[j] * xx[j];
        }
    }
    return warp_sum(acc);
}

// a work-group's rows copied into group memory with wide loads (rows read over the bus become few large reads)
__device__ __forceinline__ void stage_rows(uint8_t * dst, const uint8_t * src, size_t n) {
    if ((((uintptr_t) src) & 3) == 0 && (n & 3) == 0) {
        const uint32_t * s4 = (const uint32_t *) src;
        uint32_t * d4 = (uint32_t *) dst;
        for (size_t i = threadIdx.x; i < n / 4; i += blockDim.x) {
            d4[i] = s4[i];
        }
    } else {
        for (size_t i = threadIdx.x; i < n / 2; i += blockDim.x) {
            ((uint16_t *) dst)[i] = ((const uint16_t *) src)[i];
        }
    }
}

template <uint32_t TYPE>
__global__ void k_moe_up(const uint8_t * const * tab, uint64_t rb, int n_in, int n_out, const float * x, int ldx,
                         const int32_t * sel, int NU, float c, float * u) {
    extern __shared__ float xs[];
    const int slot = blockIdx.y, t = slot / NU;
    const int nr = blockDim.x / warpSize, r0 = blockIdx.x * nr;
    const int rows = min(nr, n_out - r0);
    uint8_t * wb = (uint8_t *) (xs + n_in);
    stage_rows(wb, tab[sel[slot]] + (size_t) r0 * rb, (size_t) rows * rb);
    for (int i = threadIdx.x; i < n_in; i += blockDim.x) {
        xs[i] = x[(size_t) t * ldx + i];
    }
    __syncthreads();
    const int wr = threadIdx.x / warpSize, r = r0 + wr;
    if (wr >= rows) {
        return;
    }
    const float a = row_dot<TYPE>(wb + (size_t) wr * rb, xs, n_in);
    if (threadIdx.x % warpSize == 0) {
        const float th = c > 0.0f ? c * tanhf(a / c) : a;
        const float rl = fmaxf(th, 0.0f);
        u[(size_t) slot * n_out + r] = rl * rl;
    }
}

template <uint32_t TYPE>
__global__ void k_moe_down(const uint8_t * const * tab, uint64_t rb, int n_in, int n_out, const float * u,
                           const int32_t * sel, const float * wts, int NU, float * y) {
    extern __shared__ float xs[];
    const int t = blockIdx.y;
    const int nr = blockDim.x / warpSize, r0 = blockIdx.x * nr;
    const int rows = min(nr, n_out - r0);
    const int wr = threadIdx.x / warpSize, r = r0 + wr;
    uint8_t * wb = (uint8_t *) (xs + n_in);
    float total = 0.0f;
    for (int k = 0; k < NU; ++k) {
        __syncthreads();
        stage_rows(wb, tab[sel[t * NU + k]] + (size_t) r0 * rb, (size_t) rows * rb);
        for (int i = threadIdx.x; i < n_in; i += blockDim.x) {
            xs[i] = u[(size_t) (t * NU + k) * n_in + i];
        }
        __syncthreads();
        if (wr < rows) {
            const float a = row_dot<TYPE>(wb + (size_t) wr * rb, xs, n_in);
            total += wts[t * NU + k] * a;
        }
    }
    if (r < n_out && threadIdx.x % warpSize == 0) {
        y[(size_t) t * n_out + r] = total;
    }
}

// RPW rows a wave, their (row, segment) pairs dealt over the lanes so that short rows keep every lane busy
template <uint32_t TYPE, int RPW>
__device__ __forceinline__ void rows_dot(const uint8_t * wb, uint64_t rb, const float * xs, int n_in, float (&o)[RPW]) {
    using D = q4d<TYPE>;
    constexpr int SEGS = D::QK / 16;
    const int S = n_in / 16, lane = threadIdx.x % warpSize;
    float acc[RPW];
#pragma unroll
    for (int q = 0; q < RPW; ++q) {
        acc[q] = 0.0f;
    }
    for (int it = lane; it < RPW * S; it += warpSize) {
        const int r = it / S, sg = it - r * S;
        const int blk = sg / SEGS, i0 = (sg % SEGS) * 16;
        float v[16];
        D::template run<16>(wb + (size_t) r * rb + (size_t) blk * D::BYTES, i0, v);
        const float * xx = xs + sg * 16;
        float d = 0.0f;
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            d += v[j] * xx[j];
        }
#pragma unroll
        for (int q = 0; q < RPW; ++q) {
            acc[q] += q == r ? d : 0.0f;
        }
    }
#pragma unroll
    for (int q = 0; q < RPW; ++q) {
        o[q] = warp_sum(acc[q]);
    }
}

// the up products at decode: a work-group of 8 waves takes 8 * RPW consecutive rows of one slot's expert
template <uint32_t TYPE, int RPW>
__global__ void k_moe_up2(const uint8_t * const * tab, uint64_t rb, int n_in, int n_out, const float * x, int ldx,
                          const int32_t * sel, int NU, float c, float * u) {
    extern __shared__ float xs[];
    const int slot = blockIdx.y, t = slot / NU;
    const int nw = blockDim.x / warpSize, r0 = blockIdx.x * nw * RPW;
    const int rows = min(nw * RPW, n_out - r0);
    uint8_t * wb = (uint8_t *) (xs + n_in);
    stage_rows(wb, tab[sel[slot]] + (size_t) r0 * rb, (size_t) rows * rb);
    for (int i = threadIdx.x; i < n_in; i += blockDim.x) {
        xs[i] = x[(size_t) t * ldx + i];
    }
    __syncthreads();
    const int w = threadIdx.x / warpSize;
    if (w * RPW >= rows) {
        return;
    }
    float o[RPW];
    rows_dot<TYPE, RPW>(wb + (size_t) w * RPW * rb, rb, xs, n_in, o);
    if (threadIdx.x % warpSize == 0) {
#pragma unroll
        for (int q = 0; q < RPW; ++q) {
            const int r = r0 + w * RPW + q;
            if (r < n_out) {
                const float th = c > 0.0f ? c * tanhf(o[q] / c) : o[q];
                const float rl = fmaxf(th, 0.0f);
                u[(size_t) slot * n_out + r] = rl * rl;
            }
        }
    }
}

// ---- the decode experts' fast bodies: Q3_K up and Q4_K down, read straight from memory with 16-byte loads

__device__ __forceinline__ float h2f(uint16_t h) {
    __half_raw r;
    r.x = h;
    return __half2float(__half(r));
}
__device__ __forceinline__ float wsum(float v) { return warp_sum(v); }

// Q4_K block: d dmin (f16) scales[12] qs[128]: 144 bytes, 16-aligned when rows are
__device__ __forceinline__ void q4k_16(const uint8_t * b, int i0, float (&v)[16]) {
    const int jb = i0 >> 5;
    const uint8_t * sc = b + 4;
    int s, mn;
    if (jb < 4) {
        s = sc[jb] & 63;
        mn = sc[jb + 4] & 63;
    } else {
        s = (sc[jb + 4] & 0xF) | ((sc[jb - 4] >> 6) << 4);
        mn = (sc[jb + 4] >> 4) | ((sc[jb] >> 6) << 4);
    }
    const float d = h2f(*(const uint16_t *) b) * (float) s;
    const float mm = h2f(*(const uint16_t *) (b + 2)) * (float) mn;
    const uint4 q = *(const uint4 *) (b + 16 + 32 * (jb >> 1) + (i0 & 16));
    const int sh = (jb & 1) << 2;
    const uint32_t qw[4] = {q.x, q.y, q.z, q.w};
#pragma unroll
    for (int w = 0; w < 4; ++w) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            v[4 * w + j] = d * (float) ((qw[w] >> (8 * j + sh)) & 15) - mm;
        }
    }
}

typedef uint4 __attribute__((aligned(2))) u4a2;
__device__ __forceinline__ void q3k_16g(const uint8_t * b, int i0, float (&v)[16]) {
    const int h = i0 >> 7, k = (i0 >> 5) & 3, l0 = i0 & 31;
    const uint4 q = *(const u4a2 *) (b + 32 + 32 * h + l0);
    const uint4 m = *(const u4a2 *) (b + l0);
    const uint8_t * s = b + 96;
    const int si = i0 >> 4;
    const int lo = si < 8 ? (s[si] & 15) : (s[si - 8] >> 4);
    const int up = (s[8 + (si & 3)] >> (2 * (si >> 2))) & 3;
    const float dl = h2f(*(const uint16_t *) (b + 108)) * (float) ((lo | (up << 4)) - 32);
    const uint32_t qw[4] = {q.x, q.y, q.z, q.w}, mw[4] = {m.x, m.y, m.z, m.w};
    const int hb = 4 * h + k;
#pragma unroll
    for (int w = 0; w < 4; ++w) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int q2 = (qw[w] >> (8 * j + 2 * k)) & 3;
            const int hi = (mw[w] >> (8 * j + hb)) & 1;
            v[4 * w + j] = dl * (float) (q2 - (hi ? 0 : 4));
        }
    }
}

// as k_up_q3k2, the (row, segment) pairs dealt evenly over the lanes
template <int ROWS>
__global__ void __launch_bounds__(512) k_up_q3k3(const uint8_t * const * tab, int n_in, int n_out, const float * x,
                                                 int ldx, const int32_t * sel, int NU, float c, float * u) {
    const int t = blockIdx.y, k = threadIdx.x / warpSize, lane = threadIdx.x % warpSize;
    const int slot = t * NU + k;
    const int r0 = blockIdx.x * ROWS;
    const uint64_t rb = (uint64_t) (n_in / 256) * 110;
    const int S = n_in / 16;
    const uint8_t * base = tab[sel[slot]] + (uint64_t) r0 * rb;
    const float * xx = x + (size_t) t * ldx;
    float acc[ROWS];
#pragma unroll
    for (int q = 0; q < ROWS; ++q) acc[q] = 0.0f;
    for (int it = lane; it < ROWS * S; it += warpSize) {
        const int r = it / S, sg = it - r * S;
        const float4 * x4 = (const float4 *) (xx + sg * 16);
        const float4 a0 = x4[0], a1 = x4[1], a2 = x4[2], a3 = x4[3];
        float v[16];
        q3k_16g(base + (uint64_t) r * rb + (sg / 16) * 110, (sg % 16) * 16, v);
        const float d = v[0] * a0.x + v[1] * a0.y + v[2] * a0.z + v[3] * a0.w + v[4] * a1.x + v[5] * a1.y +
                        v[6] * a1.z + v[7] * a1.w + v[8] * a2.x + v[9] * a2.y + v[10] * a2.z + v[11] * a2.w +
                        v[12] * a3.x + v[13] * a3.y + v[14] * a3.z + v[15] * a3.w;
#pragma unroll
        for (int q = 0; q < ROWS; ++q) acc[q] += q == r ? d : 0.0f;
    }
#pragma unroll
    for (int q = 0; q < ROWS; ++q) {
        const float o = wsum(acc[q]);
        if (lane == 0 && r0 + q < n_out) {
            const float th = c > 0.0f ? c * tanhf(o / c) : o;
            const float rl = fmaxf(th, 0.0f);
            u[(size_t) slot * n_out + r0 + q] = rl * rl;
        }
    }
}

// down, Q4_K: a work-group of NU waves takes ROWS rows; wave k the slot k; the slots summed in order at the end
template <int ROWS>
__global__ void __launch_bounds__(512) k_down_q4k2(const uint8_t * const * tab, int n_in, int n_out, const float * u,
                                                   const int32_t * sel, const float * wts, int NU, float * y) {
    __shared__ float part[16][ROWS];
    const int t = blockIdx.y, k = threadIdx.x / warpSize, lane = threadIdx.x % warpSize;
    const int r0 = blockIdx.x * ROWS;
    const uint64_t rb = (uint64_t) (n_in / 256) * 144;
    const int S = n_in / 16;
    const uint8_t * base = tab[sel[t * NU + k]];
    const float * uu = u + (size_t) (t * NU + k) * n_in;
    float acc[ROWS];
#pragma unroll
    for (int q = 0; q < ROWS; ++q) acc[q] = 0.0f;
    for (int sg = lane; sg < S; sg += warpSize) {
        const float4 * x4 = (const float4 *) (uu + sg * 16);
        const float4 a0 = x4[0], a1 = x4[1], a2 = x4[2], a3 = x4[3];
#pragma unroll
        for (int q = 0; q < ROWS; ++q) {
            if (r0 + q < n_out) {
                float v[16];
                q4k_16(base + (uint64_t) (r0 + q) * rb + (sg / 16) * 144, (sg % 16) * 16, v);
                acc[q] += v[0] * a0.x + v[1] * a0.y + v[2] * a0.z + v[3] * a0.w + v[4] * a1.x + v[5] * a1.y +
                          v[6] * a1.z + v[7] * a1.w + v[8] * a2.x + v[9] * a2.y + v[10] * a2.z + v[11] * a2.w +
                          v[12] * a3.x + v[13] * a3.y + v[14] * a3.z + v[15] * a3.w;
            }
        }
    }
#pragma unroll
    for (int q = 0; q < ROWS; ++q) {
        const float o = wsum(acc[q]);
        if (lane == 0) part[k][q] = wts[t * NU + k] * o;
    }
    __syncthreads();
    if (threadIdx.x < ROWS && r0 + (int) threadIdx.x < n_out) {
        float s = 0.0f;
        for (int j = 0; j < NU; ++j) s += part[j][threadIdx.x];
        y[(size_t) t * n_out + r0 + threadIdx.x] = s;
    }
}

// 64 values of a Q3_K block (h = 0/1, the 16 positions l0 .. l0 + 15, every k): dot with x (the block's 256 values)
__device__ __forceinline__ float q3k_item(const uint8_t * b, int item, const float * xb) {
    const int h = item >> 1, l0 = (item & 1) * 16;
    const uint4 q = *(const u4a2 *) (b + 32 + 32 * h + l0);
    const uint4 m = *(const u4a2 *) (b + l0);
    const uint8_t * s = b + 96;
    const float d = h2f(*(const uint16_t *) (b + 108));
    const uint32_t qw[4] = {q.x, q.y, q.z, q.w}, mw[4] = {m.x, m.y, m.z, m.w};
    float tot = 0.0f;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const int si = 8 * h + 2 * k + (l0 >> 4);
        const int lo = si < 8 ? (s[si] & 15) : (s[si - 8] >> 4);
        const int up = (s[8 + (si & 3)] >> (2 * (si >> 2))) & 3;
        const float dl = d * (float) ((lo | (up << 4)) - 32);
        const float4 * x4 = (const float4 *) (xb + 128 * h + 32 * k + l0);
        float a = 0.0f;
#pragma unroll
        for (int w = 0; w < 4; ++w) {
            const float4 xv = x4[w];
            const float xs[4] = {xv.x, xv.y, xv.z, xv.w};
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int q2 = (qw[w] >> (8 * j + 2 * k)) & 3;
                const int hi = (mw[w] >> (8 * j + 4 * h + k)) & 1;
                a += (float) (q2 - (hi ? 0 : 4)) * xs[j];
            }
        }
        tot += dl * a;
    }
    return tot;
}

// y = W x, Q3_K rows, x staged in group memory; 8 waves, ROWS rows a wave, (row, item) pairs dealt over the lanes
template <int ROWS>
__global__ void __launch_bounds__(256) k_gemv_q3k(const uint8_t * w, uint64_t rb, int n_in, int n_out, const float * x,
                                                  float * y) {
    extern __shared__ float xs[];
    for (int i = threadIdx.x; i < n_in; i += blockDim.x) xs[i] = x[i];
    __syncthreads();
    const int lane = threadIdx.x % warpSize, wv = threadIdx.x / warpSize;
    const int r0 = (blockIdx.x * (blockDim.x / warpSize) + wv) * ROWS;
    if (r0 >= n_out) return;
    const int NI = (n_in / 256) * 4;  // items a row
    float acc[ROWS];
#pragma unroll
    for (int q = 0; q < ROWS; ++q) acc[q] = 0.0f;
    for (int it = lane; it < ROWS * NI; it += warpSize) {
        const int r = it / NI, ii = it - r * NI;
        if (r0 + r >= n_out) break;
        const int blk = ii >> 2;
        const float d = q3k_item(w + (uint64_t) (r0 + r) * rb + (uint64_t) blk * 110, ii & 3, xs + 256 * blk);
#pragma unroll
        for (int q = 0; q < ROWS; ++q) acc[q] += q == r ? d : 0.0f;
    }
#pragma unroll
    for (int q = 0; q < ROWS; ++q) {
        const float o = wsum(acc[q]);
        if (lane == 0 && r0 + q < n_out) y[r0 + q] = o;
    }
}

// ---- the int8 dot products at one input: x quantized to int8 in blocks of 32 (as llama.cpp's q8_1, its CPU path's
// q8_K) by each work-group into group memory, four weights a v_dot4_i32_iu8
__device__ __forceinline__ int dot4(int x, int w, int c) { return __builtin_amdgcn_sudot4(true, x, false, w, c, false); }

// Q3_K, 64 values: (h, l0) - qs bytes 32h + l0 .. +15, hmask bytes l0 .. +15, the 4 k's
__device__ __forceinline__ float q3k_item_i8(const uint8_t * b, int item, const int8_t * xq, const float * xd, const int * xs) {
    const int h = item >> 1, l0 = (item & 1) * 16;
    const uint4 q = *(const u4a2 *) (b + 32 + 32 * h + l0);
    const uint4 m = *(const u4a2 *) (b + l0);
    const uint8_t * s = b + 96;
    const uint32_t qw[4] = {q.x, q.y, q.z, q.w}, mw[4] = {m.x, m.y, m.z, m.w};
    float tot = 0.0f;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const int si = 8 * h + 2 * k + (l0 >> 4);
        const int lo = si < 8 ? (s[si] & 15) : (s[si - 8] >> 4);
        const int up = (s[8 + (si & 3)] >> (2 * (si >> 2))) & 3;
        const int v0 = 128 * h + 32 * k + l0;
        const int4 xv = *(const int4 *) (xq + v0);
        const int xw[4] = {xv.x, xv.y, xv.z, xv.w};
        int acc = 0;
#pragma unroll
        for (int w = 0; w < 4; ++w) {
            const int wq = (int) (((qw[w] >> (2 * k)) & 0x03030303u) | (((mw[w] >> (4 * h + k)) & 0x01010101u) << 2));
            acc = dot4(xw[w], wq, acc);
        }
        acc -= 4 * xs[v0 >> 4];
        tot += (float) ((lo | (up << 4)) - 32) * xd[v0 >> 5] * (float) acc;
    }
    return h2f(*(const uint16_t *) (b + 108)) * tot;
}

__device__ __forceinline__ void q4k_sm(const uint8_t * s, int j, int & sc, int & m) {
    if (j < 4) { sc = s[j] & 63; m = s[j + 4] & 63; }
    else { sc = (s[j + 4] & 15) | ((s[j - 4] >> 6) << 4); m = (s[j + 4] >> 4) | ((s[j] >> 6) << 4); }
}
// Q4_K, 32 values: chunk j (64 values), l0 - qs bytes 32j + l0 .. +15: their low nibbles (values 64j + l0 ..) and high
// (64j + 32 + l0 ..)
__device__ __forceinline__ float q4k_item_i8(const uint8_t * b, int item, const int8_t * xq, const float * xd, const int * xs) {
    const int j = item >> 1, l0 = (item & 1) * 16;
    const uint4 q = *(const uint4 *) (b + 16 + 32 * j + l0);
    const uint32_t qw[4] = {q.x, q.y, q.z, q.w};
    const int vl = 64 * j + l0, vh = vl + 32;
    const int4 xa = *(const int4 *) (xq + vl), xb = *(const int4 *) (xq + vh);
    const int xl[4] = {xa.x, xa.y, xa.z, xa.w}, xh[4] = {xb.x, xb.y, xb.z, xb.w};
    int al = 0, ah = 0;
#pragma unroll
    for (int w = 0; w < 4; ++w) {
        al = dot4(xl[w], (int) (qw[w] & 0x0f0f0f0fu), al);
        ah = dot4(xh[w], (int) ((qw[w] >> 4) & 0x0f0f0f0fu), ah);
    }
    // the 12 scale bytes as 3 words (b + 4 is 4-aligned): q4k_sm's bytes
    const uint32_t * s32 = (const uint32_t *) (b + 4);
    const uint32_t w0 = s32[0], w1 = s32[1], w2 = s32[2];
    auto sb = [&](int i) -> int { return (int) (((i < 4 ? w0 : i < 8 ? w1 : w2) >> (8 * (i & 3))) & 255u); };
    int scl, ml, sch, mh;
    {
        const int a0 = 2 * j, a1 = 2 * j + 1;
        if (a0 < 4) { scl = sb(a0) & 63; ml = sb(a0 + 4) & 63; }
        else { scl = (sb(a0 + 4) & 15) | ((sb(a0 - 4) >> 6) << 4); ml = (sb(a0 + 4) >> 4) | ((sb(a0) >> 6) << 4); }
        if (a1 < 4) { sch = sb(a1) & 63; mh = sb(a1 + 4) & 63; }
        else { sch = (sb(a1 + 4) & 15) | ((sb(a1 - 4) >> 6) << 4); mh = (sb(a1 + 4) >> 4) | ((sb(a1) >> 6) << 4); }
    }
    const float dl = xd[vl >> 5], dh = xd[vh >> 5];
    const float d = h2f(*(const uint16_t *) b), dm = h2f(*(const uint16_t *) (b + 2));
    return d * (scl * dl * (float) al + sch * dh * (float) ah) - dm * (ml * dl * (float) xs[vl >> 4] + mh * dh * (float) xs[vh >> 4]);
}


// x as int8 in blocks of 32: xq [n], xd the scale a 32 [n / 32], xs the int8 sum a 16 [n / 16]; a wave a block
__global__ void k_quant_x8(const float * x, int n, int8_t * xq, float * xd, int * xs) {
    const int b = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32, l = threadIdx.x % 32;
    if (b * 32 >= n) {
        return;
    }
    const float v = x[b * 32 + l];
    float a = fabsf(v);
    for (int o = 16; o > 0; o >>= 1) {
        a = fmaxf(a, __shfl_xor(a, o, 32));
    }
    const float d = a / 127.0f;
    const int q = d > 0.0f ? (int) rintf(v / d) : 0;
    xq[b * 32 + l] = (int8_t) q;
    int sm = q;
    for (int o = 8; o > 0; o >>= 1) {
        sm += __shfl_xor(sm, o, 32);
    }
    if (l == 0) {
        xd[b] = d;
    }
    if (l % 16 == 0) {
        xs[b * 2 + l / 16] = sm;
    }
}

// y = W x for Q3_K / Q4_K rows from the int8 x (k_quant_x8): 8 waves take ROWS rows each, their (row, item) pairs
// dealt over the lanes; x is read from memory (the cache holds it: group memory would put a wave's 16-byte reads on
// the same banks)
template <bool Q3, int ROWS>
__global__ void __launch_bounds__(256) k_gemv_i8(const uint8_t * w, uint64_t rb, int n_in, int n_out, const int8_t * xq,
                                                 const float * xd, const int * xs, float * y) {
    const int lane = threadIdx.x % warpSize, wv = threadIdx.x / warpSize;
    const int r0 = (blockIdx.x * (blockDim.x / warpSize) + wv) * ROWS;
    if (r0 >= n_out) {
        return;
    }
    const int NI = (n_in / 256) * (Q3 ? 4 : 8);
    float acc[ROWS];
#pragma unroll
    for (int q = 0; q < ROWS; ++q) {
        acc[q] = 0.0f;
    }
    for (int it = lane; it < ROWS * NI; it += warpSize) {
        const int r = it / NI, ii = it - r * NI;
        if (r0 + r >= n_out) {
            break;
        }
        const int blk = Q3 ? ii >> 2 : ii >> 3;
        const uint8_t * bp = w + (uint64_t) (r0 + r) * rb + (uint64_t) blk * (Q3 ? 110 : 144);
        const float d = Q3 ? q3k_item_i8(bp, ii & 3, xq + 256 * blk, xd + 8 * blk, xs + 16 * blk)
                           : q4k_item_i8(bp, ii & 7, xq + 256 * blk, xd + 8 * blk, xs + 16 * blk);
#pragma unroll
        for (int q = 0; q < ROWS; ++q) {
            acc[q] += q == r ? d : 0.0f;
        }
    }
#pragma unroll
    for (int q = 0; q < ROWS; ++q) {
        const float o = wsum(acc[q]);
        if (lane == 0 && r0 + q < n_out) {
            y[r0 + q] = o;
        }
    }
}

// y[j] = W x[j] for NX inputs at once (a verify step's few): the weight block read once from memory, its items
// dotted with each input's int8 codes (the repeats hit the cache)
template <bool Q3, int ROWS, int NX>
__global__ void __launch_bounds__(256) k_gemv_i8n(const uint8_t * w, uint64_t rb, int n_in, int n_out,
                                                  const int8_t * xq, const float * xd, const int * xs, float * y,
                                                  int ldy) {
    const int lane = threadIdx.x % warpSize, wv = threadIdx.x / warpSize;
    const int r0 = (blockIdx.x * (blockDim.x / warpSize) + wv) * ROWS;
    if (r0 >= n_out) {
        return;
    }
    const int NI = (n_in / 256) * (Q3 ? 4 : 8);
    float acc[NX][ROWS];
#pragma unroll
    for (int j = 0; j < NX; ++j) {
#pragma unroll
        for (int q = 0; q < ROWS; ++q) {
            acc[j][q] = 0.0f;
        }
    }
    for (int it = lane; it < ROWS * NI; it += warpSize) {
        const int r = it / NI, ii = it - r * NI;
        if (r0 + r >= n_out) {
            break;
        }
        const int blk = Q3 ? ii >> 2 : ii >> 3;
        const uint8_t * bp = w + (uint64_t) (r0 + r) * rb + (uint64_t) blk * (Q3 ? 110 : 144);
#pragma unroll
        for (int j = 0; j < NX; ++j) {
            const int8_t * xj = xq + (size_t) j * n_in + 256 * blk;
            const float * dj = xd + (size_t) j * (n_in / 32) + 8 * blk;
            const int * sj = xs + (size_t) j * (n_in / 16) + 16 * blk;
            const float d = Q3 ? q3k_item_i8(bp, ii & 3, xj, dj, sj) : q4k_item_i8(bp, ii & 7, xj, dj, sj);
#pragma unroll
            for (int q = 0; q < ROWS; ++q) {
                acc[j][q] += q == r ? d : 0.0f;
            }
        }
    }
#pragma unroll
    for (int j = 0; j < NX; ++j) {
#pragma unroll
        for (int q = 0; q < ROWS; ++q) {
            const float o = wsum(acc[j][q]);
            if (lane == 0 && r0 + q < n_out) {
                y[(size_t) j * ldy + r0 + q] = o;
            }
        }
    }
}

// a dense product at one input (decode): y[r] = W[r] . x for Q3_K / Q4_K rows, 8 waves a work-group, ROWS rows a
// wave with the (row, segment) pairs dealt over the lanes
template <bool Q3, int ROWS>
__global__ void __launch_bounds__(256) k_gemv1(const uint8_t * w, uint64_t rb, int n_in, int n_out, const float * x,
                                               float * y) {
    const int lane = threadIdx.x % warpSize, wv = threadIdx.x / warpSize;
    const int r0 = (blockIdx.x * (blockDim.x / warpSize) + wv) * ROWS;
    if (r0 >= n_out) {
        return;
    }
    const int S = n_in / 16;
    const uint8_t * base = w + (uint64_t) r0 * rb;
    float acc[ROWS];
#pragma unroll
    for (int q = 0; q < ROWS; ++q) {
        acc[q] = 0.0f;
    }
    for (int it = lane; it < ROWS * S; it += warpSize) {
        const int r = it / S, sg = it - r * S;
        if (r0 + r >= n_out) {
            break;
        }
        const float4 * x4 = (const float4 *) (x + sg * 16);
        const float4 a0 = x4[0], a1 = x4[1], a2 = x4[2], a3 = x4[3];
        float v[16];
        if (Q3) {
            q3k_16g(base + (uint64_t) r * rb + (sg / 16) * 110, (sg % 16) * 16, v);
        } else {
            q4k_16(base + (uint64_t) r * rb + (sg / 16) * 144, (sg % 16) * 16, v);
        }
        const float d = v[0] * a0.x + v[1] * a0.y + v[2] * a0.z + v[3] * a0.w + v[4] * a1.x + v[5] * a1.y +
                        v[6] * a1.z + v[7] * a1.w + v[8] * a2.x + v[9] * a2.y + v[10] * a2.z + v[11] * a2.w +
                        v[12] * a3.x + v[13] * a3.y + v[14] * a3.z + v[15] * a3.w;
#pragma unroll
        for (int q = 0; q < ROWS; ++q) {
            acc[q] += q == r ? d : 0.0f;
        }
    }
#pragma unroll
    for (int q = 0; q < ROWS; ++q) {
        const float o = wsum(acc[q]);
        if (lane == 0 && r0 + q < n_out) {
            y[r0 + q] = o;
        }
    }
}

__global__ void k_table_set(const uint8_t ** tab, const int32_t * idx, const uint8_t * const * val, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        tab[idx[i]] = val[i];
    }
}

#define NC_MOE_TYPES(X) X(Q2_K) X(Q3_K) X(Q4_K) X(Q5_K) X(Q6_K) X(Q8_0) X(IQ4_XS) X(Q4_0) X(MXFP4)

unsigned blocks(int64_t n, int b) { return (unsigned) ((n + b - 1) / b); }

}  // namespace

void hc_read(void * st, const float * S, int T, int hc, int E, const float * w, const float * norm, float eps,
             float * x) {
    NC_LAUNCH(k_hc_read, dim3(T), dim3(256), S, hc, E, w, norm, eps, x);
}
void hc_write(void * st, float * S, int T, int hc, int E, const float * mix, const float * w, const float * u) {
    NC_LAUNCH(k_hc_write, dim3(blocks((int64_t) T * E, 256)), dim3(256), S, T, hc, E, mix, w, u);
}
__global__ void k_concat_rows(const float * a, const float * b, int E, float * out) {
    const int t = blockIdx.y, i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < 2 * E) {
        out[(size_t) t * 2 * E + i] = i < E ? a[(size_t) t * E + i] : b[(size_t) t * E + i - E];
    }
}
void concat_rows(void * st, const float * a, const float * b, int T, int E, float * out) {
    NC_LAUNCH(k_concat_rows, dim3(blocks(2 * E, 256), T), dim3(256), a, b, E, out);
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

// The recurrence with the rows of a column split too: G lanes share a column (D/G rows each) and sum their parts by
// shuffles, so a head's columns take G times the lanes and each lane's chain of products is G times shorter. The
// keys and queries are normalised in registers (each lane loads its own rows), no LDS.
template <int D, int G>
__global__ void __launch_bounds__(32) k_gdp_scan3(const float * mixed, int T, int C, int h, int v, int r,
                                                  const float * beta_raw, const float * alpha_raw, const float * dt_b,
                                                  const float * ssm_a, float decay_min, float * S, float * out,
                                                  float * hist) {
    constexpr int RP = D / G, CW = 32 / G;
    const int hd = blockIdx.x, lane = threadIdx.x, c = lane / G, rg = lane % G;
    const int j = blockIdx.y * CW + c;
    const bool live = j < v;
    float s[RP];
    float * Sh = S + (size_t) hd * D * D;
#pragma unroll
    for (int p = 0; p < RP; ++p) {
        s[p] = live ? Sh[(size_t) (rg * RP + p) * D + j] : 0.0f;
    }
    auto gsum = [](float x) {
#pragma unroll
        for (int o = G / 2; o > 0; o >>= 1) {
            x += __shfl_xor(x, o, 32);
        }
        return x;
    };
    const int nq = h * D, nk = h * D * r;
    const float scale = rsqrtf((float) D);
    const float dtb = dt_b[hd], sa = ssm_a[hd];
    for (int t = 0; t < T; ++t) {
        const float * mt = mixed + (size_t) t * C;
        float g = d_softplus(alpha_raw[(size_t) t * h + hd] + dtb) * sa;
        if (decay_min < 0.0f) {
            g = fminf(0.0f, fmaxf(decay_min, g));
        }
        for (int st = 0; st < r; ++st) {
            const float * kp = mt + nq + (st * h + hd) * D + rg * RP;
            float kv[RP], ss = 0.0f;
#pragma unroll
            for (int p = 0; p < RP; ++p) {
                kv[p] = kp[p];
                ss += kv[p] * kv[p];
            }
            const float kn = rsqrtf(gsum(ss) + 1e-6f);
            const float vv = live ? mt[nq + nk + (st * h + hd) * v + j] : 0.0f;
            const float bt = d_sigmoid(beta_raw[(size_t) t * h * r + st * h + hd]);
            if (st == 0) {
                const float e = expf(g);
#pragma unroll
                for (int p = 0; p < RP; ++p) {
                    s[p] *= e;
                }
            }
            float a = 0.0f;
#pragma unroll
            for (int p = 0; p < RP; ++p) {
                kv[p] *= kn;
                a += s[p] * kv[p];
            }
            const float delta = (vv - gsum(a)) * bt;
#pragma unroll
            for (int p = 0; p < RP; ++p) {
                s[p] += kv[p] * delta;
            }
        }
        const float * qp = mt + hd * D + rg * RP;
        float qv[RP], ss = 0.0f, a = 0.0f;
#pragma unroll
        for (int p = 0; p < RP; ++p) {
            qv[p] = qp[p];
            ss += qv[p] * qv[p];
            a += s[p] * qv[p];
        }
        const float qn = rsqrtf(gsum(ss) + 1e-6f);
        a = gsum(a);
        if (live && rg == 0) {
            out[((size_t) t * h + hd) * v + j] = a * qn * scale;
        }
        if (hist && live && t + 1 < T) {
            // the state after input t (a verify window's cut back to t + 1 inputs): the live columns
            float * hp = hist + ((size_t) t * h + hd) * D * v;
#pragma unroll
            for (int p = 0; p < RP; ++p) {
                hp[(size_t) (rg * RP + p) * v + j] = s[p];
            }
        }
    }
    if (live) {
#pragma unroll
        for (int p = 0; p < RP; ++p) {
            Sh[(size_t) (rg * RP + p) * D + j] = s[p];
        }
    }
}

__global__ void k_hist_restore(const float * hist, float * S, int D, int v) {
    const int hd = blockIdx.y, i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < D * v) {
        S[((size_t) hd * D + i / v) * D + i % v] = hist[(size_t) hd * D * v + i];
    }
}
void gdp_hist_restore(void * st, const float * hist, float * S, int h, int d, int v) {
    NC_LAUNCH(k_hist_restore, dim3(blocks(d * v, 256), h), dim3(256), hist, S, d, v);
}
// the conv window after `keep` of a step's inputs: the last K - 1 rows of [the window before ; x rows 0 .. keep-1]
__global__ void k_conv_rebuild(const float * old, const float * x, int keep, int C, int K, float * state) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) {
        return;
    }
    // the window [old rows 0 .. K-2, x rows 0 .. keep-1]: its last K - 1 entries are keep .. keep + K - 2
    for (int k = 0; k < K - 1; ++k) {
        const int pos = keep + k;
        state[(size_t) k * C + c] = pos < K - 1 ? old[(size_t) pos * C + c] : x[(size_t) (pos - (K - 1)) * C + c];
    }
}
void conv_rebuild(void * st, const float * old, const float * x, int keep, int C, int K, float * state) {
    NC_LAUNCH(k_conv_rebuild, dim3(blocks(C, 256)), dim3(256), old, x, keep, C, K, state);
}
// the top entry of a row, its index and the softmax's sum (one work-group): out = [index, max, sum exp(l - max)]
__global__ void k_top1(const float * l, int n, float * out) {
    __shared__ float bm[1024];
    __shared__ int bi[1024];
    float m = -INFINITY;
    int mi = 0;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        if (l[i] > m) {
            m = l[i];
            mi = i;
        }
    }
    bm[threadIdx.x] = m;
    bi[threadIdx.x] = mi;
    __syncthreads();
    for (int o = blockDim.x / 2; o > 0; o >>= 1) {
        if ((int) threadIdx.x < o) {
            const float m2 = bm[threadIdx.x + o];
            const int i2 = bi[threadIdx.x + o];
            if (m2 > bm[threadIdx.x] || (m2 == bm[threadIdx.x] && i2 < bi[threadIdx.x])) {
                bm[threadIdx.x] = m2;
                bi[threadIdx.x] = i2;
            }
        }
        __syncthreads();
    }
    const float mx = bm[0];
    const int ix = bi[0];
    __syncthreads();
    float z = 0.0f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        z += __expf(l[i] - mx);
    }
    bm[threadIdx.x] = z;
    __syncthreads();
    for (int o = blockDim.x / 2; o > 0; o >>= 1) {
        if ((int) threadIdx.x < o) {
            bm[threadIdx.x] += bm[threadIdx.x + o];
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        out[0] = (float) ix;
        out[1] = mx;
        out[2] = bm[0];
    }
}
void top1(void * st, const float * l, int n, float * out) {
    NC_LAUNCH(k_top1, dim3(1), dim3(1024), l, n, out);
}
void gdp_scan(void * st, const float * mixed, int T, int C, int h, int d, int v, int r, const float * beta_raw,
              const float * alpha_raw, const float * dt_b, const float * ssm_a, float decay_min, float * S, float * out,
              float * hist) {
    if (d != 128) {
        throw std::runtime_error("nemochonk gpu: gdp_scan is built for a state of 128");
    }
    static const int scan = std::getenv("NC_SCAN") ? std::atoi(std::getenv("NC_SCAN")) : 3;
    if (scan == 3 || scan == 4 || scan == 8) {
        if (scan == 4) {
            NC_LAUNCH((k_gdp_scan3<128, 4>), dim3(h, (v + 7) / 8), dim3(32), mixed, T, C, h, v, r, beta_raw, alpha_raw,
                      dt_b, ssm_a, decay_min, S, out, hist);
        } else if (scan == 8) {
            NC_LAUNCH((k_gdp_scan3<128, 16>), dim3(h, (v + 1) / 2), dim3(32), mixed, T, C, h, v, r, beta_raw,
                      alpha_raw, dt_b, ssm_a, decay_min, S, out, hist);
        } else {
            NC_LAUNCH((k_gdp_scan3<128, 8>), dim3(h, (v + 3) / 4), dim3(32), mixed, T, C, h, v, r, beta_raw, alpha_raw,
                      dt_b, ssm_a, decay_min, S, out, hist);
        }
        return;
    }
    if (hist) {
        throw std::runtime_error("nemochonk gpu: a verify window's states need the default scan (NC_SCAN=3, 4 or 8)");
    }
    if (scan != 1 && !std::getenv("NC_SCAN1")) {
        NC_LAUNCH(k_gdp_scan2<128>, dim3(h, (v + 31) / 32), dim3(32), mixed, T, C, h, v, r, beta_raw, alpha_raw, dt_b,
                  ssm_a, decay_min, S, out);
        return;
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

// ---- prompt attention, flash form on the matrix units (gfx11 WMMA, wave32)
// A work-group of 4 waves takes 4 inputs (a wave an input, its 16 heads the rows of one 16 x 16 tile; the heads share
// the one K/V head). The keys go by tiles of 16 through LDS as F16 (the int8 values times their scales); per tile
// S = Q K^T (16 products), the online softmax on S's rows, O += P V (16 products: V's tile transposed in LDS).
// keep (or nullptr): the indexer's choice per input and key; a tile none of the 4 inputs keeps is skipped.
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || !defined(__HIP_DEVICE_COMPILE__)
#define NC_FLASH_OK 1
#endif
typedef _Float16 nc_h16 __attribute__((ext_vector_type(16)));
typedef float nc_f8 __attribute__((ext_vector_type(8)));
constexpr int FL_D = 256, FL_H = 16, FL_W = 4, FL_KT = 16, FL_QS = FL_D + 8, FL_VS = FL_KT + 8;
__global__ void __launch_bounds__(128) k_attn_flash(const float * q, int T, const int8_t * K, const float * ks,
                                                    const int8_t * V, const float * vs, int n0, float scale,
                                                    const uint8_t * keep, int ldk, float * out) {
#ifdef NC_FLASH_OK
    __shared__ _Float16 Qs[FL_W][FL_H][FL_QS];
    __shared__ _Float16 Ks[FL_KT][FL_QS];
    __shared__ _Float16 Vt[FL_D][FL_VS];
    __shared__ _Float16 Ps[FL_W][FL_H][FL_VS];
    __shared__ int skip;
    const int tid = threadIdx.x, w = tid / 32, l = tid % 32, hi = l / 16, c16 = l % 16;
    const int t0 = blockIdx.x * FL_W, t = t0 + w;
    const bool tok = t < T;
    // Q, scaled, as F16
    for (int i = tid; i < FL_W * FL_H * FL_D; i += 128) {
        const int ww = i / (FL_H * FL_D), r = i % (FL_H * FL_D);
        const int tt = t0 + ww;
        Qs[ww][r / FL_D][r % FL_D] = (_Float16) (tt < T ? q[(size_t) tt * FL_H * FL_D + r] * scale : 0.0f);
    }
    nc_f8 o[FL_D / 16];
#pragma unroll
    for (int n = 0; n < FL_D / 16; ++n) {
        o[n] = nc_f8{0, 0, 0, 0, 0, 0, 0, 0};
    }
    float m[8], lsum[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        m[i] = -INFINITY;
        lsum[i] = 0.0f;
    }
    const int jlast = n0 + min(T, t0 + FL_W) - 1;  // the block's last key
    const int jmine = n0 + t;                       // this wave's
    for (int j0 = 0; j0 <= jlast; j0 += FL_KT) {
        __syncthreads();
        if (keep) {
            if (tid == 0) {
                skip = 1;
            }
            __syncthreads();
            if (tid < FL_W * FL_KT) {
                const int ww = tid / FL_KT, j = j0 + tid % FL_KT;
                if (t0 + ww < T && j <= n0 + t0 + ww && keep[(size_t) (t0 + ww) * ldk + j]) {
                    skip = 0;
                }
            }
            __syncthreads();
            if (skip) {
                continue;
            }
        }
        // the K and V tiles: a thread 32 values of a key
        {
            const int kk = tid / 8, d0 = (tid % 8) * 32, j = j0 + kk;
            const bool ok = j <= jlast;
            const float sk = ok ? ks[j] : 0.0f, sv = ok ? vs[j] : 0.0f;
            const int8_t * kr = K + (size_t) j * FL_D + d0;
            const int8_t * vr = V + (size_t) j * FL_D + d0;
#pragma unroll
            for (int p = 0; p < 32; p += 16) {
                int4 kq = ok ? *(const int4 *) (kr + p) : int4{0, 0, 0, 0};
                int4 vq = ok ? *(const int4 *) (vr + p) : int4{0, 0, 0, 0};
                const int8_t * kb = (const int8_t *) &kq;
                const int8_t * vb = (const int8_t *) &vq;
#pragma unroll
                for (int e = 0; e < 16; ++e) {
                    Ks[kk][d0 + p + e] = (_Float16) ((float) kb[e] * sk);
                    Vt[d0 + p + e][kk] = (_Float16) ((float) vb[e] * sv);
                }
            }
        }
        __syncthreads();
        // S = Q K^T: rows the heads, columns the tile's keys
        nc_f8 sacc = nc_f8{0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
        for (int kk = 0; kk < FL_D / 16; ++kk) {
            nc_h16 a, b;
            __builtin_memcpy(&a, &Qs[w][c16][kk * 16], 32);
            __builtin_memcpy(&b, &Ks[c16][kk * 16], 32);
            sacc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, sacc);
        }
        const int j = j0 + c16;
        bool live = tok && j <= jmine;
        if (live && keep) {
            live = keep[(size_t) t * ldk + j] != 0;
        }
        float alpha[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float sv2 = live ? sacc[i] : -INFINITY;
            float mx = sv2;
#pragma unroll
            for (int x = 1; x < 16; x <<= 1) {
                mx = fmaxf(mx, __shfl_xor(mx, x, 32));
            }
            const float mn = fmaxf(m[i], mx);
            const float pe = mn == -INFINITY ? 0.0f : __expf(sv2 - mn);
            alpha[i] = mn == -INFINITY ? 1.0f : __expf(m[i] - mn);
            float ps = pe;
#pragma unroll
            for (int x = 1; x < 16; x <<= 1) {
                ps += __shfl_xor(ps, x, 32);
            }
            lsum[i] = lsum[i] * alpha[i] + ps;
            m[i] = mn;
            Ps[w][2 * i + hi][c16] = (_Float16) pe;
        }
#pragma unroll
        for (int n = 0; n < FL_D / 16; ++n) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                o[n][i] *= alpha[i];
            }
        }
        __syncthreads();  // (Ps within the wave; the barrier also orders it)
        nc_h16 pa;
        __builtin_memcpy(&pa, &Ps[w][c16][0], 32);
#pragma unroll
        for (int n = 0; n < FL_D / 16; ++n) {
            nc_h16 b;
            __builtin_memcpy(&b, &Vt[n * 16 + c16][0], 32);
            o[n] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(pa, b, o[n]);
        }
    }
    if (tok) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float inv = lsum[i] > 0.0f ? 1.0f / lsum[i] : 0.0f;
            const int h = 2 * i + hi;
#pragma unroll
            for (int n = 0; n < FL_D / 16; ++n) {
                out[((size_t) t * FL_H + h) * FL_D + n * 16 + c16] = o[n][i] * inv;
            }
        }
    }
#endif
}

bool attn_flash(void * st, const float * q, int T, int H, int D, const int8_t * K, const float * ks, const int8_t * V,
                const float * vs, int n0, float scale, const uint8_t * keep, int ldk, float * out) {
    static const bool off = std::getenv("NC_FLASH") && std::atoi(std::getenv("NC_FLASH")) == 0;
    if (off || H != FL_H || D != FL_D) {
        return false;
    }
    NC_LAUNCH(k_attn_flash, dim3((T + FL_W - 1) / FL_W), dim3(128), q, T, K, ks, V, vs, n0, scale, keep, ldk, out);
    return true;
}
void attn_qk(void * st, const float * q, int T, int G, int Dm, const int8_t * K, const float * ks, int n0, float * sc,
             int ldsc, const int32_t * dpos, int n_cap) {
    if (G > 16 || G * Dm > 4096 || Dm % 4 != 0) {
        throw std::runtime_error("nemochonk gpu: attn_qk takes at most 16 heads of 4096 values");
    }
    const int kb = T > 8 ? 128 : 64;  // keys a work-group: fewer at decode, where the keys are all the work
    hipLaunchKernelGGL(k_attn_qk, dim3(blocks(n_cap > 0 ? n_cap : n0 + T, kb), T), dim3(kb), (size_t) G * Dm * 4, (hipStream_t) st, q, G,
                       Dm, K, ks, n0, sc, ldsc, dpos);
    NC_CHECK(hipGetLastError());
}
void attn_softmax(void * st, float * sc, int T, int H, int ldsc, int n0, float scale, const uint8_t * keep, int ldk,
                  const int32_t * dpos) {
    NC_LAUNCH(k_attn_softmax, dim3(T * H), dim3(256), sc, H, ldsc, n0, scale, keep, ldk, dpos);
}
void attn_pv(void * st, const float * p, int T, int H, int ldsc, int n0, const int8_t * V, const float * vs, int D,
             float * out, float * part, int64_t part_floats, const int32_t * dpos, int n_cap) {
    if (H > 16 || D > 1024 || D % 32 != 0) {
        throw std::runtime_error("nemochonk gpu: attn_pv takes at most 16 heads");
    }
    // the keys split so that about 192 work-groups run (2 a compute unit), splits of 64 keys at least
    const int nmax = n_cap > 0 ? n_cap : n0 + T;
    int nsp = std::max(1, std::min((192 + T - 1) / T, (nmax + 63) / 64));
    while (nsp > 1 && (int64_t) T * nsp * H * D > part_floats) {
        --nsp;
    }
    const int kspl = (nmax + nsp - 1) / nsp;
    if (nsp == 1) {
        NC_LAUNCH(k_attn_pv, dim3(T, 1), dim3(D), p, H, ldsc, n0, V, vs, D, kspl, out, dpos);
        return;
    }
    NC_LAUNCH(k_attn_pv, dim3(T, nsp), dim3(D), p, H, ldsc, n0, V, vs, D, kspl, part, dpos);
    NC_LAUNCH(k_split_sum, dim3(blocks(H * D, 256), T), dim3(256), part, nsp, H * D, out);
}
void idx_score(void * st, const float * q, const float * w, int T, int IH, int ID, const int8_t * ik,
               const float * iks, int n0, float scale, float * sc, int ldsc, const int32_t * dpos, int n_cap) {
    hipLaunchKernelGGL(k_idx_score, dim3(blocks(n_cap > 0 ? n_cap : n0 + T, 128), T), dim3(128), (size_t) IH * ID * 4, (hipStream_t) st,
                       q, w, IH, ID, ik, iks, n0, scale, sc, ldsc, dpos);
    NC_CHECK(hipGetLastError());
}
void quant_rows(void * st, const float * x, int T, int n, int8_t * q, float * s, int n0, const int32_t * dpos) {
    NC_LAUNCH(k_quant_rows, dim3(T), dim3(128), x, n, q, s, n0, dpos);
}
void topk_mask(void * st, const float * sc, int T, int ldsc, int n0, int K, uint8_t * keep, int ldk,
               const int32_t * dpos) {
    NC_LAUNCH(k_topk_mask, dim3(T), dim3(1024), sc, ldsc, n0, K, keep, ldk, dpos);
}
void gather_rows(void * st, const float * x, const int32_t * rows, int n_rows, int n, float * g) {
    if (n_rows > 0) {
        NC_LAUNCH(k_gather_rows, dim3(n_rows), dim3(256), x, rows, n, g);
    }
}
void combine_rows(void * st, const float * o, const int32_t * pos, const float * w, int T, int k_, int n, float * y) {
    NC_LAUNCH(k_combine_rows, dim3(T), dim3(256), o, pos, w, k_, n, y);
}

void route_topk(void * st, const float * logits, int T, int NE, int NU, const float * bias, bool bias_on_logits,
                bool norm, float scale, int32_t * sel, float * wts) {
    if (NE > 1024 || NU > 64) {
        throw std::runtime_error("nemochonk gpu: route_topk takes at most 1024 experts, 64 used");
    }
    NC_LAUNCH(k_route_topk, dim3(T), dim3(256), logits, NE, NU, bias, (int) bias_on_logits, (int) norm, scale, sel,
              wts);
}

bool moe_type_ok(uint32_t type) {
    switch (type) {
#define NC_T(T) case q4::T_##T:
        NC_MOE_TYPES(NC_T)
#undef NC_T
        return true;
        default:
            return false;
    }
}

void moe_up(void * st, uint32_t type, const uint8_t * const * tab, uint64_t rb, int n_in, int n_out,
            const float * x, int ldx, const int32_t * sel, int T, int NU, float c, float * u) {
    if (type == q4::T_Q3_K && NU <= 16 && n_in % 256 == 0 && n_out % 2 == 0 && !std::getenv("NC_UP1")) {
        hipLaunchKernelGGL(k_up_q3k3<2>, dim3((unsigned) (n_out / 2), (unsigned) T), dim3(32 * NU), 0,
                           (hipStream_t) st, tab, n_in, n_out, x, ldx, sel, NU, c, u);
        NC_CHECK(hipGetLastError());
        return;
    }
    (void) rb;
    if (n_in <= 2048 && !std::getenv("NC_UP1")) {
        constexpr int RPW = 4;
        const int rows = 8 * RPW;
        const dim3 grid((unsigned) ((n_out + rows - 1) / rows), (unsigned) (T * NU));
        const size_t lds = (size_t) n_in * 4 + (size_t) rows * rb + 16;
        switch (type) {
#define NC_T(TY)                                                                                                    \
    case q4::T_##TY:                                                                                                \
        hipLaunchKernelGGL((k_moe_up2<q4::T_##TY, RPW>), grid, dim3(256), lds, (hipStream_t) st, tab, rb, n_in,     \
                           n_out, x, ldx, sel, NU, c, u);                                                           \
        break;
            NC_MOE_TYPES(NC_T)
#undef NC_T
            default:
                throw std::runtime_error("nemochonk gpu: moe_up has no decoder for type " + std::to_string(type));
        }
        NC_CHECK(hipGetLastError());
        return;
    }
    const int rows = 4;  // waves (rows) a work-group
    const dim3 grid((unsigned) ((n_out + rows - 1) / rows), (unsigned) (T * NU));
    const size_t lds = (size_t) n_in * 4 + (size_t) rows * rb + 16;
    switch (type) {
#define NC_T(TY)                                                                                                     \
    case q4::T_##TY:                                                                                                 \
        hipLaunchKernelGGL(k_moe_up<q4::T_##TY>, grid, dim3(rows * 32), lds, (hipStream_t) st, tab, rb, n_in, n_out, \
                           x, ldx, sel, NU, c, u);                                                                   \
        break;
        NC_MOE_TYPES(NC_T)
#undef NC_T
        default:
            throw std::runtime_error("nemochonk gpu: moe_up has no decoder for type " + std::to_string(type));
    }
    NC_CHECK(hipGetLastError());
}

void moe_down(void * st, uint32_t type, const uint8_t * const * tab, uint64_t rb, int n_in, int n_out,
              const float * u, const int32_t * sel, const float * wts, int T, int NU, float * y) {
    if (type == q4::T_Q4_K && NU <= 16 && n_in % 256 == 0 && !std::getenv("NC_UP1")) {
        hipLaunchKernelGGL(k_down_q4k2<2>, dim3((unsigned) ((n_out + 1) / 2), (unsigned) T), dim3(32 * NU), 0,
                           (hipStream_t) st, tab, n_in, n_out, u, sel, wts, NU, y);
        NC_CHECK(hipGetLastError());
        return;
    }
    const int rows = 4;
    const dim3 grid((unsigned) ((n_out + rows - 1) / rows), (unsigned) T);
    const size_t lds = (size_t) n_in * 4 + (size_t) rows * rb + 16;
    switch (type) {
#define NC_T(TY)                                                                                                       \
    case q4::T_##TY:                                                                                                   \
        hipLaunchKernelGGL(k_moe_down<q4::T_##TY>, grid, dim3(rows * 32), lds, (hipStream_t) st, tab, rb, n_in, n_out, \
                           u, sel, wts, NU, y);                                                                        \
        break;
        NC_MOE_TYPES(NC_T)
#undef NC_T
        default:
            throw std::runtime_error("nemochonk gpu: moe_down has no decoder for type " + std::to_string(type));
    }
    NC_CHECK(hipGetLastError());
}

bool moe_down_fast_ok(uint32_t type, uint64_t rb) { return q4g_moevf_supported(type, rb); }
int64_t moe_codes_floats(int n_in, int P) { return q4_xq_row_floats(n_in, P); }

void moe_down_fast(void * st, uint32_t type, const uint8_t * const * tab, uint64_t rb, int n_in, int n_out,
                   const float * u, const int32_t * sel, const float * wts, int T, int NU, float * y, float * codes,
                   int P) {
    q4_wdesc w;
    w.type = type;
    w.n_in = n_in;
    w.n_out = n_out;
    w.row_bytes = rb;
    w.experts = tab;
    const int64_t ldq = q4_xq_row_floats(n_in, P);
    q4a_mm q{};
    q.w = w;
    q.x = u;
    q.ldx = n_in;
    q.y = codes;
    q.ldy = (int32_t) ldq;
    q.T = T * NU;
    q4g_quant_fast((hipStream_t) st, q, P);
    q4a_moevf g{};
    g.mm.w = w;
    g.mm.T = T;
    g.sel = sel;
    g.lsel = NU;
    g.k0 = NU;
    g.k_il = NU;
    g.src = codes;
    g.ldq = (int32_t) ldq;
    g.wts = wts;
    g.lwt = NU;
    g.y = y;
    g.ldy = n_out;
    q4g_moevf_down((hipStream_t) st, g, P);
}

std::string pci_id(int device) {
    char b[32] = "-";
    if (hipDeviceGetPCIBusId(b, sizeof b, device) != hipSuccess) {
        (void) hipGetLastError();
        return "-";
    }
    return b;
}

// A decode step's missed experts staged in VRAM: lt = the layer's table, then each pair's expert whose up rows are
// in [hlo, hhi) (the registered host pages: read over the bus) copied into stage slot j (the pair's index; a repeat
// of an earlier pair's expert is left to that one) with wide coalesced reads, and lt pointed at the copy
__global__ void k_ltab_copy(const uint8_t * const * tab, const uint8_t ** lt, int n) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
        lt[i] = tab[i];
    }
}
__global__ void __launch_bounds__(256) k_stage_miss(const uint8_t * const * tab, const uint8_t ** lt,
                                                    const int32_t * sel, int NE, const uint8_t * hlo,
                                                    const uint8_t * hhi, uint8_t * stage, uint64_t sb,
                                                    uint64_t up_off, uint64_t ub, uint64_t db, int max_stage) {
    const int j = blockIdx.y;
    if (j >= max_stage) {
        return;
    }
    const int e = sel[j];
    const uint8_t * up = tab[e];
    if (up < hlo || up >= hhi) {
        return;  // in VRAM
    }
    for (int i = 0; i < j; ++i) {
        if (sel[i] == e) {
            return;
        }
    }
    uint8_t * dst = stage + (uint64_t) j * sb;
    const uint8_t * dn = tab[NE + e];
    // up: bytes [0, ub) to dst, down: [0, db) to dst + up_off; 16-byte words dealt over the grid's x blocks
    const uint64_t nu = ub / 16, nd = db / 16, n = nu + nd;
    const uint64_t stride = (uint64_t) gridDim.x * blockDim.x;
    for (uint64_t w = blockIdx.x * (uint64_t) blockDim.x + threadIdx.x; w < n; w += stride) {
        if (w < nu) {
            ((uint4 *) dst)[w] = ((const uint4 *) up)[w];
        } else {
            ((uint4 *) (dst + up_off))[w - nu] = ((const uint4 *) dn)[w - nu];
        }
    }
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        lt[e] = dst;
        lt[NE + e] = dst + up_off;
    }
}
void stage_misses(void * st, const uint8_t * const * tab, const uint8_t ** lt, const int32_t * sel, int P, int NE,
                  const uint8_t * hlo, const uint8_t * hhi, uint8_t * stage, uint64_t sb, uint64_t up_off, uint64_t ub,
                  uint64_t db, int max_stage) {
    NC_LAUNCH(k_ltab_copy, dim3((2 * NE + 255) / 256), dim3(256), tab, lt, 2 * NE);
    static const int ch = std::getenv("NC_STAGE_CH") ? std::atoi(std::getenv("NC_STAGE_CH")) : 48;
    NC_LAUNCH(k_stage_miss, dim3(ch, P), dim3(256), tab, lt, sel, NE, hlo, hhi, stage, sb, up_off, ub, db, max_stage);
}

bool gemvn(void * st, uint32_t type, const uint8_t * w, uint64_t rb, int n_in, int n_out, const float * x, int ldx,
           int T, float * y, int ldy, void * scratch) {
    static const bool on = !std::getenv("NC_GEMVN") || std::atoi(std::getenv("NC_GEMVN")) != 0;
    if (!on || T < 2 || T > 8 || (type != q4::T_Q3_K && type != q4::T_Q4_K) || n_in % 256 != 0 || n_in > k_x8_max ||
        (type == q4::T_Q4_K && ((((uintptr_t) w) | rb) & 15) != 0)) {
        return false;
    }
    int8_t * xq = (int8_t *) scratch;
    float * xd = (float *) (xq + 8 * k_x8_max);
    int * xs = (int *) (xd + 8 * (k_x8_max / 32));
    if (ldx == n_in) {
        NC_LAUNCH(k_quant_x8, dim3((T * n_in / 32 + 7) / 8), dim3(256), x, T * n_in, xq, xd, xs);
    } else {
        for (int j = 0; j < T; ++j) {
            NC_LAUNCH(k_quant_x8, dim3((n_in / 32 + 7) / 8), dim3(256), x + (size_t) j * ldx, n_in,
                      xq + (size_t) j * n_in, xd + (size_t) j * (n_in / 32), xs + (size_t) j * (n_in / 16));
        }
    }
    const int R = T <= 4 ? 2 : 1;
    const unsigned g = (unsigned) ((n_out + 8 * R - 1) / (8 * R));
#define NC_IN(Q, RR, N) hipLaunchKernelGGL((k_gemv_i8n<Q, RR, N>), dim3(g), dim3(256), 0, (hipStream_t) st, w, rb, n_in, n_out, xq, xd, xs, y, ldy)
#define NC_INQ(Q) switch (T) { \
        case 2: if (R == 2) NC_IN(Q, 2, 2); else NC_IN(Q, 1, 2); break; \
        case 3: if (R == 2) NC_IN(Q, 2, 3); else NC_IN(Q, 1, 3); break; \
        case 4: if (R == 2) NC_IN(Q, 2, 4); else NC_IN(Q, 1, 4); break; \
        case 5: NC_IN(Q, 1, 5); break; case 6: NC_IN(Q, 1, 6); break; case 7: NC_IN(Q, 1, 7); break; \
        default: NC_IN(Q, 1, 8); break; }
    if (type == q4::T_Q3_K) {
        NC_INQ(true)
    } else {
        NC_INQ(false)
    }
#undef NC_INQ
#undef NC_IN
    NC_CHECK(hipGetLastError());
    return true;
}
bool gemv1(void * st, uint32_t type, const uint8_t * w, uint64_t rb, int n_in, int n_out, const float * x, float * y,
           void * scratch, bool x_ready) {
    if ((type != q4::T_Q3_K && type != q4::T_Q4_K) || n_in % 256 != 0 || (((uintptr_t) x) & 15) != 0) {
        return false;
    }
    if (type == q4::T_Q4_K && ((((uintptr_t) w) | rb) & 15) != 0) {
        return false;
    }
    static const bool i8 = !std::getenv("NC_I8") || std::atoi(std::getenv("NC_I8")) != 0;
    if (i8 && scratch && n_in <= k_x8_max) {
        int8_t * xq = (int8_t *) scratch;
        float * xd = (float *) (xq + k_x8_max);
        int * xs = (int *) (xd + k_x8_max / 32);
        if (!x_ready) {
            NC_LAUNCH(k_quant_x8, dim3((n_in / 32 + 7) / 8), dim3(256), x, n_in, xq, xd, xs);
        }
        // about 3 items a lane: the rows a wave takes from the items a row has
        const int NI = (n_in / 256) * (type == q4::T_Q3_K ? 4 : 8);
        const int rows = std::max(1, std::min(4, 96 / NI));
        const unsigned g = (unsigned) ((n_out + 8 * rows - 1) / (8 * rows));
#define NC_I8L(Q, R) hipLaunchKernelGGL((k_gemv_i8<Q, R>), dim3(g), dim3(256), 0, (hipStream_t) st, w, rb, n_in, n_out, xq, xd, xs, y)
        if (type == q4::T_Q3_K) {
            if (rows == 1) NC_I8L(true, 1); else if (rows == 2) NC_I8L(true, 2); else NC_I8L(true, 4);
        } else {
            if (rows == 1) NC_I8L(false, 1); else if (rows == 2) NC_I8L(false, 2); else NC_I8L(false, 4);
        }
#undef NC_I8L
        NC_CHECK(hipGetLastError());
        return true;
    }
    constexpr int ROWS = 2;
    const unsigned grid = (unsigned) ((n_out + 8 * ROWS - 1) / (8 * ROWS));
    if (type == q4::T_Q3_K && n_in <= 8192 && (n_out < 256 || n_out >= 6144)) {
        const int r = n_out < 256 ? 1 : 2;
        const unsigned g = (unsigned) ((n_out + 8 * r - 1) / (8 * r));
        if (r == 1) {
            hipLaunchKernelGGL(k_gemv_q3k<1>, dim3(g), dim3(256), 4 * n_in, (hipStream_t) st, w, rb, n_in, n_out, x, y);
        } else {
            hipLaunchKernelGGL(k_gemv_q3k<2>, dim3(g), dim3(256), 4 * n_in, (hipStream_t) st, w, rb, n_in, n_out, x, y);
        }
        NC_CHECK(hipGetLastError());
        return true;
    }
    if (type == q4::T_Q3_K) {
        hipLaunchKernelGGL((k_gemv1<true, ROWS>), dim3(grid), dim3(256), 0, (hipStream_t) st, w, rb, n_in, n_out, x, y);
    } else {
        hipLaunchKernelGGL((k_gemv1<false, ROWS>), dim3(grid), dim3(256), 0, (hipStream_t) st, w, rb, n_in, n_out, x,
                           y);
    }
    NC_CHECK(hipGetLastError());
    return true;
}

void table_set(void * st, const uint8_t ** tab, const int32_t * idx, const uint8_t * const * val, int n) {
    if (n > 0) {
        NC_LAUNCH(k_table_set, dim3(blocks(n, 256)), dim3(256), tab, idx, val, n);
    }
}

void * event_new() {
    hipEvent_t e = nullptr;
    NC_CHECK(hipEventCreate(&e));
    return (void *) e;
}
void * event_new_sync() {
    hipEvent_t e = nullptr;
    NC_CHECK(hipEventCreateWithFlags(&e, hipEventDisableTiming));
    return (void *) e;
}
void * stream_new() {
    hipStream_t s = nullptr;
    NC_CHECK(hipStreamCreateWithFlags(&s, hipStreamNonBlocking));
    return (void *) s;
}
void stream_sync(void * st) { NC_CHECK(hipStreamSynchronize((hipStream_t) st)); }
bool event_done(void * ev) {
    const hipError_t e = hipEventQuery((hipEvent_t) ev);
    if (e == hipErrorNotReady) {
        (void) hipGetLastError();
        return false;
    }
    NC_CHECK(e);
    return true;
}
void stream_wait(void * st, void * ev) { NC_CHECK(hipStreamWaitEvent((hipStream_t) st, (hipEvent_t) ev, 0)); }
void event_record(void * st, void * ev) { NC_CHECK(hipEventRecord((hipEvent_t) ev, (hipStream_t) st)); }
float event_ms(void * a, void * b) {
    float ms = 0.0f;
    NC_CHECK(hipEventElapsedTime(&ms, (hipEvent_t) a, (hipEvent_t) b));
    return ms;
}

const uint8_t * host_device_ptr(const void * p) {
    void * d = nullptr;
    NC_CHECK(hipHostGetDevicePointer(&d, const_cast<void *>(p), 0));
    return (const uint8_t *) d;
}

bool host_register(const void * p, uint64_t n) {
#ifdef hipHostRegisterReadOnly
    const unsigned flags = hipHostRegisterReadOnly | hipHostRegisterMapped;
#else
    const unsigned flags = 0x08 | 0x02;
#endif
    if (hipHostRegister(const_cast<void *>(p), (size_t) n, flags) != hipSuccess) {
        (void) hipGetLastError();
        return false;
    }
    return true;
}
void host_unregister(const void * p) {
    (void) hipHostUnregister(const_cast<void *>(p));
    (void) hipGetLastError();
}
void copy_h2d(void * st, void * dst, const void * src, uint64_t n) {
    NC_CHECK(hipMemcpyAsync(dst, src, (size_t) n, hipMemcpyHostToDevice, (hipStream_t) st));
}

}  // namespace gpu
}  // namespace nc
