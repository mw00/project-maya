// Project Maya - nemochonk
//
// gpu/nc_kernels.cu - NemoChonk's own kernels (gpu/nc_kernels.h), HIP. Plain and correct first: one work-group per
// row or head, FP32 throughout.

#include "nc_kernels.h"

#include <hip/hip_runtime.h>

#include "q4k_decode.h"  // maya-qwen4moe's block decoders (q4d<TYPE>)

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
__global__ void k_attn_qk(const float * q, int G, int Dm, const int8_t * K, const float * ks, int n0, float * sc,
                          int ldsc) {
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
__global__ void k_attn_pv(const float * p, int H, int ldsc, int n0, const int8_t * V, const float * vs, int D,
                          float * out) {
    const int t = blockIdx.x, d = threadIdx.x;
    const int nt = n0 + t + 1;
    float acc[16];
    for (int h = 0; h < H; ++h) {
        acc[h] = 0.0f;
    }
    const float * pr = p + (size_t) t * H * ldsc;
    for (int j = 0; j < nt; ++j) {
        const float vv = (float) V[(size_t) j * D + d] * vs[j];
        for (int h = 0; h < H; ++h) {
            acc[h] += pr[(size_t) h * ldsc + j] * vv;
        }
    }
    for (int h = 0; h < H; ++h) {
        out[((size_t) t * H + h) * D + d] = acc[h];
    }
}

__global__ void k_idx_score(const float * q, const float * w, int IH, int ID, const int8_t * ik, const float * iks,
                            int n0, float scale, float * sc, int ldsc) {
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

__global__ void k_quant_rows(const float * x, int n, int8_t * q, float * s) {
    const int t = blockIdx.x;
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

template <uint32_t TYPE>
__global__ void k_moe_up(const uint8_t * const * tab, uint64_t rb, int n_in, int n_out, const float * x, int ldx,
                         const int32_t * sel, int NU, float c, float * u) {
    extern __shared__ float xs[];
    const int slot = blockIdx.y, t = slot / NU;
    for (int i = threadIdx.x; i < n_in; i += blockDim.x) {
        xs[i] = x[(size_t) t * ldx + i];
    }
    __syncthreads();
    const int r = blockIdx.x * (blockDim.x / warpSize) + threadIdx.x / warpSize;
    if (r >= n_out) {
        return;
    }
    const uint8_t * row = tab[sel[slot]] + (size_t) r * rb;
    const float a = row_dot<TYPE>(row, xs, n_in);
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
    const int r = blockIdx.x * (blockDim.x / warpSize) + threadIdx.x / warpSize;
    float total = 0.0f;
    for (int k = 0; k < NU; ++k) {
        __syncthreads();
        for (int i = threadIdx.x; i < n_in; i += blockDim.x) {
            xs[i] = u[(size_t) (t * NU + k) * n_in + i];
        }
        __syncthreads();
        if (r < n_out) {
            const uint8_t * row = tab[sel[t * NU + k]] + (size_t) r * rb;
            const float a = row_dot<TYPE>(row, xs, n_in);
            total += wts[t * NU + k] * a;
        }
    }
    if (r < n_out && threadIdx.x % warpSize == 0) {
        y[(size_t) t * n_out + r] = total;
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
void attn_qk(void * st, const float * q, int T, int G, int Dm, const int8_t * K, const float * ks, int n0, float * sc,
             int ldsc) {
    if (G > 16 || G * Dm > 4096 || Dm % 4 != 0) {
        throw std::runtime_error("nemochonk gpu: attn_qk takes at most 16 heads of 4096 values");
    }
    hipLaunchKernelGGL(k_attn_qk, dim3(blocks(n0 + T, 128), T), dim3(128), (size_t) G * Dm * 4, (hipStream_t) st, q, G,
                       Dm, K, ks, n0, sc, ldsc);
    NC_CHECK(hipGetLastError());
}
void attn_softmax(void * st, float * sc, int T, int H, int ldsc, int n0, float scale, const uint8_t * keep, int ldk) {
    NC_LAUNCH(k_attn_softmax, dim3(T * H), dim3(256), sc, H, ldsc, n0, scale, keep, ldk);
}
void attn_pv(void * st, const float * p, int T, int H, int ldsc, int n0, const int8_t * V, const float * vs, int D,
             float * out) {
    if (H > 16 || D > 1024 || D % 32 != 0) {
        throw std::runtime_error("nemochonk gpu: attn_pv takes at most 16 heads");
    }
    NC_LAUNCH(k_attn_pv, dim3(T), dim3(D), p, H, ldsc, n0, V, vs, D, out);
}
void idx_score(void * st, const float * q, const float * w, int T, int IH, int ID, const int8_t * ik,
               const float * iks, int n0, float scale, float * sc, int ldsc) {
    hipLaunchKernelGGL(k_idx_score, dim3(blocks(n0 + T, 128), T), dim3(128), (size_t) IH * ID * 4, (hipStream_t) st,
                       q, w, IH, ID, ik, iks, n0, scale, sc, ldsc);
    NC_CHECK(hipGetLastError());
}
void quant_rows(void * st, const float * x, int T, int n, int8_t * q, float * s) {
    NC_LAUNCH(k_quant_rows, dim3(T), dim3(128), x, n, q, s);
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
    const int rows = 4;  // waves (rows) a work-group
    const dim3 grid((unsigned) ((n_out + rows - 1) / rows), (unsigned) (T * NU));
    const size_t lds = (size_t) n_in * 4;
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
    const int rows = 4;
    const dim3 grid((unsigned) ((n_out + rows - 1) / rows), (unsigned) T);
    const size_t lds = (size_t) n_in * 4;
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

void table_set(void * st, const uint8_t ** tab, const int32_t * idx, const uint8_t * const * val, int n) {
    if (n > 0) {
        NC_LAUNCH(k_table_set, dim3(blocks(n, 256)), dim3(256), tab, idx, val, n);
    }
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
