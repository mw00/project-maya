// src/glimmer/glimmer_vision_gpu.cu - see glimmer_vision_gpu.hpp.

#include "glimmer_vision_gpu.hpp"

#include <algorithm>
#include <cmath>

#include <cublas_v2.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace strata::glimmer {
namespace {

constexpr int kRows = 2048;                       // rows a matrix product takes at a time
constexpr size_t kScores = size_t(64) << 20;      // attention scores held at a time, over all heads
constexpr float kProbScale = 4096.0f;             // fp16 keeps no precision near 1 / 16384: probabilities are held scaled

// LayerNorm of row blockIdx.x of x, as fp16.
__global__ void k_ln(const float* x, const float* w, const float* b, int W, float eps, __half* y) {
    __shared__ double part[256];
    const float* xr = x + static_cast<size_t>(blockIdx.x) * W;
    const int t = threadIdx.x;
    double s = 0.0;
    for (int i = t; i < W; i += 256) s += xr[i];
    part[t] = s;
    __syncthreads();
    for (int h = 128; h; h >>= 1) { if (t < h) part[t] += part[t + h]; __syncthreads(); }
    const double mean = part[0] / W;
    __syncthreads();
    s = 0.0;
    for (int i = t; i < W; i += 256) { const double d = xr[i] - mean; s += d * d; }
    part[t] = s;
    __syncthreads();
    for (int h = 128; h; h >>= 1) { if (t < h) part[t] += part[t + h]; __syncthreads(); }
    const float inv = 1.0f / sqrtf(static_cast<float>(part[0] / W) + eps), m = static_cast<float>(mean);
    for (int i = t; i < W; i += 256) y[static_cast<size_t>(blockIdx.x) * W + i] = __float2half_rn((xr[i] - m) * inv * w[i] + b[i]);
}

// x / rms(x), a row a block.
__global__ void k_rms(float* x, int W, float eps) {
    __shared__ double part[256];
    float* xr = x + static_cast<size_t>(blockIdx.x) * W;
    const int t = threadIdx.x;
    double s = 0.0;
    for (int i = t; i < W; i += 256) s += static_cast<double>(xr[i]) * xr[i];
    part[t] = s;
    __syncthreads();
    for (int h = 128; h; h >>= 1) { if (t < h) part[t] += part[t + h]; __syncthreads(); }
    const float inv = 1.0f / sqrtf(static_cast<float>(part[0] / W) + eps);
    for (int i = t; i < W; i += 256) xr[i] *= inv;
}

// y = fp16(f(x + b)), f the erf GELU or nothing. b may be null.
__global__ void k_bias_f16(const float* x, const float* b, int W, bool gelu, int64_t n, __half* y) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float v = x[i] + (b ? b[i % W] : 0.0f);
    if (gelu) v = 0.5f * v * (1.0f + erff(v * 0.70710678118654752440f));
    y[i] = __float2half_rn(v);
}

__global__ void k_add(float* x, const float* y, const float* b, int W, int64_t n) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) x[i] += y[i] + b[i % W];
}

// y = fp16(rotate(x + b)): pairs (2i, 2i + 1) of a head turn by (column + 1) f_i in its first half, (row + 1) f_i in the second.
__global__ void k_rope(const float* x, const float* b, const int32_t* order, int gw, int heads, int hd, int64_t pairs, __half* y) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= pairs) return;
    const int W = heads * hd, half = hd / 2, qtr = hd / 4;
    const int row = static_cast<int>(i / (W / 2)), c = static_cast<int>(i % (W / 2)), p = c % half;
    const int r = order[row], pos = (p < qtr ? r % gw : r / gw) + 1;
    const float ang = pos * powf(10000.0f, -2.0f * (p % qtr) / half);
    float sn, cs;
    sincosf(ang, &sn, &cs);
    const float u = x[2 * i] + b[2 * c], v = x[2 * i + 1] + b[2 * c + 1];
    y[2 * i] = __float2half_rn(u * cs - v * sn);
    y[2 * i + 1] = __float2half_rn(u * sn + v * cs);
}

// softmax of each of the nk-long score rows, times kProbScale, as fp16.
__global__ void k_softmax(const float* s, int nk, __half* p) {
    __shared__ float part[256];
    const float* r = s + static_cast<size_t>(blockIdx.x) * nk;
    const int t = threadIdx.x;
    float m = -INFINITY;
    for (int i = t; i < nk; i += 256) m = fmaxf(m, r[i]);
    part[t] = m;
    __syncthreads();
    for (int h = 128; h; h >>= 1) { if (t < h) part[t] = fmaxf(part[t], part[t + h]); __syncthreads(); }
    m = part[0];
    __syncthreads();
    float a = 0.0f;
    for (int i = t; i < nk; i += 256) a += expf(r[i] - m);
    part[t] = a;
    __syncthreads();
    for (int h = 128; h; h >>= 1) { if (t < h) part[t] += part[t + h]; __syncthreads(); }
    const float inv = kProbScale / part[0];
    for (int i = t; i < nk; i += 256) p[static_cast<size_t>(blockIdx.x) * nk + i] = __float2half_rn(expf(r[i] - m) * inv);
}

// The merge x merge squares of patches, raster order, channel first: y[square][c * merge^2 + s] = x[at[patch]][c].
__global__ void k_merge(const __half* x, const int32_t* at, int gw, int M, int W, __half* y) {
    const int nx = gw / M, q = blockIdx.x, my = q / nx, mx = q % nx;
    for (int i = threadIdx.x; i < W * M * M; i += blockDim.x) {
        const int c = i / (M * M), s = i % (M * M);
        const int r = (my * M + s / M) * gw + mx * M + s % M;
        y[static_cast<size_t>(q) * W * M * M + i] = x[static_cast<size_t>(at[r]) * W + c];
    }
}

int blocks(int64_t n) { return static_cast<int>((n + 255) / 256); }

}  // namespace

struct VisionGpu::Impl {
    VisionDims d;
    int max_patches = 0;
    cudaStream_t s = nullptr;
    cublasHandle_t blas = nullptr;
    std::vector<void*> held;
    struct Layer { __half *q, *k, *v, *o, *up, *down; float *qb, *kb, *vb, *ob, *upb, *downb, *ln1w, *ln1b, *ln2w, *ln2b; };
    std::vector<Layer> layers;
    float *postw = nullptr, *postb = nullptr;
    __half *m0 = nullptr, *m1 = nullptr, *m2 = nullptr;
    // work memory for max_patches
    float *x = nullptr, *att = nullptr, *scores = nullptr, *f = nullptr;
    __half *q = nullptr, *k = nullptr, *v = nullptr, *probs = nullptr, *h = nullptr, *hf = nullptr;
    int32_t *order = nullptr, *at = nullptr;

    ~Impl() {
        if (s) cudaStreamSynchronize(s);
        for (void* p : held) cudaFree(p);
        if (blas) cublasDestroy(blas);
        if (s) cudaStreamDestroy(s);
    }
    template <class T> bool take(T*& p, size_t n) {
        void* v = nullptr;
        if (cudaMalloc(&v, n * sizeof(T)) != cudaSuccess) return false;
        held.push_back(v);
        p = static_cast<T*>(v);
        return true;
    }
    size_t f_elems() const {   // the widest product: a chunk's MLP rows, or the projector's
        const size_t nm = static_cast<size_t>(max_patches) / (d.merge * d.merge);
        return std::max(static_cast<size_t>(kRows) * d.ff, nm * std::max(d.proj_hidden, d.out));
    }
};

VisionGpu::VisionGpu() : p_(std::make_unique<Impl>()) {}
VisionGpu::~VisionGpu() = default;

size_t VisionGpu::bytes(const VisionDims& d, int max_patches) {
    Impl t;
    t.d = d;
    t.max_patches = max_patches;
    const size_t W = d.width, n = max_patches, P = d.proj_hidden;
    const size_t mats = d.layers * (4 * W * W + 2 * W * d.ff) + W * d.merge * d.merge * P + P * P + P * d.out;
    return mats * 2 + n * W * (4 + 4 + 2 * 4) + kScores * 6 + t.f_elems() * 6 + (size_t(64) << 20);
}

std::unique_ptr<VisionGpu> VisionGpu::create(const VisionDims& d, int max_patches, std::string& err) {
    std::unique_ptr<VisionGpu> g(new VisionGpu());
    Impl& m = *g->p_;
    m.d = d;
    m.max_patches = max_patches;
    m.layers.resize(d.layers);
    const size_t W = d.width, F = d.ff, P = d.proj_hidden, n = max_patches;
    bool ok = cudaStreamCreateWithFlags(&m.s, cudaStreamNonBlocking) == cudaSuccess && cublasCreate(&m.blas) == CUBLAS_STATUS_SUCCESS &&
              cublasSetStream(m.blas, m.s) == CUBLAS_STATUS_SUCCESS;
    for (auto& l : m.layers) {
        for (auto* p : {&l.q, &l.k, &l.v, &l.o}) ok = ok && m.take(*p, W * W);
        for (auto* p : {&l.up, &l.down}) ok = ok && m.take(*p, W * F);
        for (auto* p : {&l.qb, &l.kb, &l.vb, &l.ob, &l.downb, &l.ln1w, &l.ln1b, &l.ln2w, &l.ln2b}) ok = ok && m.take(*p, W);
        ok = ok && m.take(l.upb, F);
    }
    ok = ok && m.take(m.postw, W) && m.take(m.postb, W) && m.take(m.m0, W * d.merge * d.merge * P) && m.take(m.m1, P * P) &&
         m.take(m.m2, P * d.out) && m.take(m.x, n * W) && m.take(m.att, n * W) && m.take(m.q, n * W) && m.take(m.k, n * W) &&
         m.take(m.v, n * W) && m.take(m.h, n * W) && m.take(m.scores, kScores) && m.take(m.probs, kScores) && m.take(m.f, m.f_elems()) &&
         m.take(m.hf, m.f_elems()) && m.take(m.order, n) && m.take(m.at, n);
    if (!ok) {
        cudaGetLastError();
        err = "no device memory for the image encoder";
        return nullptr;
    }
    return g;
}

template <class T, class U> static bool put(T* dst, const std::vector<U>& src) {
    static_assert(sizeof(T) == sizeof(U), "same element size");
    return cudaMemcpy(dst, src.data(), src.size() * sizeof(U), cudaMemcpyHostToDevice) == cudaSuccess;
}

bool VisionGpu::set_layer(int l, const VisionLayerHost& h, std::string& err) {
    auto& d = p_->layers[static_cast<size_t>(l)];
    const bool ok = put(d.q, h.q) && put(d.k, h.k) && put(d.v, h.v) && put(d.o, h.o) && put(d.up, h.up) && put(d.down, h.down) &&
                    put(d.qb, h.qb) && put(d.kb, h.kb) && put(d.vb, h.vb) && put(d.ob, h.ob) && put(d.upb, h.upb) &&
                    put(d.downb, h.downb) && put(d.ln1w, h.ln1w) && put(d.ln1b, h.ln1b) && put(d.ln2w, h.ln2w) && put(d.ln2b, h.ln2b);
    if (!ok) err = "copying the image encoder to the card";
    return ok;
}

bool VisionGpu::set_tail(const std::vector<float>& postw, const std::vector<float>& postb, const std::vector<uint16_t>& m0,
                         const std::vector<uint16_t>& m1, const std::vector<uint16_t>& m2, std::string& err) {
    Impl& m = *p_;
    const bool ok = put(m.postw, postw) && put(m.postb, postb) && put(m.m0, m0) && put(m.m1, m1) && put(m.m2, m2);
    if (!ok) err = "copying the image encoder to the card";
    return ok;
}

bool VisionGpu::run(const float* x, const std::vector<int32_t>& order, const std::vector<int>& wins, const std::vector<char>& full,
                    int gh, int gw, float* out, std::string& err) {
    Impl& m = *p_;
    const VisionDims& d = m.d;
    const int n = gh * gw, W = d.width, F = d.ff, H = d.heads, D = W / H, M = d.merge;
    if (n > m.max_patches) { err = "a picture past the image encoder's largest"; return false; }
    std::vector<int32_t> at(static_cast<size_t>(n));
    for (int i = 0; i < n; ++i) at[static_cast<size_t>(order[static_cast<size_t>(i)])] = i;
    bool ok = cudaMemcpyAsync(m.x, x, static_cast<size_t>(n) * W * 4, cudaMemcpyHostToDevice, m.s) == cudaSuccess &&
              cudaMemcpyAsync(m.order, order.data(), static_cast<size_t>(n) * 4, cudaMemcpyHostToDevice, m.s) == cudaSuccess &&
              cudaMemcpyAsync(m.at, at.data(), static_cast<size_t>(n) * 4, cudaMemcpyHostToDevice, m.s) == cudaSuccess;
    const float one = 1.0f, zero = 0.0f;
    // y[rows][no] = a[rows][ni] w[no][ni]^T
    auto mul = [&](const __half* w, const __half* a, float* y, int rows, int ni, int no) {
        ok = ok && cublasGemmEx(m.blas, CUBLAS_OP_T, CUBLAS_OP_N, no, rows, ni, &one, w, CUDA_R_16F, ni, a, CUDA_R_16F, ni, &zero, y,
                                CUDA_R_32F, no, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT) == CUBLAS_STATUS_SUCCESS;
    };
    // queries [a, a + len) of the window order over keys of the same range, every head
    auto attend = [&](int a, int len) {
        const int step = static_cast<int>(std::max<size_t>(1, std::min<size_t>(len, kScores / (static_cast<size_t>(H) * len))));
        const float scale = 1.0f / std::sqrt(static_cast<float>(D)), back = 1.0f / kProbScale;
        const size_t o = static_cast<size_t>(a) * W;
        for (int q0 = 0; ok && q0 < len; q0 += step) {
            const int nq = std::min(step, len - q0);
            const size_t oq = o + static_cast<size_t>(q0) * W;
            const long long each = static_cast<long long>(nq) * len;
            ok = cublasGemmStridedBatchedEx(m.blas, CUBLAS_OP_T, CUBLAS_OP_N, len, nq, D, &scale, m.k + o, CUDA_R_16F, W, D, m.q + oq,
                                            CUDA_R_16F, W, D, &zero, m.scores, CUDA_R_32F, len, each, H, CUBLAS_COMPUTE_32F,
                                            CUBLAS_GEMM_DEFAULT) == CUBLAS_STATUS_SUCCESS;
            k_softmax<<<nq * H, 256, 0, m.s>>>(m.scores, len, m.probs);
            ok = ok && cublasGemmStridedBatchedEx(m.blas, CUBLAS_OP_N, CUBLAS_OP_N, D, nq, len, &back, m.v + o, CUDA_R_16F, W, D, m.probs,
                                                  CUDA_R_16F, len, each, &zero, m.att + oq, CUDA_R_32F, W, D, H, CUBLAS_COMPUTE_32F,
                                                  CUBLAS_GEMM_DEFAULT) == CUBLAS_STATUS_SUCCESS;
        }
    };
    for (int l = 0; ok && l < d.layers; ++l) {
        const auto& w = m.layers[static_cast<size_t>(l)];
        for (int r = 0; r < n; r += kRows) {
            const int c = std::min(kRows, n - r);
            const size_t o = static_cast<size_t>(r) * W;
            const int64_t e = static_cast<int64_t>(c) * W;
            k_ln<<<c, 256, 0, m.s>>>(m.x + o, w.ln1w, w.ln1b, W, d.eps, m.h);
            mul(w.q, m.h, m.f, c, W, W);
            k_rope<<<blocks(e / 2), 256, 0, m.s>>>(m.f, w.qb, m.order + r, gw, H, D, e / 2, m.q + o);
            mul(w.k, m.h, m.f, c, W, W);
            k_rope<<<blocks(e / 2), 256, 0, m.s>>>(m.f, w.kb, m.order + r, gw, H, D, e / 2, m.k + o);
            mul(w.v, m.h, m.f, c, W, W);
            k_bias_f16<<<blocks(e), 256, 0, m.s>>>(m.f, w.vb, W, false, e, m.v + o);
        }
        if (full[static_cast<size_t>(l)]) attend(0, n);
        else {
            int a = 0;
            for (int len : wins) { attend(a, len); a += len; }
        }
        for (int r = 0; r < n; r += kRows) {
            const int c = std::min(kRows, n - r);
            const size_t o = static_cast<size_t>(r) * W;
            const int64_t e = static_cast<int64_t>(c) * W, ef = static_cast<int64_t>(c) * F;
            k_bias_f16<<<blocks(e), 256, 0, m.s>>>(m.att + o, nullptr, W, false, e, m.h);
            mul(w.o, m.h, m.f, c, W, W);
            k_add<<<blocks(e), 256, 0, m.s>>>(m.x + o, m.f, w.ob, W, e);
            k_ln<<<c, 256, 0, m.s>>>(m.x + o, w.ln2w, w.ln2b, W, d.eps, m.h);
            mul(w.up, m.h, m.f, c, W, F);
            k_bias_f16<<<blocks(ef), 256, 0, m.s>>>(m.f, w.upb, F, true, ef, m.hf);
            mul(w.down, m.hf, m.f, c, F, W);
            k_add<<<blocks(e), 256, 0, m.s>>>(m.x + o, m.f, w.downb, W, e);
        }
    }
    const int nm = n / (M * M), P = d.proj_hidden;
    k_ln<<<n, 256, 0, m.s>>>(m.x, m.postw, m.postb, W, d.eps, m.h);
    k_merge<<<nm, 256, 0, m.s>>>(m.h, m.at, gw, M, W, m.q);
    mul(m.m0, m.q, m.f, nm, W * M * M, P);
    k_bias_f16<<<blocks(static_cast<int64_t>(nm) * P), 256, 0, m.s>>>(m.f, nullptr, P, true, static_cast<int64_t>(nm) * P, m.hf);
    mul(m.m1, m.hf, m.f, nm, P, P);
    k_bias_f16<<<blocks(static_cast<int64_t>(nm) * P), 256, 0, m.s>>>(m.f, nullptr, P, true, static_cast<int64_t>(nm) * P, m.hf);
    mul(m.m2, m.hf, m.f, nm, P, d.out);
    k_rms<<<nm, 256, 0, m.s>>>(m.f, d.out, d.out_eps);
    ok = ok && cudaMemcpyAsync(out, m.f, static_cast<size_t>(nm) * d.out * 4, cudaMemcpyDeviceToHost, m.s) == cudaSuccess;
    ok = cudaStreamSynchronize(m.s) == cudaSuccess && ok;
    if (!ok) err = std::string("the image encoder failed on the card: ") + cudaGetErrorString(cudaGetLastError());
    return ok;
}

}  // namespace strata::glimmer
