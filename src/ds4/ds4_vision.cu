// src/ds4/ds4_vision.cu - DeepSeek-V4.1's vision tower (see ds4_vision.cuh).
//
// One encode, N patches on a gh x gw grid:
//   patchify (the reference's (x / 255 - 0.5) / 0.5, BF16) -> x = patch_embed(patches)               FP32 [N][1024]
//   per block, its weights in slot (b % 2) while block b + 1's copy runs:
//     xn = norm1(x); qkv = rope(wqkv(xn) + bias)                       (rows in pieces of rb_: the FP32 GEMM output)
//     per query piece of qb_ rows, per head: S = Q K^T / 8 (FP32), P = softmax(S) (BF16), O[:, head] = P V;
//       x[piece] += wo(O) + bias
//     xn = norm2(x); per row piece: x += w2(silu(gate) * up), gate | up = w1(xn)
//   xn = norm(x); the 3 x 3 unfold; GELU(w1 + b1); w2 + b2 -> BF16 rows (the aligner's weights stream in pieces too)
#include "ds4_vision.cuh"

#include <cublas_v2.h>
#include "ds4_numerics.cuh"
#include <cuda_runtime.h>

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstring>
#include <cstdio>
#include <cstdlib>
#include <chrono>

namespace maya::ds4 {
namespace {

#define VK(call)                                                                      \
    do {                                                                              \
        cudaError_t e_ = (call);                                                      \
        if (e_ != cudaSuccess) { \
            vision_check_cuda_status = (int) e_;                                                      \
            err = std::string("vision: ") + #call + ": " + cudaGetErrorString(e_);    \
            return false;                                                             \
        }                                                                             \
    } while (0)
#define VB(call)                                                                                      \
    do {                                                                                              \
        cublasStatus_t e_ = (call);                                                                   \
        if (e_ != CUBLAS_STATUS_SUCCESS) { \
            vision_check_blas_status = (int) e_;                                                            \
            err = std::string("vision: ") + #call + ": cuBLAS status " + std::to_string((int) e_);   \
            return false;                                                                             \
        }                                                                                             \
    } while (0)



// Per-thread options: a check never changes process environment or another encode.
struct VisionSpeedChoice { int head_batch = 0; bool project_rows = false; };
thread_local bool vision_speed_override = false;
thread_local VisionSpeedChoice vision_speed_override_choice;
thread_local int vision_speed_check_role = 0;  // 0 ordinary, 1 reference, 2 candidate
thread_local int vision_check_cuda_status = 0, vision_check_blas_status = 0;
struct VisionSpeedScope {
    bool saved_override;
    VisionSpeedChoice saved_choice;
    int saved_role;
    VisionSpeedScope(VisionSpeedChoice choice, int role)
        : saved_override(vision_speed_override), saved_choice(vision_speed_override_choice),
          saved_role(vision_speed_check_role) {
        vision_speed_override = true;
        vision_speed_override_choice = choice;
        vision_speed_check_role = role;
    }
    ~VisionSpeedScope() {
        vision_speed_override = saved_override;
        vision_speed_override_choice = saved_choice;
        vision_speed_check_role = saved_role;
    }
};
VisionSpeedChoice vision_speed_choice() {
    if (vision_speed_override) return vision_speed_override_choice;
    const char* hb = std::getenv("MAYA_DS4_VISION_HEAD_BATCH");
    const char* pr = std::getenv("MAYA_DS4_VISION_PROJECT_ROWS");
    return {hb != nullptr ? std::atoi(hb) : 0, pr != nullptr && std::atoi(pr) != 0};
}
struct VisionRunCoverage {
    int head_batch = 0, project_rows = 0, qb = 0, native_qb = 0, min_group = 0, max_group = 0;
    size_t attention_calls = 0, projection_calls = 0, batched_groups = 0, scatter_calls = 0;
};
thread_local VisionRunCoverage vision_run_coverage;
double vision_check_now_ms() {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
}
bool vision_bf16_nonfinite(uint16_t v) { return (v & 0x7f80u) == 0x7f80u; }
float vision_bf16_float(uint16_t v) {
    const uint32_t bits = (uint32_t) v << 16;
    float out;
    std::memcpy(&out, &bits, sizeof(out));
    return out;
}
struct VisionSpanComparison {
    size_t common = 0, bit_diffs = 0, unpaired = 0, finite_pairs = 0;
    size_t reference_nonfinite = 0, candidate_nonfinite = 0;
    double maxabs = 0;
};
VisionSpanComparison vision_compare_rows(const std::vector<uint16_t>& reference,
                                        const std::vector<uint16_t>& candidate) {
    VisionSpanComparison out;
    for (uint16_t v : reference) out.reference_nonfinite += vision_bf16_nonfinite(v);
    for (uint16_t v : candidate) out.candidate_nonfinite += vision_bf16_nonfinite(v);
    out.common = std::min(reference.size(), candidate.size());
    out.unpaired = std::max(reference.size(), candidate.size()) - out.common;
    for (size_t i = 0; i < out.common; ++i) {
        out.bit_diffs += reference[i] != candidate[i];
        if (!vision_bf16_nonfinite(reference[i]) && !vision_bf16_nonfinite(candidate[i])) {
            ++out.finite_pairs;
            const double a = vision_bf16_float(reference[i]), b = vision_bf16_float(candidate[i]);
            out.maxabs = std::max(out.maxabs, std::abs(a - b));
        }
    }
    return out;
}

// Diagnostic only. No payloads, paths, hashes or request identifiers are emitted.
// Events stay on the original streams; report only queries already completed work.
struct VisionPhases {
    struct Sample { const char* name; cudaEvent_t a = nullptr, b = nullptr; };
    bool on = false;
    std::vector<Sample> samples;
    size_t copy_bytes = 0;
    VisionPhases() {
        const char* v = std::getenv("MAYA_DS4_VISION_PHASES");
        on = v != nullptr && std::atoi(v) != 0;
    }
    ~VisionPhases() {
        for (auto& v : samples) {
            if (v.a) cudaEventDestroy(v.a);
            if (v.b) cudaEventDestroy(v.b);
        }
    }
    size_t begin(const char* name, cudaStream_t stream) {
        if (!on) return (size_t) -1;
        Sample v{name};
        if (cudaEventCreate(&v.a) != cudaSuccess || cudaEventCreate(&v.b) != cudaSuccess ||
            cudaEventRecord(v.a, stream) != cudaSuccess) {
            if (v.a) cudaEventDestroy(v.a);
            if (v.b) cudaEventDestroy(v.b);
            return (size_t) -1;  // optional diagnostics never become an inference gate
        }
        samples.push_back(v);
        return samples.size() - 1;
    }
    void end(size_t i, cudaStream_t stream) {
        if (i != (size_t) -1) cudaEventRecord(samples[i].b, stream);
    }
    void report(int patches, int cells, int qb, int rb, int dim, int heads, int layers, size_t room) {
        if (!on) return;
        std::fprintf(stderr, "MAYA_VISION_NUMERIC check_role=%d patches=%d cells=%d qb=%d rb=%d dim=%d heads=%d layers=%d room_bytes=%zu weight_h2d_bytes=%zu",
                     vision_speed_check_role, patches, cells, qb, rb, dim, heads, layers, room, copy_bytes);
        const char* names[] = {"setup", "patch", "copy", "copy_wait", "qkv", "attention_projection", "mlp", "aligner", "d2h"};
        size_t incomplete = 0;
        for (const char* name : names) {
            double ms = 0;
            size_t count = 0;
            for (const auto& v : samples) {
                if (std::strcmp(v.name, name) != 0) continue;
                float dt = 0;
                if (cudaEventQuery(v.b) == cudaSuccess && cudaEventElapsedTime(&dt, v.a, v.b) == cudaSuccess) {
                    ms += dt;
                    ++count;
                } else ++incomplete;
            }
            std::fprintf(stderr, " %s_ms=%.3f %s_n=%zu", name, ms, name, count);
        }
        std::fprintf(stderr, " incomplete=%zu\n", incomplete);
    }
};

constexpr int kT = 256;                  // threads of the row kernels
constexpr int kSmT = 512, kSmPer = 20;   // softmax: a row of up to 10240 keys in registers
constexpr size_t kWs = 16u << 20;        // cuBLAS workspace

__device__ __forceinline__ float bf(uint16_t b) { return __uint_as_float((uint32_t) b << 16); }
__device__ __forceinline__ uint16_t bfr(float f) { return bf16_rn(f); }

__device__ float block_reduce(float v, bool is_max) {
    __shared__ float red[32];
    __shared__ float tot;
    for (int o = 16; o > 0; o >>= 1) {
        const float u = __shfl_xor_sync(0xffffffffu, v, o);
        v = is_max ? fmaxf(v, u) : v + u;
    }
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5, nw = (blockDim.x + 31) >> 5;
    __syncthreads();   // (an earlier call's readers of red / tot are done)
    if (lane == 0) red[w] = v;
    __syncthreads();
    if (w == 0) {
        v = lane < nw ? red[lane] : (is_max ? -FLT_MAX : 0.0f);
        for (int o = 16; o > 0; o >>= 1) {
            const float u = __shfl_xor_sync(0xffffffffu, v, o);
            v = is_max ? fmaxf(v, u) : v + u;
        }
        if (lane == 0) tot = v;
    }
    __syncthreads();
    return tot;
}

// patch i of the gh x gw grid: its 3 x p x p values, channel-major (the reference's reshape / permute)
__global__ void patchify_kernel(const uint8_t* __restrict__ rgb, int width, int gw, int p, uint16_t* __restrict__ out) {
    const int i = blockIdx.x, e = threadIdx.x, pp = p * p;
    if (e >= 3 * pp) return;
    const int c = e / pp, r = e % pp, y = (i / gw) * p + r / p, x = (i % gw) * p + r % p;
    const float u = (float) rgb[((size_t) y * width + x) * 3 + c];
    out[(size_t) i * 3 * pp + e] = bfr(__fdiv_rn(__fsub_rn(__fdiv_rn(u, 255.0f), 0.5f), 0.5f));
}

// x[r] += y[r] (y null: nothing) + bias
__global__ void add_rows_kernel(float* __restrict__ x, const float* __restrict__ y, int ldy,
                                const uint16_t* __restrict__ bias, int dim) {
    const int r = blockIdx.x;
    for (int e = threadIdx.x; e < dim; e += blockDim.x) {
        float v = x[(size_t) r * dim + e];
        if (y != nullptr) v += y[(size_t) r * ldy + e];
        if (bias != nullptr) v += bf(bias[e]);
        x[(size_t) r * dim + e] = v;
    }
}

__global__ void rmsnorm_kernel(const float* __restrict__ x, const uint16_t* __restrict__ w, int dim, float eps,
                               uint16_t* __restrict__ out) {
    const int r = blockIdx.x;
    const float* xr = x + (size_t) r * dim;
    float ss = 0.0f;
    for (int e = threadIdx.x; e < dim; e += blockDim.x) ss += xr[e] * xr[e];
    ss = block_reduce(ss, false);
    const float rs = rsqrtf(ss / (float) dim + eps);
    for (int e = threadIdx.x; e < dim; e += blockDim.x) out[(size_t) r * dim + e] = bfr(bf(w[e]) * (xr[e] * rs));
}

// a piece's rows of wqkv's output (+ bias, rounded to BF16 as the reference's linear) into qkv, q and k rotated: the
// head's first half pairs with its second; frequency j < hd / 4 turns with the patch's row, the rest with its column
__global__ void qkv_rope_kernel(const float* __restrict__ y, const uint16_t* __restrict__ bias, int r0, int gw,
                                const float* __restrict__ inv_freq, int heads, int hd, uint16_t* __restrict__ qkv) {
    const int r = blockIdx.x, gr = r0 + r, dim = heads * hd, half = hd / 2, nf = hd / 4;
    const int row = gr / gw, col = gr % gw;
    const float* yr = y + (size_t) r * 3 * dim;
    uint16_t* o = qkv + (size_t) gr * 3 * dim;
    for (int i = threadIdx.x; i < 2 * heads * half; i += blockDim.x) {
        const int base = (i / half) * hd, d = i % half;
        const float x1 = bf(bfr(yr[base + d] + bf(bias[base + d])));
        const float x2 = bf(bfr(yr[base + d + half] + bf(bias[base + d + half])));
        float sn, cs;
        sincosf((float) (d < nf ? row : col) * inv_freq[d % nf], &sn, &cs);
        o[base + d] = bfr(x1 * cs - x2 * sn);
        o[base + d + half] = bfr(x2 * cs + x1 * sn);
    }
    for (int e = 2 * dim + threadIdx.x; e < 3 * dim; e += blockDim.x) o[e] = bfr(yr[e] + bf(bias[e]));
}

__global__ void __launch_bounds__(kSmT) softmax_kernel(const float* __restrict__ s, int n, uint16_t* __restrict__ p) {
    const float* sr = s + (size_t) blockIdx.x * n;
    uint16_t* pr = p + (size_t) blockIdx.x * n;
    float v[kSmPer];
    float m = -FLT_MAX;
#pragma unroll
    for (int k = 0; k < kSmPer; ++k) {
        const int e = threadIdx.x + k * kSmT;
        v[k] = e < n ? sr[e] : -FLT_MAX;
        m = fmaxf(m, v[k]);
    }
    m = block_reduce(m, true);
    float sum = 0.0f;
#pragma unroll
    for (int k = 0; k < kSmPer; ++k) {
        const int e = threadIdx.x + k * kSmT;
        v[k] = e < n ? expf(v[k] - m) : 0.0f;
        sum += v[k];
    }
    const float inv = 1.0f / block_reduce(sum, false);
#pragma unroll
    for (int k = 0; k < kSmPer; ++k) {
        const int e = threadIdx.x + k * kSmT;
        if (e < n) pr[e] = bfr(v[k] * inv);
    }
}

__global__ void __launch_bounds__(kSmT) softmax_heads_kernel(const float* __restrict__ s, int n, uint16_t* __restrict__ p,
                                                                          int rows_per_head) {
    const size_t row = (size_t) blockIdx.y * rows_per_head + blockIdx.x;
    const float* sr = s + row * n;
    uint16_t* pr = p + row * n;
    float v[kSmPer];
    float m = -FLT_MAX;
#pragma unroll
    for (int k = 0; k < kSmPer; ++k) {
        const int e = threadIdx.x + k * kSmT;
        v[k] = e < n ? sr[e] : -FLT_MAX;
        m = fmaxf(m, v[k]);
    }
    m = block_reduce(m, true);
    float sum = 0.0f;
#pragma unroll
    for (int k = 0; k < kSmPer; ++k) {
        const int e = threadIdx.x + k * kSmT;
        v[k] = e < n ? expf(v[k] - m) : 0.0f;
        sum += v[k];
    }
    const float inv = 1.0f / block_reduce(sum, false);
#pragma unroll
    for (int k = 0; k < kSmPer; ++k) {
        const int e = threadIdx.x + k * kSmT;
        if (e < n) pr[e] = bfr(v[k] * inv);
    }
}

// mid = silu(gate) * up, gate | up the halves of w1's row (BF16 steps, as the reference's)
__global__ void silu_mul_kernel(const float* __restrict__ y, int inter, uint16_t* __restrict__ mid) {
    const int r = blockIdx.y, e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= inter) return;
    const float gt = bf(bfr(y[(size_t) r * 2 * inter + e])), up = bf(bfr(y[(size_t) r * 2 * inter + inter + e]));
    mid[(size_t) r * inter + e] = bfr(bf(bfr(gt / (1.0f + expf(-gt)))) * up);
}

// the aligner's input: block (bi, bj) of the m x m patches as one row, value c * m * m + kh * m + kw (F.unfold's
// order), zero past the grid
__global__ void unfold_kernel(const uint16_t* __restrict__ xn, int gh, int gw, int m, int dim, int lw,
                              uint16_t* __restrict__ un) {
    const int l = blockIdx.x, bi = l / lw, bj = l % lw, mm = m * m;
    for (int f = threadIdx.x; f < dim * mm; f += blockDim.x) {
        const int c = f / mm, k = f % mm, y = bi * m + k / m, x = bj * m + k % m;
        un[(size_t) l * dim * mm + f] = y < gh && x < gw ? xn[((size_t) y * gw + x) * dim + c] : (uint16_t) 0;
    }
}

// out = act(bf16(y + bias)): GELU (erf) or none
__global__ void bias_act_kernel(const float* __restrict__ y, const uint16_t* __restrict__ bias, int n, int gelu,
                                uint16_t* __restrict__ out) {
    const int r = blockIdx.y, e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= n) return;
    float v = bf(bfr(y[(size_t) r * n + e] + bf(bias[e])));
    if (gelu) v = 0.5f * v * (1.0f + erff(v * 0.70710678118654752f));
    out[(size_t) r * n + e] = bfr(v);
}


// Copy raw BF16 bits from packed [head][query][hd] into [query][all_heads*hd].
// The caller selects dead y_/xn_ scratch; no extra room or conversion.
__global__ void scatter_head_rows_kernel(const uint16_t* __restrict__ packed, int nq, int hd,
                                         int heads, int dim, uint16_t* __restrict__ out) {
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (size_t) heads * nq * hd) return;
    const int d = (int) (i % hd), q = (int) (i / hd % nq), h = (int) (i / ((size_t) hd * nq));
    out[(size_t) q * dim + h * hd + d] = packed[i];
}

int cdiv(int a, int b) { return (a + b - 1) / b; }

// y[r][o] = alpha * sum_k x[r][k] W[o][k] (row-major W [out][in] with row stride ldw, x [rows][ldx], y [rows][ldy])
bool gemm(cublasHandle_t h, const uint16_t* W, int ldw, const uint16_t* x, int ldx, void* y, cudaDataType yt, int ldy,
          int rows, int in, int out, float alpha, std::string& err) {
    const float beta = 0.0f;
    VB(cublasGemmEx(h, CUBLAS_OP_T, CUBLAS_OP_N, out, rows, in, &alpha, W, CUDA_R_16BF, ldw, x, CUDA_R_16BF, ldx, &beta,
                    y, yt, ldy, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
    return true;
}

// the tower's cuBLAS handle and its two streams, each one made where it is missing (a start that failed half way is
// finished by the next call), the handle on the first stream
bool make_handles(void*& blas, void*& st, void*& cs, std::string& err) {
    if (blas == nullptr) {
        cublasHandle_t h = nullptr;
        VB(cublasCreate(&h));
        blas = h;
    }
    for (void** p : {&st, &cs})
        if (*p == nullptr) {
            cudaStream_t s = nullptr;
            VK(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
            *p = s;
        }
    VB(cublasSetStream((cublasHandle_t) blas, (cudaStream_t) st));   // (the workspace: the room's, set by each encode)
    return true;
}

}  // namespace

VisionTower::~VisionTower() { release(); }

void VisionTower::release() {
    if (at_ < 0) return;
    int cur = 0;
    cudaGetDevice(&cur);
    cudaSetDevice(at_);
    for (int i = 0; i < 2; ++i) {
        if (copied_[i]) cudaEventDestroy((cudaEvent_t) copied_[i]);
        if (used_[i]) cudaEventDestroy((cudaEvent_t) used_[i]);
        copied_[i] = used_[i] = nullptr;
    }
    if (blas_) cublasDestroy((cublasHandle_t) blas_);
    if (st_) cudaStreamDestroy((cudaStream_t) st_);
    if (cs_) cudaStreamDestroy((cudaStream_t) cs_);
    if (host_) cudaFreeHost(host_);
    if (pre_host_) cudaFreeHost(pre_host_);
    cudaSetDevice(cur);
    blas_ = st_ = cs_ = nullptr;
    host_ = nullptr;
    pre_host_ = nullptr;
    dev_ = at_ = -1;
    room_ = cur_ = host_b_ = 0;
}

bool VisionTower::load(const VisionGeo& g, int device, const Reader& read, std::string& err) {
    g_ = g;
    const int D = g.dim, I = g.inter, P = g.patch, M = g.merge, hd = g.heads > 0 ? g.dim / g.heads : 0;
    if (g.layers <= 0 || hd * g.heads != D || hd % 4 != 0 || P <= 0 || M <= 0 || g.max_tokens < 5) {
        err = "vision: geometry not covered";
        return false;
    }
    // the largest aligner grid within max_tokens (n_h * (n_w + 1) + 2): the work buffers' size
    int cells = 0;
    for (int h = 1; h <= g.max_tokens - 2; ++h) {
        const int w = (g.max_tokens - 2) / h - 1;
        if (w >= 1) cells = std::max(cells, h * w);
    }
    max_n_ = cells * M * M;
    if (max_n_ > kSmT * kSmPer) {
        err = "vision: " + std::to_string(max_n_) + " patches are more than the attention covers";
        return false;
    }
    cudaSetDevice(device);
    at_ = device;
    room_ = cur_ = 0;
    // the checkpoint's tensors, checked before anything is read
    struct Want {
        std::string name;
        std::vector<int64_t> shape;
    };
    std::vector<Want> want = {{"vision.patch_embed.proj.weight", {D, 3 * P * P}},
                              {"vision.patch_embed.proj.bias", {D}},
                              {"vision.norm.weight", {D}},
                              {"aligner.w1.weight", {g.out, (int64_t) D * M * M}},
                              {"aligner.w1.bias", {g.out}},
                              {"aligner.w2.weight", {g.out, g.out}},
                              {"aligner.w2.bias", {g.out}}};
    for (int l = 0; l < g.layers; ++l) {
        const std::string B = "vision.blocks." + std::to_string(l) + ".";
        want.push_back({B + "norm1.weight", {D}});
        want.push_back({B + "norm2.weight", {D}});
        want.push_back({B + "attn.wqkv.weight", {3 * D, D}});
        want.push_back({B + "attn.wqkv.bias", {3 * D}});
        want.push_back({B + "attn.wo.weight", {D, D}});
        want.push_back({B + "attn.wo.bias", {D}});
        want.push_back({B + "mlp.w1.weight", {2 * I, D}});
        want.push_back({B + "mlp.w2.weight", {D, I}});
    }
    for (const Want& w : want) {
        std::vector<int64_t> s;
        if (!read(w.name, s, nullptr)) {
            err = "vision: " + w.name + " is not in the checkpoint";
            return false;
        }
        if (s != w.shape) {
            err = "vision: " + w.name + " has another shape than the config's";
            return false;
        }
    }
    // the streamed weights, pinned
    block_n_ = (size_t) 3 * D * D + (size_t) D * D + (size_t) 2 * I * D + (size_t) D * I;
    al1_off_ = block_n_ * g.layers;
    al2_off_ = al1_off_ + (size_t) g.out * D * M * M;
    const size_t host_n = al2_off_ + (size_t) g.out * g.out;
    if (cudaHostAlloc((void**) &host_, host_n * 2, cudaHostAllocDefault) != cudaSuccess) {
        host_ = nullptr;
        err = "vision: pinning " + std::to_string((host_n * 2) >> 20) + " MiB of host memory failed";
        return false;
    }
    std::vector<int64_t> s;
    for (int l = 0; l < g.layers; ++l) {
        const std::string B = "vision.blocks." + std::to_string(l) + ".";
        uint16_t* b = host_ + (size_t) l * block_n_;
        if (!read(B + "attn.wqkv.weight", s, b) || !read(B + "attn.wo.weight", s, b + (size_t) 3 * D * D) ||
            !read(B + "mlp.w1.weight", s, b + (size_t) 4 * D * D) ||
            !read(B + "mlp.w2.weight", s, b + (size_t) 4 * D * D + (size_t) 2 * I * D)) {
            err = "vision: block " + std::to_string(l) + ": read failed";
            return false;
        }
    }
    if (!read("aligner.w1.weight", s, host_ + al1_off_) || !read("aligner.w2.weight", s, host_ + al2_off_)) {
        err = "vision: the aligner: read failed";
        return false;
    }
    // the room an encode is handed, laid out once: the small weights first (copied in by every encode from their
    // pinned image here), then the work buffers - the order and sizes of the tower's own allocations before v1.1.31,
    // each 256-byte aligned, so every buffer and GEMM is as it was
    size_t off = 0;
    auto put = [&](size_t bytes) {
        const size_t o = off;
        off += (bytes + 255) / 256 * 256;
        return o;
    };
    lay_ = Lay{};
    lay_.pe_w = put((size_t) D * 3 * P * P * 2);
    lay_.pe_b = put((size_t) D * 2);
    lay_.norm = put((size_t) D * 2);
    lay_.al1_b = put((size_t) g.out * 2);
    lay_.al2_b = put((size_t) g.out * 2);
    for (int l = 0; l < g.layers; ++l) {
        lay_.n1.push_back(put((size_t) D * 2));
        lay_.n2.push_back(put((size_t) D * 2));
        lay_.bqkv.push_back(put((size_t) 3 * D * 2));
        lay_.bo.push_back(put((size_t) D * 2));
    }
    const int nf = hd / 4;   // the rotary's frequencies: theta ^ -(2i / (hd / 2)), hd / 4 of them
    lay_.inv_freq = put((size_t) nf * 4);
    lay_.pre = off;
    if (cudaHostAlloc((void**) &pre_host_, lay_.pre, cudaHostAllocDefault) != cudaSuccess) {
        pre_host_ = nullptr;
        err = "vision: pinning " + std::to_string(lay_.pre >> 10) + " KiB of host memory failed";
        return false;
    }
    std::memset(pre_host_, 0, lay_.pre);
    auto keep = [&](const std::string& name, size_t o) -> bool {
        std::vector<int64_t> sh;
        if (!read(name, sh, pre_host_ + o)) {
            err = "vision: " + name + ": read failed";
            return false;
        }
        return true;
    };
    bool ok = keep("vision.patch_embed.proj.weight", lay_.pe_w) && keep("vision.patch_embed.proj.bias", lay_.pe_b) &&
              keep("vision.norm.weight", lay_.norm) && keep("aligner.w1.bias", lay_.al1_b) &&
              keep("aligner.w2.bias", lay_.al2_b);
    for (int l = 0; l < g.layers && ok; ++l) {
        const std::string B = "vision.blocks." + std::to_string(l) + ".";
        ok = keep(B + "norm1.weight", lay_.n1[l]) && keep(B + "norm2.weight", lay_.n2[l]) &&
             keep(B + "attn.wqkv.bias", lay_.bqkv[l]) && keep(B + "attn.wo.bias", lay_.bo[l]);
    }
    if (!ok) return false;
    {
        std::vector<float> f(nf);
        for (int i = 0; i < nf; ++i) f[i] = 1.0f / std::pow(g.theta, (float) (2 * i) / (float) (hd / 2));
        std::memcpy(pre_host_ + lay_.inv_freq, f.data(), (size_t) nf * 4);
    }
    // the work buffers: the patch grid's rows whole (the residual, its norm, q / k / v), the GEMM outputs a piece of
    // rows at a time, the attention's scores a piece of queries at a time (~48 MB)
    const int L = cells;
    lay_.cells = cells;
    rb_ = 2048;
    qb_ = std::max(16, (int) ((48u << 20) / ((size_t) max_n_ * 4)) / 16 * 16);
    slot_n_ = std::max(block_n_, (size_t) 1 << 22);
    const size_t y_n = (size_t) rb_ * std::max({3 * D, 2 * I, D});
    const size_t qkv_n = std::max({(size_t) max_n_ * 3 * D,
                                   (size_t) max_n_ * 3 * P * P + ((size_t) max_n_ * 3 * P * P + 1) / 2,   // patches, pixels
                                   (size_t) L * D * M * M + (size_t) 2 * L * g.out});                      // the aligner's
    if ((size_t) L * g.out > y_n || (size_t) max_n_ * D > y_n) {
        err = "vision: work buffer sizes";
        return false;
    }
    lay_.x = put((size_t) max_n_ * D * 4);
    lay_.xn = put((size_t) max_n_ * D * 2);
    lay_.qkv = put(qkv_n * 2);
    lay_.y = put(y_n * 4);
    lay_.o = put((size_t) max_n_ * D * 2);
    lay_.mid = put((size_t) rb_ * I * 2);
    lay_.s = put((size_t) qb_ * max_n_ * 4);
    lay_.p = put((size_t) qb_ * max_n_ * 2);
    lay_.slot0 = put(slot_n_ * 2);
    lay_.slot1 = put(slot_n_ * 2);
    lay_.ws = put(kWs);
    room_ = off;
    host_b_ = host_n * 2 + lay_.pre;
    n1_.assign(g.layers, nullptr);
    n2_.assign(g.layers, nullptr);
    bqkv_.assign(g.layers, nullptr);
    bo_.assign(g.layers, nullptr);
    // (the cuBLAS handle and the two streams: on AMD made at the first picture - encode - not here: on ROCm a stream
    // takes one of the GPU's few hardware queues (GPU_MAX_HW_QUEUES, 4), and two made before the engine's own streams
    // moved those onto shared queues on this GPU - its prompt chunks ~25% slower with the tower loaded, no picture sent.
    // NVIDIA's streams take no such queue: made here, as before, so the handle's VRAM is taken before the plan)
#if !defined(MAYA_USE_HIP)
    if (!make_handles(blas_, st_, cs_, err)) return false;
#endif
    for (int i = 0; i < 2; ++i) {
        cudaEvent_t a = nullptr, b = nullptr;
        VK(cudaEventCreateWithFlags(&a, cudaEventDisableTiming));
        VK(cudaEventCreateWithFlags(&b, cudaEventDisableTiming));
        copied_[i] = a;
        used_[i] = b;
    }
    dev_ = device;
    return true;
}

bool VisionTower::encode(const uint8_t* rgb, int width, int height, uint8_t* room, std::vector<uint16_t>& rows,
                         int& n_h, int& n_w, std::string& err) {
    if (dev_ < 0) {
        err = "vision: not loaded";
        return false;
    }
    if (room == nullptr || ((uintptr_t) room & 255) != 0) {
        err = "vision: no room on the GPU for the picture";
        return false;
    }
    cudaSetDevice(dev_);
    // (load's note: on AMD made at the first picture, after the engine's streams)
    if ((blas_ == nullptr || st_ == nullptr || cs_ == nullptr) && !make_handles(blas_, st_, cs_, err)) return false;
    cur_ = room_;
    bool ok = false;
    const char* sc = std::getenv("MAYA_DS4_VISION_SPEED_CHECK");
    if (sc == nullptr || std::atoi(sc) == 0) {
        ok = run(rgb, width, height, room, rows, n_h, n_w, err);
    } else {
        const VisionSpeedChoice chosen = vision_speed_choice();
        vision_run_coverage = {};
        vision_check_cuda_status = vision_check_blas_status = 0;
        const double reference_start = vision_check_now_ms();
        {
            VisionSpeedScope reference({0, false}, 1);
            // These are the caller's live rows and geometry. Candidate never owns them.
            ok = run(rgb, width, height, room, rows, n_h, n_w, err);
        }
        const double reference_ms = vision_check_now_ms() - reference_start;
        const VisionRunCoverage reference_coverage = vision_run_coverage;
        const int reference_cuda_status = vision_check_cuda_status, reference_blas_status = vision_check_blas_status;
        std::vector<uint16_t> candidate_rows;
        int candidate_h = 0, candidate_w = 0;
        bool candidate_ok = false, candidate_attempted = false;
        std::string candidate_error;  // never logged, never assigned to the reference's err
        double candidate_ms = 0;
        VisionRunCoverage candidate_coverage;
        int work_sync_status = 0, copy_sync_status = 0;
        int candidate_cuda_status = 0, candidate_blas_status = 0;
        if (ok) {
            vision_run_coverage = {};
            vision_check_cuda_status = vision_check_blas_status = 0;
            const double candidate_start = vision_check_now_ms();
            {
                VisionSpeedScope candidate(chosen, 2);
                candidate_attempted = true;
                candidate_ok = run(rgb, width, height, room, candidate_rows, candidate_h, candidate_w, candidate_error);
            }
            // A candidate that returns before its final sync can still own queued work.
            // Drain both original streams before comparing or handing the room back.
            work_sync_status = (int) cudaStreamSynchronize((cudaStream_t) st_);
            copy_sync_status = (int) cudaStreamSynchronize((cudaStream_t) cs_);
            candidate_ms = vision_check_now_ms() - candidate_start;
            candidate_coverage = vision_run_coverage;
            candidate_cuda_status = vision_check_cuda_status;
            candidate_blas_status = vision_check_blas_status;
        }
        VisionSpanComparison compared;
        const bool comparable = ok && candidate_ok && work_sync_status == 0 && copy_sync_status == 0;
        if (comparable) compared = vision_compare_rows(rows, candidate_rows);
        else if (ok) {
            for (uint16_t v : rows) compared.reference_nonfinite += vision_bf16_nonfinite(v);
        }
        const int shape_mismatch = comparable && (n_h != candidate_h || n_w != candidate_w || rows.size() != candidate_rows.size());
        std::fprintf(stderr,
            "MAYA_VISION_SPEED_CHECK_NUMERIC reference_ok=%d candidate_attempted=%d candidate_ok=%d compared=%d live_reference=1 work_sync_status=%d copy_sync_status=%d reference_cuda_status=%d reference_blas_status=%d candidate_cuda_status=%d candidate_blas_status=%d width=%d height=%d patch=%d merge=%d patches=%zu grid_h=%d grid_w=%d candidate_grid_h=%d candidate_grid_w=%d dim=%d out=%d heads=%d layers=%d max_tokens=%d room_bytes=%zu reference_head_batch=%d reference_project_rows=%d candidate_head_batch=%d candidate_project_rows=%d reference_qb=%d candidate_qb=%d row_piece=%d row_tail=%zu reference_query_tail=%zu candidate_query_tail=%zu reference_min_group=%d reference_max_group=%d candidate_min_group=%d candidate_max_group=%d reference_attention_calls=%zu candidate_attention_calls=%zu reference_projection_calls=%zu candidate_projection_calls=%zu candidate_batched_groups=%zu candidate_scatter_calls=%zu reference_values=%zu candidate_values=%zu common_values=%zu bit_diffs=%zu unpaired_values=%zu shape_mismatch=%d reference_nonfinite=%zu candidate_nonfinite=%zu finite_pairs=%zu maxabs=%.9g reference_ms=%.3f candidate_ms=%.3f\n",
            (int) ok, (int) candidate_attempted, (int) candidate_ok, (int) comparable, work_sync_status, copy_sync_status,
            reference_cuda_status, reference_blas_status, candidate_cuda_status, candidate_blas_status,
            width, height, g_.patch, g_.merge, ok ? (size_t) (height / g_.patch) * (width / g_.patch) : 0,
            ok ? n_h : 0, ok ? n_w : 0, candidate_h, candidate_w, g_.dim, g_.out, g_.heads, g_.layers, g_.max_tokens, room_,
            reference_coverage.head_batch, reference_coverage.project_rows, chosen.head_batch, (int) chosen.project_rows,
            reference_coverage.qb, candidate_coverage.qb, rb_, ok ? (size_t) (height / g_.patch) * (width / g_.patch) % rb_ : 0,
            reference_coverage.qb > 0 ? (size_t) (height / g_.patch) * (width / g_.patch) % reference_coverage.qb : 0,
            candidate_coverage.qb > 0 ? (size_t) (height / g_.patch) * (width / g_.patch) % candidate_coverage.qb : 0,
            reference_coverage.min_group, reference_coverage.max_group, candidate_coverage.min_group, candidate_coverage.max_group,
            reference_coverage.attention_calls, candidate_coverage.attention_calls, reference_coverage.projection_calls,
            candidate_coverage.projection_calls, candidate_coverage.batched_groups, candidate_coverage.scatter_calls,
            ok ? rows.size() : 0, candidate_ok ? candidate_rows.size() : 0, compared.common, compared.bit_diffs, compared.unpaired,
            shape_mismatch, compared.reference_nonfinite, compared.candidate_nonfinite, compared.finite_pairs, compared.maxabs,
            reference_ms, candidate_ms);
        // Record the candidate comparison and continue with the reference result.
        // Discard all candidate rows; the reference's result, geometry and err remain live.
        if (!candidate_ok || work_sync_status != 0 || copy_sync_status != 0) cudaGetLastError();
    }
    // every copy and kernel of this encode done before the room goes back to its owner (one that failed half way too)
    cudaStreamSynchronize((cudaStream_t) st_);
    cudaStreamSynchronize((cudaStream_t) cs_);
    if (!ok) cudaGetLastError();
    cur_ = 0;
    pe_w_ = pe_b_ = norm_ = al1_b_ = al2_b_ = nullptr;
    rgb_ = nullptr;
    patch_ = xn_ = qkv_ = o_ = mid_ = p_ = un_ = a16_ = outb_ = nullptr;
    x_ = y_ = s_ = inv_freq_ = nullptr;
    slot_[0] = slot_[1] = nullptr;
    ws_ = nullptr;
    return ok;
}

bool VisionTower::run(const uint8_t* rgb, int width, int height, uint8_t* room, std::vector<uint16_t>& rows, int& n_h,
                      int& n_w, std::string& err) {
    const VisionGeo& g = g_;
    const int D = g.dim, I = g.inter, P = g.patch, M = g.merge, hd = D / g.heads, H3 = 3 * D;
    if (width <= 0 || height <= 0 || width % P != 0 || height % P != 0) {
        err = "vision: an image of " + std::to_string(width) + " x " + std::to_string(height) +
              " pixels (both sides must be multiples of " + std::to_string(P) + ")";
        return false;
    }
    const int gh = height / P, gw = width / P, N = gh * gw;
    n_h = cdiv(gh, M);
    n_w = cdiv(gw, M);
    const int L = n_h * n_w;
    if (N > max_n_ || n_h * (n_w + 1) + 2 > g.max_tokens) {
        err = "vision: an image of " + std::to_string(width) + " x " + std::to_string(height) + " pixels is more than " +
              std::to_string(g.max_tokens) + " image tokens";
        return false;
    }
    cudaSetDevice(dev_);
    cublasHandle_t h = (cublasHandle_t) blas_;
    cudaStream_t s = (cudaStream_t) st_, cs = (cudaStream_t) cs_;
    // the room laid out (load's lay_), the small weights copied in ahead of every kernel on s, cuBLAS's workspace
    auto at = [room](size_t o) { return room + o; };
    pe_w_ = (uint16_t*) at(lay_.pe_w), pe_b_ = (uint16_t*) at(lay_.pe_b), norm_ = (uint16_t*) at(lay_.norm);
    al1_b_ = (uint16_t*) at(lay_.al1_b), al2_b_ = (uint16_t*) at(lay_.al2_b);
    for (int l = 0; l < g.layers; ++l) {
        n1_[l] = (uint16_t*) at(lay_.n1[l]), n2_[l] = (uint16_t*) at(lay_.n2[l]);
        bqkv_[l] = (uint16_t*) at(lay_.bqkv[l]), bo_[l] = (uint16_t*) at(lay_.bo[l]);
    }
    inv_freq_ = (float*) at(lay_.inv_freq);
    x_ = (float*) at(lay_.x), xn_ = (uint16_t*) at(lay_.xn), qkv_ = (uint16_t*) at(lay_.qkv), y_ = (float*) at(lay_.y);
    o_ = (uint16_t*) at(lay_.o), mid_ = (uint16_t*) at(lay_.mid), s_ = (float*) at(lay_.s), p_ = (uint16_t*) at(lay_.p);
    slot_[0] = (uint16_t*) at(lay_.slot0), slot_[1] = (uint16_t*) at(lay_.slot1);
    ws_ = at(lay_.ws);
    patch_ = qkv_;   // (before block 0's qkv)
    rgb_ = (uint8_t*) (qkv_ + (size_t) max_n_ * 3 * P * P);
    un_ = qkv_;      // (after the last block's attention)
    a16_ = un_ + (size_t) lay_.cells * D * M * M;
    outb_ = a16_ + (size_t) lay_.cells * g.out;
    VisionPhases phases;
    const size_t setup_phase = phases.begin("setup", s);
    VK(cudaMemcpyAsync(room, pre_host_, lay_.pre, cudaMemcpyHostToDevice, s));
    VB(cublasSetWorkspace(h, ws_, kWs));
    phases.end(setup_phase, s);
    // the weights in the order the encode takes them: the blocks, then the aligner's in pieces of a slot
    std::vector<Piece> pcs;
    for (int l = 0; l < g.layers; ++l) pcs.push_back({host_ + (size_t) l * block_n_, block_n_});
    const int in1 = D * M * M, r1 = (int) std::min<size_t>(g.out, slot_n_ / in1), r2 = (int) std::min<size_t>(g.out, slot_n_ / g.out);
    for (int o0 = 0; o0 < g.out; o0 += r1)
        pcs.push_back({host_ + al1_off_ + (size_t) o0 * in1, (size_t) std::min(r1, g.out - o0) * in1});
    for (int o0 = 0; o0 < g.out; o0 += r2)
        pcs.push_back({host_ + al2_off_ + (size_t) o0 * g.out, (size_t) std::min(r2, g.out - o0) * g.out});
    auto fetch = [&](size_t i) -> bool {
        const int k = (int) (i % 2);
        VK(cudaStreamWaitEvent(cs, (cudaEvent_t) used_[k], 0));
        const size_t cp = phases.begin("copy", cs);
        VK(cudaMemcpyAsync(slot_[k], pcs[i].host, pcs[i].n * 2, cudaMemcpyHostToDevice, cs));
        phases.end(cp, cs);
        if (phases.on) phases.copy_bytes += pcs[i].n * 2;
        VK(cudaEventRecord((cudaEvent_t) copied_[k], cs));
        return true;
    };
    size_t pi = 0;   // the piece being used
    auto take = [&]() -> const uint16_t* {   // the next piece's slot, once its copy is in (the one after it started)
        const int k = (int) (pi % 2);
        if (pi + 1 < pcs.size() && !fetch(pi + 1)) return nullptr;
        const size_t wait = phases.begin("copy_wait", s);
        if (cudaStreamWaitEvent(s, (cudaEvent_t) copied_[k], 0) != cudaSuccess) {
            err = "vision: waiting for a weight copy failed";
            return nullptr;
        }
        phases.end(wait, s);
        return slot_[k];
    };
    auto done = [&]() {   // the piece's work is queued: its slot is free once that ran
        cudaEventRecord((cudaEvent_t) used_[pi % 2], s);
        ++pi;
    };
    if (!fetch(0)) return false;

    const size_t patch_phase = phases.begin("patch", s);
    // the patches
    VK(cudaMemcpyAsync(rgb_, rgb, (size_t) N * 3 * P * P, cudaMemcpyHostToDevice, s));
    patchify_kernel<<<N, 3 * P * P, 0, s>>>(rgb_, width, gw, P, patch_);
    if (!gemm(h, pe_w_, 3 * P * P, patch_, 3 * P * P, x_, CUDA_R_32F, D, N, 3 * P * P, D, 1.0f, err)) return false;
    add_rows_kernel<<<N, kT, 0, s>>>(x_, nullptr, 0, pe_b_, D);

    phases.end(patch_phase, s);
    const VisionSpeedChoice selected_speed = vision_speed_choice();
    const int head_batch_mode = selected_speed.head_batch;
    const bool batch_heads = head_batch_mode != 0;
    const bool repack_heads = head_batch_mode == 2;
    const bool project_rows = selected_speed.project_rows;
    // Both flags default off. Physical capacities are those of the original lay_.s/p;
    // y_ already holds max_n_*D FP32 values (checked at load), so packed BF16 O fits.
    // Mode 2: original S+P are one FP32 score scratch; dead y_ stores
    // BF16 probabilities; dead xn_ stores packed BF16 O. All live Q/K/V
    // remain in qkv_, and the original full o_ remains the destination.
    const size_t score_elems = repack_heads ? (lay_.slot0 - lay_.s) / sizeof(float) : (size_t) qb_ * max_n_;
    const size_t prob_elems = repack_heads ? (lay_.o - lay_.y) / sizeof(uint16_t) : (size_t) qb_ * max_n_;
    const size_t packed_elems = repack_heads ? (lay_.qkv - lay_.xn) / sizeof(uint16_t) : (lay_.o - lay_.y) / sizeof(uint16_t);
    uint16_t* work_p = repack_heads ? reinterpret_cast<uint16_t*>(y_) : p_;
    size_t attention_calls = 0, projection_calls = 0, batched_groups = 0, scatter_calls = 0;
    int min_group = g.heads, max_group = 0;
    const float scale = 1.0f / std::sqrt((float) hd);
    const int native_qb = (int) std::max<size_t>(1, std::min<size_t>((size_t) N, (size_t) qb_ * max_n_ / (size_t) N));
    const size_t planned_heads = std::min({(size_t) g.heads, score_elems / N, prob_elems / N, packed_elems / hd});
    const int qb = repack_heads ? (int) std::min({(size_t) N, score_elems / planned_heads / N,
                            prob_elems / planned_heads / N, packed_elems / planned_heads / hd}) : native_qb;
    for (int l = 0; l < g.layers; ++l) {
        const uint16_t* wqkv = take();
        if (wqkv == nullptr) return false;
        const uint16_t *wo = wqkv + (size_t) H3 * D, *w1 = wo + (size_t) D * D, *w2 = w1 + (size_t) 2 * I * D;
        const size_t qkv_phase = phases.begin("qkv", s);
        rmsnorm_kernel<<<N, kT, 0, s>>>(x_, n1_[l], D, g.eps, xn_);
        for (int r0 = 0; r0 < N; r0 += rb_) {
            const int nr = std::min(rb_, N - r0);
            if (!gemm(h, wqkv, D, xn_ + (size_t) r0 * D, D, y_, CUDA_R_32F, H3, nr, D, H3, 1.0f, err)) return false;
            qkv_rope_kernel<<<nr, kT, 0, s>>>(y_, bqkv_[l], r0, gw, inv_freq_, g.heads, hd, qkv_);
        }
        phases.end(qkv_phase, s);
        const size_t attn_phase = phases.begin("attention_projection", s);
        for (int q0 = 0; q0 < N; q0 += qb) {
            const int nq = std::min(qb, N - q0);
            const float one = 1.0f, zero = 0.0f;
            // Mode 1 keeps native query pieces. Mode 2 derives the piece size
            // from scratch that is dead during attention. Head dimension stays.
            const int group = batch_heads ? (int) std::min({(size_t) g.heads,
                    score_elems / ((size_t) nq * N), prob_elems / ((size_t) nq * N),
                    packed_elems / ((size_t) nq * hd)}) : 1;
            uint16_t* output = o_ + (project_rows ? (size_t) q0 * D : 0);
            for (int hh = 0; hh < g.heads;) {
                const int nh = std::min(group, g.heads - hh);
                min_group = std::min(min_group, nh);
                max_group = std::max(max_group, nh);
                if (nh == 1) {
                    // This is the original pair of GEMMs, unchanged strides/types.
                    VB(cublasGemmEx(h, CUBLAS_OP_T, CUBLAS_OP_N, N, nq, hd, &scale, qkv_ + D + hh * hd, CUDA_R_16BF, H3,
                                    qkv_ + (size_t) q0 * H3 + hh * hd, CUDA_R_16BF, H3, &zero, s_, CUDA_R_32F, N,
                                    CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
                    softmax_kernel<<<nq, kSmT, 0, s>>>(s_, N, work_p);
                    VB(cublasGemmEx(h, CUBLAS_OP_N, CUBLAS_OP_N, hd, nq, N, &one, qkv_ + 2 * D + hh * hd, CUDA_R_16BF, H3,
                                    work_p, CUDA_R_16BF, N, &zero, output + hh * hd, CUDA_R_16BF, D, CUBLAS_COMPUTE_32F,
                                    CUBLAS_GEMM_DEFAULT));
                } else {
                    const long long plane = (long long) nq * N;
                    // The BF16 packed output is contiguous per head, so no overlapping
                    // strided-batch destinations or writes into another head's padding.
                    uint16_t* packed = repack_heads ? xn_ : reinterpret_cast<uint16_t*>(y_);
                    VB(cublasGemmStridedBatchedEx(h, CUBLAS_OP_T, CUBLAS_OP_N, N, nq, hd, &scale,
                            qkv_ + D + hh * hd, CUDA_R_16BF, H3, (long long) hd,
                            qkv_ + (size_t) q0 * H3 + hh * hd, CUDA_R_16BF, H3, (long long) hd,
                            &zero, s_, CUDA_R_32F, N, plane, nh, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
                    softmax_heads_kernel<<<dim3(nq, nh), kSmT, 0, s>>>(s_, N, work_p, nq);
                    VB(cublasGemmStridedBatchedEx(h, CUBLAS_OP_N, CUBLAS_OP_N, hd, nq, N, &one,
                            qkv_ + 2 * D + hh * hd, CUDA_R_16BF, H3, (long long) hd,
                            work_p, CUDA_R_16BF, N, plane, &zero, packed, CUDA_R_16BF, hd,
                            (long long) hd * nq, nh, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
                    const size_t elems = (size_t) nh * nq * hd;
                    scatter_head_rows_kernel<<<(unsigned) ((elems + kT - 1) / kT), kT, 0, s>>>(
                            packed, nq, hd, nh, D, output + hh * hd);
                    ++batched_groups;
                    ++scatter_calls;
                }
                attention_calls += 2;
                hh += nh;
            }
            if (!project_rows) {
                if (!gemm(h, wo, D, o_, D, y_, CUDA_R_32F, D, nq, D, D, 1.0f, err)) return false;
                add_rows_kernel<<<nq, kT, 0, s>>>(x_ + (size_t) q0 * D, y_, D, bo_[l], D);
                ++projection_calls;
            }
        }
        if (project_rows) {
            for (int r0 = 0; r0 < N; r0 += rb_) {
                const int nr = std::min(rb_, N - r0);
                if (!gemm(h, wo, D, o_ + (size_t) r0 * D, D, y_, CUDA_R_32F, D, nr, D, D, 1.0f, err)) return false;
                add_rows_kernel<<<nr, kT, 0, s>>>(x_ + (size_t) r0 * D, y_, D, bo_[l], D);
                ++projection_calls;
            }
        }
        phases.end(attn_phase, s);
        const size_t mlp_phase = phases.begin("mlp", s);
        rmsnorm_kernel<<<N, kT, 0, s>>>(x_, n2_[l], D, g.eps, xn_);
        for (int r0 = 0; r0 < N; r0 += rb_) {
            const int nr = std::min(rb_, N - r0);
            if (!gemm(h, w1, D, xn_ + (size_t) r0 * D, D, y_, CUDA_R_32F, 2 * I, nr, D, 2 * I, 1.0f, err)) return false;
            silu_mul_kernel<<<dim3(cdiv(I, kT), nr), kT, 0, s>>>(y_, I, mid_);
            if (!gemm(h, w2, I, mid_, I, y_, CUDA_R_32F, D, nr, I, D, 1.0f, err)) return false;
            add_rows_kernel<<<nr, kT, 0, s>>>(x_ + (size_t) r0 * D, y_, D, nullptr, D);
        }
        phases.end(mlp_phase, s);
        done();
    }
    const size_t aligner_phase = phases.begin("aligner", s);
    rmsnorm_kernel<<<N, kT, 0, s>>>(x_, norm_, D, g.eps, xn_);

    // the aligner
    unfold_kernel<<<L, kT, 0, s>>>(xn_, gh, gw, M, D, n_w, un_);
    for (int o0 = 0; o0 < g.out; o0 += r1) {
        const uint16_t* w = take();
        if (w == nullptr) return false;
        if (!gemm(h, w, in1, un_, in1, y_ + o0, CUDA_R_32F, g.out, L, in1, std::min(r1, g.out - o0), 1.0f, err))
            return false;
        done();
    }
    bias_act_kernel<<<dim3(cdiv(g.out, kT), L), kT, 0, s>>>(y_, al1_b_, g.out, 1, a16_);
    for (int o0 = 0; o0 < g.out; o0 += r2) {
        const uint16_t* w = take();
        if (w == nullptr) return false;
        if (!gemm(h, w, g.out, a16_, g.out, y_ + o0, CUDA_R_32F, g.out, L, g.out, std::min(r2, g.out - o0), 1.0f, err))
            return false;
        done();
    }
    bias_act_kernel<<<dim3(cdiv(g.out, kT), L), kT, 0, s>>>(y_, al2_b_, g.out, 0, outb_);
    phases.end(aligner_phase, s);
    rows.resize((size_t) L * g.out);
    const size_t d2h_phase = phases.begin("d2h", s);
    VK(cudaMemcpyAsync(rows.data(), outb_, rows.size() * 2, cudaMemcpyDeviceToHost, s));
    phases.end(d2h_phase, s);
    VK(cudaStreamSynchronize(s));
    VK(cudaGetLastError());
    vision_run_coverage = {head_batch_mode, (int) project_rows, qb, native_qb, min_group, max_group,
                           attention_calls, projection_calls, batched_groups, scatter_calls};
    const char* diag = std::getenv("MAYA_DS4_VISION_PHASES");
    if (diag != nullptr && std::atoi(diag) != 0)
        std::fprintf(stderr, "MAYA_VISION_NEXT_NUMERIC check_role=%d head_batch=%d project_rows=%d qb=%d native_qb=%d attention_calls=%zu projection_calls=%zu batched_groups=%zu scatter_calls=%zu\n",
                     vision_speed_check_role, head_batch_mode, (int) project_rows, qb, native_qb, attention_calls, projection_calls, batched_groups, scatter_calls);
    phases.report(N, L, qb, rb_, D, g.heads, g.layers, room_);
    return true;
}

}  // namespace maya::ds4
