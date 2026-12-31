// Project Maya - qwen4moe
//
// gpu/q4_vision.cu - the Qwen3-VL vision tower on the GPU: the picture to the rows the CPU tower (q4_vision.cpp)
// computes, with the matmuls on cuBLAS. The pipeline shape - a room arena the encode takes and gives back, the
// tower's weights streamed from the mmproj file's mapped bytes one block at a time (nothing of it is kept in VRAM
// between pictures), tiled full attention, the merger reading the merge-ordered patches as [rows][4*width] - follows
// src/ling/ling_vision.cu, the GPU tower of the same graph in another engine; the graph, the rounding decisions and
// every geometry check are q4_vision.h's and q4_mmproj's.
//
// Where the arithmetic differs from the CPU path, on purpose: activations are FP32 with the GEMM inputs at the
// working dtype (BF16 on a GPU that has it, else FP16) - the rounding llama.cpp's CPU backend applies to a BF16
// weight's matmul, which is what an mmproj of BF16 weights gets there too; GELU is the tanh form without ggml's F16
// table; the patch conv reads FP32 pixels rather than F16-rounded ones. The rope is the CPU path's own: its
// vision_rope_cache builds the cos/sin of every patch on the host and the kernel only applies them, so the rotation
// is the same arithmetic at the same values. The rows therefore sit near the CPU tower's - the distance every GPU
// tower in Maya keeps from its CPU one - and tests/qwen4moe/test_vision.cpp's part oracle stays the CPU path's.
//
// A tensor of any type but BF16, F32 or F16 (a quantised mmproj) makes the encode return false and the CPU path run.

#include "q4_vision.h"

#include <cmath>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include "q4_gguf.h"
#include "q4_mmproj.h"

namespace q4 {

#define VQ(call)                                                                                   \
    do {                                                                                           \
        const cudaError_t e_ = (call);                                                             \
        if (e_ != cudaSuccess) {                                                                   \
            err = std::string("vision gpu: ") + #call + ": " + cudaGetErrorString(e_);             \
            return false;                                                                          \
        }                                                                                          \
    } while (0)
#define VB(call)                                                                                   \
    do {                                                                                           \
        const cublasStatus_t b_ = (call);                                                          \
        if (b_ != CUBLAS_STATUS_SUCCESS) {                                                         \
            err = std::string("vision gpu: ") + #call + ": cublas " + std::to_string((int) b_);    \
            return false;                                                                          \
        }                                                                                          \
    } while (0)
// The same check where returning is not an option (a void helper): the error is said, the caller's next check
// (the rows' download below) catches a failure that matters.
#define VQV(call)                                                                                  \
    do {                                                                                           \
        const cudaError_t e_ = (call);                                                             \
        if (e_ != cudaSuccess) {                                                                   \
            err = std::string("vision gpu: ") + #call + ": " + cudaGetErrorString(e_);             \
        }                                                                                          \
    } while (0)

namespace {

using bf16_t = __nv_bfloat16;

constexpr size_t kScoreBudget = (size_t) 256 << 20;  // <= 256 MiB of attention scores held at once (the room's
                                                      // biggest piece at the largest pictures; the cards have room)
constexpr int    kFfnChunk    = 2048;               // the MLP's rows a pass
constexpr size_t kCublasWs    = (size_t) 16 << 20;  // cuBLAS's workspace

inline size_t align256(size_t n) { return (n + 255u) & ~size_t(255u); }

// The three tensor types the GEMMs read (cuBLAS takes BF16, FP16 and FP32; a quantised weight would have to be
// decoded to run, and an mmproj that quantises its tower is left to the CPU path).
inline bool type_ok(uint32_t t) { return t == T_F32 || t == T_F16 || t == T_BF16; }

// A tensor's elements in the file's own order (ne[0] contiguous) as FP32; false for a type the GEMMs cannot take.
bool read_f32(const gguf_tensor * t, std::vector<float> & out) {
    if (!t) {
        out.clear();
        return true;
    }
    const size_t n = (size_t) t->nelements();
    out.resize(n);
    switch (t->type) {
    case T_F32:
        std::memcpy(out.data(), t->data, n * sizeof(float));
        break;
    case T_BF16: {
        const bf16_t * s = (const bf16_t *) t->data;
        for (size_t i = 0; i < n; ++i) out[i] = __bfloat162float(s[i]);
        break;
    }
    case T_F16: {
        const __half * s = (const __half *) t->data;
        for (size_t i = 0; i < n; ++i) out[i] = __half2float(s[i]);
        break;
    }
    default:
        return false;
    }
    return true;
}

inline uint16_t work_bits_host(float v, bool out_bf16) {
    if (out_bf16) {
        const bf16_t t = __float2bfloat16(v);
        uint16_t     u;
        std::memcpy(&u, &t, sizeof(u));
        return u;
    }
    const __half h = __float2half_rn(v);
    uint16_t     u;
    std::memcpy(&u, &h, sizeof(u));
    return u;
}

__device__ __forceinline__ uint16_t work_bits_dev(float v, int out_bf16) {
    if (out_bf16) {
        const bf16_t t = __float2bfloat16(v);
        return *(uint16_t *) &t;
    }
    const __half h = __float2half_rn(v);
    return *(uint16_t *) &h;
}

__device__ __forceinline__ float gelu_tanh_dev(float x) {
    return 0.5f * x * (1.0f + tanhf(0.79788456080286536f * (x + 0.044715f * x * x * x)));
}

__device__ __forceinline__ float warp_sum_v(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

__device__ __forceinline__ float warp_max_v(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}

__device__ float block_sum_v(float v, float *red) {
    v = warp_sum_v(v);
    const int    lane = threadIdx.x & 31, w = threadIdx.x >> 5;
    if (lane == 0) red[w] = v;
    __syncthreads();
    float s = 0.0f;
    const int nw = (int) (blockDim.x >> 5);
    for (int i = 0; i < nw; ++i) s += red[i];
    __syncthreads();
    return s;
}

// The pixels of one patch, normalised, into the patch matrix's K order: t * (3 * ps * ps) + c * (ps * ps) + row * ps
// + col - the mmproj's decoded patch kernels' own row order (channel, row, column), the two temporal slots side by
// side, so one GEMM against [W0 | W1] is the CPU path's dot(x, W0) + dot(x, W1). A still picture repeats frame 0 in
// both slots, as the CPU path does; a video pair puts frame 0 and frame 1 through the two slots. One block per patch
// slot, ps * ps threads: one thread per pixel of the patch, writing its 3 channels x 2 slots.
__global__ void patch_pack_kernel(const uint8_t *__restrict__ rgb0, const uint8_t *__restrict__ rgb1, int Hp, int Wp,
                                  int mw, int ps, int video, float m0, float m1, float m2, float s0, float s1,
                                  float s2, uint16_t *__restrict__ out, int out_bf16) {
    const int p   = blockIdx.x;
    const int tid = threadIdx.x;
    const int pp  = ps * ps;
    if (tid >= pp) return;
    const int sub = p & 3;
    const int blk = p >> 2;
    const int bx  = blk % mw;
    const int by  = blk / mw;
    const int sy  = sub >> 1;
    const int sx  = sub & 1;
    const int y   = (by * 2 + sy) * ps + tid / ps;
    const int x   = (bx * 2 + sx) * ps + tid % ps;
    const float mean[3] = {m0, m1, m2};
    const float invs[3] = {1.0f / s0, 1.0f / s1, 1.0f / s2};
    for (int t = 0; t < 2; ++t) {
        const uint8_t *rgb = (t == 0 || !video) ? rgb0 : rgb1;
        const uint8_t *px  = rgb + ((size_t) y * Wp + x) * 3;
        uint16_t      *dst = out + (size_t) p * (2 * 3 * pp) + (size_t) t * (3 * pp);
        for (int c = 0; c < 3; ++c) {
            const float v = ((float) px[c] * (1.0f / 255.0f) - mean[c]) * invs[c];
            dst[(size_t) c * pp + tid] = work_bits_dev(v, out_bf16);
        }
    }
}

// A staged GEMM weight whose type is not the working dtype, converted in place is not possible (the sizes differ),
// so: the file's bytes copied to a scratch area, this kernel to the working area the GEMM reads. src_type is the
// file's type id (T_F32, T_F16 or T_BF16 - type_ok() admitted it).
__global__ void convert_weights_kernel(const void *__restrict__ src, uint16_t *__restrict__ dst, size_t n,
                                       int src_type, int out_bf16) {
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float v;
    if (src_type == T_F32) {
        v = ((const float *) src)[i];
    } else if (src_type == T_BF16) {
        v = __bfloat162float(((const bf16_t *) src)[i]);
    } else {
        v = __half2float(((const __half *) src)[i]);
    }
    dst[i] = work_bits_dev(v, out_bf16);
}

// The patch embedding's bias and the position embedding's bilinear sample, added to one patch's row. The patch slots
// are in the merge order (p = ((by * mw + bx) * 2 + sy) * 2 + sx), so slot p's patch is at (py, px) = (by * 2 + sy,
// bx * 2 + sx) - the same decode the rope cache and the attention use. The learned grid is resampled to the patch
// grid with align-corners bilinear weights, as ggml's upscale (the CPU path's vision_resize_grid_bilinear) and the
// HF interpolator do; the FP32 pos file's rows are [grid_side * grid_side][D], position y * grid_side + x.
__global__ void add_bias_pos_kernel(float *__restrict__ x, const float *__restrict__ bias,
                                    const float *__restrict__ pos, int N, int D, int gh, int gw, int mw,
                                    int grid_side) {
    const int p   = blockIdx.x;
    const int sub = p & 3;
    const int blk = p >> 2;
    const int bx  = blk % mw;
    const int by  = blk / mw;
    const int py  = by * 2 + (sub >> 1);
    const int px  = bx * 2 + (sub & 1);

    const float hf = (gh > 1) ? ((float) py * (float) (grid_side - 1) / (float) (gh - 1)) : 0.0f;
    const float wf = (gw > 1) ? ((float) px * (float) (grid_side - 1) / (float) (gw - 1)) : 0.0f;
    const int   h0 = (int) floorf(hf);
    const int   w0 = (int) floorf(wf);
    const int   h1 = min(h0 + 1, grid_side - 1);
    const int   w1 = min(w0 + 1, grid_side - 1);
    const float dh = hf - (float) h0;
    const float dw = wf - (float) w0;
    const float w11 = dh * dw;
    const float w10 = dh - w11;
    const float w01 = dw - w11;
    const float w00 = 1.0f - dh - w01;

    const float *e00 = pos + (size_t) (h0 * grid_side + w0) * D;
    const float *e01 = pos + (size_t) (h0 * grid_side + w1) * D;
    const float *e10 = pos + (size_t) (h1 * grid_side + w0) * D;
    const float *e11 = pos + (size_t) (h1 * grid_side + w1) * D;
    float       *row = x + (size_t) p * D;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        const float pe = w00 * e00[d] + w01 * e01[d] + w10 * e10[d] + w11 * e11[d];
        row[d] = row[d] + bias[d] + pe;
    }
}

// LayerNorm of N rows of D, FP32 in, the working dtype out (what a GEMM reads); w and b are never null (the caller
// stages ones and zeros for tensors the mmproj does not carry, as layer_norm_row treats a null).
__global__ void layernorm_kernel(const float *__restrict__ x, const float *__restrict__ w,
                                 const float *__restrict__ b, int D, float eps, uint16_t *__restrict__ y16,
                                 int out_bf16) {
    __shared__ float red[16];
    const float    *r = x + (size_t) blockIdx.x * D;
    float           s = 0.0f;
    for (int i = threadIdx.x; i < D; i += blockDim.x) s += r[i];
    const float mean = block_sum_v(s, red) / (float) D;
    float       q    = 0.0f;
    for (int i = threadIdx.x; i < D; i += blockDim.x) {
        const float d = r[i] - mean;
        q += d * d;
    }
    const float inv = rsqrtf(block_sum_v(q, red) / (float) D + eps);
    uint16_t   *dst = y16 + (size_t) blockIdx.x * D;
    for (int i = threadIdx.x; i < D; i += blockDim.x) {
        dst[i] = work_bits_dev((r[i] - mean) * inv * w[i] + b[i], out_bf16);
    }
}

// The same LayerNorm, FP32 out (the optional pre-LN, which feeds another LayerNorm, not a GEMM).
__global__ void layernorm_f32_kernel(const float *__restrict__ x, const float *__restrict__ w,
                                     const float *__restrict__ b, int D, float eps) {
    __shared__ float red[16];
    float           *r = (float *) x + (size_t) blockIdx.x * D;
    float            s = 0.0f;
    for (int i = threadIdx.x; i < D; i += blockDim.x) s += r[i];
    const float mean = block_sum_v(s, red) / (float) D;
    float       q    = 0.0f;
    for (int i = threadIdx.x; i < D; i += blockDim.x) {
        const float d = r[i] - mean;
        q += d * d;
    }
    const float inv = rsqrtf(block_sum_v(q, red) / (float) D + eps);
    for (int i = threadIdx.x; i < D; i += blockDim.x) {
        r[i] = (r[i] - mean) * inv * w[i] + b[i];
    }
}

// QKV [N][3*D] + bias split into Q, K, V [H][N][HD] (FP32), with the vision rope applied to Q and K: the pair (i,
// i + HD/2) of every head rotated by the cos/sin the host built with the CPU path's own vision_rope_cache for this
// patch slot (rope[p * HD + 2i], rope[p * HD + 2i + 1]) - the same rotation as the CPU path's, x[ic] = x0 * cs -
// x1 * sn, x[ic + half] = x0 * sn + x1 * cs. V is not rotated. One block per (patch slot, head), HD threads.
__global__ void qkv_split_rope_kernel(const float *__restrict__ qkv, const float *__restrict__ bias,
                                      const float *__restrict__ rope, int N, int H, int HD, int mw,
                                      float *__restrict__ Q, float *__restrict__ K, float *__restrict__ V) {
    const int p   = blockIdx.x;
    const int h   = blockIdx.y;
    const int tid = threadIdx.x;
    if (tid >= HD) return;
    const int D    = H * HD;
    const int half = HD >> 1;

    const size_t dst_off = ((size_t) h * N + p) * HD;
    const float *src     = qkv + (size_t) p * 3 * D;

    V[dst_off + tid] = src[2 * D + h * HD + tid] + bias[2 * D + h * HD + tid];

    if (tid < half) {
        const float c = rope[(size_t) p * HD + 2 * tid];
        const float s = rope[(size_t) p * HD + 2 * tid + 1];
        const float q0 = src[0 * D + h * HD + tid] + bias[0 * D + h * HD + tid];
        const float q1 = src[0 * D + h * HD + tid + half] + bias[0 * D + h * HD + tid + half];
        Q[dst_off + tid]        = q0 * c - q1 * s;
        Q[dst_off + tid + half] = q0 * s + q1 * c;
        const float k0 = src[1 * D + h * HD + tid] + bias[1 * D + h * HD + tid];
        const float k1 = src[1 * D + h * HD + tid + half] + bias[1 * D + h * HD + tid + half];
        K[dst_off + tid]        = k0 * c - k1 * s;
        K[dst_off + tid + half] = k0 * s + k1 * c;
    }
}

// Row-wise softmax in place over S [H * BQ][N].
__global__ void softmax_rows_kernel(float *__restrict__ S, int N) {
    __shared__ float red[16];
    float           *row = S + (size_t) blockIdx.x * N;
    float            mx  = -INFINITY;
    for (int j = threadIdx.x; j < N; j += blockDim.x) mx = fmaxf(mx, row[j]);
    mx = warp_max_v(mx);
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5;
    if (lane == 0) red[w] = mx;
    __syncthreads();
    if (threadIdx.x == 0) {
        float m = red[0];
        const int nw = (int) (blockDim.x >> 5);
        for (int i = 1; i < nw; ++i) m = fmaxf(m, red[i]);
        red[0] = m;
    }
    __syncthreads();
    const float m = red[0];
    float       sm = 0.0f;
    for (int j = threadIdx.x; j < N; j += blockDim.x) {
        const float v = expf(row[j] - m);
        row[j]        = v;
        sm += v;
    }
    const float inv = 1.0f / block_sum_v(sm, red);
    for (int j = threadIdx.x; j < N; j += blockDim.x) row[j] *= inv;
}

// The attention output [H][BQ][HD] (FP32) transposed into the working dtype at rows [q0 .. q0+BQ) - [BQ][H*HD].
__global__ void attn_out_to_work_kernel(const float *__restrict__ O, int H, int BQ, int HD, uint16_t *__restrict__ dst,
                                        int out_bf16) {
    const int    q = blockIdx.x;
    const int    D = H * HD;
    uint16_t    *out_row = dst + (size_t) q * D;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        const int h = d / HD;
        const int c = d - h * HD;
        out_row[d] = work_bits_dev(O[((size_t) h * BQ + q) * HD + c], out_bf16);
    }
}

__global__ void add_bias_res_kernel(float *__restrict__ x, const float *__restrict__ y, const float *__restrict__ b,
                                    size_t total, int D) {
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < total) x[i] += y[i] + b[i % (size_t) D];
}

__global__ void add_bias_inplace_kernel(float *__restrict__ y, const float *__restrict__ b, size_t total, int D) {
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < total) y[i] += b[i % (size_t) D];
}

// bias then the tanh GELU, FP32 in, the working dtype out (the MLP's and the merger's).
__global__ void gelu_tanh_bias_kernel(const float *__restrict__ in, const float *__restrict__ b, size_t total, int W,
                                      uint16_t *__restrict__ out16, int out_bf16) {
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < total) out16[i] = work_bits_dev(gelu_tanh_dev(in[i] + b[i % (size_t) W]), out_bf16);
}

}  // namespace

bool vision_encode_gpu(const vision_gpu_request & rq, vision_output & out, std::string & err) {
    const mmproj_hparams & hp = rq.mp.hp();
    const mmproj_tensors & w  = rq.mp.w();

    // --- geometry (the CPU path's checks; a picture the tower cannot take leaves it to the CPU path to say so) ----
    const int E   = (int) hp.n_embd;
    const int F   = (int) hp.n_ff;
    const int H   = (int) hp.n_head;
    const int HD  = (int) hp.d_head;
    const int ps  = (int) hp.patch_size;
    const int G   = (int) hp.n_pos_side;
    const int Hm  = (int) hp.n_mm_hidden;
    const int OD  = (int) hp.n_out;
    const int NL  = (int) hp.n_layer;
    if (E <= 0 || F <= 0 || H <= 0 || HD <= 0 || ps <= 0 || G <= 0 || Hm <= 0 || OD <= 0 || NL <= 0 ||
        w.layers.size() != (size_t) NL || (size_t) H * HD != (size_t) E) {
        err = "the tower's geometry is not one this encoder reads";
        return false;
    }
    const rgb_image & f0 = rq.frames[0];
    const int        Wh  = f0.width;
    const int        Hp  = f0.height;
    if (Wh <= 0 || Hp <= 0 || Wh % (ps * 2) != 0 || Hp % (ps * 2) != 0 ||
        f0.rgb.size() != (size_t) Wh * Hp * 3) {
        err = "the picture's sides are not positive multiples of the patch x merge";
        return false;
    }
    const int   gx = Wh / ps;
    const int   gy = Hp / ps;
    const int   mw = gx / 2;
    const int   mh = gy / 2;
    const int64_t N = (int64_t) gx * gy;
    const int64_t R = (int64_t) mw * mh;
    if (N <= 0 || R <= 0 || rq.n_frames < 1 || rq.n_frames > 2) {
        return false;
    }
    if (rq.n_frames == 2) {
        const rgb_image & f1 = rq.frames[1];
        if (f1.width != Wh || f1.height != Hp || f1.rgb.size() != (size_t) Wh * Hp * 3) {
            err = "the video pair's frames are not the same size as the first";
            return false;
        }
    }

    // --- the working dtype: BF16 where the GPU has it, FP16 below sm_80 (as the other engines' towers do) ---------
#if defined(MAYA_USE_HIP) || defined(Q4_WITH_HIP)
    // ROCm builds take the FP16 path's cuBLAS types, as ling's do (hipBLAS's BF16 support varies by card).
    const bool out_bf16 = false;
#else
    int cc_maj = 8;
    VQ(cudaDeviceGetAttribute(&cc_maj, cudaDevAttrComputeCapabilityMajor, rq.gpu_device));
    const bool out_bf16 = cc_maj >= 8;
#endif

    // --- every tensor the GEMMs read must be one cuBLAS takes; the rest is decoded to FP32 on the host -------------
    for (int i = 0; i < NL; ++i) {
        const mmproj_layer &L = w.layers[(size_t) i];
        const gguf_tensor  *qs[4] = {L.qkv_w, L.o_w, L.up_w, L.down_w};
        for (const gguf_tensor *t : qs) {
            if (!t || !type_ok(t->type)) {
                err = "a block's GEMM weight is missing or not BF16, F32 or FP16";
                return false;
            }
        }
    }
    if (!w.mm0_w || !w.mm2_w || !type_ok(w.mm0_w->type) || !type_ok(w.mm2_w->type)) {
        err = "the merger's weights are missing or not BF16, F32 or FP16";
        return false;
    }
    const gguf_tensor * small_ts[4];  // patch kernels, bias, position grid - all decoded to FP32
    small_ts[0] = w.patch_w0;
    small_ts[1] = w.patch_w1;
    small_ts[2] = w.patch_b;
    small_ts[3] = w.pos_embd;
    for (size_t i = 0; i < 4; ++i) {
        if (!small_ts[i] || !type_ok(small_ts[i]->type)) {
            err = "the patch or position tensors are missing or not BF16, F32 or FP16";
            return false;
        }
    }

    // host-side FP32 copies of the small tensors (the patch kernels' two temporal slices, the bias, the position
    // grid, the merger's LN and biases); null tensors become the ones/zeros layer_norm_row and add_bias use for them
    std::vector<float> pw0, pw1, patch_b, pos_f32, pre_w, pre_b, post_w, post_b, mm0_b, mm2_b;
    if (!read_f32(w.patch_w0, pw0) || !read_f32(w.patch_w1, pw1) || !read_f32(w.patch_b, patch_b) ||
        !read_f32(w.pos_embd, pos_f32) || !read_f32(w.pre_ln_w, pre_w) || !read_f32(w.pre_ln_b, pre_b) ||
        !read_f32(w.post_ln_w, post_w) || !read_f32(w.post_ln_b, post_b) || !read_f32(w.mm0_b, mm0_b) ||
        !read_f32(w.mm2_b, mm2_b)) {
        err = "a small tensor could not be read as FP32";
        return false;
    }
    const size_t K = (size_t) 3 * ps * ps;  // one temporal slice's patch-kernel row: channel, row, column
    if (pw0.size() != (size_t) E * K || pw1.size() != (size_t) E * K || patch_b.size() != (size_t) E ||
        pos_f32.size() != (size_t) G * G * E) {
        err = "the patch or position tensors are not the shapes the tower reads";
        return false;
    }
    auto ones = [](size_t n) { return std::vector<float>(n, 1.0f); };
    auto zeros = [](size_t n) { return std::vector<float>(n, 0.0f); };
    if (pre_w.empty() != pre_b.empty()) {
        if (pre_w.empty()) pre_w = ones((size_t) E); else pre_b = zeros((size_t) E);
    }
    if (post_w.empty() != post_b.empty()) {
        if (post_w.empty()) post_w = ones((size_t) E); else post_b = zeros((size_t) E);
    }
    // (after the padding above, pre_w / post_w non-empty ⇔ the mmproj carried that LayerNorm)
    const bool have_post = !post_w.empty() || !post_b.empty();

    // the patch GEMM's weight: the two temporal slices side by side, [E][2K], at the working dtype - one GEMM
    // against it is the CPU path's dot(x, W0) + dot(x, W1) over the doubled frame
    std::vector<uint16_t> pww((size_t) E * 2 * K);
    for (size_t e = 0; e < (size_t) E; ++e) {
        for (size_t k = 0; k < K; ++k) {
            pww[e * 2 * K + k]         = work_bits_host(pw0[e * K + k], out_bf16);
            pww[e * 2 * K + K + k]     = work_bits_host(pw1[e * K + k], out_bf16);
        }
    }

    // the rope: the CPU path's own table per patch slot, in the merge order (vision_rope_cache is the oracle's
    // arithmetic; N slots x HD floats, built serially - tens of milliseconds against a seconds-long encode)
    std::vector<float> rope((size_t) N * HD);
    for (int py = 0; py < gy; ++py) {
        for (int px = 0; px < gx; ++px) {
            const int64_t i = vision_patch_index(px, py, gx);
            vision_rope_cache(py, px, HD, rope.data() + (size_t) i * HD);
        }
    }

    // per-block FP32 vectors (LN weights and biases; a tensor the file does not carry becomes ones/zeros)
    struct BlockF32 {
        std::vector<float> ln1_w, ln1_b, ln2_w, ln2_b, qkv_b, o_b, up_b, down_b;
    };
    std::vector<BlockF32> bf((size_t) NL);
    for (int i = 0; i < NL; ++i) {
        const mmproj_layer & L  = w.layers[(size_t) i];
        BlockF32            & fb = bf[(size_t) i];
        if (!read_f32(L.ln1_w, fb.ln1_w) || !read_f32(L.ln1_b, fb.ln1_b) || !read_f32(L.ln2_w, fb.ln2_w) ||
            !read_f32(L.ln2_b, fb.ln2_b) || !read_f32(L.qkv_b, fb.qkv_b) || !read_f32(L.o_b, fb.o_b) ||
            !read_f32(L.up_b, fb.up_b) || !read_f32(L.down_b, fb.down_b)) {
            err = "a block's LN or bias tensor could not be read as FP32";
            return false;
        }
        if (fb.ln1_w.empty() != fb.ln1_b.empty()) { if (fb.ln1_w.empty()) fb.ln1_w = ones((size_t) E); else fb.ln1_b = zeros((size_t) E); }
        if (fb.ln2_w.empty() != fb.ln2_b.empty()) { if (fb.ln2_w.empty()) fb.ln2_w = ones((size_t) E); else fb.ln2_b = zeros((size_t) E); }
        if (fb.qkv_b.empty()) fb.qkv_b = zeros((size_t) 3 * E);
        if (fb.o_b.empty()) fb.o_b = zeros((size_t) E);
        if (fb.up_b.empty()) fb.up_b = zeros((size_t) F);
        if (fb.down_b.empty()) fb.down_b = zeros((size_t) E);
    }
    if (mm0_b.empty()) mm0_b = zeros((size_t) Hm);
    if (mm2_b.empty()) mm2_b = zeros((size_t) OD);

    // --- the room: everything one encode takes at once, allocated in one piece and given back with it --------------
    const int64_t BQ = std::max<int64_t>(1, std::min<int64_t>(N, std::min<int64_t>(512, (int64_t) (kScoreBudget / ((size_t) H * (size_t) N * 4)))));
    // The staging areas hold one phase's GEMM weights at a time - a block's four (the merger's two), each in its own
    // slot, all of them live until the phase's last GEMM has run - so the areas are sized for a phase's total, the
    // largest of the block phase and the merger phase. q4_mmproj checked every block's tensors to the same shapes.
    size_t     wtmp_total = 0, wwork_total = 0;
    size_t     f32_total = (patch_b.size() + pos_f32.size() + rope.size()) * 4u;
    auto       phase_add = [](size_t & raw, size_t & work, const gguf_tensor * t) {
        raw += (size_t) t->nelements() * (t->type == T_F32 ? 4u : 2u);
        work += (size_t) t->nelements() * 2u;
    };
    for (int i = 0; i < NL; ++i) {
        const mmproj_layer & L = w.layers[(size_t) i];
        size_t               raw = 0, work = 0;
        phase_add(raw, work, L.qkv_w);
        phase_add(raw, work, L.o_w);
        phase_add(raw, work, L.up_w);
        phase_add(raw, work, L.down_w);
        wtmp_total  = std::max(wtmp_total, raw);
        wwork_total = std::max(wwork_total, work);
        f32_total += ((size_t) 4 * E + 3 * E + E + F + E) * 4u;  // the block's LN weights and biases, all of them
    }
    {
        size_t raw = 0, work = 0;
        phase_add(raw, work, w.mm0_w);
        phase_add(raw, work, w.mm2_w);
        wtmp_total  = std::max(wtmp_total, raw);
        wwork_total = std::max(wwork_total, work);
    }
    f32_total += ((size_t) 2 * E + Hm + OD) * 4u;  // the merger's LN and biases
    if (!pre_w.empty()) f32_total += pre_w.size() * 4u + pre_b.size() * 4u;
    if (!post_w.empty()) f32_total += post_w.size() * 4u + post_b.size() * 4u;

    size_t need = kCublasWs;
    need += align256((size_t) rq.n_frames * Hp * Wh * 3);   // the pictures
    need += align256((size_t) N * E * 4);                   // x, FP32
    need += align256((size_t) N * 2 * K * 2);               // x16: the patch matrix, then LN outputs (wider than D)
    need += align256(pww.size() * 2u);                      // the patch GEMM's weight
    need += align256(wtmp_total);                           // a phase's weights' file bytes, staged in slots
    need += align256(wwork_total);                          // ... and their working-dtype copies
    need += align256(f32_total);                            // LN weights, biases, pos, rope
    need += align256((size_t) N * 3 * E * 4);               // qkv
    need += align256((size_t) N * E * 4) * 3;               // Q, K, V: separate buffers - the split writes another
                                                            // layout over the qkv bytes in place, and blocks run in
                                                            // any order, so one block's rows would race another's
    need += align256((size_t) H * BQ * N * 4);              // the score tile
    need += align256((size_t) H * BQ * HD * 4);             // the attention output tile
    need += align256((size_t) kFfnChunk * F * 4);           // the MLP's middle
    need += align256((size_t) kFfnChunk * F * 2);
    need += align256((size_t) kFfnChunk * E * 4);
    need += align256((size_t) R * Hm * 4);                  // the merger's hidden
    need += align256((size_t) R * Hm * 2);
    need += align256((size_t) R * OD * 4);                  // ... and the rows
    need += 1u << 16;  // the 256-byte alignment of every take() and ftake() slot, 27 blocks' worth of them

    VQ(cudaSetDevice(rq.gpu_device));
    uint8_t *owned = nullptr;
    bool      borrowed = false;
    if (g_vision_room.acquire) {  // borrow the room from the backend: it lends the VRAM the expert tiers staged in
        owned = g_vision_room.acquire(rq.gpu_device, need);
        borrowed = (owned != nullptr);
    }
    if (owned == nullptr) {
        const cudaError_t e_ = cudaMalloc((void **) &owned, need);
        if (e_ != cudaSuccess) {
            err = "vision gpu: no memory for a room of " + std::to_string(need) + " bytes: " +
                  cudaGetErrorString(e_);
            return false;
        }
    }

    struct Cleanup {
        uint8_t     *mem  = nullptr;
        cublasHandle_t blas = nullptr;
        cudaStream_t s    = nullptr;
        bool          borrowed = false;  // the room came from the backend's provider: hand it back, don't cudaFree
        int           dev = 0;
        size_t        need = 0;
        ~Cleanup() {
            if (blas != nullptr) cublasDestroy(blas);
            if (s != nullptr) cudaStreamDestroy(s);
            if (mem != nullptr) {
                if (borrowed && g_vision_room.release) {
                    g_vision_room.release(dev, mem, need);
                } else {
                    cudaFree(mem);
                }
            }
        }
    } cl;
    cl.mem = owned;
    cl.borrowed = borrowed;
    cl.dev = rq.gpu_device;
    cl.need = need;
    VQ(cudaStreamCreateWithFlags(&cl.s, cudaStreamNonBlocking));
    VB(cublasCreate(&cl.blas));
    VB(cublasSetStream(cl.blas, cl.s));

    size_t off = 0;
    auto   take = [&](size_t bytes) -> uint8_t * {
        uint8_t *ptr = owned + off;
        off += align256(bytes);
        return ptr;
    };

    const cudaDataType_t gemm_dt = out_bf16 ? CUDA_R_16BF : CUDA_R_16F;
#if !(defined(MAYA_USE_HIP) || defined(Q4_WITH_HIP))
    const cublasComputeType_t attn_compute = out_bf16 ? CUBLAS_COMPUTE_32F_FAST_TF32 : CUBLAS_COMPUTE_32F;
    uint8_t                *ws_ptr         = take(kCublasWs);
    VB(cublasSetWorkspace(cl.blas, ws_ptr, kCublasWs));
    if (out_bf16) VB(cublasSetMathMode(cl.blas, CUBLAS_TF32_TENSOR_OP_MATH));
#else
    const cublasComputeType_t attn_compute = CUBLAS_COMPUTE_32F;
    uint8_t                *ws_ptr         = take(kCublasWs);
    VB(cublasSetWorkspace(cl.blas, ws_ptr, kCublasWs));
#endif

    uint8_t     *d_rgb0 = take((size_t) Hp * Wh * 3);
    uint8_t     *d_rgb1 = rq.n_frames == 2 ? take((size_t) Hp * Wh * 3) : nullptr;
    float       *d_x    = (float *) take((size_t) N * E * 4);
    uint16_t    *d_x16  = (uint16_t *) take((size_t) N * 2 * K * 2);
    uint16_t    *d_pww  = (uint16_t *) take(pww.size() * 2u);
    uint8_t     *d_wtmp = take(wtmp_total);
    uint16_t    *d_wwork = (uint16_t *) take(wwork_total);
    uint8_t     *d_f32  = take(f32_total);
    float       *d_qkv  = (float *) take((size_t) N * 3 * E * 4);
    float       *d_Q    = (float *) take((size_t) N * E * 4);
    float       *d_K    = (float *) take((size_t) N * E * 4);
    float       *d_V    = (float *) take((size_t) N * E * 4);
    float       *d_S    = (float *) take((size_t) H * BQ * N * 4);
    float       *d_O    = (float *) take((size_t) H * BQ * HD * 4);
    float       *d_mid  = (float *) take((size_t) kFfnChunk * F * 4);
    uint16_t    *d_mid16 = (uint16_t *) take((size_t) kFfnChunk * F * 2);
    float       *d_mlp   = (float *) take((size_t) kFfnChunk * E * 4);
    float       *d_hid   = (float *) take((size_t) R * Hm * 4);
    uint16_t    *d_hid16 = (uint16_t *) take((size_t) R * Hm * 2);
    float       *d_rows  = (float *) take((size_t) R * OD * 4);

    // the FP32 staging area: patch bias, position grid, rope, then per block and the merger's vectors as they come
    size_t        foff = 0;
    auto          ftake = [&](size_t bytes) -> float * {
        float *ptr = (float *) (d_f32 + foff);
        foff += align256(bytes);
        return ptr;
    };
    auto upload_f32 = [&](float *dst, const std::vector<float> & v) {
        if (!v.empty()) {
            VQV(cudaMemcpyAsync(dst, v.data(), v.size() * sizeof(float), cudaMemcpyHostToDevice, cl.s));
        }
    };
    float *d_patch_b = ftake(patch_b.size() * 4);
    float *d_pos     = ftake(pos_f32.size() * 4);
    float *d_rope    = ftake(rope.size() * 4);
    upload_f32(d_patch_b, patch_b);
    upload_f32(d_pos, pos_f32);
    upload_f32(d_rope, rope);
    float *d_pre_w  = nullptr;
    float *d_pre_b  = nullptr;
    float *d_post_w = nullptr;
    float *d_post_b = nullptr;
    if (!pre_w.empty()) {
        d_pre_w = ftake(pre_w.size() * 4);
        d_pre_b = ftake(pre_b.size() * 4);
        upload_f32(d_pre_w, pre_w);
        upload_f32(d_pre_b, pre_b);
    }
    if (have_post) {
        d_post_w = ftake(post_w.size() * 4);
        d_post_b = ftake(post_b.size() * 4);
        upload_f32(d_post_w, post_w);
        upload_f32(d_post_b, post_b);
    }
    float *d_mm0_b = ftake(mm0_b.size() * 4);
    float *d_mm2_b = ftake(mm2_b.size() * 4);
    upload_f32(d_mm0_b, mm0_b);
    upload_f32(d_mm2_b, mm2_b);

    // row-major Y[M, N_out] (FP32) = X[M, K] (working dtype) @ W[N_out, K]^T (working dtype): the file's weights
    // are n_out contiguous rows of n_in values (the GGUF order wview reads), so they stage as they are. The algo is
    // cuBLAS' default, as maya-hy4's tower uses: a BF16 GEMM asked for DEFAULT_TENSOR_OP comes back NOT_SUPPORTED.
    auto gemm_work = [&](const uint16_t *X, const uint16_t *W, int M, int N_out, int Kk, float *Y) -> bool {
        const float          alpha = 1.0f, beta = 0.0f;
        const cublasStatus_t st   = cublasGemmEx(cl.blas, CUBLAS_OP_T, CUBLAS_OP_N, N_out, M, Kk, &alpha, W, gemm_dt,
                                                 Kk, X, gemm_dt, Kk, &beta, Y, CUDA_R_32F, N_out, CUBLAS_COMPUTE_32F,
                                                 CUBLAS_GEMM_DEFAULT);
        if (st != CUBLAS_STATUS_SUCCESS) {
            err = "vision gpu: cublasGemmEx: " + std::to_string((int) st);
            return false;
        }
        return true;
    };
    // A phase's weight stager: each GEMM weight of the phase gets its own slot in the scratch area (the file's
    // bytes) and, when its type is not the working dtype, its own slot in the working area (the converted copy the
    // GEMM reads). The phase's offsets are function-scope - a factory returning a lambda that captured its own
    // locals by reference would read them after the factory returned - and each phase resets them before its first
    // weight. nullptr on a failed copy (the caller falls back to the CPU path).
    size_t stage_roff = 0, stage_woff = 0;
    auto   stage_weight = [&](const gguf_tensor * t) -> const uint16_t * {
        const size_t n   = (size_t) t->nelements();
        const size_t raw = n * (t->type == T_F32 ? 4u : 2u);
        uint8_t     *rslot = d_wtmp + stage_roff;
        stage_roff += align256(raw);
        const cudaError_t e_ = cudaMemcpyAsync(rslot, t->data, raw, cudaMemcpyHostToDevice, cl.s);
        if (e_ != cudaSuccess) {
            err = "vision gpu: cudaMemcpyAsync for " + t->name + ": " + cudaGetErrorString(e_);
            return nullptr;
        }
        if (t->type == (out_bf16 ? T_BF16 : T_F16)) {
            return (const uint16_t *) rslot;  // already the working dtype
        }
        uint16_t *wslot = d_wwork + stage_woff;
        stage_woff += align256(n * 2u);
        convert_weights_kernel<<<(unsigned) ((n + 255) / 256), 256, 0, cl.s>>>(rslot, wslot, n, (int) t->type,
                                                                               out_bf16 ? 1 : 0);
        return wslot;
    };

    // 1. the pictures, the patch embedding, the position embedding -------------------------------------------------
    VQ(cudaMemcpyAsync(d_rgb0, f0.rgb.data(), (size_t) Hp * Wh * 3, cudaMemcpyHostToDevice, cl.s));
    if (rq.n_frames == 2) {
        VQ(cudaMemcpyAsync(d_rgb1, rq.frames[1].rgb.data(), (size_t) Hp * Wh * 3, cudaMemcpyHostToDevice, cl.s));
    }
    patch_pack_kernel<<<(unsigned) N, (unsigned) (ps * ps), 0, cl.s>>>(
        d_rgb0, d_rgb1 ? d_rgb1 : d_rgb0, Hp, Wh, mw, ps, rq.n_frames == 2 ? 1 : 0, hp.image_mean[0],
        hp.image_mean[1], hp.image_mean[2], hp.image_std[0], hp.image_std[1], hp.image_std[2], d_x16,
        out_bf16 ? 1 : 0);
    VQ(cudaMemcpyAsync(d_pww, pww.data(), pww.size() * 2u, cudaMemcpyHostToDevice, cl.s));
    if (!gemm_work(d_x16, d_pww, (int) N, E, (int) (2 * K), d_x)) {
        return false;
    }
    add_bias_pos_kernel<<<(unsigned) N, 256, 0, cl.s>>>(d_x, d_patch_b, d_pos, (int) N, E, gy, gx, mw, G);
    if (d_pre_w) {
        layernorm_f32_kernel<<<(unsigned) N, 256, 0, cl.s>>>(d_x, d_pre_w, d_pre_b, E, hp.eps);
        // (a pre-LN the file carries with only one of weight and bias: the padding above staged the other)
    }

    // 2. the blocks ------------------------------------------------------------------------------------------------
    const float attn_scale = 1.0f / sqrtf((float) HD);
    for (int il = 0; il < NL; ++il) {
        const mmproj_layer & L = w.layers[(size_t) il];
        BlockF32            & fb = bf[(size_t) il];

        float *b_ln1_w = ftake(fb.ln1_w.size() * 4);
        float *b_ln1_b = ftake(fb.ln1_b.size() * 4);
        float *b_ln2_w = ftake(fb.ln2_w.size() * 4);
        float *b_ln2_b = ftake(fb.ln2_b.size() * 4);
        float *b_qkv_b = ftake(fb.qkv_b.size() * 4);
        float *b_o_b   = ftake(fb.o_b.size() * 4);
        float *b_up_b  = ftake(fb.up_b.size() * 4);
        float *b_down_b = ftake(fb.down_b.size() * 4);
        upload_f32(b_ln1_w, fb.ln1_w);
        upload_f32(b_ln1_b, fb.ln1_b);
        upload_f32(b_ln2_w, fb.ln2_w);
        upload_f32(b_ln2_b, fb.ln2_b);
        upload_f32(b_qkv_b, fb.qkv_b);
        upload_f32(b_o_b, fb.o_b);
        upload_f32(b_up_b, fb.up_b);
        upload_f32(b_down_b, fb.down_b);

        stage_roff = 0;
        stage_woff = 0;
        const uint16_t *wqkv  = stage_weight(L.qkv_w);
        const uint16_t *wo    = stage_weight(L.o_w);
        const uint16_t *wup   = stage_weight(L.up_w);
        const uint16_t *wdown = stage_weight(L.down_w);
        if (!wqkv || !wo || !wup || !wdown) {
            return false;
        }

        layernorm_kernel<<<(unsigned) N, 256, 0, cl.s>>>(d_x, b_ln1_w, b_ln1_b, E, hp.eps, d_x16,
                                                         out_bf16 ? 1 : 0);
        if (!gemm_work(d_x16, wqkv, (int) N, 3 * E, E, d_qkv)) {
            return false;
        }
        qkv_split_rope_kernel<<<dim3((unsigned) N, (unsigned) H), 128, 0, cl.s>>>(d_qkv, b_qkv_b, d_rope, (int) N, H,
                                                                                  HD, mw, d_Q, d_K, d_V);
        const float beta0 = 0.0f, alpha1 = 1.0f;
        for (int64_t q0 = 0; q0 < N; q0 += BQ) {
            const int bq = (int) std::min<int64_t>(BQ, N - q0);
            VB(cublasGemmStridedBatchedEx(
                cl.blas, CUBLAS_OP_T, CUBLAS_OP_N, (int) N, bq, HD, &attn_scale, d_K, CUDA_R_32F, HD,
                (long long) N * HD, d_Q + (size_t) q0 * HD, CUDA_R_32F, HD, (long long) N * HD, &beta0, d_S,
                CUDA_R_32F, (int) N, (long long) bq * N, H, attn_compute, CUBLAS_GEMM_DEFAULT));
            softmax_rows_kernel<<<(unsigned) (H * bq), 256, 0, cl.s>>>(d_S, (int) N);
            VB(cublasGemmStridedBatchedEx(
                cl.blas, CUBLAS_OP_N, CUBLAS_OP_N, HD, bq, (int) N, &alpha1, d_V, CUDA_R_32F, HD, (long long) N * HD,
                d_S, CUDA_R_32F, (int) N, (long long) bq * N, &beta0, d_O, CUDA_R_32F, HD, (long long) bq * HD, H,
                attn_compute, CUBLAS_GEMM_DEFAULT));
            attn_out_to_work_kernel<<<(unsigned) bq, 256, 0, cl.s>>>(d_O, H, bq, HD, d_x16 + (size_t) q0 * E,
                                                                     out_bf16 ? 1 : 0);
        }
        if (!gemm_work(d_x16, wo, (int) N, E, E, d_qkv)) {
            return false;
        }
        const size_t tot = (size_t) N * E;
        add_bias_res_kernel<<<(unsigned) ((tot + 255) / 256), 256, 0, cl.s>>>(d_x, d_qkv, b_o_b, tot, E);

        layernorm_kernel<<<(unsigned) N, 256, 0, cl.s>>>(d_x, b_ln2_w, b_ln2_b, E, hp.eps, d_x16, out_bf16 ? 1 : 0);
        for (int64_t r0 = 0; r0 < N; r0 += kFfnChunk) {
            const int nr = (int) std::min<int64_t>(kFfnChunk, N - r0);
            if (!gemm_work(d_x16 + (size_t) r0 * E, wup, nr, F, E, d_mid)) {
                return false;
            }
            const size_t nmid = (size_t) nr * F;
            gelu_tanh_bias_kernel<<<(unsigned) ((nmid + 255) / 256), 256, 0, cl.s>>>(d_mid, b_up_b, nmid, F, d_mid16,
                                                                                     out_bf16 ? 1 : 0);
            if (!gemm_work(d_mid16, wdown, nr, E, F, d_mlp)) {
                return false;
            }
            const size_t nout = (size_t) nr * E;
            add_bias_res_kernel<<<(unsigned) ((nout + 255) / 256), 256, 0, cl.s>>>(d_x + (size_t) r0 * E, d_mlp,
                                                                                   b_down_b, nout, E);
        }
    }

    // 3. the merger: the LN over the ViT width (when the file carries one), then the merge-ordered patches read as
    //    [rows][4*width] - four consecutive slots are one 2x2 window - through mm.0, the GELU, mm.2 -------------
    if (have_post) {
        layernorm_kernel<<<(unsigned) N, 256, 0, cl.s>>>(d_x, d_post_w, d_post_b, E, hp.eps, d_x16,
                                                         out_bf16 ? 1 : 0);
    } else {
        convert_weights_kernel<<<(unsigned) ((N * E + 255) / 256), 256, 0, cl.s>>>(d_x, d_x16, (size_t) N * E, T_F32,
                                                                                  out_bf16 ? 1 : 0);
    }
    stage_roff = 0;
    stage_woff = 0;
    const uint16_t *wmm0 = stage_weight(w.mm0_w);
    const uint16_t *wmm2 = stage_weight(w.mm2_w);
    if (!wmm0 || !wmm2) {
        return false;
    }
    if (!gemm_work(d_x16, wmm0, (int) R, Hm, 4 * E, d_hid)) {
        return false;
    }
    {
        const size_t n = (size_t) R * Hm;
        gelu_tanh_bias_kernel<<<(unsigned) ((n + 255) / 256), 256, 0, cl.s>>>(d_hid, d_mm0_b, n, Hm, d_hid16,
                                                                              out_bf16 ? 1 : 0);
    }
    if (!gemm_work(d_hid16, wmm2, (int) R, OD, Hm, d_rows)) {
        return false;
    }
    {
        const size_t n = (size_t) R * OD;
        add_bias_inplace_kernel<<<(unsigned) ((n + 255) / 256), 256, 0, cl.s>>>(d_rows, d_mm2_b, n, OD);
    }

    // 4. the rows and their positions --------------------------------------------------------------------------------
    out.embd.resize((size_t) R * OD);
    VQ(cudaMemcpyAsync(out.embd.data(), d_rows, (size_t) R * OD * sizeof(float), cudaMemcpyDeviceToHost, cl.s));
    VQ(cudaStreamSynchronize(cl.s));

    out.width  = Wh;
    out.height = Hp;
    out.nx     = mw;
    out.ny     = mh;
    out.n_embd = OD;
    out.p0     = rq.p0;
    out.n_pos  = vision_text_advance(mw, mh);
    out.pos.resize((size_t) R * 4);
    vision_text_positions(mw, mh, rq.p0, out.pos.data());
    return true;
}

}  // namespace q4
