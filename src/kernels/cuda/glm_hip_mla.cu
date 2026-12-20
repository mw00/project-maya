// src/kernels/cuda/glm_hip_mla.cu - HIP-only RDNA3 WMMA MLA split attention, LDS-cached mla_out, and wide BF16 router GEMV.
// Identical per-token math for T = 1 and T = 2..4 so --draft off == MTP_FIXED=0 == MTP_FIXED=2 bit-for-bit.
#if defined(MAYA_USE_HIP)

#include "maya/kernels/glm_hip_mla.hpp"
#include "maya/kernels/rdna_wmma.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <cuda_fp16.h>
#include <mutex>

namespace maya::kernels::glm_hip_mla {
namespace {

constexpr int kChunk = 32;
constexpr int kKv = 512;
constexpr int kLat8Stride = 544; // 512 int8 + 16 __half scales
constexpr int kCombMax = 256;

struct block_q8_1_mla {
    __half2 ds;
    int8_t qs[32];
};
static_assert(sizeof(block_q8_1_mla) == 36, "block_q8_1 size");

struct MlaBatchDesc {
    const int* cells[4];
    int n_sel[4];
};

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

__device__ __forceinline__ float warp_max(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}

__device__ __forceinline__ void q8_1_store_warp(float v, block_q8_1_mla* dst, int lane) {
    const float amax = warp_max(fabsf(v));
    const float sum = warp_sum(v);
    const float d = fminf(amax / 127.0f, 65504.0f);
    const int8_t q = amax == 0.0f ? 0 : (int8_t) fmaxf(-127.0f, fminf(127.0f, roundf(v / d)));
    dst->qs[lane] = q;
    if (lane == 0) dst->ds = make_half2(d, fmaxf(-65504.0f, fminf(65504.0f, sum)));
}

// RDNA3 FP16 WMMA MLA split kernel: 1 block = (1 chunk of 32 cells, 16 heads, 1 token).
// Identical arithmetic for T=1 and T=2..4 -> 0-ULP bit-exact across draft modes.
// Uses 26 KB LDS (fits 2 blocks/WGP) and 2 x 16-cell online-softmax WMMA steps (zero re-reads).
__global__ void __launch_bounds__(256)
mla_split_wmma_hip_kernel(const float* __restrict__ q_abs, int64_t q_stride,
                          const uint16_t* __restrict__ lat, MlaBatchDesc desc,
                          int n_head, float scale,
                          float* __restrict__ part, int64_t part_tok_stride, bool q8) {
#if defined(MAYA_RDNA_WMMA)
    using namespace maya::kernels;
    constexpr int SL_LD = 520;
    __shared__ __align__(16) _Float16 sl[16][SL_LD];       // 16.6 KB
    __shared__ __align__(16) _Float16 p_sm[16][16];        // 0.5 KB
    __shared__ float scores[8][16][16];                    // 8.0 KB
    __shared__ float qi[8][16];                            // 0.5 KB
    __shared__ float sm[16], denom[16], rescale[16];
    __shared__ int s_cell[16];

    const int b = (int) blockIdx.x;
    const int h0 = (int) blockIdx.y * 16;
    const int t = (int) blockIdx.z;
    const int tid = (int) threadIdx.x;
    const int lane = tid & 31, wave = tid >> 5, l16 = lane & 15, hi = lane >> 4;

    const int ns_tok = desc.n_sel[t];
    const int s_base = b * kChunk;
    if (s_base >= ns_tok) return;
    const int* cl = desc.cells[t];

    // Power-of-2 per-(wave, head) scaling of F32 q_abs -> FP16 (matches mla_attn_wmma2_kernel)
    const float* qr = q_abs + (size_t) t * (size_t) q_stride + (size_t) (h0 + l16) * kKv + wave * 64;
    float mx = 0.0f;
#pragma unroll
    for (int k = 0; k < 64; ++k) mx = fmaxf(mx, fabsf(qr[k]));
    int ex = 0;
    if (mx > 0.0f) { frexpf(mx, &ex); ex = max(-60, min(60, 14 - ex)); }
    const float f = ldexpf(1.0f, ex);
    if (hi == 0) qi[wave][l16] = ldexpf(1.0f, -ex);
    wmma_h16 qf[4];
#pragma unroll
    for (int k = 0; k < 4; ++k)
#pragma unroll
        for (int j = 0; j < 16; ++j) qf[k][j] = (_Float16) (qr[16 * k + j] * f);

    wmma_f8 acc[4] = {};
    if (tid < 16) { sm[tid] = -INFINITY; denom[tid] = 0.0f; }

    const uint8_t* lat8 = (const uint8_t*) lat;
#pragma unroll
    for (int cs = 0; cs < 2; ++cs) {
        const int s0 = s_base + cs * 16;
        if (s0 >= ns_tok) break;
        __syncthreads();
        if (tid < 16) s_cell[tid] = (s0 + tid < ns_tok) ? cl[s0 + tid] : -1;
        __syncthreads();

        // Coalesced staging of 16 x 512 latents into sl[16][520]
        if (q8) {
            for (int task = wave; task < 16 * 16; task += 8) {
                const int r = task >> 4;
                const int g = task & 15;
                const int cell = s_cell[r];
                _Float16 hv = (_Float16) 0.0f;
                if (cell >= 0) {
                    const uint8_t* rec = lat8 + (size_t) kLat8Stride * (size_t) cell;
                    const float sc = __half2float(((const __half*) (rec + kKv))[g]);
                    const int8_t qv = ((const int8_t*) rec)[(g << 5) + lane];
                    hv = (_Float16) ((float) qv * sc);
                }
                sl[r][(g << 5) + lane] = hv;
            }
        } else {
            for (int i = tid; i < 16 * 64; i += 256) {
                const int r = i >> 6, c8 = i & 63;
                const int cell = s_cell[r];
                *(uint4*) (&sl[r][c8 * 8]) = cell < 0 ? make_uint4(0u, 0u, 0u, 0u)
                                                      : *(const uint4*) (lat + (size_t) cell * kKv + c8 * 8);
            }
        }
        __syncthreads();

        wmma_f8 dot = {};
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const wmma_h16 bk = *(const wmma_h16*) (&sl[l16][wave * 64 + 16 * k]);
            dot = wmma_f16(qf[k], bk, dot);
        }
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int row = wmma_row(i, hi);
            scores[wave][row][l16] = dot[i] * qi[wave][row];
        }
        __syncthreads();

        const int r = tid >> 4, col = tid & 15;
        float v = 0.0f;
#pragma unroll
        for (int w = 0; w < 8; ++w) v += scores[w][r][col];
        v = (s_cell[col] >= 0) ? (v * scale) : -INFINITY;
        float m = v;
#pragma unroll
        for (int o = 8; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
        const float old_m = sm[r], new_m = fmaxf(old_m, m);
        const float p = (v == -INFINITY) ? 0.0f : expf(v - new_m);
        float sum = p;
#pragma unroll
        for (int o = 8; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
        p_sm[r][col] = (_Float16) p;
        if (col == 0) {
            const float sc = (old_m == -INFINITY) ? 0.0f : expf(old_m - new_m);
            rescale[r] = sc;
            denom[r] = denom[r] * sc + sum;
            sm[r] = new_m;
        }
        __syncthreads();

        const wmma_h16 a = *(const wmma_h16*) p_sm[l16];
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            if (cs > 0) {
#pragma unroll
                for (int i = 0; i < 8; ++i) acc[nt][i] *= rescale[wmma_row(i, hi)];
            }
            wmma_h16 bv;
#pragma unroll
            for (int k = 0; k < 16; ++k) bv[k] = sl[k][wave * 64 + nt * 16 + l16];
            acc[nt] = wmma_f16(a, bv, acc[nt]);
        }
    }

    float* pm = part + (size_t) t * (size_t) part_tok_stride +
                ((size_t) b * (size_t) n_head + (size_t) h0) * (kKv + 2);
    if (tid < 16) {
        pm[(size_t) tid * (kKv + 2) + kKv] = sm[tid];
        pm[(size_t) tid * (kKv + 2) + kKv + 1] = denom[tid];
    }
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int r = wmma_row(i, hi);
            pm[(size_t) r * (kKv + 2) + wave * 64 + nt * 16 + l16] = acc[nt][i];
        }
    }
#else
    (void) q_abs; (void) q_stride; (void) lat; (void) desc; (void) n_head; (void) scale;
    (void) part; (void) part_tok_stride; (void) q8;
    __trap();
#endif
}

__global__ void __launch_bounds__(128)
mla_combine_hip_kernel(const float* __restrict__ part, int64_t part_tok_stride,
                       MlaBatchDesc desc, int n_head,
                       float* __restrict__ ctx, int64_t ctx_stride) {
    __shared__ float s_f[kCombMax];
    __shared__ unsigned char s_ok[kCombMax];
    __shared__ float s_ml[2];

    const int h = (int) blockIdx.x;
    const int t = (int) blockIdx.z;
    const int n_chunks = (desc.n_sel[t] + kChunk - 1) / kChunk;
    const float* pt = part + (size_t) t * (size_t) part_tok_stride;

    if (threadIdx.x == 0) {
        float M = -INFINITY;
        for (int b = 0; b < n_chunks; ++b) M = fmaxf(M, pt[((size_t) b * n_head + h) * (kKv + 2) + kKv]);
        float Lsum = 0.0f;
        for (int b = 0; b < n_chunks; ++b) {
            const float* pb = pt + ((size_t) b * n_head + h) * (kKv + 2);
            if (pb[kKv] != -INFINITY) Lsum += expf(pb[kKv] - M) * pb[kKv + 1];
        }
        s_ml[0] = M;
        s_ml[1] = Lsum;
    }
    __syncthreads();

    const float M = s_ml[0], Lsum = s_ml[1];
    for (int b = threadIdx.x; b < n_chunks; b += blockDim.x) {
        const float mb = pt[((size_t) b * n_head + h) * (kKv + 2) + kKv];
        s_ok[b] = mb != -INFINITY;
        s_f[b] = mb != -INFINITY ? expf(mb - M) : 0.0f;
    }
    __syncthreads();

    const float invL = Lsum > 0.0f ? 1.0f / Lsum : 0.0f;
    const int c = (int) blockIdx.y * 128 + (int) threadIdx.x;
    float acc = 0.0f;
    for (int b = 0; b < n_chunks; ++b) {
        const float* pb = pt + ((size_t) b * n_head + h) * (kKv + 2);
        if (s_ok[b]) acc += s_f[b] * pb[c];
    }
    ctx[(size_t) t * (size_t) ctx_stride + (size_t) kKv * h + c] = acc * invL;
}

// 0-ULP bit-exact LDS-cached headwise GEMV for mla_out (K == 512, NC = 1..4).
template <int NC>
__global__ void __launch_bounds__(256)
mla_out_k512_hip_kernel(const uint16_t* __restrict__ W, const float* __restrict__ in, int64_t in_s,
                        int R, block_q8_1_mla* __restrict__ q8, int64_t q8_s) {
    __shared__ float sx[NC][kKv];
    __shared__ float s_o[NC][32];
    const int tid = (int) threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int row0 = (int) blockIdx.x * 32;
    const int h = row0 / R;
    const float* xh = in + (size_t) h * kKv;

    for (int i = tid; i < NC * 128; i += 256) {
        const int c = i >> 7;
        const int e4 = i & 127;
        *(float4*) &sx[c][e4 * 4] = *(const float4*) (xh + (size_t) c * (size_t) in_s + e4 * 4);
    }
    __syncthreads();

#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int row = row0 + warp * 4 + j;
        const uint4* r8 = (const uint4*) (W + (size_t) row * kKv);
        float s[NC];
#pragma unroll
        for (int c = 0; c < NC; ++c) s[c] = 0.0f;
#pragma unroll
        for (int k = lane; k < kKv / 8; k += 32) {
            const uint4 w = r8[k];
#pragma unroll
            for (int c = 0; c < NC; ++c) {
                const float4 a = *(const float4*) &sx[c][k * 8];
                const float4 b = *(const float4*) &sx[c][k * 8 + 4];
                s[c] += __uint_as_float(w.x << 16) * a.x + __uint_as_float(w.x & 0xffff0000u) * a.y +
                        __uint_as_float(w.y << 16) * a.z + __uint_as_float(w.y & 0xffff0000u) * a.w +
                        __uint_as_float(w.z << 16) * b.x + __uint_as_float(w.z & 0xffff0000u) * b.y +
                        __uint_as_float(w.w << 16) * b.z + __uint_as_float(w.w & 0xffff0000u) * b.w;
            }
        }
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            const float v = warp_sum(s[c]);
            if (lane == 0) s_o[c][warp * 4 + j] = v;
        }
    }
    __syncthreads();
    if (warp < NC) {
        q8_1_store_warp(s_o[warp][lane], q8 + (size_t) warp * (size_t) q8_s + (row0 >> 5), lane);
    }
}

// 1-row-per-block (4 warps = 128 threads) BF16 router GEMV: 288 blocks saturate all 96 XTX CUs.
// Identical arithmetic for T=1 and T=2..4 -> 0-ULP bit-exact across draft modes.
template <int NT>
__global__ void __launch_bounds__(128)
router_bf16_hip_kernel(const uint16_t* __restrict__ W, const float* __restrict__ X, int64_t x_stride,
                       float* __restrict__ Y, int64_t y_stride, int K) {
    const int row = (int) blockIdx.x;
    const int tid = (int) threadIdx.x;
    const int lane = tid & 31, warp = tid >> 5;
    const uint4* w8 = (const uint4*) (W + (size_t) row * (size_t) K);
    const int n8 = K >> 3;

    float acc[NT];
#pragma unroll
    for (int t = 0; t < NT; ++t) acc[t] = 0.0f;

    for (int k = tid; k < n8; k += 128) {
        const uint4 w = w8[k];
        const float w0 = __uint_as_float(w.x << 16);
        const float w1 = __uint_as_float(w.x & 0xffff0000u);
        const float w2 = __uint_as_float(w.y << 16);
        const float w3 = __uint_as_float(w.y & 0xffff0000u);
        const float w4 = __uint_as_float(w.z << 16);
        const float w5 = __uint_as_float(w.z & 0xffff0000u);
        const float w6 = __uint_as_float(w.w << 16);
        const float w7 = __uint_as_float(w.w & 0xffff0000u);
#pragma unroll
        for (int t = 0; t < NT; ++t) {
            const float4* x4 = (const float4*) (X + (size_t) t * (size_t) x_stride);
            const float4 a = x4[2 * k];
            const float4 b = x4[2 * k + 1];
            acc[t] += w0 * a.x + w1 * a.y + w2 * a.z + w3 * a.w +
                      w4 * b.x + w5 * b.y + w6 * b.z + w7 * b.w;
        }
    }

    __shared__ float sred[NT][4];
#pragma unroll
    for (int t = 0; t < NT; ++t) {
        const float v = warp_sum(acc[t]);
        if (lane == 0) sred[t][warp] = v;
    }
    __syncthreads();
    if (tid < NT) {
        Y[(size_t) tid * (size_t) y_stride + row] = (sred[tid][0] + sred[tid][1]) + (sred[tid][2] + sred[tid][3]);
    }
}

float* mla_hip_part(int dev, size_t need_floats) {
    static std::mutex mu;
    static float* buf[16] = {};
    static size_t cap[16] = {};
    if (dev < 0 || dev >= 16) return nullptr;
    if (cap[dev] >= need_floats && buf[dev] != nullptr) return buf[dev];
    std::lock_guard<std::mutex> lk(mu);
    if (cap[dev] >= need_floats && buf[dev] != nullptr) return buf[dev];
    if (buf[dev] != nullptr) {
        (void) cudaFree(buf[dev]);
        buf[dev] = nullptr;
        cap[dev] = 0;
    }
    const size_t alloc_floats = std::max(need_floats, (size_t) 4 * 80 * 64 * (kKv + 2));
    if (cudaMalloc(&buf[dev], alloc_floats * sizeof(float)) != cudaSuccess) {
        (void) cudaGetLastError();
        return nullptr;
    }
    cap[dev] = alloc_floats;
    return buf[dev];
}

bool rdna_wmma_gpu() {
#if !defined(MAYA_HAS_WMMA) || !MAYA_HAS_WMMA
    return false;
#else
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) return false;
    static int cache[64] = {};
    if (cache[dev] != 0) return cache[dev] > 0;
    cudaDeviceProp p{};
    const bool ok = cudaGetDeviceProperties(&p, dev) == cudaSuccess &&
                    (std::strncmp(p.gcnArchName, "gfx11", 5) == 0 || std::strncmp(p.gcnArchName, "gfx12", 5) == 0);
    cache[dev] = ok ? 1 : -1;
    return ok;
#endif
}

} // namespace

bool enabled() {
    static const bool on = [] {
        const char* v = std::getenv("MAYA_GLM_HIP_MLA");
        return v == nullptr || std::atoi(v) != 0;
    }();
    return on;
}

bool attend_batch(const float* q_abs, int64_t q_stride, const uint16_t* lat,
                  const int* const* cells_ptrs, const int* n_sel_arr, int T,
                  int n_head, int qk_nope, int kv_lora,
                  float* ctx, int64_t ctx_stride, cudaStream_t s, bool lat_q8) {
#if defined(MAYA_HAS_WMMA) && MAYA_HAS_WMMA
    if (!enabled() || !rdna_wmma_gpu() || kv_lora != kKv || T < 1 || T > 4 || n_head <= 0 || n_head > 128 || (n_head & 15) != 0)
        return false;
    int max_sel = 0;
    MlaBatchDesc desc{};
    for (int t = 0; t < T; ++t) {
        desc.cells[t] = cells_ptrs[t];
        desc.n_sel[t] = n_sel_arr[t];
        max_sel = std::max(max_sel, n_sel_arr[t]);
    }
    if (max_sel <= 0) return false;
    const int n_chunks = (max_sel + kChunk - 1) / kChunk;
    if (n_chunks > kCombMax) return false;

    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) return false;
    const int64_t part_tok_stride = (int64_t) n_chunks * (int64_t) n_head * (kKv + 2);
    float* part = mla_hip_part(dev, (size_t) T * (size_t) part_tok_stride);
    if (part == nullptr) return false;

    const float scale = 1.0f / std::sqrt((float) qk_nope);
    const dim3 grid((unsigned) n_chunks, (unsigned) (n_head / 16), (unsigned) T);
    mla_split_wmma_hip_kernel<<<grid, 256, 0, s>>>(q_abs, q_stride, lat, desc, n_head, scale,
                                                   part, part_tok_stride, lat_q8);
    mla_combine_hip_kernel<<<dim3((unsigned) n_head, (unsigned) (kKv / 128), (unsigned) T), 128, 0, s>>>(
        part, part_tok_stride, desc, n_head, ctx, ctx_stride);
    return true;
#else
    (void) q_abs; (void) q_stride; (void) lat; (void) cells_ptrs; (void) n_sel_arr; (void) T;
    (void) n_head; (void) qk_nope; (void) kv_lora; (void) ctx; (void) ctx_stride; (void) s; (void) lat_q8;
    return false;
#endif
}

bool mla_out(const float* ctx, int64_t ctx_stride, const uint16_t* wv_b,
             int n_head, int kv_lora, int v_head, int ncol,
             void* out_q8_1, int64_t out_stride_bytes, cudaStream_t s) {
    if (!enabled() || kv_lora != kKv || v_head <= 0 || (v_head & 31) != 0 || ncol < 1 || ncol > 4)
        return false;
    const unsigned blocks = (unsigned) (n_head * v_head / 32);
    auto* q8 = (block_q8_1_mla*) out_q8_1;
    const int64_t q8_s = out_stride_bytes / (int64_t) sizeof(block_q8_1_mla);
    if (ncol == 1) mla_out_k512_hip_kernel<1><<<blocks, 256, 0, s>>>(wv_b, ctx, ctx_stride, v_head, q8, q8_s);
    else if (ncol == 2) mla_out_k512_hip_kernel<2><<<blocks, 256, 0, s>>>(wv_b, ctx, ctx_stride, v_head, q8, q8_s);
    else if (ncol == 3) mla_out_k512_hip_kernel<3><<<blocks, 256, 0, s>>>(wv_b, ctx, ctx_stride, v_head, q8, q8_s);
    else mla_out_k512_hip_kernel<4><<<blocks, 256, 0, s>>>(wv_b, ctx, ctx_stride, v_head, q8, q8_s);
    return true;
}

bool router_bf16(const void* W_bf16, const float* X, int64_t x_stride,
                 float* Y, int64_t y_stride, int N, int K, int T, cudaStream_t s) {
    if (!enabled() || W_bf16 == nullptr || X == nullptr || Y == nullptr || N <= 0 || (K & 7) != 0 ||
        T < 1 || T > 4 || (((uintptr_t) W_bf16) & 15u) != 0u || (((uintptr_t) X) & 15u) != 0u)
        return false;
    const auto* w = (const uint16_t*) W_bf16;
    if (T == 1) router_bf16_hip_kernel<1><<<(unsigned) N, 128, 0, s>>>(w, X, x_stride, Y, y_stride, K);
    else if (T == 2) router_bf16_hip_kernel<2><<<(unsigned) N, 128, 0, s>>>(w, X, x_stride, Y, y_stride, K);
    else if (T == 3) router_bf16_hip_kernel<3><<<(unsigned) N, 128, 0, s>>>(w, X, x_stride, Y, y_stride, K);
    else router_bf16_hip_kernel<4><<<(unsigned) N, 128, 0, s>>>(w, X, x_stride, Y, y_stride, K);
    return true;
}

float* scratch_pair(int dev, int n_head) {
    static std::mutex mu;
    static float* buf[16] = {};
    static int cap_h[16] = {};
    if (dev < 0 || dev >= 16 || n_head <= 0) return nullptr;
    if (cap_h[dev] >= n_head && buf[dev] != nullptr) return buf[dev];
    std::lock_guard<std::mutex> lk(mu);
    if (cap_h[dev] >= n_head && buf[dev] != nullptr) return buf[dev];
    if (buf[dev] != nullptr) {
        (void) cudaFree(buf[dev]);
        buf[dev] = nullptr;
        cap_h[dev] = 0;
    }
    const int alloc_h = std::max(n_head, 64);
    if (cudaMalloc(&buf[dev], (size_t) 2 * (size_t) alloc_h * kKv * sizeof(float)) != cudaSuccess) {
        (void) cudaGetLastError();
        return nullptr;
    }
    cap_h[dev] = alloc_h;
    return buf[dev];
}

} // namespace maya::kernels::glm_hip_mla

#endif // MAYA_USE_HIP
