// src/kernels/cuda/glmd_dec.cu - glm-dsa L1-4: the decode attention of mla2 shaped for the GPU (see
// include/maya/kernels/glmd_dec.hpp).  glm-dsa only: mla2 (glmd_fast.cu) calls it.  CUDA and HIP builds; on HIP the
// warps are hip_compat's 32-lane ones (wave64 cards: the half-wavefront mapping), and dev_cfg's device policy decides
// where it runs (S7b).
#include "maya/kernels/glmd_dec.hpp"

#include "maya/core/glm_env.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#if !defined(MAYA_USE_HIP)
#include <cuda_fp4.h>
#include <cuda_fp8.h>
#endif

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace glmd {
namespace {

constexpr int kLora = 512;                   // kv_lora
constexpr int kRope = 64;                    // qk_rope
constexpr int kK = kLora + kRope;            // a cell's staged values
constexpr int kTile = 32;                    // cells a tile: one a lane in the scores
constexpr int kWarps = 8;                    // a block's warps
constexpr int kThreads = kWarps * 32;
constexpr int kStride = kK + 4;              // halves a staged cell: 1,160 B, 8-byte rows, the lanes' reads conflict-free
constexpr int kRec8 = kLora + kLora / 16;    // Maya's INT8 latent record: 512 codes + 16 FP16 scales (544 B)
constexpr int kPart = kLora + 2;             // a partial: O, m, l
constexpr int kMaxSplits = 64;

bool launch_ok(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e == cudaSuccess) return true;
    std::fprintf(stderr, "glmd_dec %s: %s\n", what, cudaGetErrorString(e));
    return false;
}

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
__device__ __forceinline__ int n_live(int n_sel, const int* n_sel_dev) {
    return n_sel_dev != nullptr ? min(n_sel, *n_sel_dev) : n_sel;
}
// the splits for n live cells: whole tiles, at most s_max (the combine computes the same)
__device__ __forceinline__ int n_splits(int n, int s_max) { return min((n + kTile - 1) / kTile, s_max); }

// 4 INT8 codes (one word) times an FP16 scale, as 2 half2: each value is __float2half((float) code * scale) - the
// FP16 product of two exact halves is the correctly rounded exact product, which that f32 product (19 bits) is too.
// A byte b: half 0x6400 | (b ^ 0x80) is 1152 + b exactly.
__device__ __forceinline__ void dec4(uint32_t w, __half2 sc2, uint32_t& lo, uint32_t& hi) {
    const uint32_t x = w ^ 0x80808080u;
    const uint32_t p0 = __byte_perm(x, 0x64646464u, 0x5140), p1 = __byte_perm(x, 0x64646464u, 0x7362);
    const __half2 off = __floats2half2_rn(1152.0f, 1152.0f);
    const __half2 h0 = __hmul2(__hsub2(*(const __half2*) &p0, off), sc2);
    const __half2 h1 = __hmul2(__hsub2(*(const __half2*) &p1, off), sc2);
    lo = *(const uint32_t*) &h0;
    hi = *(const uint32_t*) &h1;
}

// ---- 4-bit rotated latent KV decode (NVFP4 / rk4v4, scheme A), CUDA-only --------------------
// Mirrors src/ling/ling_kernels.cu's k4_* helpers (commit 5e12810). Scheme A: the writer applies an
// H256 rotation to each 256-dim half; decode applies the SAME rotation (H is self-inverse) so Q,
// output, weights and attention stay untouched.  KEPT IN SYNC with the ling copy on any codec change.
// The 4-bit path is selected by mla_dec's kv_fmt arg; kv_fmt=0 keeps the legacy fp16/q8 path byte-for-byte.
#if !defined(MAYA_USE_HIP)
__device__ __forceinline__ float k4_decode_scale(std::uint8_t s) {
    __nv_fp8_e4m3 e; e.__x = s;
    return static_cast<float>(e);
}
__device__ __forceinline__ float2 k4_decode_e2m1x2(std::uint8_t b) {
    __nv_fp4x2_e2m1 e; e.__x = b;
    return static_cast<float2>(e);
}
__device__ __forceinline__ void k4_dequant16(const std::uint8_t* code8, std::uint8_t scale, float* out) {
    const float rs = k4_decode_scale(scale);
#pragma unroll
    for (int p = 0; p < 8; ++p) {
        const float2 v = k4_decode_e2m1x2(code8[p]);
        out[2*p] = v.x * rs; out[2*p+1] = v.y * rs;
    }
}
__device__ __forceinline__ int k4_lloyd4_code(int index) {
    constexpr int codes[8] = {6, 18, 31, 44, 58, 75, 96, 127};
    return (index & 8) != 0 ? -codes[index & 7] : codes[index & 7];
}
// 32 lanes dequantize one coded row into sbuf (natural order) — one group per lane for nvfp4,
// 4 lanes per group for rk4v4.  No un-rotation here: the H256 shuffle below applies it.
__device__ __forceinline__ void k4_dequant_row_warp(const std::uint8_t* coded, float* sbuf, int lane, int fmt) {
    if (fmt == 1) {  // nvfp4: 2 halves x 16 groups x 16 values
        const int half = lane >> 4, gin = lane & 15;
        const std::uint8_t* codes = coded + half * 144 + gin * 8;
        const std::uint8_t scale = coded[half * 144 + 128 + gin];
        float tmp[16]; k4_dequant16(codes, scale, tmp);
#pragma unroll
        for (int j = 0; j < 16; ++j) sbuf[half * 256 + gin * 16 + j] = tmp[j];
    } else {         // rk4v4: 2 halves x 4 groups x 64 values, 4 lanes/group
        const int g = lane >> 2, sub = lane & 3, half = g >> 2, gin = g & 3;
        const std::uint8_t* codes = coded + half * 136 + gin * 32 + sub * 8;
        const float s = __half2float(*(const __half*)(coded + half * 136 + 128 + gin * 2));
#pragma unroll
        for (int p = 0; p < 8; ++p) {
            const std::uint8_t b = codes[p];
            sbuf[half * 256 + gin * 64 + sub * 16 + 2*p]     = (float) k4_lloyd4_code(b & 0x0f) * s;
            sbuf[half * 256 + gin * 64 + sub * 16 + 2*p + 1] = (float) k4_lloyd4_code((b >> 4) & 0x0f) * s;
        }
    }
}
// Load one 512-value 4-bit row, undo H256 via warp shuffle, write 512 halves to dst (= sL row).
__device__ __forceinline__ void k4_load_row_warp(const std::uint8_t* rec, int fmt, float* sbuf, __half* dst, int lane) {
    k4_dequant_row_warp(rec, sbuf, lane, fmt);
    __syncwarp();
    constexpr unsigned FULL = 0xffffffffu;
#pragma unroll
    for (int half = 0; half < 2; ++half) {
        float v[8];
#pragma unroll
        for (int r = 0; r < 8; ++r) v[r] = sbuf[half * 256 + lane + 32 * r];
#pragma unroll
        for (int stride = 1; stride <= 16; stride <<= 1) {
#pragma unroll
            for (int r = 0; r < 8; ++r) {
                const float peer = __shfl_xor_sync(FULL, v[r], stride);
                v[r] = (lane & stride) == 0 ? v[r] + peer : peer - v[r];
            }
        }
#pragma unroll
        for (int span = 1; span < 8; span <<= 1) {
#pragma unroll
            for (int base = 0; base < 8; base += 2 * span) {
#pragma unroll
                for (int off = 0; off < span; ++off) {
                    const float a = v[base + off], b = v[base + off + span];
                    v[base + off] = a + b; v[base + off + span] = a - b;
                }
            }
        }
#pragma unroll
        for (int r = 0; r < 8; ++r) dst[half * 256 + lane + 32 * r] = __float2half_rn(v[r] * 0x1p-4f);
    }
}
#endif  // !MAYA_USE_HIP

// grid (s_max, n_head / (8 HPW)): block (b, g) walks tiles [b T / S, (b + 1) T / S) for heads 8 HPW g ..; warp w
// holds heads 8 HPW g + HPW w ..  Dynamic shared memory: the tile (kTile x kStride halves), q (HPW x 8 heads x kK f32),
// the tile's cells.
template <int LQ8, int HPW, int KFMT = 0>
__global__ void __launch_bounds__(kThreads, 1)
    mla_dec_kernel(const float* __restrict__ q_abs, const float* __restrict__ q, int q_stride, int q_pe_off,
                   const void* __restrict__ lat, const uint16_t* __restrict__ k_pe, const int* __restrict__ cells,
                   int n_sel, const int* __restrict__ n_sel_dev, int n_head, float scale, int s_max,
                   float* __restrict__ part) {
    constexpr int HB = kWarps * HPW;
    extern __shared__ __align__(16) unsigned char smem[];
#if !defined(MAYA_USE_HIP)
    // Static smem for the 4-bit path: per-warp 512-float dequant scratch + an all-zero coded row
    // for padding cells.  Unreferenced when KFMT=0, so NVCC omits it from the legacy kernels.
    __shared__ float s4[kWarps][512];
    __shared__ std::uint8_t zero_rec[288];
#endif
    uint16_t* sL = (uint16_t*) smem;
    float* sQ = (float*) (smem + kTile * kStride * 2);
    int* s_cell = (int*) (sQ + HB * kK);
    const int n = n_live(n_sel, n_sel_dev);
    const int S = n_splits(n, s_max);
    const int b = blockIdx.x;
    if (b >= S) return;
    const int n_tiles = (n + kTile - 1) / kTile;
    const int t0 = (int) ((long long) b * n_tiles / S), t1 = (int) ((long long) (b + 1) * n_tiles / S);
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int h0 = blockIdx.y * HB + warp * HPW;
    if constexpr (KFMT != 0) {
#if !defined(MAYA_USE_HIP)
        // Zero the padding-cell coded row once per block (all-zero codes/scales decode to zero).
        for (int i = tid; i < 288; i += kThreads) zero_rec[i] = 0;
        __syncthreads();
#endif
    }
    // the warp's heads' [q_abs | q_pe] (f32) into shared memory
#pragma unroll
    for (int e = 0; e < HPW; ++e) {
        float4* qs = (float4*) (sQ + (warp * HPW + e) * kK);
        const float4* a4 = (const float4*) (q_abs + (size_t) (h0 + e) * kLora);
        const float4* p4 = (const float4*) (q + (size_t) (h0 + e) * q_stride + q_pe_off);
        for (int i = lane; i < kK / 4; i += 32) qs[i] = i < kLora / 4 ? a4[i] : p4[i - kLora / 4];
    }
    const float* qs = sQ + warp * HPW * kK;
    float m[HPW], l[HPW], o[HPW][16];
#pragma unroll
    for (int e = 0; e < HPW; ++e) {
        m[e] = -INFINITY;
        l[e] = 0.0f;
#pragma unroll
        for (int j = 0; j < 16; ++j) o[e][j] = 0.0f;
    }
    for (int t = t0; t < t1; ++t) {
        __syncthreads();   // (the previous tile's reads of sL / s_cell are done; q is staged)
        if (tid < kTile) {
            const int i = t * kTile + tid;
            s_cell[tid] = i < n ? cells[i] : -1;
        }
        __syncthreads();
        // stage the tile: latents as FP16 (INT8 or 4-bit record decoded as mla2 stages it), then k_pe; -1 = zeros
        if constexpr (KFMT != 0) {
#if !defined(MAYA_USE_HIP)
            // 4-bit rotated latent: warp w decodes cells [w*4, w*4+4).  k4_load_row_warp undoes
            // H256 and writes 512 halves straight into the sL row, matching the fp16/q8 staging
            // layout, so the score computation below is unchanged.
            constexpr size_t rec_bytes = KFMT == 1 ? 288 : 272;  // nvfp4 / rk4v4 row bytes
#pragma unroll
            for (int q = 0; q < kTile / kWarps; ++q) {
                const int s = warp * (kTile / kWarps) + q;
                const int c = s_cell[s];
                const std::uint8_t* rec = c >= 0
                    ? (const std::uint8_t*) lat + (size_t) c * rec_bytes
                    : zero_rec;
                k4_load_row_warp(rec, KFMT, s4[warp], (__half*) (sL + (size_t) s * kStride), lane);
            }
#endif
        } else if constexpr (LQ8 == 0) {
            for (int i = tid; i < kTile * (kLora / 8); i += kThreads) {
                const int s = i >> 6, j = i & 63;
                const int c = s_cell[s];
                uint4 v = make_uint4(0, 0, 0, 0);
                if (c >= 0) v = ((const uint4*) lat)[(size_t) c * (kLora / 8) + j];
                uint2* d = (uint2*) (sL + s * kStride + 8 * j);
                d[0] = make_uint2(v.x, v.y);
                d[1] = make_uint2(v.z, v.w);
            }
        } else {
            for (int i = tid; i < kTile * (kLora / 16); i += kThreads) {
                const int s = i >> 5, j = i & 31;   // codes [16 j, 16 j + 16) of cell s
                const int c = s_cell[s];
                uint32_t pk[8] = {0, 0, 0, 0, 0, 0, 0, 0};
                if (c >= 0) {
                    const uint8_t* rec = (const uint8_t*) lat + (size_t) c * kRec8;
                    const uint4 v = *(const uint4*) (rec + 16 * j);
                    const __half sh = ((const __half*) (rec + kLora))[j >> 1];
                    const __half2 sc2 = __halves2half2(sh, sh);
                    dec4(v.x, sc2, pk[0], pk[1]);
                    dec4(v.y, sc2, pk[2], pk[3]);
                    dec4(v.z, sc2, pk[4], pk[5]);
                    dec4(v.w, sc2, pk[6], pk[7]);
                }
                uint2* d = (uint2*) (sL + s * kStride + 16 * j);
#pragma unroll
                for (int e = 0; e < 4; ++e) d[e] = make_uint2(pk[2 * e], pk[2 * e + 1]);
            }
        }
        for (int i = tid; i < kTile * kRope / 8; i += kThreads) {
            const int s = i >> 3, j = i & 7;
            const int c = s_cell[s];
            uint4 v = make_uint4(0, 0, 0, 0);
            if (c >= 0) v = ((const uint4*) k_pe)[(size_t) c * (kRope / 8) + j];
            uint2* d = (uint2*) (sL + s * kStride + kLora + 8 * j);
            d[0] = make_uint2(v.x, v.y);
            d[1] = make_uint2(v.z, v.w);
        }
        __syncthreads();
        // scores: lane = cell; four partial sums a head (each staged value read once for the warp's heads)
        const uint16_t* Lc = sL + lane * kStride;
        float acc[HPW][4];
#pragma unroll
        for (int e = 0; e < HPW; ++e) acc[e][0] = acc[e][1] = acc[e][2] = acc[e][3] = 0.0f;
#pragma unroll 8
        for (int d = 0; d < kK; d += 4) {
            const uint2 lv = *(const uint2*) (Lc + d);
            const float2 f0 = __half22float2(*(const __half2*) &lv.x), f1 = __half22float2(*(const __half2*) &lv.y);
#pragma unroll
            for (int e = 0; e < HPW; ++e) {
                const float4 x = *(const float4*) (qs + e * kK + d);
                acc[e][0] = fmaf(f0.x, x.x, acc[e][0]);
                acc[e][1] = fmaf(f0.y, x.y, acc[e][1]);
                acc[e][2] = fmaf(f1.x, x.z, acc[e][2]);
                acc[e][3] = fmaf(f1.y, x.w, acc[e][3]);
            }
        }
        // the online softmax (f32 m, l; a tile of padding changes nothing)
        const bool valid = s_cell[lane] >= 0;
        float ew[HPW];
#pragma unroll
        for (int e = 0; e < HPW; ++e) {
            const float sc = valid ? ((acc[e][0] + acc[e][1]) + (acc[e][2] + acc[e][3])) * scale : -INFINITY;
            const float nm = fmaxf(m[e], warp_max(sc));
            const float al = m[e] == -INFINITY ? 0.0f : expf(m[e] - nm);
            ew[e] = sc == -INFINITY ? 0.0f : expf(sc - nm);
            l[e] = l[e] * al + warp_sum(ew[e]);
            m[e] = nm;
#pragma unroll
            for (int j = 0; j < 16; ++j) o[e][j] *= al;
        }
        // O += P . L: lane holds values {2 lane + 64 j, + 1} of its heads; each staged pair read once for them
#pragma unroll 4
        for (int c = 0; c < kTile; ++c) {
            float w[HPW];
#pragma unroll
            for (int e = 0; e < HPW; ++e) w[e] = __shfl_sync(0xffffffffu, ew[e], c);
            const __half2* Lr = (const __half2*) (sL + c * kStride) + lane;
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const float2 f = __half22float2(Lr[32 * j]);
#pragma unroll
                for (int e = 0; e < HPW; ++e) {
                    o[e][2 * j] = fmaf(w[e], f.x, o[e][2 * j]);
                    o[e][2 * j + 1] = fmaf(w[e], f.y, o[e][2 * j + 1]);
                }
            }
        }
    }
#pragma unroll
    for (int e = 0; e < HPW; ++e) {
        float* p = part + ((size_t) b * n_head + h0 + e) * kPart;
#pragma unroll
        for (int j = 0; j < 8; ++j) *(float2*) (p + 2 * lane + 64 * j) = make_float2(o[e][2 * j], o[e][2 * j + 1]);
        if (lane == 0) {
            p[kLora] = m[e];
            p[kLora + 1] = l[e];
        }
    }
}

// one block a head: the S partials merged in f32 (mla2_combine_kernel's rule), ctx = O / l
__global__ void __launch_bounds__(kThreads) mla_dec_combine_kernel(const float* __restrict__ part, int n_sel,
                                                                   const int* __restrict__ n_sel_dev, int n_head,
                                                                   int s_max, float* __restrict__ ctx) {
    __shared__ float s_w[kMaxSplits];
    __shared__ float s_inv;
    const int h = blockIdx.x, tid = threadIdx.x;
    const int S = n_splits(n_live(n_sel, n_sel_dev), s_max);
    if (tid < 32) {
        float mb[2], lb[2], M = -INFINITY;
#pragma unroll
        for (int k = 0; k < 2; ++k) {
            const int b = tid + 32 * k;
            const float* pb = part + ((size_t) b * n_head + h) * kPart;
            mb[k] = b < S ? pb[kLora] : -INFINITY;
            lb[k] = b < S ? pb[kLora + 1] : 0.0f;
            M = fmaxf(M, mb[k]);
        }
        M = warp_max(M);
        float L = 0.0f;
#pragma unroll
        for (int k = 0; k < 2; ++k) {
            const float w = mb[k] == -INFINITY ? 0.0f : expf(mb[k] - M);
            s_w[tid + 32 * k] = w;
            L += w * lb[k];
        }
        L = warp_sum(L);
        if (tid == 0) s_inv = L > 0.0f ? 1.0f / L : 0.0f;
    }
    __syncthreads();
    for (int c = tid; c < kLora; c += kThreads) {
        float acc = 0.0f;
        for (int b = 0; b < S; ++b) acc += s_w[b] * part[((size_t) b * n_head + h) * kPart + c];
        ctx[(size_t) kLora * h + c] = acc * s_inv;
    }
}

size_t smem_bytes(int hpw) { return (size_t) kTile * kStride * 2 + (size_t) kWarps * hpw * kK * 4 + kTile * 4; }

// the device's choice (cached): heads a warp (2: 16 heads a block, 74 KB of shared memory; 1: 8 heads, 55 KB, the
// devices with 64 KB a block - the AMD GPUs; 0: neither fits - mla2 keeps its own kernels), the blocks a multiprocessor
// holds, and whether mla2 takes it on this device (on: it fits and the policy below says yes)
struct DevCfg {
    int hpw = -1, per_sm = 0, sms = 0;
    bool on = false;
};

// The device's default (MAYA_GLMD_MLA_DEC unset or auto).  A CUDA build: wherever it fits (L1-4's default,
// unchanged).  A HIP build: only on the archs where it was measured faster than mla2's own kernels, in the bench and in
// GLM-5.3's decode - gfx1151 (Radeon 8060S / 8065S, Strix / Gorgon Halo; SUN-NOTES S7b) - and mla2's kernels on every
// other AMD arch until someone measures it there (it builds and fits on all of them: 55 KB of LDS a block).
// MAYA_GLMD_MLA_DEC=1 takes it on any device it fits; =0 keeps mla2's kernels everywhere (decode_mla's legacy_attn).
bool auto_device(int dev) {
#if defined(MAYA_USE_HIP)
    hipDeviceProp_t prop{};
    if (hipGetDeviceProperties(&prop, dev) != hipSuccess) return false;
    return std::strncmp(prop.gcnArchName, "gfx1151", 7) == 0;
#else
    (void) dev;
    return true;
#endif
}
const DevCfg& dev_cfg() {
    static DevCfg cfg[64];
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) dev = 0;
    DevCfg& c = cfg[dev];
    if (c.hpw >= 0) return c;
    c.hpw = 0;
    int optin = 0;
    cudaDeviceGetAttribute(&c.sms, cudaDevAttrMultiProcessorCount, dev);
    cudaDeviceGetAttribute(&optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev);
    for (const int hpw : {2, 1}) {
        const size_t sm = smem_bytes(hpw);
        if ((size_t) optin < sm) continue;
        bool ok = true;
        int per = 0;
        if (hpw == 2) {
            ok = cudaFuncSetAttribute(mla_dec_kernel<0, 2>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) sm) ==
                     cudaSuccess &&
                 cudaFuncSetAttribute(mla_dec_kernel<1, 2>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) sm) ==
                     cudaSuccess &&
                 cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per, mla_dec_kernel<1, 2>, kThreads, sm) == cudaSuccess;
        } else {
            ok = cudaFuncSetAttribute(mla_dec_kernel<0, 1>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) sm) ==
                     cudaSuccess &&
                 cudaFuncSetAttribute(mla_dec_kernel<1, 1>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) sm) ==
                     cudaSuccess &&
                 cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per, mla_dec_kernel<1, 1>, kThreads, sm) == cudaSuccess;
        }
        if (ok && per > 0 && c.hpw == 0) {
            c.hpw = hpw;
            c.per_sm = per;
        }
        cudaGetLastError();
    }
    const int sw = maya::glmenv::parse(std::getenv("MAYA_GLMD_MLA_DEC"));
    c.on = c.hpw > 0 && (sw == maya::glmenv::kOn || auto_device(dev));
    return c;
}

}  // namespace

static int eff_hpw(int n_head, int cfg_hpw) {
    return (cfg_hpw == 2 && (n_head % (kWarps * 2)) == 0) ? 2 : 1;
}

bool mla_dec_ok(int n_head, int kv_lora, int qk_rope, bool any_device) {
    if (kv_lora != kLora || qk_rope != kRope || n_head <= 0) return false;
    const DevCfg& c = dev_cfg();
    // (any_device: where it fits - hpw > 0 - whatever auto_device and MAYA_GLMD_MLA_DEC say)
    return (c.on || (any_device && c.hpw > 0)) && n_head % (kWarps * eff_hpw(n_head, c.hpw)) == 0;
}

int mla_dec_splits(int n_head) {
    const DevCfg& c = dev_cfg();
    if (c.hpw <= 0) return 0;
    const int groups = std::max(1, n_head / (kWarps * eff_hpw(n_head, c.hpw)));
    return std::max(1, std::min(kMaxSplits, c.per_sm * std::max(1, c.sms) / groups));
}

size_t mla_dec_part_bytes(int n_head) { return (size_t) kMaxSplits * n_head * kPart * sizeof(float); }

bool mla_dec(const float* q_abs, const float* q, int q_stride, int q_pe_off, const void* lat, int lat_q8,
             const unsigned short* k_pe, const int* cells, int n_sel, const int* n_sel_dev, int n_head, int kv_lora,
             int qk_rope, float scale, float* part, float* ctx, void* stream, bool any_device, int kv_fmt) {
    if (!mla_dec_ok(n_head, kv_lora, qk_rope, any_device) || !q_abs || !q || !lat || !k_pe || !part || !ctx ||
        n_sel < 0 || (n_sel > 0 && !cells) || q_stride % 4 || q_pe_off % 4 || ((uintptr_t) lat & 15u) ||
        ((uintptr_t) k_pe & 15u) || ((uintptr_t) q_abs & 15u) || ((uintptr_t) q & 15u))
        return false;
#if defined(MAYA_USE_HIP)
    if (kv_fmt != 0) return false;   // 4-bit rotated KV is CUDA-only (needs cuda_fp4/fp8)
#endif
    cudaStream_t s = (cudaStream_t) stream;
    const DevCfg& c = dev_cfg();
    const int hpw = eff_hpw(n_head, c.hpw);
    const int s_max = mla_dec_splits(n_head);
    if (n_sel > 0) {
        const dim3 grid(s_max, n_head / (kWarps * hpw));
        const size_t sm = smem_bytes(hpw);
        const unsigned short* kp = k_pe;
#define K4_LAUNCH(KF, LQ, HT) \
        mla_dec_kernel<LQ, HT, KF><<<grid, kThreads, sm, s>>>(q_abs, q, q_stride, q_pe_off, lat, kp, cells, n_sel, \
                                                              n_sel_dev, n_head, scale, s_max, part)
        if (kv_fmt != 0) {
#if !defined(MAYA_USE_HIP)
            // The 4-bit template instances have their own dynamic-smem ceiling; dev_cfg only
            // registered the legacy ones.  Register them here (harmless if already set).
#define K4_ATTR(KF, HT) \
            cudaFuncSetAttribute(mla_dec_kernel<0, HT, KF>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) smem_bytes(HT))
            K4_ATTR(1, 2); K4_ATTR(2, 2); K4_ATTR(1, 1); K4_ATTR(2, 1);
#undef K4_ATTR
            cudaGetLastError();
            if (hpw == 2) {
                if (kv_fmt == 1) K4_LAUNCH(1, 0, 2);
                else             K4_LAUNCH(2, 0, 2);
            } else {
                if (kv_fmt == 1) K4_LAUNCH(1, 0, 1);
                else             K4_LAUNCH(2, 0, 1);
            }
#endif
        } else if (hpw == 2) {
            if (lat_q8) K4_LAUNCH(0, 1, 2);
            else        K4_LAUNCH(0, 0, 2);
        } else {
            if (lat_q8) K4_LAUNCH(0, 1, 1);
            else        K4_LAUNCH(0, 0, 1);
        }
#undef K4_LAUNCH
    }
    mla_dec_combine_kernel<<<n_head, kThreads, 0, s>>>(part, n_sel, n_sel_dev, n_head, s_max, ctx);
    return launch_ok("mla_dec");
}

}  // namespace glmd
