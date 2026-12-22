// engine/src/glimmer/glimmer_v70.cu - Q4_K kernels for Volta (sm_70) on 16-row weight tiles (see glimmer_v70.hpp)
#include "glimmer_v70.hpp"

#include "strata/kernels/dp4a.hpp"

#include <mma.h>
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace strata::glimmer::v70 {
namespace {

constexpr int kTileBytes = 2304;
// A nibble n shifted to bits 6..9 of a half is the subnormal n * 2^-18. The block kernel multiplies with W / 64, so that
// the f16 multiplier d * scale * 2^18 / 64 stays finite up to d = 0.25 (this model's files reach 0.16), and scales y back.
constexpr float kDown = 1.0f / 64.0f;
constexpr float kNibble = 262144.0f * kDown;

struct Q81 { half2 ds; int8_t qs[32]; };   // the layout of native_mmvq's Q81Block (d, sum, 32 values)

struct Segs {
    const uint8_t* w[4];
    float* y[4];
    int n[4];
};

void check(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) throw std::runtime_error(std::string("glimmer v70 ") + what + ": " + cudaGetErrorString(e));
}

// Scale and min multipliers of sub-blocks 2j and 2j+1 from a block header's three scale words.
__device__ __forceinline__ void sub_scales(uint32_t sA, uint32_t sB, uint32_t sC, int j, int& s0, int& m0, int& s1, int& m1) {
    const int b0 = (2 * j) & 3, b1 = (2 * j + 1) & 3;
    if (j < 2) {
        s0 = (sA >> (8 * b0)) & 63; m0 = (sB >> (8 * b0)) & 63;
        s1 = (sA >> (8 * b1)) & 63; m1 = (sB >> (8 * b1)) & 63;
    } else {
        const uint32_t c0 = sC >> (8 * b0), c1 = sC >> (8 * b1);
        s0 = (c0 & 0xF) | (((sA >> (8 * b0 + 6)) & 3) << 4); m0 = ((c0 >> 4) & 0xF) | (((sB >> (8 * b0 + 6)) & 3) << 4);
        s1 = (c1 & 0xF) | (((sA >> (8 * b1 + 6)) & 3) << 4); m1 = ((c1 >> 4) & 0xF) | (((sB >> (8 * b1 + 6)) & 3) << 4);
    }
}
__device__ __forceinline__ float2 header_dm(int word) {
    half2 h;
    *reinterpret_cast<int*>(&h) = word;
    return __half22float2(h);
}

// The segment and tile of a global tile index. Constant indices only: a runtime index into the parameter arrays would
// copy them to local memory.
__device__ __forceinline__ bool find_seg(const Segs& sg, int nseg, int& tile, const uint8_t*& w, float*& y, int& n) {
    w = nullptr; y = nullptr; n = 0;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        if (w == nullptr && i < nseg) {
            const int nt = sg.n[i] / 16;
            if (tile < nt) { w = sg.w[i]; y = sg.y[i]; n = sg.n[i]; }
            else tile -= nt;
        }
    }
    return w != nullptr;
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 700
#define GLIMMER_V70_DEVICE 1
#endif

// ---- 2..16 columns on the fp16 tensor cores. A Volta matrix_a fragment gives each lane 16 consecutive k of one row
// (row_of_lane below), which is what 16 qs bytes hold, so the weights go from memory to the fragment without a pass
// through shared memory. One fma applies the scale and the min to two nibbles.
__global__ void __launch_bounds__(128) k_q4k_block(Segs sg, int nseg, int tiles, const __half* __restrict__ x, int n_in,
                                                   int ncols, int splits) {
#ifdef GLIMMER_V70_DEVICE
    using namespace nvcuda;
    using FragA = wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major>;
    using FragB = wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::col_major>;
    constexpr int kLd = 256 + 8;
    __shared__ __align__(16) half s_x[16][kLd];
    __shared__ __align__(16) float s_c[4][256];
    const int tid = int(threadIdx.x), warp = tid >> 5, lane = tid & 31;
    const int r = ((lane >> 4) & 1) * 4 + ((lane >> 2) & 1) * 8 + (lane & 3);   // row_of_lane
    int tile = int(blockIdx.x) * 4 + warp;
    const uint8_t* w; float* y; int n_out;
    const bool ok = tile < tiles && find_seg(sg, nseg, tile, w, y, n_out);
    const int nsb = n_in / 256, per = (nsb + splits - 1) / splits;
    const int sb0 = int(blockIdx.y) * per, sb1 = min(nsb, sb0 + per);
    const uint8_t* tw = ok ? w + size_t(tile) * nsb * kTileBytes : nullptr;

    wmma::fragment<wmma::accumulator, 16, 16, 16, float> c;
    wmma::fill_fragment(c, 0.0f);
    auto ld = [&](int sb, int off) { return *reinterpret_cast<const int4*>(tw + size_t(sb) * kTileBytes + off + r * 16); };
    int4 q[2] = {}, hd = {};
    if (ok && sb0 < sb1) { hd = ld(sb0, 0); q[0] = ld(sb0, 256); q[1] = ld(sb0, 512); }
    for (int sb = sb0; sb < sb1; ++sb) {
        __syncthreads();
        for (int i = tid; i < 512; i += 128) {
            const int col = i >> 5, k8 = (i & 31) * 8;
            *reinterpret_cast<int4*>(&s_x[col][k8]) = (col < ncols)
                ? *reinterpret_cast<const int4*>(x + size_t(col) * n_in + sb * 256 + k8) : make_int4(0, 0, 0, 0);
        }
        __syncthreads();
        if (!ok) continue;
        const int4 h = hd;
        const float2 dm = header_dm(h.x);
        if (sb + 1 < sb1) hd = ld(sb + 1, 0);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            int s0, m0, s1, m1;
            sub_scales(uint32_t(h.y), uint32_t(h.z), uint32_t(h.w), j, s0, m0, s1, m1);
            const half2 sc0 = __float2half2_rn(dm.x * kNibble * float(s0)), mn0 = __float2half2_rn(-dm.y * kDown * float(m0));
            const half2 sc1 = __float2half2_rn(dm.x * kNibble * float(s1)), mn1 = __float2half2_rn(-dm.y * kDown * float(m1));
            FragA lo[2], hi[2];
#pragma unroll
            for (int u = 0; u < 2; ++u) {
                const uint32_t v[4] = {uint32_t(q[u].x), uint32_t(q[u].y), uint32_t(q[u].z), uint32_t(q[u].w)};
                half2* fl = reinterpret_cast<half2*>(&lo[u].x[0]);
                half2* fh = reinterpret_cast<half2*>(&hi[u].x[0]);
#pragma unroll
                for (int t = 0; t < 4; ++t) {
                    uint32_t a = (v[t] << 6) & 0x03C003C0u, b = (v[t] >> 2) & 0x03C003C0u;
                    uint32_t e = (v[t] << 2) & 0x03C003C0u, f = (v[t] >> 6) & 0x03C003C0u;
                    fl[2 * t]     = __hfma2(*reinterpret_cast<half2*>(&a), sc0, mn0);
                    fl[2 * t + 1] = __hfma2(*reinterpret_cast<half2*>(&b), sc0, mn0);
                    fh[2 * t]     = __hfma2(*reinterpret_cast<half2*>(&e), sc1, mn1);
                    fh[2 * t + 1] = __hfma2(*reinterpret_cast<half2*>(&f), sc1, mn1);
                }
                // The next 32 qs bytes are in flight while these are multiplied.
                if (j < 3) q[u] = ld(sb, 256 + (2 * (j + 1) + u) * 256);
                else if (sb + 1 < sb1) q[u] = ld(sb + 1, 256 + u * 256);
            }
#pragma unroll
            for (int u = 0; u < 2; ++u) {
                FragB fb;
                wmma::load_matrix_sync(fb, &s_x[0][64 * j + 16 * u], kLd);
                wmma::mma_sync(c, lo[u], fb, c);
                wmma::load_matrix_sync(fb, &s_x[0][64 * j + 32 + 16 * u], kLd);
                wmma::mma_sync(c, hi[u], fb, c);
            }
        }
    }
    if (!ok) return;
    wmma::store_matrix_sync(s_c[warp], c, 16, wmma::mem_row_major);
    __syncwarp();
    for (int i = lane; i < 256; i += 32) {
        const int rr = i & 15, col = i >> 4;
        if (col < ncols) {
            float* d = y + size_t(col) * n_out + tile * 16 + rr;
            const float v = s_c[warp][rr * 16 + col] * (1.0f / kDown);
            if (splits > 1) atomicAdd(d, v);
            else *d = v;
        }
    }
#endif
}

// ---- 17..128 columns: k_q4k_block with G column groups of 16 behind every decoded fragment, so that a prompt of a few
// hundred tokens is multiplied from the packed weights with one or a few passes over them instead of an unpacked copy.
template <int G>
__global__ void __launch_bounds__(128) k_q4k_wide(Segs sg, int nseg, int tiles, const __half* __restrict__ x, int n_in,
                                                  int col0, int ncols, int splits) {
#ifdef GLIMMER_V70_DEVICE
    using namespace nvcuda;
    using FragA = wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major>;
    using FragB = wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::col_major>;
    constexpr int kLd = 64 + 8;                      // a quarter superblock of every column at a time
    __shared__ __align__(16) half s_x[G * 16][kLd];
    const int tid = int(threadIdx.x), warp = tid >> 5, lane = tid & 31;
    const int r = ((lane >> 4) & 1) * 4 + ((lane >> 2) & 1) * 8 + (lane & 3);   // row_of_lane
    int tile = int(blockIdx.x) * 4 + warp;
    const uint8_t* w; float* y; int n_out;
    const bool ok = tile < tiles && find_seg(sg, nseg, tile, w, y, n_out);
    const int nsb = n_in / 256, per = (nsb + splits - 1) / splits;
    const int sb0 = int(blockIdx.y) * per, sb1 = min(nsb, sb0 + per);
    const uint8_t* tw = ok ? w + size_t(tile) * nsb * kTileBytes : nullptr;
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> c[G];
#pragma unroll
    for (int g = 0; g < G; ++g) wmma::fill_fragment(c[g], 0.0f);
    auto ld = [&](int sb, int off) { return *reinterpret_cast<const int4*>(tw + size_t(sb) * kTileBytes + off + r * 16); };
    int4 q[2] = {}, h = {};
    if (ok && sb0 < sb1) { q[0] = ld(sb0, 256); q[1] = ld(sb0, 512); }
    for (int sb = sb0; sb < sb1; ++sb) {
        if (ok) h = ld(sb, 0);
        const float2 dm = header_dm(h.x);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            __syncthreads();
            for (int i = tid; i < G * 16 * 8; i += 128) {
                const int col = i >> 3, k8 = (i & 7) * 8;
                *reinterpret_cast<int4*>(&s_x[col][k8]) = (col < ncols)
                    ? *reinterpret_cast<const int4*>(x + size_t(col0 + col) * n_in + sb * 256 + j * 64 + k8) : make_int4(0, 0, 0, 0);
            }
            __syncthreads();
            if (!ok) continue;
            int s0, m0, s1, m1;
            sub_scales(uint32_t(h.y), uint32_t(h.z), uint32_t(h.w), j, s0, m0, s1, m1);
            const half2 sc[2] = {__float2half2_rn(dm.x * kNibble * float(s0)), __float2half2_rn(dm.x * kNibble * float(s1))};
            const half2 mn[2] = {__float2half2_rn(-dm.y * kDown * float(m0)), __float2half2_rn(-dm.y * kDown * float(m1))};
#pragma unroll
            for (int u = 0; u < 2; ++u) {
                const uint32_t v[4] = {uint32_t(q[u].x), uint32_t(q[u].y), uint32_t(q[u].z), uint32_t(q[u].w)};
                if (j < 3) q[u] = ld(sb, 256 + (2 * (j + 1) + u) * 256);
                else if (sb + 1 < sb1) q[u] = ld(sb + 1, 256 + u * 256);
#pragma unroll
                for (int half_ = 0; half_ < 2; ++half_) {
                    FragA fa;
                    half2* f = reinterpret_cast<half2*>(&fa.x[0]);
#pragma unroll
                    for (int t = 0; t < 4; ++t) {
                        uint32_t a = (half_ ? v[t] << 2 : v[t] << 6) & 0x03C003C0u, b = (half_ ? v[t] >> 6 : v[t] >> 2) & 0x03C003C0u;
                        f[2 * t]     = __hfma2(*reinterpret_cast<half2*>(&a), sc[half_], mn[half_]);
                        f[2 * t + 1] = __hfma2(*reinterpret_cast<half2*>(&b), sc[half_], mn[half_]);
                    }
#pragma unroll
                    for (int g = 0; g < G; ++g) {
                        FragB fb;
                        wmma::load_matrix_sync(fb, &s_x[g * 16][32 * half_ + 16 * u], kLd);
                        wmma::mma_sync(c[g], fa, fb, c[g]);
                    }
                }
            }
        }
    }
    __syncthreads();
    if (!ok) return;
    float* s_c = reinterpret_cast<float*>(&s_x[0][0]) + warp * 256;   // G * 2304 bytes of columns: room for 4 x 1 KB from G = 2
#pragma unroll
    for (int g = 0; g < G; ++g) {
        wmma::store_matrix_sync(s_c, c[g], 16, wmma::mem_row_major);
        __syncwarp();
        for (int i = lane; i < 256; i += 32) {
            const int rr = i & 15, col = g * 16 + (i >> 4);
            if (col < ncols) {
                float* d = y + size_t(col0 + col) * n_out + tile * 16 + rr;
                const float v = s_c[rr * 16 + (i >> 4)] * (1.0f / kDown);
                if (splits > 1) atomicAdd(d, v);
                else *d = v;
            }
        }
        __syncwarp();
    }
#endif
}

// ---- One column, int8. A warp takes every fourth superblock of a tile; lanes r and r + 16 hold row r's first and last
// 16 bytes of each 32-byte half. The min term uses the dp4a sum of the quantized activations, as the GGUF-order kernels do.
__device__ __forceinline__ float vec_partial(const uint8_t* __restrict__ tw, const Q81* __restrict__ x, int nsb, int first, int lane) {
    const int r = lane & 15, h = lane >> 4;
    float acc = 0.0f;
    for (int sb = first; sb < nsb; sb += 4) {
        const uint8_t* p = tw + size_t(sb) * kTileBytes + r * 16;
        const int4 hd = *reinterpret_cast<const int4*>(p);
        int4 q[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) q[j] = *reinterpret_cast<const int4*>(p + 256 + (2 * j + h) * 256);
        const float2 dm = header_dm(hd.x);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const Q81* x0 = x + sb * 8 + 2 * j;
            const Q81* x1 = x0 + 1;
            int s0, m0, s1, m1;
            sub_scales(uint32_t(hd.y), uint32_t(hd.z), uint32_t(hd.w), j, s0, m0, s1, m1);
            const int v[4] = {q[j].x, q[j].y, q[j].z, q[j].w};
            int d0 = 0, d1 = 0, su0 = 0, su1 = 0;
#pragma unroll
            for (int t = 0; t < 4; ++t) {
                const int u0 = reinterpret_cast<const int*>(x0->qs + 16 * h)[t];
                const int u1 = reinterpret_cast<const int*>(x1->qs + 16 * h)[t];
                d0 = STRATA_DP4A(v[t] & 0x0f0f0f0f, u0, d0);
                d1 = STRATA_DP4A((v[t] >> 4) & 0x0f0f0f0f, u1, d1);
                su0 = STRATA_DP4A(0x01010101, u0, su0);
                su1 = STRATA_DP4A(0x01010101, u1, su1);
            }
            const float e0 = __low2float(x0->ds), e1 = __low2float(x1->ds);
            acc += dm.x * (e0 * float(s0 * d0) + e1 * float(s1 * d1)) - dm.y * (e0 * float(m0 * su0) + e1 * float(m1 * su1));
        }
    }
    return acc + __shfl_xor_sync(0xffffffffu, acc, 16);
}

__global__ void __launch_bounds__(128) k_q4k_vec(Segs sg, int nseg, const Q81* __restrict__ x, int n_in) {
    __shared__ float s[4][16];
    const int lane = int(threadIdx.x) & 31, warp = int(threadIdx.x) >> 5;
    int tile = int(blockIdx.x);
    const uint8_t* w; float* y; int n_out;
    if (!find_seg(sg, nseg, tile, w, y, n_out)) return;
    const int nsb = n_in / 256;
    const float a = vec_partial(w + size_t(tile) * nsb * kTileBytes, x, nsb, warp, lane);
    if (lane < 16) s[warp][lane] = a;
    __syncthreads();
    if (threadIdx.x < 16) y[tile * 16 + lane] = (s[0][lane] + s[1][lane]) + (s[2][lane] + s[3][lane]);
}

__global__ void __launch_bounds__(256) k_q4k_vec_swiglu(const uint8_t* __restrict__ wg, const uint8_t* __restrict__ wu,
                                                        const Q81* __restrict__ x, float* __restrict__ act, int n_in) {
    __shared__ float s[8][16];
    const int lane = int(threadIdx.x) & 31, warp = int(threadIdx.x) >> 5;
    const int nsb = n_in / 256;
    const uint8_t* w = (warp < 4) ? wg : wu;
    const float a = vec_partial(w + size_t(blockIdx.x) * nsb * kTileBytes, x, nsb, warp & 3, lane);
    if (lane < 16) s[warp][lane] = a;
    __syncthreads();
    if (threadIdx.x < 16) {
        const float g = (s[0][lane] + s[1][lane]) + (s[2][lane] + s[3][lane]);
        const float u = (s[4][lane] + s[5][lane]) + (s[6][lane] + s[7][lane]);
        act[blockIdx.x * 16 + lane] = (g / (1.0f + expf(-g))) * u;
    }
}

// The values of nc_dequant_to_f16 on the GGUF layout (fmaf(d * scale, n, -dmin * min) rounded once to f16).
// A block takes one tile of 16 rows x 256 elements. A warp takes two rows and a lane 8 + 8 elements of them, placed so that
// the lanes of one store instruction write whole 64-byte runs of a row.
__global__ void __launch_bounds__(256) k_q4k_dequant(const uint8_t* __restrict__ w, __half* __restrict__ dst, int n_in) {
    const int t = threadIdx.x & 1, u = (threadIdx.x >> 1) & 7, r = threadIdx.x >> 4;
    const int nsb = n_in / 256;
    const int tile = int(blockIdx.x) / nsb, sb = int(blockIdx.x) % nsb;
    const uint8_t* p = w + size_t(blockIdx.x) * kTileBytes + r * 16;
    const int4 hd = *reinterpret_cast<const int4*>(p);
    const uint2 q = *reinterpret_cast<const uint2*>(p + 256 + u * 256 + t * 8);
    const float2 dm = header_dm(hd.x);
    const int j = u >> 1;
    int s0, m0, s1, m1;
    sub_scales(uint32_t(hd.y), uint32_t(hd.z), uint32_t(hd.w), j, s0, m0, s1, m1);
    const float a0 = dm.x * float(s0), n0 = dm.y * float(m0), a1 = dm.x * float(s1), n1 = dm.y * float(m1);
    __half* y = dst + (size_t(tile) * 16 + r) * n_in + sb * 256 + 64 * j + (u & 1) * 16 + t * 8;
    half2 lo[4], hi[4];
#pragma unroll
    for (int e = 0; e < 4; ++e) {
        const uint32_t v = ((e < 2) ? q.x : q.y) >> (16 * (e & 1));
        lo[e] = __floats2half2_rn(fmaf(a0, float(v & 15u), -n0), fmaf(a0, float((v >> 8) & 15u), -n0));
        hi[e] = __floats2half2_rn(fmaf(a1, float((v >> 4) & 15u), -n1), fmaf(a1, float((v >> 12) & 15u), -n1));
    }
    *reinterpret_cast<int4*>(y) = *reinterpret_cast<const int4*>(lo);
    *reinterpret_cast<int4*>(y + 32) = *reinterpret_cast<const int4*>(hi);
}

__global__ void k_f16_perm(const float* __restrict__ x, __half* __restrict__ dst, int total) {
    const int i = (blockIdx.x * blockDim.x + threadIdx.x) * 4;
    if (i >= total) return;
    const float4 v = *reinterpret_cast<const float4*>(x + i);
    half2 o[2] = {__floats2half2_rn(v.x, v.z), __floats2half2_rn(v.y, v.w)};
    *reinterpret_cast<int2*>(dst + i) = *reinterpret_cast<const int2*>(o);
}

Segs make_segs(int nseg, const void* const* w, float* const* y, const int* n_out, int& tiles) {
    if (nseg < 1 || nseg > 4) throw std::invalid_argument("glimmer v70: 1..4 matrices a launch");
    Segs sg{};
    tiles = 0;
    for (int i = 0; i < nseg; ++i) {
        sg.w[i] = static_cast<const uint8_t*>(w[i]);
        sg.y[i] = y[i];
        sg.n[i] = n_out[i];
        tiles += n_out[i] / 16;
    }
    return sg;
}

}  // namespace

bool pack_supported(int dev, int ggml_type, int n_in, int n_out) {
    static const bool on = [] { const char* v = std::getenv("GLIMMER_PACK_Q4K"); return v == nullptr || v[0] != '0'; }();
    if (!on || ggml_type != 12 || n_in % 256 != 0 || n_out % 16 != 0) return false;
    int major = 0, minor = 0;
    cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev);
    cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev);
    return major == 7 && minor == 0;
}

bool pack_q4k(const uint8_t* src, uint8_t* dst, int n_in, int n_out) {
    const size_t nsb = static_cast<size_t>(n_in) / 256, row = nsb * 144;
    const int tiles = n_out / 16;
    std::atomic<bool> ok{true};
    std::atomic<int> next{0};
    auto work = [&] {
        for (int t0; (t0 = next.fetch_add(16)) < tiles && ok.load(std::memory_order_relaxed);) {
            for (int t = t0; t < std::min(tiles, t0 + 16); ++t) {
                for (int r = 0; r < 16; ++r) {
                    const uint8_t* s = src + (static_cast<size_t>(t) * 16 + r) * row;
                    for (size_t sb = 0; sb < nsb; ++sb, s += 144) {
                        __half d;
                        std::memcpy(&d, s, 2);
                        // d * 63 * kNibble must stay finite in f16 (scales have 6 bits)
                        if (!(std::fabs(__half2float(d)) * 63.0f * kNibble < 65504.0f)) { ok = false; return; }
                        uint8_t* p = dst + (static_cast<size_t>(t) * nsb + sb) * kTileBytes + r * 16;
                        std::memcpy(p, s, 16);
                        for (int u = 0; u < 8; ++u) std::memcpy(p + 256 + u * 256, s + 16 + u * 16, 16);
                    }
                }
            }
        }
    };
    const int nt = static_cast<int>(std::max(1u, std::min(8u, std::thread::hardware_concurrency())));
    std::vector<std::thread> th;
    for (int i = 1; i < nt; ++i) th.emplace_back(work);
    work();
    for (auto& t : th) t.join();
    return ok;
}

void to_f16_perm(const float* x, __half* dst, int total, cudaStream_t s) {
    k_f16_perm<<<(total / 4 + 255) / 256, 256, 0, s>>>(x, dst, total);
    check("f16 permute");
}

void q4k_block(int nseg, const void* const* w, float* const* y, const int* n_out, const __half* x, int n_in, int T,
               cudaStream_t s) {
    if (T < 1 || T > 16) throw std::invalid_argument("glimmer v70: 1..16 columns");
    static const int target = [] { const char* v = std::getenv("GLIMMER_V70_BLOCKS"); return v ? std::atoi(v) : 240; }();
    int tiles = 0;
    const Segs sg = make_segs(nseg, w, y, n_out, tiles);
    const int blocks = (tiles + 3) / 4, nsb = n_in / 256;
    // Few rows: split k as well, so that every SM has work (the splits add into y).
    int splits = std::max(1, std::min(nsb / 2, (target + blocks / 2) / blocks));
    const int per = (nsb + splits - 1) / splits;
    splits = (nsb + per - 1) / per;
    if (splits > 1) for (int i = 0; i < nseg; ++i) cudaMemsetAsync(y[i], 0, sizeof(float) * size_t(T) * n_out[i], s);
    k_q4k_block<<<dim3(unsigned(blocks), unsigned(splits)), 128, 0, s>>>(sg, nseg, tiles, x, n_in, T, splits);
    check("block GEMM");
}

void q4k_wide(int nseg, const void* const* w, float* const* y, const int* n_out, const __half* x, int n_in, int T, cudaStream_t s) {
    if (T < 17) throw std::invalid_argument("glimmer v70: 17 columns or more");
    int tiles = 0;
    const Segs sg = make_segs(nseg, w, y, n_out, tiles);
    const int blocks = (tiles + 3) / 4, nsb = n_in / 256;
    int splits = std::max(1, std::min(nsb / 2, (240 + blocks / 2) / blocks));
    const int per = (nsb + splits - 1) / splits;
    splits = (nsb + per - 1) / per;
    if (splits > 1) for (int i = 0; i < nseg; ++i) cudaMemsetAsync(y[i], 0, sizeof(float) * size_t(T) * n_out[i], s);
    const int groups = (T + 15) / 16, passes = (groups + 7) / 8;
    for (int p = 0, g0 = 0; p < passes; ++p) {
        const int g = (groups - g0 + passes - p - 1) / (passes - p), col0 = g0 * 16, n = std::min(T - col0, g * 16);
        const dim3 grid = dim3(static_cast<unsigned>(blocks), static_cast<unsigned>(splits));
        switch (g) {
            case 1: case 2: k_q4k_wide<2><<<grid, 128, 0, s>>>(sg, nseg, tiles, x, n_in, col0, n, splits); break;
            case 3: k_q4k_wide<3><<<grid, 128, 0, s>>>(sg, nseg, tiles, x, n_in, col0, n, splits); break;
            case 4: k_q4k_wide<4><<<grid, 128, 0, s>>>(sg, nseg, tiles, x, n_in, col0, n, splits); break;
            case 5: k_q4k_wide<5><<<grid, 128, 0, s>>>(sg, nseg, tiles, x, n_in, col0, n, splits); break;
            case 6: k_q4k_wide<6><<<grid, 128, 0, s>>>(sg, nseg, tiles, x, n_in, col0, n, splits); break;
            case 7: k_q4k_wide<7><<<grid, 128, 0, s>>>(sg, nseg, tiles, x, n_in, col0, n, splits); break;
            default: k_q4k_wide<8><<<grid, 128, 0, s>>>(sg, nseg, tiles, x, n_in, col0, n, splits); break;
        }
        g0 += g;
    }
    check("wide GEMM");
}

void q4k_vec(int nseg, const void* const* w, float* const* y, const int* n_out, const void* x_q8_1, int n_in, cudaStream_t s) {
    int tiles = 0;
    const Segs sg = make_segs(nseg, w, y, n_out, tiles);
    k_q4k_vec<<<unsigned(tiles), 128, 0, s>>>(sg, nseg, static_cast<const Q81*>(x_q8_1), n_in);
    check("GEMV");
}

void q4k_vec_swiglu(const void* w_gate, const void* w_up, const void* x_q8_1, float* act, int n_in, int n_out, cudaStream_t s) {
    k_q4k_vec_swiglu<<<unsigned(n_out / 16), 256, 0, s>>>(static_cast<const uint8_t*>(w_gate), static_cast<const uint8_t*>(w_up),
                                                          static_cast<const Q81*>(x_q8_1), act, n_in);
    check("SwiGLU GEMV");
}

void q4k_dequant_f16(const void* w, __half* dst, int n_in, int n_out, cudaStream_t s) {
    k_q4k_dequant<<<unsigned(size_t(n_out / 16) * (n_in / 256)), 256, 0, s>>>(static_cast<const uint8_t*>(w), dst, n_in);
    check("dequant");
}

}  // namespace strata::glimmer::v70
