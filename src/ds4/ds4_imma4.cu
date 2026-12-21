// src/ds4/ds4_imma4.cu - Opt-in sm_80+ int8 tensor-core (mma.sync.m16n8k32) IQ4_XS dense kernels.
#include "ds4_imma4.cuh"

#if !defined(MAYA_USE_HIP) && !defined(MAYA_USE_SYCL)

#include "ds4_pdl.cuh"

#include <cuda_fp16.h>
#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdlib>

namespace maya::ds4::gguf::imma4 {

namespace {

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
// ggml kvalues_iq4nl[16] = {-127,-104,-83,-65, -49,-35,-22,-10, 1,13,25,38, 53,69,89,113}
constexpr uint32_t kIq4Lut0 = 0xbfad9881u;   // {-127, -104, -83, -65}
constexpr uint32_t kIq4Lut1 = 0xf6eaddcfu;   // { -49,  -35, -22, -10}
constexpr uint32_t kIq4Lut2 = 0x26190d01u;   // {   1,   13,  25,  38}
constexpr uint32_t kIq4Lut3 = 0x71594535u;   // {  53,   69,  89, 113}

__device__ __forceinline__ int2 iq4_tab16_reg(uint32_t q4) {
    uint32_t tmp[2];
    const uint32_t sel = 0x32103210u | ((q4 & 0x88888888u) >> 1);
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const uint32_t sh = 16 * i;
        const uint32_t lo = __byte_perm(kIq4Lut0, kIq4Lut1, q4 >> sh);
        const uint32_t hi = __byte_perm(kIq4Lut2, kIq4Lut3, q4 >> sh);
        tmp[i] = __byte_perm(lo, hi, sel >> sh);
    }
    return make_int2((int) __byte_perm(tmp[0], tmp[1], 0x6420), (int) __byte_perm(tmp[0], tmp[1], 0x7531));
}
#endif

struct Jobs {
    iq::MvJob j[kMaxMvJobs];
};
static_assert(sizeof(Jobs) == (size_t) kMaxMvJobs * sizeof(iq::MvJob), "Jobs must have no implicit padding bytes");

// ------------------------------------------------------------------ IQ4_XS IMMA GEMV / small-batch GEMM
// Mode A (SPLIT_K = 1): 4 warps/CTA, each warp owns one 16-row tile (64 rows/CTA), zero __syncthreads() in K-loop.
// Mode B (SPLIT_K = 4): 4 warps/CTA split K super-blocks for one 16-row tile (16 rows/CTA), small smem reduction.
// Single uint4 coalesced header load gets both (ra, rb) headers; single uint4 weight load per sub-block pair
// feeds register-only iq4_tab16_reg -> mma.sync.aligned.m16n8k32 directly (zero min term).
template <int NG, int SPLIT_K>
__global__ void __launch_bounds__(128) imma4_iq4xs_kernel(const Jobs J) {
    pdl_wait();
    pdl_trigger();
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    constexpr int kWarps = 4;
    const iq::MvJob& b = J.j[blockIdx.y];
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int tile_m = SPLIT_K == 1 ? ((int) blockIdx.x * kWarps + warp) : (int) blockIdx.x;
    const int r0 = tile_m * kTileM;
    if (r0 >= b.n) return;

    const int nsb = b.k / 32;
    const int nkb = b.k / kTileK;
    const int ncol = b.ncol;
    const int ra = r0 + g;
    const int rb = r0 + g + 8;
    const size_t tile_stride = (size_t) nkb * kIq4XsTileBytes;
    const uint8_t* tile_base = b.w + (size_t) tile_m * tile_stride;

    float4 acc[NG];
#pragma unroll
    for (int G = 0; G < NG; ++G) acc[G] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);

    const int sb_start = SPLIT_K == 1 ? 0 : warp;
    const int sb_step = SPLIT_K == 1 ? 1 : kWarps;

    for (int sb = sb_start; sb < nkb; sb += sb_step) {
        const uint8_t* tp = tile_base + (size_t) sb * kIq4XsTileBytes;
        // One uint4 loads both row ra (x,y) and row rb (z,w) 8-byte IQ4_XS headers.
        const uint4 hab = __ldg((const uint4*) (tp + (size_t) g * 16u));
        const float da = __half2float(__ushort_as_half((uint16_t) (hab.x & 0xffffu)));
        const uint32_t sha = hab.x >> 16;
        const uint32_t sla = hab.y;
        const float db = __half2float(__ushort_as_half((uint16_t) (hab.z & 0xffffu)));
        const uint32_t shb = hab.z >> 16;
        const uint32_t slb = hab.w;

        const uint8_t* qbase = tp + 128u;

#pragma unroll
        for (int pr = 0; pr < 4; ++pr) {
            const uint4 qw = __ldg((const uint4*) (qbase + (size_t) pr * 512u + (size_t) lane * 16u));

#pragma unroll
            for (int half = 0; half < 2; ++half) {
                const int ib = 2 * pr + half;
                const int kb = sb * 8 + ib;
                const uint32_t qra = half == 0 ? qw.x : qw.z;
                const uint32_t qrb = half == 0 ? qw.y : qw.w;
                // iq4_tab16_reg produces (a0, a2) for ra and (a1, a3) for rb in m16n8k32 operand order.
                const int2 va = iq4_tab16_reg(qra);
                const int2 vb = iq4_tab16_reg(qrb);
                const uint32_t a0 = (uint32_t) va.x, a2 = (uint32_t) va.y;
                const uint32_t a1 = (uint32_t) vb.x, a3 = (uint32_t) vb.y;

                const int lsa = (int) (((sla >> (4 * ib)) & 15u) | (((sha >> (2 * ib)) & 3u) << 4)) - 32;
                const int lsb = (int) (((slb >> (4 * ib)) & 15u) | (((shb >> (2 * ib)) & 3u) << 4)) - 32;
                const float fa = da * (float) lsa;
                const float fb = db * (float) lsb;

#pragma unroll
                for (int G = 0; G < NG; ++G) {
                    const int cb = G * 8 + g;
                    uint32_t b0 = 0u, b1 = 0u;
                    if (cb < ncol) {
                        const uint32_t* xp = (const uint32_t*) (b.xq + (size_t) cb * b.k + (size_t) kb * 32u);
                        b0 = __ldg(xp + t);
                        b1 = __ldg(xp + 4 + t);
                    }
                    int d0 = 0, d1 = 0, d2 = 0, d3 = 0;
                    asm volatile(
                        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
                        "{%10,%10,%10,%10};\n"
                        : "=r"(d0), "=r"(d1), "=r"(d2), "=r"(d3)
                        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(0));

                    const int c0 = G * 8 + 2 * t;
                    const float xd0 = c0 < ncol ? __ldg(b.xd + (size_t) c0 * nsb + kb) : 0.0f;
                    const float xd1 = (c0 + 1) < ncol ? __ldg(b.xd + (size_t) (c0 + 1) * nsb + kb) : 0.0f;

                    acc[G].x = fmaf(fa * xd0, (float) d0, acc[G].x);
                    acc[G].y = fmaf(fa * xd1, (float) d1, acc[G].y);
                    acc[G].z = fmaf(fb * xd0, (float) d2, acc[G].z);
                    acc[G].w = fmaf(fb * xd1, (float) d3, acc[G].w);
                }
            }
        }
    }

    if constexpr (SPLIT_K == 1) {
        const float ba = b.bias != nullptr && ra < b.n ? b.bias[ra] : 0.0f;
        const float bb = b.bias != nullptr && rb < b.n ? b.bias[rb] : 0.0f;
#pragma unroll
        for (int G = 0; G < NG; ++G) {
            const int c0 = G * 8 + 2 * t;
            if (ra < b.n) {
                if (c0 < ncol) b.y[(size_t) c0 * b.ycs + ra] = b.alpha * acc[G].x + ba;
                if (c0 + 1 < ncol) b.y[(size_t) (c0 + 1) * b.ycs + ra] = b.alpha * acc[G].y + ba;
            }
            if (rb < b.n) {
                if (c0 < ncol) b.y[(size_t) c0 * b.ycs + rb] = b.alpha * acc[G].z + bb;
                if (c0 + 1 < ncol) b.y[(size_t) (c0 + 1) * b.ycs + rb] = b.alpha * acc[G].w + bb;
            }
        }
    } else {
        __shared__ float red[kWarps][kTileM][8 * NG];
#pragma unroll
        for (int G = 0; G < NG; ++G) {
            const int c0 = G * 8 + 2 * t;
            red[warp][g][c0] = acc[G].x;
            red[warp][g][c0 + 1] = acc[G].y;
            red[warp][g + 8][c0] = acc[G].z;
            red[warp][g + 8][c0 + 1] = acc[G].w;
        }
        __syncthreads();
        constexpr int CW = 8 * NG;
        for (int i = threadIdx.x; i < kTileM * CW; i += 128) {
            const int r = i / CW, c = i % CW;
            if (r0 + r < b.n && c < ncol) {
                const float v = (red[0][r][c] + red[1][r][c]) + (red[2][r][c] + red[3][r][c]);
                b.y[(size_t) c * b.ycs + (r0 + r)] =
                    b.alpha * v + (b.bias != nullptr ? b.bias[r0 + r] : 0.0f);
            }
        }
    }
#else
#if defined(__CUDA_ARCH__)
    __trap();
#endif
    (void) J;
#endif
}

// ------------------------------------------------------------------ Prefill FP16 row reconstruction
// Grid: (k / 256, n / 16), 32 threads/block (1 warp per 16x256 tile).
__global__ void imma4_iq4xs_f16_rows_kernel(const uint8_t* __restrict__ raw, int k, int n,
                                            uint16_t* __restrict__ dst, int ld_dst) {
    pdl_wait();
    pdl_trigger();
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const int sb = (int) blockIdx.x;
    const int tile_m = (int) blockIdx.y;
    const int nkb = k / kTileK;
    const int lane = threadIdx.x & 31;
    const int g = lane >> 2, t = lane & 3;
    const int ra = tile_m * kTileM + g, rb = ra + 8;
    const uint8_t* tp = raw + ((size_t) tile_m * (size_t) nkb + (size_t) sb) * kIq4XsTileBytes;
    const uint4 hab = __ldg((const uint4*) (tp + (size_t) g * 16u));
    const float da = __half2float(__ushort_as_half((uint16_t) (hab.x & 0xffffu)));
    const uint32_t sha = hab.x >> 16, sla = hab.y;
    const float db = __half2float(__ushort_as_half((uint16_t) (hab.z & 0xffffu)));
    const uint32_t shb = hab.z >> 16, slb = hab.w;
    const uint8_t* qbase = tp + 128u;

#pragma unroll
    for (int pr = 0; pr < 4; ++pr) {
        const uint4 qw = __ldg((const uint4*) (qbase + (size_t) pr * 512u + (size_t) lane * 16u));
#pragma unroll
        for (int half = 0; half < 2; ++half) {
            const int ib = 2 * pr + half;
            const int col0 = sb * kTileK + ib * 32;
            const int2 va = iq4_tab16_reg(half == 0 ? qw.x : qw.z);
            const int2 vb = iq4_tab16_reg(half == 0 ? qw.y : qw.w);
            const int lsa = (int) (((sla >> (4 * ib)) & 15u) | (((sha >> (2 * ib)) & 3u) << 4)) - 32;
            const int lsb = (int) (((slb >> (4 * ib)) & 15u) | (((shb >> (2 * ib)) & 3u) << 4)) - 32;
            const float fa = da * (float) lsa, fb = db * (float) lsb;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                if (ra < n) {
                    dst[(size_t) ra * ld_dst + col0 + 4 * t + j] =
                        __half_as_ushort(__float2half_rn(fa * (float) (int8_t) ((va.x >> (8 * j)) & 0xffu)));
                    dst[(size_t) ra * ld_dst + col0 + 16 + 4 * t + j] =
                        __half_as_ushort(__float2half_rn(fa * (float) (int8_t) ((va.y >> (8 * j)) & 0xffu)));
                }
                if (rb < n) {
                    dst[(size_t) rb * ld_dst + col0 + 4 * t + j] =
                        __half_as_ushort(__float2half_rn(fb * (float) (int8_t) ((vb.x >> (8 * j)) & 0xffu)));
                    dst[(size_t) rb * ld_dst + col0 + 16 + 4 * t + j] =
                        __half_as_ushort(__float2half_rn(fb * (float) (int8_t) ((vb.y >> (8 * j)) & 0xffu)));
                }
            }
        }
    }
#else
#if defined(__CUDA_ARCH__)
    __trap();
#endif
    (void) raw;
    (void) k;
    (void) n;
    (void) dst;
    (void) ld_dst;
#endif
}

std::atomic<int> g_mode_override{-1};

}  // namespace

bool device_ok(int dev) {
    static std::atomic<int> known[64];
    if (dev < 0) {
        if (cudaGetDevice(&dev) != cudaSuccess) return false;
    }
    if (dev < 0 || dev >= 64) return false;
    int v = known[dev].load(std::memory_order_relaxed);
    if (v == 0) {
        int major = 0;
        v = (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess && major >= 8) ? 2 : 1;
        known[dev].store(v, std::memory_order_relaxed);
    }
    return v == 2;
}

int env_mode() {
    static const int env_v =
        resolve_mode(std::getenv("MAYA_DS4_IQ4XS_IMMA"), std::getenv("DS4_IQ4XS_IMMA"), -1);
    const int ov = g_mode_override.load(std::memory_order_relaxed);
    return ov >= 0 ? resolve_mode(nullptr, nullptr, ov) : env_v;
}

void set_mode_override(int mode) {
    g_mode_override.store(mode, std::memory_order_relaxed);
}

bool shape_enabled(int gg_type, int n, int k, int dev) {
    const int m = env_mode();
    if (!shape_eligible(m, gg_type, n, k, true)) return false;
    return device_ok(dev);
}

bool mv(const iq::MvJob* jobs, int nj, cudaStream_t s) {
    if (jobs == nullptr || nj <= 0 || nj > kMaxMvJobs || !device_ok()) return false;
    Jobs J{};
    int max_n = 0, max_c = 1, min_k = 1 << 30;
    for (int i = 0; i < nj; ++i) {
        const iq::MvJob& q = jobs[i];
        if (!shape_valid(q.type, q.n, q.k) || q.w == nullptr || q.xq == nullptr || q.xd == nullptr ||
            q.y == nullptr || q.ncol < 1 || q.ncol > kMaxMvCols ||
            ((uintptr_t) q.w & 15u) != 0 || ((uintptr_t) q.xq & 3u) != 0 || ((uintptr_t) q.xd & 3u) != 0)
            return false;
        J.j[i] = q;
        max_n = std::max(max_n, q.n);
        max_c = std::max(max_c, q.ncol);
        min_k = std::min(min_k, q.k);
    }
    const LaunchPlan p = plan_mv_launch(nj, max_n, min_k, max_c);
    if (p.grid_x == 0) return false;
    const dim3 grid(p.grid_x, p.grid_y);
    if (!p.split_k) {
        if (p.ng == 1) pdl_launch(imma4_iq4xs_kernel<1, 1>, grid, 128, 0, s, J);
        else pdl_launch(imma4_iq4xs_kernel<2, 1>, grid, 128, 0, s, J);
    } else {
        if (p.ng == 1) pdl_launch(imma4_iq4xs_kernel<1, 4>, grid, 128, 0, s, J);
        else pdl_launch(imma4_iq4xs_kernel<2, 4>, grid, 128, 0, s, J);
    }
    return true;
}

bool f16_rows(int gg_type, const uint8_t* raw, int k, int n, uint16_t* dst, int ld_dst, cudaStream_t s) {
    if (!shape_valid(gg_type, n, k) || raw == nullptr || dst == nullptr || ld_dst < k ||
        ((uintptr_t) raw & 15u) != 0 || !device_ok())
        return false;
    const dim3 grid((unsigned) (k / kTileK), (unsigned) (n / kTileM));
    pdl_launch(imma4_iq4xs_f16_rows_kernel, grid, 32, 0, s, raw, k, n, dst, ld_dst);
    return true;
}

}  // namespace maya::ds4::gguf::imma4

#endif  // !MAYA_USE_HIP && !MAYA_USE_SYCL
