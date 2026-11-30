// src/kernels/cuda/glm_dense_mv.cuh - one-token GEMV for the dense Q4_K projections (+ BF16 jobs of the same input),
// one persistent launch an input width; engine_take() is called from mv() in glm_fast.cu. Rows bit-identical to
// mv_kernel_t<12> / mv_kernel (BF16) for ncol = 1. MAYA_GLM_DENSE_MV=0: mv's kernels.
//
// Kept from mv (bit-exactness): lane L does calls k = L + 32 t of a row in order (call = 16 values of
// super-block k / 16), dot_q4_K's float expressions, s += call, warp_sum's butterfly, mv_out's alpha * s + bias.
// Changed (all exact): persistent CTA per SM; rows staged with cp.async into a per-warp ring; a lane's activations
// decoded once a launch; scales unpacked once per (block, j) and shuffled to the 4 lanes using them; int -> float
// by the 1.5 * 2^23 magic (products < 2^22). BF16 rows: row_dot_bf16's order, through the same ring.
// Runs per device where it fits: sm_80+ (cp.async) and up to smem_bytes<8192>() = 163,840 B of shared memory a block.
#pragma once
#if !defined(MAYA_USE_HIP)   // (CUDA only: glm_fast.cu includes it outside the AMD build)
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>

namespace dmv {

constexpr int kMaxJobs = 8, kMaxBf16Jobs = 4;
constexpr int BLK = 144;   // Q4_K super-block bytes (256 values)

// One launch: Q4_K jobs that share n_in and the q8_1 activation xq, plus optional BF16 jobs (same n_in, float xf).
struct Batch {
    const uint8_t* w[kMaxJobs];
    float* y[kMaxJobs];
    const float* bias[kMaxJobs];   // nullptr: none
    float alpha[kMaxJobs];
    int row_end[kMaxJobs];         // cumulative n_out
    int n;
    const void* xq;                // q8_1, n_in / 32 blocks
    const int* skip;               // gf::set_skip's flag (nullptr: none)
    const uint16_t* bw[kMaxBf16Jobs];
    float* by[kMaxBf16Jobs];
    const float* bbias[kMaxBf16Jobs];
    float balpha[kMaxBf16Jobs];
    int brow_end[kMaxBf16Jobs];
    int nb;
    const float* xf;               // 16-byte aligned
};

namespace detail {

__device__ __forceinline__ uint32_t prmt(uint32_t a, uint32_t b, uint32_t s) {
    uint32_t r;
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(s));
    return r;
}
__device__ __forceinline__ void cp_async16(void* smem, const void* gmem) {
    const uint32_t s = (uint32_t) __cvta_generic_to_shared(smem);
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(s), "l"(gmem));
#else
    __trap();
#endif
}
__device__ __forceinline__ void cp_async_commit() {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
    asm volatile("cp.async.commit_group;");
#endif
}
template<int N> __device__ __forceinline__ void cp_async_wait() {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
    asm volatile("cp.async.wait_group %0;" ::"n"(N));
#endif
}
__device__ __forceinline__ float mv_out(float alpha, float s, float bias) { return __fadd_rn(__fmul_rn(alpha, s), bias); }

// lane l's call t: dot_q4_K's 4 activation ints, their two 8-int sums, the two q8_1 scales
__device__ __forceinline__ void act_of(const uint8_t* xq, int t, int l, int* u, int* su, float* d8) {
    const int c = l & 15, j = c >> 2, qq = c & 3, kbx = 2 * t + (l >> 4);
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const uint8_t* b = xq + (size_t) (kbx * 8 + 2 * j + i) * 36;
        u[2 * i] = *(const int*) (b + 4 + 4 * qq);
        u[2 * i + 1] = *(const int*) (b + 20 + 4 * qq);
        d8[i] = __low2float(*(const half2*) b);
        su[i] = __dp4a(0x01010101, u[2 * i + 1], __dp4a(0x01010101, u[2 * i], 0));
    }
}

// k0's aux[] for sub-blocks 2j, 2j+1 as one word: bytes sc0, sc1, m0, m1
__device__ __forceinline__ uint32_t scale_word(const uint4& meta, uint32_t sel, uint32_t mA, uint32_t mB, uint32_t mC) {
    const uint32_t z = prmt(meta.y, meta.z, sel), n4 = prmt(meta.w, meta.w >> 4, sel);
    return (z & mA) | ((z >> 2) & mB) | (n4 & mC);
}

// one call, dot_q4_K's float expressions in its order
__device__ __forceinline__ float q4_call(const uint8_t* blk, uint32_t sw, uint32_t dmw, const int* u, const int* su,
                                         const float* d8, int qo) {
    const int v0 = *(const int*) (blk + qo), v1 = *(const int*) (blk + qo + 16);
    const int sc[2] = {(int) (sw & 0xffu), (int) ((sw >> 8) & 0xffu)};
    const int m[2] = {(int) ((sw >> 16) & 0xffu), (int) (sw >> 24)};
    float sumf_d = 0.0f, sumf_m = 0.0f;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int v0i = (v0 >> (4 * i)) & 0x0f0f0f0f;
        const int v1i = (v1 >> (4 * i)) & 0x0f0f0f0f;
        const int dot1 = __dp4a(v1i, u[2 * i + 1], __dp4a(v0i, u[2 * i], 0));
        const float xd = __int_as_float(dot1 * sc[i] + 0x4B400000) - 12582912.0f;   // == (float) (dot1 * sc)
        const float xm = __int_as_float(su[i] * m[i] + 0x4B400000) - 12582912.0f;
        sumf_d += d8[i] * xd;
        sumf_m += d8[i] * xm;
    }
    const float2 dm = __half22float2(*(const half2*) &dmw);
    return dm.x * sumf_d - dm.y * sumf_m;
}

// warp_sum's butterfly for N rows spread over lanes; lane (lane & (32/N - 1)) == 0 holds row lane / (32/N)
template<int N>
__device__ __forceinline__ float reduce_rows(float* v, int lane) {
    int n = N;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        if (n > 1) {
            const bool up = lane & o;
#pragma unroll
            for (int i = 0; i < N / 2; ++i)
                if (i < n / 2) {
                    const float keep = up ? v[i + n / 2] : v[i], send = up ? v[i] : v[i + n / 2];
                    v[i] = keep + __shfl_xor_sync(0xffffffffu, send, o);
                }
            n >>= 1;
        } else {
            v[0] += __shfl_xor_sync(0xffffffffu, v[0], o);
        }
    }
    return v[0];
}

template<int NIN> struct Cfg;   // warps a CTA, rows a unit, units in flight (measured, README)
template<> struct Cfg<2048> { static constexpr int NW = 16, RT = 4, NS = 2; };
template<> struct Cfg<4096> { static constexpr int NW = 16, RT = 2, NS = 2; };
template<> struct Cfg<8192> { static constexpr int NW = 16, RT = 2, NS = 2; };
template<> struct Cfg<16384> { static constexpr int NW = 16, RT = 1, NS = 3; };

template<int NIN>
__host__ __device__ constexpr int smem_bytes() {
    constexpr int SB = (NIN < 4096 ? NIN : 4096) / 256 * BLK;
    return Cfg<NIN>::NW * Cfg<NIN>::NS * Cfg<NIN>::RT * SB + (NIN > 4096 ? NIN / 512 * 32 * 32 : 0);
}

template<int NIN>
__global__ void __launch_bounds__(Cfg<NIN>::NW * 32, 1) q4k_mv_kernel(const MAYA_GRID_CONSTANT Batch J) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
    __trap();   // cp.async: sm_80+
#else
    constexpr int NW = Cfg<NIN>::NW, RT = Cfg<NIN>::RT, NS = Cfg<NIN>::NS;
    constexpr int SLAB = NIN < 4096 ? NIN : 4096;          // inputs a lane's activation registers cover
    constexpr int SB = SLAB / 256 * BLK, RB = NIN / 256 * BLK, Q = NIN / SLAB, CPL = SLAB / 512;
    constexpr bool XS = Q > 1;                              // long rows: activations in shared memory
    constexpr int UB = RT * SB, SEG = SB / 16;
    constexpr int CB = UB >= 4096 ? 4096 : UB >= 2048 ? 2048 : 1024, CH = NIN * 2 / CB, TPC = CB / 512;
    constexpr long long CQ1 = RB / 256, CB1 = NIN * 2 / 256;   // row costs in 256-byte units
    static_assert(CPL % 4 == 0 && 32 % RT == 0, "shape");
    if (J.skip != nullptr && *J.skip) return;
    extern __shared__ __align__(16) uint8_t smem[];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    // warps split bytes: Q4_K rows, then BF16 rows (they land on the last warps)
    const int nq = J.n ? J.row_end[J.n - 1] : 0, nbr = J.nb ? J.brow_end[J.nb - 1] : 0;
    const long long CQ = nq * CQ1, C = CQ + nbr * CB1;
    const long long TW = (long long) gridDim.x * NW, gw = (long long) blockIdx.x * NW + warp;
    const long long c0 = gw * C / TW, c1 = (gw + 1) * C / TW;
    const int rb = (int) ((min(c0, CQ) + CQ1 - 1) / CQ1), re = (int) ((min(c1, CQ) + CQ1 - 1) / CQ1);
    const int bb = (int) ((max(c0 - CQ, 0LL) + CB1 - 1) / CB1), be = (int) ((max(c1 - CQ, 0LL) + CB1 - 1) / CB1);
    const int nuq = (re - rb + RT - 1) / RT * Q, nun = nuq + (be - bb) * CH;   // units: (row group, slab), BF16 chunks
    uint8_t* ring = smem + warp * (NS * UB);
    uint4* xs = (uint4*) (smem + NW * NS * UB);
    auto job_of = [&](int r) {
        int ji = 0;
#pragma unroll
        for (int k = 0; k < kMaxJobs - 1; ++k) ji += (k < J.n - 1 && r >= J.row_end[k]);
        return ji;
    };
    auto bjob_of = [&](int b) {
        int ji = 0;
#pragma unroll
        for (int k = 0; k < kMaxBf16Jobs - 1; ++k) ji += (k < J.nb - 1 && b >= J.brow_end[k]);
        return ji;
    };
    int staged = 0;
    auto stage_next = [&]() {
        if (staged < nun) {
            uint8_t* dst = ring + (staged % NS) * UB;
            if (staged < nuq) {
                const int q = staged % Q, r0 = rb + staged / Q * RT;
                const int j0 = job_of(r0);
                if (Q == 1 && r0 + RT <= re && job_of(r0 + RT - 1) == j0) {   // RT rows back to back: one copy
                    const uint8_t* src = J.w[j0] + (size_t) (r0 - (j0 ? J.row_end[j0 - 1] : 0)) * RB;
#pragma unroll
                    for (int k = 0; k < (RT * SEG + 31) / 32; ++k) {
                        const int s = lane + 32 * k;
                        if ((RT * SEG) % 32 == 0 || s < RT * SEG) cp_async16(dst + s * 16, src + s * 16);
                    }
                } else {
#pragma unroll
                    for (int rr = 0; rr < RT; ++rr) {
                        const int r = min(r0 + rr, re - 1);   // a short last group repeats its last row (not written)
                        const int ji = job_of(r);
                        const uint8_t* src = J.w[ji] + (size_t) (r - (ji ? J.row_end[ji - 1] : 0)) * RB + q * SB;
#pragma unroll
                        for (int k = 0; k < (SEG + 31) / 32; ++k) {
                            const int s = lane + 32 * k;
                            if (s < SEG) cp_async16(dst + rr * SB + s * 16, src + s * 16);
                        }
                    }
                }
            } else {
                const int v = staged - nuq, b = bb + v / CH, ch = v % CH;
                const int ji = bjob_of(b);
                const uint8_t* src =
                    (const uint8_t*) J.bw[ji] + (size_t) (b - (ji ? J.brow_end[ji - 1] : 0)) * (NIN * 2) + ch * CB;
#pragma unroll
                for (int k = 0; k < TPC; ++k) cp_async16(dst + (lane + 32 * k) * 16, src + (lane + 32 * k) * 16);
            }
        }
        ++staged;
        cp_async_commit();   // empty groups keep the wait count uniform
    };
#pragma unroll
    for (int i = 0; i < NS - 1; ++i) stage_next();
    if constexpr (XS) {   // [call t][half][lane] x 16 bytes: (u0..u3), (su0, su1, d80, d81)
        for (int e = threadIdx.x; e < NIN / 512 * 32; e += NW * 32) {
            int u[4], s2[2];
            float d8[2];
            act_of((const uint8_t*) J.xq, e >> 5, e & 31, u, s2, d8);
            xs[((e >> 5) * 2) * 32 + (e & 31)] = make_uint4(u[0], u[1], u[2], u[3]);
            xs[((e >> 5) * 2 + 1) * 32 + (e & 31)] = make_uint4(s2[0], s2[1], __float_as_uint(d8[0]), __float_as_uint(d8[1]));
        }
        __syncthreads();
    }
    if (nun == 0) return;
    const int hb = lane >> 4, jl = (lane & 15) >> 2, qo = 16 + 32 * jl + 4 * (lane & 3);
    const int jd = lane & 3;   // scale decode: this lane unpacks (block lane / 4, j = lane % 4)
    const uint32_t dsel = (jd & 1) ? 0x7632u : 0x5410u;
    const uint32_t dmA = jd < 2 ? 0x3f3f3f3fu : 0u, dmB = jd < 2 ? 0u : 0x30303030u, dmC = jd < 2 ? 0u : 0x0f0f0f0fu;
    int au[XS ? 1 : CPL][4], asu[XS ? 1 : CPL][2];
    float ad[XS ? 1 : CPL][2];
    if constexpr (!XS) {
        if (nuq > 0) {
#pragma unroll
            for (int t = 0; t < CPL; ++t) act_of((const uint8_t*) J.xq, t, lane, au[t], asu[t], ad[t]);
        }
    }
    float s[RT];
    for (int u = 0; u < nuq; ++u) {
        __syncwarp();
        stage_next();
        cp_async_wait<NS - 1>();
        __syncwarp();
        const uint8_t* cur = ring + (u % NS) * UB;
        const int q = u % Q;
        if (q == 0) {
#pragma unroll
            for (int rr = 0; rr < RT; ++rr) s[rr] = 0.0f;
        }
#pragma unroll
        for (int tg = 0; tg < CPL; tg += 4) {   // 4 calls = 8 super-blocks x 4 j = one scale word a lane
            uint32_t swp[RT], dmp[RT];
#pragma unroll
            for (int rr = 0; rr < RT; ++rr) {
                const uint4 meta = *(const uint4*) (cur + rr * SB + (2 * tg + (lane >> 2)) * BLK);
                swp[rr] = scale_word(meta, dsel, dmA, dmB, dmC);
                dmp[rr] = meta.x;
            }
#pragma unroll
            for (int t = tg; t < tg + 4; ++t) {
                int xu[4], xsu[2];
                float xd[2];
                if constexpr (XS) {
                    const uint4 a = xs[((q * CPL + t) * 2) * 32 + lane], b = xs[((q * CPL + t) * 2 + 1) * 32 + lane];
                    xu[0] = a.x, xu[1] = a.y, xu[2] = a.z, xu[3] = a.w;
                    xsu[0] = b.x, xsu[1] = b.y, xd[0] = __uint_as_float(b.z), xd[1] = __uint_as_float(b.w);
                } else {
#pragma unroll
                    for (int i = 0; i < 4; ++i) xu[i] = au[t][i];
                    xsu[0] = asu[t][0], xsu[1] = asu[t][1], xd[0] = ad[t][0], xd[1] = ad[t][1];
                }
                const int src = (2 * (t - tg) + hb) * 4 + jl;
#pragma unroll
                for (int rr = 0; rr < RT; ++rr) {
                    const uint32_t sw = __shfl_sync(0xffffffffu, swp[rr], src);
                    const uint32_t dmw = __shfl_sync(0xffffffffu, dmp[rr], src);
                    s[rr] += q4_call(cur + rr * SB + (2 * t + hb) * BLK, sw, dmw, xu, xsu, xd, qo);
                }
            }
        }
        if (q == Q - 1) {
            const float tot = reduce_rows<RT>(s, lane);
            const int rr = lane / (32 / RT), r = rb + u / Q * RT + rr;
            if ((lane & (32 / RT - 1)) == 0 && r < re) {
                const int ji = job_of(r);
                const int lr = r - (ji ? J.row_end[ji - 1] : 0);
                J.y[ji][lr] = mv_out(J.alpha[ji], tot, J.bias[ji] ? J.bias[ji][lr] : 0.0f);
            }
        }
    }
    float sb = 0.0f;
    for (int u = nuq; u < nun; ++u) {   // BF16 rows: row_dot_bf16, CB bytes a unit
        __syncwarp();
        stage_next();
        cp_async_wait<NS - 1>();
        __syncwarp();
        const uint8_t* cur = ring + (u % NS) * UB;
        const int v = u - nuq, b = bb + v / CH, ch = v % CH;
        if (ch == 0) sb = 0.0f;
        const float4* x4 = (const float4*) J.xf;
#pragma unroll
        for (int tt = 0; tt < TPC; ++tt) {
            const int k = lane + 32 * (ch * TPC + tt);
            const uint4 w = *(const uint4*) (cur + (tt * 32 + lane) * 16);
            const float4 a = x4[2 * k], c = x4[2 * k + 1];
            sb += __uint_as_float(w.x << 16) * a.x + __uint_as_float(w.x & 0xffff0000u) * a.y +
                  __uint_as_float(w.y << 16) * a.z + __uint_as_float(w.y & 0xffff0000u) * a.w +
                  __uint_as_float(w.z << 16) * c.x + __uint_as_float(w.z & 0xffff0000u) * c.y +
                  __uint_as_float(w.w << 16) * c.z + __uint_as_float(w.w & 0xffff0000u) * c.w;
        }
        if (ch == CH - 1) {
            const float tot = reduce_rows<1>(&sb, lane);
            if (lane == 0) {
                const int ji = bjob_of(b);
                const int lr = b - (ji ? J.brow_end[ji - 1] : 0);
                J.by[ji][lr] = mv_out(J.balpha[ji], tot, J.bbias[ji] ? J.bbias[ji][lr] : 0.0f);
            }
        }
    }
#endif
}

template<int NIN>
inline cudaError_t launch_t(const Batch& J, cudaStream_t s) {
    auto k = q4k_mv_kernel<NIN>;
    constexpr int smem = smem_bytes<NIN>();
    static int st[64];   // per device: 0 unknown, -1 mv's kernels (short of shared memory), else blocks (one an SM)
    int dev = 0;
    cudaGetDevice(&dev);
    if (dev < 0 || dev >= 64) return cudaErrorInvalidDevice;
    if (st[dev] == 0) {
        // the first call can come while a decode layer is recorded as a CUDA graph (thread-local capture): the set-up
        // loads the kernel, which that mode may refuse - relaxed for these calls, the launch itself is captured
        cudaStreamCaptureMode mode = cudaStreamCaptureModeRelaxed;
        const bool relaxed = cudaThreadExchangeStreamCaptureMode(&mode) == cudaSuccess;
        int nsm = 0, optin = 0, occ = 0;
        cudaDeviceGetAttribute(&nsm, cudaDevAttrMultiProcessorCount, dev);
        cudaDeviceGetAttribute(&optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev);
        const bool ok = optin >= smem &&
                        cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, smem) == cudaSuccess &&
                        cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ, k, Cfg<NIN>::NW * 32, smem) == cudaSuccess &&
                        occ >= 1;
        if (!ok) {
            cudaGetLastError();
            std::fprintf(stderr, "glm fast: dense GEMV: GPU %d allows %d B of shared memory a block, %d inputs need %d; "
                         "mv's kernels stay there\n", dev, optin, NIN, smem);
        }
        if (relaxed) cudaThreadExchangeStreamCaptureMode(&mode);
        st[dev] = ok ? nsm : -1;
    }
    if (st[dev] < 0) return cudaErrorNotSupported;
    k<<<st[dev], Cfg<NIN>::NW * 32, smem, s>>>(J);
    return cudaGetLastError();
}

}   // namespace detail

inline bool supported(int n_in) { return n_in == 2048 || n_in == 4096 || n_in == 8192 || n_in == 16384; }

// y = alpha * (W . x) + bias for every job of J. Needs sm_80+ (cp.async), Q4_K rows of n_in inputs sharing J.xq,
// BF16 jobs (J.nb > 0) of the same n_in with J.xf; at most kMaxJobs + kMaxBf16Jobs jobs.
inline cudaError_t launch(const Batch& J, int n_in, cudaStream_t s = 0) {
    if (J.n < 0 || J.n > kMaxJobs || J.nb < 0 || J.nb > kMaxBf16Jobs || J.n + J.nb == 0) return cudaErrorInvalidValue;
    if (J.nb > 0 && ((uintptr_t) J.xf & 15)) return cudaErrorMisalignedAddress;
    switch (n_in) {
        case 2048: return detail::launch_t<2048>(J, s);
        case 4096: return detail::launch_t<4096>(J, s);
        case 8192: return detail::launch_t<8192>(J, s);
        case 16384: return detail::launch_t<16384>(J, s);
        default: return cudaErrorNotSupported;
    }
}

// gf::mv's jobs this kernel takes: one-column Q4_K jobs sharing n_in and xq (+ BF16 jobs of that n_in sharing xf),
// launched together; each taken job is marked done. Anything else, or any launch error, stays with mv's kernels.
template<class Job>
inline void engine_take(const Job* jobs, int n, bool* done, const int* skip, cudaStream_t s) {
    constexpr int kQ4K = 12, kBF16 = 30;
    static const bool on = [] {
        const char* e = std::getenv("MAYA_GLM_DENSE_MV");
        return !(e != nullptr && e[0] == '0' && e[1] == 0);
    }();
    if (!on) return;
    static int cap[64];   // per device: 0 unknown, 1 sm_80+, 2 mv's kernels
    int dev = 0;
    cudaGetDevice(&dev);
    if (dev < 0 || dev >= 64) return;
    if (cap[dev] == 0) {
        int major = 0;
        cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev);
        cap[dev] = major >= 8 ? 1 : 2;
        static std::atomic<bool> told{false};
        if (cap[dev] == 1 && !told.exchange(true))
            std::fprintf(stderr, "glm fast: dense Q4_K GEMV in one persistent launch (MAYA_GLM_DENSE_MV)\n");
    }
    if (cap[dev] != 1) return;
    for (;;) {
        int lead = -1;
        for (int i = 0; i < n && lead < 0; ++i)
            if (!done[i] && jobs[i].ncol == 1 && jobs[i].type == kQ4K && jobs[i].xq != nullptr && supported(jobs[i].n_in))
                lead = i;
        if (lead < 0) return;
        const int nin = jobs[lead].n_in;
        Batch b{};
        b.xq = jobs[lead].xq;
        b.skip = skip;
        int took[kMaxJobs + kMaxBf16Jobs], nt = 0, rows = 0, brows = 0;
        for (int i = 0; i < n && b.n < kMaxJobs; ++i) {
            const Job& J = jobs[i];
            if (done[i] || J.ncol != 1 || J.type != kQ4K || J.n_in != nin || J.xq != b.xq) continue;
            b.w[b.n] = (const uint8_t*) J.w;
            b.y[b.n] = J.y;
            b.bias[b.n] = J.bias;
            b.alpha[b.n] = J.alpha;
            b.row_end[b.n++] = rows += J.n_out;
            took[nt++] = i;
        }
        for (int i = 0; i < n && b.nb < kMaxBf16Jobs; ++i) {
            const Job& J = jobs[i];
            if (done[i] || J.ncol != 1 || J.type != kBF16 || J.n_in != nin || J.xf == nullptr || ((uintptr_t) J.xf & 15))
                continue;
            if (b.nb > 0 && J.xf != b.xf) continue;
            b.xf = J.xf;
            b.bw[b.nb] = (const uint16_t*) J.w;
            b.by[b.nb] = J.y;
            b.bbias[b.nb] = J.bias;
            b.balpha[b.nb] = J.alpha;
            b.brow_end[b.nb++] = brows += J.n_out;
            took[nt++] = i;
        }
        if (launch(b, nin, s) != cudaSuccess) {
            cudaGetLastError();   // not sticky: mv's kernels take these jobs
            return;
        }
        for (int k = 0; k < nt; ++k) done[took[k]] = true;
    }
}

}   // namespace dmv

#endif   // !MAYA_USE_HIP
