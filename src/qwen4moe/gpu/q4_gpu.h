// Project Maya - qwen4moe
//
// q4_gpu.h - the portability layer of the qwen4moe GPU kernels (src/qwen4moe/gpu/*.cu). One kernel source compiles
// as CUDA (nvcc 12.0 and newer, sm_70 and newer), as HIP (clang, gfx906 and newer, HIP 5.7 to 7.x) and, for the
// parity tests on machines without a GPU, as plain C++ on the CPU (Q4_GPU_EMU, see q4_gpu_emu.h). A kernel file
// includes this header and nothing vendor-specific: no cuda*/hip* names, no <<<>>> outside Q4_LAUNCH, no inline PTX
// or AMDGCN builtins outside an architecture guard with a portable fallback. The rules and the reasons are in
// docs/qwen4moe/GPU_DESIGN.md, section 5 (portability).
//
// Kernel rules this header relies on:
//   - 1-D thread blocks whose size is a multiple of 64 (valid for wave32 and wave64), so q4_lane() is
//     threadIdx.x % Q4_WARP and a warp is Q4_WARP consecutive threads.
//   - Lanes exchange values only through q4_shfl*/q4_ballot, called by every lane of the warp (warp-uniform
//     control flow); threads of a block exchange shared memory only across __syncthreads().
//   - Q4_WARP is a device-side constant. Host code takes the warp size from q4g_device_info::warp, never from
//     Q4_WARP (in a HIP host pass Q4_WARP is a placeholder; q4g_probe checks the two agree on the device).
//   - No floating-point atomics on values that reach the logits (the order would change the bits); integer
//     atomics for counters only.

#pragma once

#include <cmath>
#include <cstring>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>

// ----------------------------------------------------------------------------------------------------------------
// backend

#if defined(Q4_GPU_EMU)
#    include "q4_gpu_emu.h"  // the CPU emulation: threadIdx & co., __syncthreads, __shfl*, the hip* runtime subset
#    define Q4_GPU_BACKEND "emu"
#elif defined(__HIP__)
#    define Q4_GPU_HIP 1
#    include <hip/hip_runtime.h>
#    define Q4_GPU_BACKEND "hip"
#elif defined(__CUDACC__)
#    define Q4_GPU_CUDA 1
#    include <cuda_runtime.h>
#    include <cuda_fp16.h>
#    define Q4_GPU_BACKEND "cuda"
#else
#    error "q4_gpu.h: compile as CUDA (nvcc), as HIP (clang -x hip, hipcc) or as the CPU emulation (-DQ4_GPU_EMU)"
#endif

// Q4_DEVICE_PASS: this compilation emits device code (nvcc and clang compile each .cu once for the host and once
// per GPU architecture; the emulation has one pass that is both)
#if (defined(Q4_GPU_CUDA) && defined(__CUDA_ARCH__)) || (defined(Q4_GPU_HIP) && defined(__HIP_DEVICE_COMPILE__)) || \
    defined(Q4_GPU_EMU)
#    define Q4_DEVICE_PASS 1
#endif

// ----------------------------------------------------------------------------------------------------------------
// warp size

#if defined(Q4_GPU_CUDA)
#    define Q4_WARP 32
#elif defined(Q4_GPU_HIP) && defined(__HIP_DEVICE_COMPILE__)
// Taken from the processor family, not from __AMDGCN_WAVEFRONT_SIZE__ (deprecated in newer clang, and -Werror is
// on). RDNA runs wave32 by default; a build with -mwavefrontsize64 would disagree, and q4g_probe refuses it.
#    if defined(__GFX9__)
#        define Q4_WARP 64  // GCN5 / CDNA (gfx906, gfx90a, gfx942, ...): wave64 only
#    elif defined(__GFX10__) || defined(__GFX11__) || defined(__GFX12__)
#        define Q4_WARP 32  // RDNA 2, 3, 3.5, 4
#    else
#        error "q4_gpu.h: unsupported AMD GPU family (gfx9, gfx10, gfx11, gfx12 are supported)"
#    endif
#elif defined(Q4_GPU_HIP)
// HIP host pass: kernel bodies are parsed but not compiled, so any constant works here (see the rules above)
#    define Q4_WARP 64
#elif defined(Q4_GPU_EMU)
#    define Q4_WARP Q4_EMU_WARP
#endif

static_assert(Q4_WARP == 32 || Q4_WARP == 64, "q4_gpu.h: the warp size must be 32 or 64");

// ----------------------------------------------------------------------------------------------------------------
// launches and shared memory

// Q4_LAUNCH(kernel, grid, block, smem_bytes, stream, args...). A template kernel with several template arguments
// is launched through a function pointer: `auto * k = &my_kernel<128, 4>; Q4_LAUNCH(k, ...)`.
#if defined(Q4_GPU_EMU)
#    define Q4_LAUNCH(kernel, grid, block, smem, stream, ...) \
        hipLaunchKernelGGL(kernel, (grid), (block), (smem), (stream), __VA_ARGS__)
#else
#    define Q4_LAUNCH(kernel, grid, block, smem, stream, ...) kernel<<<(grid), (block), (smem), (stream)>>>(__VA_ARGS__)
#endif

// Dynamic shared memory of a kernel, 16-byte aligned: Q4_DYNAMIC_SMEM(float, buf); then buf[i].
#if defined(Q4_GPU_EMU)
#    define Q4_DYNAMIC_SMEM(type, name) HIP_DYNAMIC_SHARED(type, name)
#elif defined(Q4_GPU_HIP)
#    define Q4_DYNAMIC_SMEM(type, name)                                              \
        extern __shared__ __attribute__((aligned(16))) unsigned char q4_dsmem_[];   \
        type * name = reinterpret_cast<type *>(q4_dsmem_)
#else
#    define Q4_DYNAMIC_SMEM(type, name)                         \
        extern __shared__ __align__(16) unsigned char q4_dsmem_[]; \
        type * name = reinterpret_cast<type *>(q4_dsmem_)
#endif

// device helper functions; in the emulation they are ordinary inline C++ functions
#if defined(Q4_GPU_EMU)
#    define Q4_DEV inline
#else
#    define Q4_DEV __device__ __forceinline__
#endif

// loop unrolling hints: Q4_UNROLL before a loop with a constant trip count, Q4_UNROLL_N(4) for a factor. A macro
// rather than #pragma unroll, which GCC does not know (the emulation compiles with -Wall -Werror too).
#define Q4_PRAGMA(x) _Pragma(#x)
#if defined(Q4_GPU_EMU)
#    define Q4_UNROLL
#    define Q4_UNROLL_N(n)
#else
#    define Q4_UNROLL      Q4_PRAGMA(unroll)
#    define Q4_UNROLL_N(n) Q4_PRAGMA(unroll n)
#endif

// ----------------------------------------------------------------------------------------------------------------
// lanes, shuffles, ballots, reductions

using q4_mask_t = uint64_t;  // a ballot: bit i is lane i (32 bits used on wave32)

Q4_DEV int q4_lane() {
    return (int) (threadIdx.x % Q4_WARP);
}

Q4_DEV int q4_warp_id() {
    return (int) (threadIdx.x / Q4_WARP);
}

#if defined(Q4_GPU_HIP) && defined(__HIP_DEVICE_COMPILE__)
// ds_bpermute: every lane reads the value of lane `src` (a byte address, hence << 2). Builtins rather than the HIP
// wrappers: __shfl_* (non-sync) and __shfl_*_sync changed between HIP 5.7 and 7.x; the builtin did not.
Q4_DEV int q4_amd_bpermute(int src, int v) {
    return __builtin_amdgcn_ds_bpermute(src << 2, v);
}
#endif

Q4_DEV int q4_shfl_xor(int v, int mask) {
#if defined(Q4_GPU_CUDA)
    return __shfl_xor_sync(0xffffffffu, v, mask, 32);
#elif defined(Q4_GPU_HIP) && defined(__HIP_DEVICE_COMPILE__)
    return q4_amd_bpermute(q4_lane() ^ mask, v);
#elif defined(Q4_GPU_EMU)
    return __shfl_xor(v, mask, Q4_WARP);
#else
    (void) mask;  // HIP host pass: never executed
    return v;
#endif
}

Q4_DEV float q4_shfl_xor(float v, int mask) {
#if defined(Q4_GPU_CUDA)
    return __shfl_xor_sync(0xffffffffu, v, mask, 32);
#elif defined(Q4_GPU_HIP) && defined(__HIP_DEVICE_COMPILE__)
    return __builtin_bit_cast(float, q4_amd_bpermute(q4_lane() ^ mask, __builtin_bit_cast(int, v)));
#elif defined(Q4_GPU_EMU)
    return __shfl_xor(v, mask, Q4_WARP);
#else
    (void) mask;
    return v;
#endif
}

// the value of lane `src` (0 <= src < Q4_WARP)
Q4_DEV int q4_shfl(int v, int src) {
#if defined(Q4_GPU_CUDA)
    return __shfl_sync(0xffffffffu, v, src, 32);
#elif defined(Q4_GPU_HIP) && defined(__HIP_DEVICE_COMPILE__)
    return q4_amd_bpermute(src, v);
#elif defined(Q4_GPU_EMU)
    return __shfl(v, src, Q4_WARP);
#else
    (void) src;
    return v;
#endif
}

Q4_DEV float q4_shfl(float v, int src) {
#if defined(Q4_GPU_CUDA)
    return __shfl_sync(0xffffffffu, v, src, 32);
#elif defined(Q4_GPU_HIP) && defined(__HIP_DEVICE_COMPILE__)
    return __builtin_bit_cast(float, q4_amd_bpermute(src, __builtin_bit_cast(int, v)));
#elif defined(Q4_GPU_EMU)
    return __shfl(v, src, Q4_WARP);
#else
    (void) src;
    return v;
#endif
}

Q4_DEV q4_mask_t q4_ballot(bool p) {
#if defined(Q4_GPU_CUDA)
    return (q4_mask_t) __ballot_sync(0xffffffffu, p);
#elif defined(Q4_GPU_HIP) && defined(__HIP_DEVICE_COMPILE__)
#    if Q4_WARP == 64
    return (q4_mask_t) __builtin_amdgcn_ballot_w64(p);
#    else
    return (q4_mask_t) __builtin_amdgcn_ballot_w32(p);
#    endif
#elif defined(Q4_GPU_EMU)
    return (q4_mask_t) __ballot(p);
#else
    return p ? 1u : 0u;
#endif
}

// number of set bits of a ballot
Q4_DEV int q4_popc(q4_mask_t m) {
#if defined(Q4_GPU_CUDA) || defined(Q4_GPU_HIP)
    return (int) __popcll((unsigned long long) m);
#else
    unsigned long long x = (unsigned long long) m;  // portable SWAR count (MSVC has no __builtin_popcountll)
    x = x - ((x >> 1) & 0x5555555555555555ull);
    x = (x & 0x3333333333333333ull) + ((x >> 2) & 0x3333333333333333ull);
    x = (x + (x >> 4)) & 0x0f0f0f0f0f0f0f0full;
    return (int) ((x * 0x0101010101010101ull) >> 56);
#endif
}

// Butterfly reductions: every lane ends with the same bits (each step adds the same two partial sums), and the
// order is fixed by Q4_WARP, so a result is repeatable on one architecture (it differs between wave32 and wave64).
Q4_DEV float q4_warp_sum(float v) {
    Q4_UNROLL
    for (int o = Q4_WARP / 2; o > 0; o >>= 1) {
        v += q4_shfl_xor(v, o);
    }
    return v;
}

Q4_DEV float q4_warp_max(float v) {
    Q4_UNROLL
    for (int o = Q4_WARP / 2; o > 0; o >>= 1) {
        v = fmaxf(v, q4_shfl_xor(v, o));
    }
    return v;
}

Q4_DEV int q4_warp_sum_i32(int v) {
    Q4_UNROLL
    for (int o = Q4_WARP / 2; o > 0; o >>= 1) {
        v += q4_shfl_xor(v, o);
    }
    return v;
}

// The canonical reduction (docs/qwen4moe/GPU_DESIGN.md, 4.0): a butterfly over aligned groups of 32 lanes
// (xor 16, 8, 4, 2, 1). On wave64 each half-wave is a group of its own, so wave32 and wave64 (and a SYCL sub-group of
// 16 holding two of the 32 virtual lanes per work-item) produce the same bits. Kernels whose results must not depend
// on the GPU (the K reductions of GEMV / GEMM, attention, norms) reduce with this, never with q4_warp_sum.
Q4_DEV float q4_sum32(float v) {
    Q4_UNROLL
    for (int o = 16; o > 0; o >>= 1) {
        v += q4_shfl_xor(v, o);
    }
    return v;
}

Q4_DEV float q4_max32(float v) {
    Q4_UNROLL
    for (int o = 16; o > 0; o >>= 1) {
        v = fmaxf(v, q4_shfl_xor(v, o));
    }
    return v;
}

// Sum over the NT threads of a block (NT a multiple of Q4_WARP); `red` is shared memory of NT / Q4_WARP floats.
// Every thread gets the total. Called by all threads of the block.
template <int NT>
Q4_DEV float q4_block_sum(float v, float * red) {
    static_assert(NT % Q4_WARP == 0, "q4_block_sum: the block must hold whole warps");
    constexpr int NW = NT / Q4_WARP;
    v = q4_warp_sum(v);
    if constexpr (NW > 1) {
        if (q4_lane() == 0) {
            red[q4_warp_id()] = v;
        }
        __syncthreads();
        v = q4_lane() < NW ? red[q4_lane()] : 0.0f;
        v = q4_warp_sum(v);
        __syncthreads();  // red may be reused right after
    }
    return v;
}

// The canonical block sum: q4_sum32 within each group of 32 threads, then the NT / 32 group sums by q4_sum32 again
// (a fixed tree for a given NT, the same bits on wave32 and wave64). `red` is shared memory of NT / 32 floats.
template <int NT>
Q4_DEV float q4_block_sum32(float v, float * red) {
    static_assert(NT % 64 == 0 && NT <= 1024, "q4_block_sum32: 64 to 1024 threads, a multiple of 64");
    constexpr int NG = NT / 32;
    v = q4_sum32(v);
    if ((threadIdx.x & 31) == 0) {
        red[threadIdx.x >> 5] = v;
    }
    __syncthreads();
    v = (threadIdx.x & 31) < NG ? red[threadIdx.x & 31] : 0.0f;  // every group reads the same values
    v = q4_sum32(v);
    __syncthreads();  // red may be reused right after
    return v;
}

template <int NT>
Q4_DEV float q4_block_max(float v, float * red) {
    static_assert(NT % Q4_WARP == 0, "q4_block_max: the block must hold whole warps");
    constexpr int NW = NT / Q4_WARP;
    v = q4_warp_max(v);
    if constexpr (NW > 1) {
        if (q4_lane() == 0) {
            red[q4_warp_id()] = v;
        }
        __syncthreads();
        v = q4_lane() < NW ? red[q4_lane()] : -INFINITY;
        v = q4_warp_max(v);
        __syncthreads();
    }
    return v;
}

// ----------------------------------------------------------------------------------------------------------------
// numbers: bit casts, FP16 / BF16 (stored as uint16_t), int8 dot products, the activation functions

Q4_DEV float q4_as_f32(uint32_t u) {
#if defined(Q4_GPU_CUDA)
    return __uint_as_float(u);
#elif defined(Q4_GPU_HIP)
    return __builtin_bit_cast(float, u);
#else
    float f;
    memcpy(&f, &u, 4);
    return f;
#endif
}

Q4_DEV uint32_t q4_as_u32(float f) {
#if defined(Q4_GPU_CUDA)
    return __float_as_uint(f);
#elif defined(Q4_GPU_HIP)
    return __builtin_bit_cast(uint32_t, f);
#else
    uint32_t u;
    memcpy(&u, &f, 4);
    return u;
#endif
}

// BF16 -> FP32 is exact
Q4_DEV float q4_bf16_to_f32(uint16_t h) {
    return q4_as_f32((uint32_t) h << 16);
}

// FP32 -> BF16, round to nearest even; a NaN stays a (quiet) NaN. Same bits as q4::fp32_to_bf16.
Q4_DEV uint16_t q4_f32_to_bf16(float f) {
    const uint32_t u = q4_as_u32(f);
    if ((u & 0x7fffffffu) > 0x7f800000u) {
        return (uint16_t) ((u >> 16) | 64u);
    }
    return (uint16_t) ((u + (0x7fffu + ((u >> 16) & 1u))) >> 16);
}

// FP16 -> FP32 is exact
Q4_DEV float q4_f16_to_f32(uint16_t h) {
#if defined(Q4_GPU_CUDA)
    return __half2float(__ushort_as_half(h));
#elif defined(Q4_GPU_HIP)
    return (float) __builtin_bit_cast(_Float16, h);
#else
    // the emulation: integer decode (subnormals, infinities and NaNs included)
    const uint32_t s = (uint32_t) (h & 0x8000u) << 16;
    const uint32_t e = (h >> 10) & 0x1fu;
    uint32_t       m = h & 0x3ffu;
    if (e == 0x1fu) {
        return q4_as_f32(s | 0x7f800000u | (m << 13) | (m ? 0x400000u : 0u));
    }
    if (e == 0) {
        if (m == 0) {
            return q4_as_f32(s);
        }
        int ex = -1;
        do {
            m <<= 1;
            ++ex;
        } while ((m & 0x400u) == 0);
        return q4_as_f32(s | ((uint32_t) (112 - ex) << 23) | ((m & 0x3ffu) << 13));
    }
    return q4_as_f32(s | ((e + 112u) << 23) | (m << 13));
#endif
}

// FP32 -> FP16, round to nearest even (overflow gives infinity), as the hardware conversion does
Q4_DEV uint16_t q4_f32_to_f16(float f) {
#if defined(Q4_GPU_CUDA)
    return __half_as_ushort(__float2half_rn(f));
#elif defined(Q4_GPU_HIP)
    return __builtin_bit_cast(uint16_t, (_Float16) f);
#else
    const uint32_t u = q4_as_u32(f);
    const uint32_t s = (u >> 16) & 0x8000u;
    const uint32_t a = u & 0x7fffffffu;
    if (a > 0x7f800000u) {
        return (uint16_t) (s | 0x7e00u);  // as q4::fp32_to_fp16
    }
    if (a >= 0x477ff000u) {  // rounds to >= 65520: infinity
        return (uint16_t) (s | 0x7c00u);
    }
    if (a < 0x38800000u) {  // subnormal or zero in FP16: scale into the integer range and round
        const float r = q4_as_f32(a) * 16777216.0f;  // * 2^24: one FP16 subnormal step is 2^-24
        const uint32_t q = (uint32_t) rintf(r);
        return (uint16_t) (s | q);
    }
    const uint32_t r = a + 0xfffu + ((a >> 13) & 1u) - (112u << 23);
    return (uint16_t) (s | (r >> 13));
#endif
}

// sum of the four int8 products of a and b, plus c (dp4a)
Q4_DEV int q4_dp4a(int a, int b, int c) {
#if defined(Q4_GPU_CUDA)
    return __dp4a(a, b, c);
#elif defined(Q4_GPU_HIP) && defined(__HIP_DEVICE_COMPILE__) &&                                                \
    (defined(__gfx906__) || defined(__gfx908__) || defined(__gfx90a__) || defined(__gfx940__) ||               \
     defined(__gfx941__) || defined(__gfx942__) || defined(__gfx950__) || defined(__gfx1030__) ||              \
     defined(__gfx1031__) || defined(__gfx1032__) || defined(__gfx1034__) || defined(__gfx1035__) ||           \
     defined(__gfx1036__))
    return __builtin_amdgcn_sdot4(a, b, c, false);  // v_dot4_i32_i8
#elif defined(Q4_GPU_HIP) && defined(__HIP_DEVICE_COMPILE__) && (defined(__GFX11__) || defined(__GFX12__))
    return __builtin_amdgcn_sudot4(true, a, true, b, c, false);  // v_dot4_i32_iu8, both operands signed
#else
    const int8_t * x = (const int8_t *) &a;
    const int8_t * y = (const int8_t *) &b;
    return c + x[0] * y[0] + x[1] * y[1] + x[2] * y[2] + x[3] * y[3];
#endif
}

// min / max for any ordered type (std::min is not a device function without --expt-relaxed-constexpr)
template <class T>
Q4_DEV T q4_min(T a, T b) {
    return b < a ? b : a;
}

template <class T>
Q4_DEV T q4_max(T a, T b) {
    return a < b ? b : a;
}

// the activation functions, written as the CPU reference writes them (q4_ref.cpp: op_sigmoid, op_silu,
// op_softplus); expf is the accurate one on every backend (no fast-math anywhere)
Q4_DEV float q4_sigmoid(float x) {
    return 1.0f / (1.0f + expf(-x));
}

Q4_DEV float q4_silu(float x) {
    return x / (1.0f + expf(-x));
}

Q4_DEV float q4_softplus(float x) {
    return x > 20.0f ? x : log1pf(expf(x));
}

// ----------------------------------------------------------------------------------------------------------------
// host side: the runtime API under one prefix, errors, device facts

#if defined(Q4_GPU_CUDA)
#    define Q4G(name) cuda##name
using q4g_device_prop_t = cudaDeviceProp;
#else
#    define Q4G(name) hip##name  // HIP, and the emulation (which implements the subset the engine uses)
using q4g_device_prop_t = hipDeviceProp_t;
#endif

using q4g_error_t  = Q4G(Error_t);
using q4g_stream_t = Q4G(Stream_t);
using q4g_event_t  = Q4G(Event_t);

[[noreturn]] inline void q4g_fail(const char * call, q4g_error_t e, const char * file, int line) {
    throw std::runtime_error(std::string(file) + ":" + std::to_string(line) + ": " + call + ": " +
                             Q4G(GetErrorString)(e));
}

#define Q4G_CHECK(call)                                     \
    do {                                                    \
        const q4g_error_t q4g_e_ = (call);                  \
        if (q4g_e_ != Q4G(Success)) {                       \
            q4g_fail(#call, q4g_e_, __FILE__, __LINE__);    \
        }                                                   \
    } while (0)

// pinned host memory (the names differ between CUDA and HIP; newer HIP releases deprecate some of the host
// allocation names, and -Werror is on, hence the pragmas)
#if defined(__clang__)
#    pragma clang diagnostic push
#    pragma clang diagnostic ignored "-Wdeprecated-declarations"
#endif
inline q4g_error_t q4g_malloc_host(void ** p, size_t n) {
#if defined(Q4_GPU_CUDA)
    return cudaMallocHost(p, n);
#else
    return hipHostMalloc(p, n, hipHostMallocDefault);
#endif
}

inline q4g_error_t q4g_free_host(void * p) {
#if defined(Q4_GPU_CUDA)
    return cudaFreeHost(p);
#else
    return hipHostFree(p);
#endif
}
#if defined(__clang__)
#    pragma clang diagnostic pop
#endif

// What the host needs to know about a device to pick kernels and launch shapes.
struct q4g_device_info {
    int         index          = 0;
    std::string name;
    std::string arch;            // "sm_86", "gfx1100", "emu64"
    int         warp           = 32;  // from the device: what the kernels were compiled with must agree (q4g_probe)
    int         n_sm           = 0;   // multiprocessors / compute units
    size_t      smem_per_block = 0;
    size_t      total_mem      = 0;
    bool        integrated     = false;  // shares host memory (APU): pinned host buffers are as fast as device ones
};

inline q4g_device_info q4g_query_device(int dev) {
    q4g_device_prop_t p{};
    Q4G_CHECK(Q4G(GetDeviceProperties)(&p, dev));
    q4g_device_info d;
    d.index          = dev;
    d.name           = p.name;
    d.warp           = p.warpSize;
    d.n_sm           = p.multiProcessorCount;
    d.smem_per_block = p.sharedMemPerBlock;
    d.total_mem      = p.totalGlobalMem;
    d.integrated     = p.integrated != 0;
#if defined(Q4_GPU_CUDA)
    d.arch = "sm_" + std::to_string(p.major) + std::to_string(p.minor);
#elif defined(Q4_GPU_HIP)
    d.arch = p.gcnArchName;
    const size_t colon = d.arch.find(':');  // "gfx90a:sramecc+:xnack-"
    if (colon != std::string::npos) {
        d.arch.resize(colon);
    }
#else
    d.arch = "emu" + std::to_string(Q4_WARP);
#endif
    return d;
}

// The warp size the device runs and the one the kernels were compiled with, read on the device. A mismatch (an
// RDNA build with -mwavefrontsize64, or a fat binary without this architecture) must stop the backend. Defined in
// the one .cu file that launches it (q4_gpu_ctx.cu defines Q4_GPU_PROBE_IMPL before including this header).
#if defined(Q4_GPU_PROBE_IMPL)
__global__ void q4g_probe_kernel(int * out) {
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        out[0] = Q4_WARP;
        out[1] = (int) warpSize;
    }
}
#endif
