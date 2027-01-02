// SPDX-License-Identifier: Apache-2.0
// Spec: docs/maya-core/spec/backend-table.md
// Project Maya - Maya-Core
//
// q4_gpu.h - the portability layer of the Maya-Core GPU kernels. A kernel body is written once, against this header
// only, and compiles four ways:
//   - CUDA: nvcc 12.0 or newer; sm_70 and newer (sm_60/61 experimental, compile-checked only);
//   - HIP: clang (hipcc), gfx906 and newer, HIP 5.7 to 7.x, Linux and Windows;
//   - SYCL: icpx / icx with -fsycl, Intel GPUs, sub-group 16 or 32 (the SYCL half is maya-core/sycl/q4_sycl.h);
//   - the CPU emulation (-DQ4_GPU_EMU, q4_gpu_emu.h): plain C++, for the parity tests on machines without a GPU.
// The rules and the reasons are in docs/maya-core/GPU_DESIGN.md, section 5 (portability). In short, a kernel body:
//   - takes the calling work-item as `const q4_item & it` (it.tid(), it.bx(), ...) and passes it to every helper here
//     that needs it; it never names threadIdx, blockIdx, __syncthreads, __shfl*, nd_item or a vendor API;
//   - gets its group-local memory as an argument (16-byte aligned) and carves it with q4_lds_take; no __shared__
//     arrays in a body. Only the entry point gets the memory: Q4_DYNAMIC_SMEM (CUDA, HIP, emulation) or a
//     sycl::local_accessor (q4_sycl.h);
//   - runs in 1-D work-groups of NT threads, NT a compile-time multiple of 64 from 64 to Q4_NT_MAX = 512 (every
//     sub-group width divides it), in a grid of up to three dimensions; its entry point declares NT
//     (Q4_LAUNCH_BOUNDS(NT) here, Q4S_KERNEL(NT) in q4_sycl.h), so the compilers budget registers for NT threads;
//   - exchanges values between lanes only through q4_shfl*, q4_ballot and the reductions, called by every lane of the
//     sub-group (sub-group-uniform control flow), and group-local memory only across q4_sync(it);
//   - sums floats whose order reaches a result only with the canonical reductions (q4_sum16, q4_block_sum16): fixed
//     trees over aligned groups of 16 lanes, the same bits for every sub-group width and every backend. Max, min,
//     integer sums and ballots may use the whole sub-group (their result does not depend on the order);
//   - uses no floating-point atomics on values that reach the logits (integer atomics for counters only);
//   - on its canonical paths computes exp, log1p, sigmoid, silu and softplus with the exact functions q4x_* of
//     maya-core/q4_exact.h (the same bits on every device and on the host), never __expf, native_* or rsqrt;
//     a*b + c is two roundings (the builds turn contraction off) and an fma is written as q4_fma / q4x_fma.
// Q4_WARP, the sub-group width, is a compile-time constant of the device code: 32 (NVIDIA, RDNA), 64 (gfx9), 16 or 32
// (Intel), 16, 32 or 64 (emulation). Host code never uses it: launch shapes and group-local memory sizes never depend
// on it (Q4_RED_FLOATS(NT) sizes the scratch of the block reductions for every width), and the host reads the width
// from the device (q4g_device_info::warp). In a HIP host pass Q4_WARP is a placeholder, 16, the narrowest width, so a
// size computed from it by mistake is too large rather than too small; tools/qwen4/gpu_compile_check.sh rejects
// Q4_WARP in launch code (q4g_*.cu, q4s_*.cpp, q4a_*.h).

#pragma once

#if !defined(__METAL_VERSION__)
#    include <cinttypes>
#    include <cmath>
#    include <cstddef>
#    include <cstdint>
#    include <cstdio>
#    include <cstring>
#    include <stdexcept>
#    include <string>

#    include "../q4_gpu_caps.h"
#endif

#if defined(__HIP__) && defined(__linux__) && !defined(Q4_GPU_EMU)
#    include <dirent.h>
#endif

// ----------------------------------------------------------------------------------------------------------------
// backend

#if defined(__METAL_VERSION__)
#    define Q4_GPU_METAL 1
#    include "../metal/q4_metal.h"  // q4_item from the entry point's attributes, Q4_METAL_SG, the C math names
#    define Q4_GPU_BACKEND "metal"
#elif defined(Q4_GPU_EMU)
#    include "q4_gpu_emu.h"  // the CPU emulation: threadIdx & co., __syncthreads, __shfl*, the hip* runtime subset
#    define Q4_GPU_BACKEND "emu"
#elif defined(SYCL_LANGUAGE_VERSION)
#    define Q4_GPU_SYCL 1
#    include "../sycl/q4_sycl.h"  // q4_item over sycl::nd_item, Q4_SYCL_SG, the launch helpers
#    define Q4_GPU_BACKEND "sycl"
#elif defined(__HIP__)
#    define Q4_GPU_HIP 1
#    include <hip/hip_runtime.h>
#    define Q4_GPU_BACKEND "hip"
#elif defined(__CUDACC__)
#    define Q4_GPU_CUDA 1
#    include <atomic>
#    include <mutex>
#    include <cuda_runtime.h>
#    include <cuda_fp16.h>
#    define Q4_GPU_BACKEND "cuda"
#else
#    error "q4_gpu.h: compile as CUDA (nvcc), HIP (clang -x hip), SYCL (icpx -fsycl) or the emulation (-DQ4_GPU_EMU)"
#endif

#include "../q4_exact.h"  // q4x_*: exp, log1p, sigmoid, silu, softplus, roundf with the same bits everywhere (5.4)

// Q4_DEVICE_PASS: this compilation emits device code (nvcc, clang and icpx compile a source once for the host and once
// per device target; the emulation has one pass that is both)
#if (defined(Q4_GPU_CUDA) && defined(__CUDA_ARCH__)) || (defined(Q4_GPU_HIP) && defined(__HIP_DEVICE_COMPILE__)) || \
    (defined(Q4_GPU_SYCL) && defined(__SYCL_DEVICE_ONLY__)) || defined(Q4_GPU_EMU) || defined(Q4_GPU_METAL)
#    define Q4_DEVICE_PASS 1
#endif

// ----------------------------------------------------------------------------------------------------------------
// the sub-group width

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
// HIP host pass: kernel bodies are parsed but not compiled for a device. The device passes use 32 or 64; the host
// placeholder is the narrowest width, so anything sized from it on the host (which the rules forbid) over-allocates.
#    define Q4_WARP 16
#elif defined(Q4_GPU_SYCL)
#    define Q4_WARP Q4_SYCL_SG  // pinned on every kernel by Q4S_KERNEL(NT) (q4_sycl.h)
#elif defined(Q4_GPU_EMU)
#    define Q4_WARP Q4_EMU_WARP
#elif defined(Q4_GPU_METAL)
#    define Q4_WARP Q4_METAL_SG  // Apple7 and newer: SIMD-groups of 32 (q4_metal.h)
#endif

static_assert(Q4_WARP == 16 || Q4_WARP == 32 || Q4_WARP == 64, "q4_gpu.h: the sub-group width must be 16, 32 or 64");

// ----------------------------------------------------------------------------------------------------------------
// function attributes, launches, group-local memory

// device helper functions; in the emulation, in SYCL and in Metal they are ordinary inline C++ functions
#if defined(Q4_GPU_EMU) || defined(Q4_GPU_SYCL) || defined(Q4_GPU_METAL)
#    define Q4_DEV inline
#    define Q4_HD  inline
#else
#    define Q4_DEV __device__ __forceinline__
#    define Q4_HD  __host__ __device__ __forceinline__  // also callable from host code (constants, shapes)
#endif

// loop unrolling hints: Q4_UNROLL before a loop with a constant trip count, Q4_UNROLL_N(4) for a factor. A macro
// rather than #pragma unroll, and only in device passes: the host compilers (g++, MSVC) do not know the pragma and
// warn about it (an error with -Werror or /WX) in Q4_HD functions, and the emulation compiles with -Wall -Werror too.
// On Windows the device pass is preprocessed by nvcc's MS-compatible front end; the MSVC keyword __pragma(unroll)
// is the form of it that GPU_DESIGN 1.4 names (the C99 _Pragma operator is not guaranteed there).
#define Q4_PRAGMA(x) _Pragma(#x)
#if defined(Q4_DEVICE_PASS) && !defined(Q4_GPU_EMU)
#    if defined(_MSC_VER) && !defined(__clang__)
#        define Q4_UNROLL      __pragma(unroll)
#        define Q4_UNROLL_N(n) __pragma(unroll n)
#    else
#        define Q4_UNROLL      Q4_PRAGMA(unroll)
#        define Q4_UNROLL_N(n) Q4_PRAGMA(unroll n)
#    endif
#else
#    define Q4_UNROLL
#    define Q4_UNROLL_N(n)
#endif

// The largest work-group (rule R4 of the design): 512 threads. With the entry point's Q4_LAUNCH_BOUNDS(NT), every
// supported GPU runs a group of NT <= 512 at the register count the compiler chose, Xe2's large-GRF mode included.
#define Q4_NT_MAX 512
#if defined(Q4_GPU_EMU)
static_assert(q4emu::max_block_threads == Q4_NT_MAX, "q4_gpu_emu.h and q4_gpu.h disagree on the largest work-group");
#endif

// The group-local floats a body passes as `red` to q4_block_sum16 and q4_block_max: NT / 16, enough for every
// sub-group width (never NT / Q4_WARP, which is not a host-side constant).
#define Q4_RED_FLOATS(NT) ((NT) / 16)

// The entry point of a kernel declares its work-group size NT (CUDA, HIP; SYCL entry points use Q4S_KERNEL(NT) of
// q4_sycl.h), so register allocation targets NT threads and a launch of NT threads cannot fail for lack of registers:
//   template <int NT> __global__ void Q4_LAUNCH_BOUNDS(NT) q4g_rmsnorm(...) { ... }
//   __global__ void Q4_LAUNCH_BOUNDS(NT, 2) q4g_kernel(...) { ... }  // optional minBlocksPerMultiprocessor
// A launch with more than NT threads fails; the launchers launch exactly NT.
#if !defined(Q4_GPU_SYCL) && !defined(Q4_GPU_METAL)
#    define Q4_LAUNCH_BOUNDS(...) __launch_bounds__(__VA_ARGS__)
#    if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU)
#        define Q4_CUDA_LB(nt, mb) __launch_bounds__(nt, mb)
#    else
#        define Q4_CUDA_LB(nt, mb) __launch_bounds__(nt)
#    endif
#endif

#if !defined(Q4_GPU_SYCL) && !defined(Q4_GPU_METAL)
// Q4_LAUNCH(kernel, grid, block, lds_bytes, stream, args...), in launch code only (never in a kernel body). A template
// kernel with several template arguments is launched through a function pointer: `auto * k = &my_kernel<128, 4>;`.
// SYCL launches through q4_sycl.h (q4s_range, q4s_lds_ptr).
#    if defined(Q4_GPU_EMU)
#        define Q4_LAUNCH(kernel, grid, block, smem, stream, ...) \
            hipLaunchKernelGGL(kernel, (grid), (block), (smem), (stream), __VA_ARGS__)
#    else
#        define Q4_LAUNCH(kernel, grid, block, smem, stream, ...) \
            kernel<<<(grid), (block), (smem), (stream)>>>(__VA_ARGS__)
#    endif

// The group-local memory of a kernel, in an entry point only: Q4_DYNAMIC_SMEM(unsigned char, lds);
// then pass lds to the body. Aligned to 32 bytes on CUDA (required by WMMA matrix pointers) and
// 16 bytes on HIP. Its size is the lds_bytes of the launch (at most Q4_LDS_MAX without opt-in).
#    if defined(Q4_GPU_EMU)
#        define Q4_DYNAMIC_SMEM(type, name) HIP_DYNAMIC_SHARED(type, name)
#    elif defined(Q4_GPU_HIP)
#        define Q4_DYNAMIC_SMEM(type, name)                                            \
            extern __shared__ __attribute__((aligned(16))) unsigned char q4_dsmem_[]; \
            [[maybe_unused]] type * name = reinterpret_cast<type *>(q4_dsmem_)
#    else
#        define Q4_DYNAMIC_SMEM(type, name)                                    \
            extern __shared__ __align__(32) unsigned char q4_dsmem_[];         \
            [[maybe_unused]] type * name = reinterpret_cast<type *>(q4_dsmem_)
#    endif
#endif

#define Q4_LDS_MAX 49152  // bytes of group-local memory a launch may ask for (CUDA's limit without an opt-in)

// Carve n objects of type T out of the group-local memory p, keeping 16-byte alignment:
//   float * xs = q4_lds_take<float>(lds, n); float * red = q4_lds_take<float>(lds, Q4_RED_FLOATS(NT));
template <class T>
Q4_DEV T * q4_lds_take(unsigned char *& p, size_t n) {
    T * r = reinterpret_cast<T *>(p);
    p += (n * sizeof(T) + 15) & ~(size_t) 15;
    return r;
}

// ----------------------------------------------------------------------------------------------------------------
// the work-item

#if !defined(Q4_GPU_SYCL) && !defined(Q4_GPU_METAL)
// The calling thread of a kernel body (CUDA, HIP, emulation): an empty object whose accessors read the built-in
// indices. The SYCL q4_item (q4_sycl.h) wraps a sycl::nd_item<3> and has the same accessors.
struct q4_item {
    Q4_DEV int tid() const { return (int) threadIdx.x; }  // thread in its 1-D work-group, 0 .. NT-1
    Q4_DEV int nt() const { return (int) blockDim.x; }    // NT
    Q4_DEV int bx() const { return (int) blockIdx.x; }    // work-group in the grid
    Q4_DEV int by() const { return (int) blockIdx.y; }
    Q4_DEV int bz() const { return (int) blockIdx.z; }
    Q4_DEV int nbx() const { return (int) gridDim.x; }    // grid size in work-groups
    Q4_DEV int nby() const { return (int) gridDim.y; }
    Q4_DEV int nbz() const { return (int) gridDim.z; }
};
#endif

// lane and sub-group of the calling thread (sub-groups are Q4_WARP consecutive threads; the probe checks that the
// device agrees), and its place in the canonical groups of 16 lanes (section 5.3 of the design)
Q4_DEV int q4_lane(const q4_item & it) {
    return it.tid() % Q4_WARP;
}

Q4_DEV int q4_warp_id(const q4_item & it) {
    return it.tid() / Q4_WARP;
}

Q4_DEV int q4_lane16(const q4_item & it) {
    return it.tid() & 15;
}

Q4_DEV int q4_group16(const q4_item & it) {
    return it.tid() >> 4;
}

// barrier of the work-group: every thread of the group calls it, and group-local memory written before it is
// visible to every thread after it
Q4_DEV void q4_sync(const q4_item & it) {
#if defined(Q4_GPU_SYCL)
    sycl::group_barrier(it.ndi.get_group());
#elif defined(Q4_GPU_METAL)
    (void) it;
    metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup | metal::mem_flags::mem_device);
#else
    (void) it;
    __syncthreads();
#endif
}

// sub-group barrier: every lane of the sub-group calls it, and sub-group-local writes before it are visible after
Q4_DEV void q4_warp_sync(const q4_item & it) {
#if defined(Q4_GPU_SYCL)
    sycl::group_barrier(it.ndi.get_sub_group());
#elif defined(Q4_GPU_CUDA)
    (void) it;
    __syncwarp();
#elif defined(Q4_GPU_HIP) && defined(__HIP_DEVICE_COMPILE__)
    (void) it;
    asm volatile("" ::: "memory");
#elif defined(Q4_GPU_METAL)
    (void) it;
    metal::simdgroup_barrier(metal::mem_flags::mem_threadgroup);
#else
    (void) it;
#endif
}

// ----------------------------------------------------------------------------------------------------------------
// lanes, shuffles, ballots, reductions

using q4_mask_t = uint64_t;  // a ballot: bit i is lane i (Q4_WARP bits used)

#if defined(Q4_GPU_HIP) && defined(__HIP_DEVICE_COMPILE__)
// ds_bpermute: every lane reads the value of lane `src` (a byte address, hence << 2). Builtins rather than the HIP
// wrappers: __shfl_* (non-sync) and __shfl_*_sync changed between HIP 5.7 and 7.x; the builtin did not.
Q4_DEV int q4_amd_bpermute(int src, int v) {
    return __builtin_amdgcn_ds_bpermute(src << 2, v);
}
#endif

// the value of lane (my lane ^ mask), 0 < mask < Q4_WARP
Q4_DEV int q4_shfl_xor(const q4_item & it, int v, int mask) {
#if defined(Q4_GPU_CUDA)
    (void) it;
    return __shfl_xor_sync(0xffffffffu, v, mask, 32);
#elif defined(Q4_GPU_HIP) && defined(__HIP_DEVICE_COMPILE__)
    return q4_amd_bpermute(q4_lane(it) ^ mask, v);
#elif defined(Q4_GPU_SYCL)
    return sycl::permute_group_by_xor(it.ndi.get_sub_group(), v, (uint32_t) mask);
#elif defined(Q4_GPU_METAL)
    (void) it;
    return metal::simd_shuffle_xor(v, (ushort) mask);
#elif defined(Q4_GPU_EMU)
    (void) it;
    return __shfl_xor(v, mask, Q4_WARP);
#else
    (void) it;  // HIP host pass: never executed
    (void) mask;
    return v;
#endif
}

Q4_DEV float q4_shfl_xor(const q4_item & it, float v, int mask) {
#if defined(Q4_GPU_CUDA)
    (void) it;
    return __shfl_xor_sync(0xffffffffu, v, mask, 32);
#elif defined(Q4_GPU_HIP) && defined(__HIP_DEVICE_COMPILE__)
    return __builtin_bit_cast(float, q4_amd_bpermute(q4_lane(it) ^ mask, __builtin_bit_cast(int, v)));
#elif defined(Q4_GPU_SYCL)
    return sycl::permute_group_by_xor(it.ndi.get_sub_group(), v, (uint32_t) mask);
#elif defined(Q4_GPU_METAL)
    (void) it;
    return metal::simd_shuffle_xor(v, (ushort) mask);
#elif defined(Q4_GPU_EMU)
    (void) it;
    return __shfl_xor(v, mask, Q4_WARP);
#else
    (void) it;
    (void) mask;
    return v;
#endif
}

Q4_DEV uint32_t q4_shfl_xor(const q4_item & it, uint32_t v, int mask) {
    return (uint32_t) q4_shfl_xor(it, (int) v, mask);
}

// the value of lane `src` (0 <= src < Q4_WARP)
Q4_DEV int q4_shfl(const q4_item & it, int v, int src) {
#if defined(Q4_GPU_CUDA)
    (void) it;
    return __shfl_sync(0xffffffffu, v, src, 32);
#elif defined(Q4_GPU_HIP) && defined(__HIP_DEVICE_COMPILE__)
    (void) it;
    return q4_amd_bpermute(src, v);
#elif defined(Q4_GPU_SYCL)
    return sycl::select_from_group(it.ndi.get_sub_group(), v, (uint32_t) src);
#elif defined(Q4_GPU_METAL)
    (void) it;
    return metal::simd_shuffle(v, (ushort) src);
#elif defined(Q4_GPU_EMU)
    (void) it;
    return __shfl(v, src, Q4_WARP);
#else
    (void) it;
    (void) src;
    return v;
#endif
}

Q4_DEV float q4_shfl(const q4_item & it, float v, int src) {
#if defined(Q4_GPU_CUDA)
    (void) it;
    return __shfl_sync(0xffffffffu, v, src, 32);
#elif defined(Q4_GPU_HIP) && defined(__HIP_DEVICE_COMPILE__)
    (void) it;
    return __builtin_bit_cast(float, q4_amd_bpermute(src, __builtin_bit_cast(int, v)));
#elif defined(Q4_GPU_SYCL)
    return sycl::select_from_group(it.ndi.get_sub_group(), v, (uint32_t) src);
#elif defined(Q4_GPU_METAL)
    (void) it;
    return metal::simd_shuffle(v, (ushort) src);
#elif defined(Q4_GPU_EMU)
    (void) it;
    return __shfl(v, src, Q4_WARP);
#else
    (void) it;
    (void) src;
    return v;
#endif
}

Q4_DEV uint32_t q4_shfl(const q4_item & it, uint32_t v, int src) {
    return (uint32_t) q4_shfl(it, (int) v, src);
}

// bit i set when lane i's p is true
Q4_DEV q4_mask_t q4_ballot(const q4_item & it, bool p) {
#if defined(Q4_GPU_CUDA)
    (void) it;
    return (q4_mask_t) __ballot_sync(0xffffffffu, p);
#elif defined(Q4_GPU_HIP) && defined(__HIP_DEVICE_COMPILE__)
    (void) it;
#    if Q4_WARP == 64
    return (q4_mask_t) __builtin_amdgcn_ballot_w64(p);
#    else
    return (q4_mask_t) __builtin_amdgcn_ballot_w32(p);
#    endif
#elif defined(Q4_GPU_SYCL)
    // SYCL 2020 has no ballot without an extension: an OR over the sub-group of each lane's bit
    const q4_mask_t bit = p ? (q4_mask_t) 1 << q4_lane(it) : (q4_mask_t) 0;
    return sycl::reduce_over_group(it.ndi.get_sub_group(), bit, sycl::bit_or<q4_mask_t>());
#elif defined(Q4_GPU_METAL)
    (void) it;
    return (q4_mask_t) (metal::simd_vote::vote_t) metal::simd_ballot(p);
#elif defined(Q4_GPU_EMU)
    (void) it;
    return (q4_mask_t) __ballot(p);
#else
    (void) it;
    return p ? 1u : 0u;
#endif
}

// number of set bits of a ballot
Q4_DEV int q4_popc(q4_mask_t m) {
#if defined(Q4_GPU_CUDA) || defined(Q4_GPU_HIP)
    return (int) __popcll((unsigned long long) m);
#elif defined(Q4_GPU_METAL)
    return (int) metal::popcount(m);
#else
    unsigned long long x = (unsigned long long) m;  // portable SWAR count (MSVC has no __builtin_popcountll)
    x = x - ((x >> 1) & 0x5555555555555555ull);
    x = (x & 0x3333333333333333ull) + ((x >> 2) & 0x3333333333333333ull);
    x = (x + (x >> 4)) & 0x0f0f0f0f0f0f0f0full;
    return (int) ((x * 0x0101010101010101ull) >> 56);
#endif
}

// Reductions over the whole sub-group whose result does not depend on the order: integer sums (exact, wrapping: the
// additions are unsigned, so an overflow is defined in C++ too, as in the emulation) and max. Every lane gets the
// result.
Q4_DEV int q4_warp_sum_i32(const q4_item & it, int v) {
    Q4_UNROLL
    for (int o = Q4_WARP / 2; o > 0; o >>= 1) {
        v = (int) ((unsigned) v + (unsigned) q4_shfl_xor(it, v, o));
    }
    return v;
}

Q4_DEV float q4_warp_max(const q4_item & it, float v) {
    Q4_UNROLL
    for (int o = Q4_WARP / 2; o > 0; o >>= 1) {
        v = fmaxf(v, q4_shfl_xor(it, v, o));
    }
    return v;
}

// The canonical sum (docs/maya-core/GPU_DESIGN.md 5.3): a butterfly over aligned groups of 16 lanes (xor 8, 4, 2, 1).
// Each step adds the same two partial sums on both lanes (IEEE addition is commutative), so all 16 lanes end with the
// same bits, and a sub-group of 16, 32 or 64 lanes gives the same result: wave32, wave64, Intel sub-groups and the CPU
// lane (q4c_sum16 of q4_canon.h) agree bit for bit. Every float sum that reaches a result uses this or
// q4_block_sum16.
Q4_DEV float q4_sum16(const q4_item & it, float v) {
    Q4_UNROLL
    for (int o = 8; o > 0; o >>= 1) {
        v += q4_shfl_xor(it, v, o);
    }
    return v;
}

Q4_DEV float q4_max16(const q4_item & it, float v) {
    Q4_UNROLL
    for (int o = 8; o > 0; o >>= 1) {
        v = fmaxf(v, q4_shfl_xor(it, v, o));
    }
    return v;
}

// The canonical work-group sum: q4_sum16 in each group of 16 threads, then each group reduces the NT / 16 group sums
// the same way (lane l adds red[l], red[l + 16], red[l + 32], ... in that order, then q4_sum16). A fixed tree for a
// given NT, whatever the sub-group width. `red` is group-local memory of Q4_RED_FLOATS(NT) = NT / 16 floats; every
// thread gets the total. Called by all threads of the group.
template <int NT>
Q4_DEV float q4_block_sum16(const q4_item & it, float v, float * red) {
    static_assert(NT % 64 == 0 && NT <= Q4_NT_MAX, "q4_block_sum16: 64 to Q4_NT_MAX threads, a multiple of 64");
    constexpr int NG = NT / 16;
    v = q4_sum16(it, v);
    const int l = it.tid() & 15;
    if (l == 0) {
        red[it.tid() >> 4] = v;
    }
    q4_sync(it);
    float s = l < NG ? red[l] : 0.0f;
    for (int g = l + 16; g < NG; g += 16) {
        s += red[g];
    }
    v = q4_sum16(it, s);
    q4_sync(it);  // red may be reused right after
    return v;
}

// minus infinity for the kernels. MSVC's INFINITY is (float)(1e+300 * 1e+300), which nvcc rejects when MSVC is the
// host compiler (error #221-D), so the value is made from its bits.
Q4_DEV float q4_neg_inf() {
#if defined(Q4_GPU_METAL)
    return as_type<float>(0xff800000u);
#else
    const uint32_t u = 0xff800000u;
    float          f;
    memcpy(&f, &u, sizeof f);
    return f;
#endif
}

// work-group max (order-free). `red` is group-local memory of Q4_RED_FLOATS(NT) = NT / 16 floats, like
// q4_block_sum16's: this function uses the first NT / Q4_WARP of them, which is NT / 16 on 16-wide sub-groups only.
// Every thread gets the max; called by all threads of the group.
template <int NT>
Q4_DEV float q4_block_max(const q4_item & it, float v, float * red) {
    static_assert(NT % 64 == 0 && NT <= Q4_NT_MAX, "q4_block_max: 64 to Q4_NT_MAX threads, a multiple of 64");
    constexpr int NW = NT / Q4_WARP;
    v = q4_warp_max(it, v);
    if (q4_lane(it) == 0) {
        red[q4_warp_id(it)] = v;
    }
    q4_sync(it);
    v = q4_neg_inf();
    for (int w = 0; w < NW; ++w) {
        v = fmaxf(v, red[w]);
    }
    q4_sync(it);
    return v;
}

// The canonical dot-product order (GPU_DESIGN.md 5.3): for a vector of k elements, lane l of a group of 16 takes the
// segments s = l, l + 16, l + 32, ... of q4_seg_len(k) consecutive elements, accumulates their products in increasing
// element order into one q4_fma chain, and the group ends with q4_sum16. A pure function of k.
Q4_HD int q4_seg_len(int k) {
    int l = 32;
    while (l > 1 && l * 16 > k) {
        l >>= 1;
    }
    return l;
}

// The canonical dot product of a[0..k) and b[0..k) by the calling group of 16 lanes: lane l runs one q4_fma chain
// over the segments l, l + 16, ... of q4_seg_len(k) values (in increasing order), then q4_sum16. Every lane of the
// 16-group gets the result, the same bits as q4c_dot16 (maya-core/q4_canon.h). a and b in global or group-local
// memory. Like every shuffle, it is called by every lane of the sub-group (rule R5): a 16-group with nothing to
// compute (a row past the end) still calls it, with k = 0, and does not store; k may differ between 16-groups.
Q4_DEV float q4_dot16(const q4_item & it, const float * a, const float * b, int k) {
    const int lr  = q4_seg_len(k);
    float     acc = 0.0f;
    for (int s = q4_lane16(it); s * lr < k; s += 16) {
        const int e1 = s * lr + lr < k ? s * lr + lr : k;
        for (int e = s * lr; e < e1; ++e) {
            acc = q4x_fma(a[e], b[e], acc);
        }
    }
    return q4_sum16(it, acc);
}

// The canonical sum of a[0..k) by the calling group of 16 lanes (the dot product with ones: fma(a, 1, acc) rounds
// as acc + a); equal to q4c_vsum16. Called as q4_dot16 is.
Q4_DEV float q4_vsum16(const q4_item & it, const float * a, int k) {
    const int lr  = q4_seg_len(k);
    float     acc = 0.0f;
    for (int s = q4_lane16(it); s * lr < k; s += 16) {
        const int e1 = s * lr + lr < k ? s * lr + lr : k;
        for (int e = s * lr; e < e1; ++e) {
            acc = acc + a[e];
        }
    }
    return q4_sum16(it, acc);
}

// ----------------------------------------------------------------------------------------------------------------
// numbers: math wrappers, bit casts, FP16 / BF16 (stored as uint16_t), int8 dot products, activation functions

// math through these names (SYCL device code takes sycl:: math, Metal metal::precise::; CUDA, HIP and the emulation
// the C names). Metal has no log1p: q4_log1pf is the exact q4x_log1pf there (q4_exact.h).
#if defined(Q4_GPU_METAL)
Q4_DEV float q4_fma(float a, float b, float c) {
    return metal::fma(a, b, c);
}
Q4_DEV float q4_expf(float x) {
    return metal::precise::exp(x);
}
Q4_DEV float q4_logf(float x) {
    return metal::precise::log(x);
}
Q4_DEV float q4_log1pf(float x) {
    return q4x_log1pf(x);
}
Q4_DEV float q4_sqrtf(float x) {
    return metal::precise::sqrt(x);
}
Q4_DEV float q4_rintf(float x) {
    return metal::rint(x);
}
Q4_DEV float q4_fabsf(float x) {
    return metal::fabs(x);
}
#elif defined(Q4_GPU_SYCL)
Q4_DEV float q4_fma(float a, float b, float c) {
    return sycl::fma(a, b, c);
}
Q4_DEV float q4_expf(float x) {
    return sycl::exp(x);
}
Q4_DEV float q4_logf(float x) {
    return sycl::log(x);
}
Q4_DEV float q4_log1pf(float x) {
    return sycl::log1p(x);
}
Q4_DEV float q4_sqrtf(float x) {
    return sycl::sqrt(x);
}
Q4_DEV float q4_rintf(float x) {
    return sycl::rint(x);
}
Q4_DEV float q4_fabsf(float x) {
    return sycl::fabs(x);
}
#else
Q4_DEV float q4_fma(float a, float b, float c) {
    return fmaf(a, b, c);
}
Q4_DEV float q4_expf(float x) {
    return expf(x);
}
Q4_DEV float q4_logf(float x) {
    return logf(x);
}
Q4_DEV float q4_log1pf(float x) {
    return log1pf(x);
}
Q4_DEV float q4_sqrtf(float x) {
    return sqrtf(x);
}
Q4_DEV float q4_rintf(float x) {
    return rintf(x);
}
Q4_DEV float q4_fabsf(float x) {
    return fabsf(x);
}
#endif

Q4_DEV float q4_as_f32(uint32_t u) {
#if defined(Q4_GPU_CUDA)
    return __uint_as_float(u);
#elif defined(Q4_GPU_HIP)
    return __builtin_bit_cast(float, u);
#elif defined(Q4_GPU_SYCL)
    return sycl::bit_cast<float>(u);
#elif defined(Q4_GPU_METAL)
    return as_type<float>(u);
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
#elif defined(Q4_GPU_SYCL)
    return sycl::bit_cast<uint32_t>(f);
#elif defined(Q4_GPU_METAL)
    return as_type<uint32_t>(f);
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
#elif defined(Q4_GPU_SYCL)
    return static_cast<float>(sycl::bit_cast<sycl::half>(h));
#else
    // the emulation and SYCL: integer decode (subnormals, infinities and NaNs included)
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

// FP32 -> FP16, round to nearest even (overflow gives infinity), as the hardware conversion does. A NaN gives
// sign | 0x7e00 on every backend, as q4::fp32_to_fp16 does: the hardware conversions differ there (CUDA's gives
// 0x7fff, a HIP cast keeps payload bits), so NaNs are canonicalised first and the bits never depend on the backend.
Q4_DEV uint16_t q4_f32_to_f16(float f) {
    const uint32_t u = q4_as_u32(f);
    const uint32_t s = (u >> 16) & 0x8000u;
    const uint32_t a = u & 0x7fffffffu;
    if (a > 0x7f800000u) {
        return (uint16_t) (s | 0x7e00u);
    }
#if defined(Q4_GPU_CUDA)
    return __half_as_ushort(__float2half_rn(f));
#elif defined(Q4_GPU_HIP)
    return __builtin_bit_cast(uint16_t, (_Float16) f);
#elif defined(Q4_GPU_SYCL)
    return sycl::bit_cast<uint16_t>(static_cast<sycl::half>(f));
#else
    if (a >= 0x477ff000u) {  // rounds to >= 65520: infinity
        return (uint16_t) (s | 0x7c00u);
    }
    if (a < 0x38800000u) {  // subnormal or zero in FP16: scale into the integer range and round
        const float    r = q4_as_f32(a) * 16777216.0f;  // * 2^24: one FP16 subnormal step is 2^-24
        const uint32_t q = (uint32_t) q4_rintf(r);
        return (uint16_t) (s | q);
    }
    const uint32_t r = a + 0xfffu + ((a >> 13) & 1u) - (112u << 23);
    return (uint16_t) (s | (r >> 13));
#endif
}

// sum of the four int8 products of a and b, plus c (dp4a); exact, so every path gives the same result
Q4_DEV int q4_dp4a(int a, int b, int c) {
#if defined(Q4_GPU_CUDA) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 610
    return __dp4a(a, b, c);
#elif defined(Q4_GPU_HIP) && defined(__HIP_DEVICE_COMPILE__) &&                                                \
    (defined(__gfx906__) || defined(__gfx908__) || defined(__gfx90a__) || defined(__gfx940__) ||               \
     defined(__gfx941__) || defined(__gfx942__) || defined(__gfx950__) || defined(__gfx1030__) ||              \
     defined(__gfx1031__) || defined(__gfx1032__) || defined(__gfx1033__) || defined(__gfx1034__) ||           \
     defined(__gfx1035__) || defined(__gfx1036__))
    return __builtin_amdgcn_sdot4(a, b, c, false);  // v_dot4_i32_i8
#elif defined(Q4_GPU_HIP) && defined(__HIP_DEVICE_COMPILE__) && (defined(__GFX11__) || defined(__GFX12__))
    return __builtin_amdgcn_sudot4(true, a, true, b, c, false);  // v_dot4_i32_iu8, both operands signed
#else
    // sm_60, gfx1010-1013, SYCL, the emulation, host passes
    return c + (int) (int8_t) (a & 0xff) * (int) (int8_t) (b & 0xff) +
           (int) (int8_t) ((a >> 8) & 0xff) * (int) (int8_t) ((b >> 8) & 0xff) +
           (int) (int8_t) ((a >> 16) & 0xff) * (int) (int8_t) ((b >> 16) & 0xff) +
           (int) (int8_t) ((a >> 24) & 0xff) * (int) (int8_t) ((b >> 24) & 0xff);
#endif
}

// integer atomics (counters, work queues); never on floats that reach a result
#if defined(Q4_GPU_METAL)
// Metal: relaxed atomics through a generic pointer (Metal Shading Language 4.1), so the same call serves device
// buffers (counters, work queues) and group-local memory (the QSA top-k's histograms): a cast to a device atomic
// would send a group-local address to device memory.
Q4_DEV int q4_atomic_add(int * p, int v) {
    return metal::atomic_fetch_add_explicit(reinterpret_cast<metal::atomic_int *>(p), v, metal::memory_order_relaxed);
}
Q4_DEV unsigned q4_atomic_add(unsigned * p, unsigned v) {
    return metal::atomic_fetch_add_explicit(reinterpret_cast<metal::atomic_uint *>(p), v,
                                            metal::memory_order_relaxed);
}
#else
Q4_DEV int q4_atomic_add(int * p, int v) {
#    if defined(Q4_GPU_SYCL)
    return sycl::atomic_ref<int, sycl::memory_order::relaxed, sycl::memory_scope::device>(*p).fetch_add(v);
#    else
    return atomicAdd(p, v);
#    endif
}

Q4_DEV unsigned q4_atomic_add(unsigned * p, unsigned v) {
#    if defined(Q4_GPU_SYCL)
    return sycl::atomic_ref<unsigned, sycl::memory_order::relaxed, sycl::memory_scope::device>(*p).fetch_add(v);
#    else
    return atomicAdd(p, v);
#    endif
}
#endif

// min / max for any ordered type (std::min is not a device function without --expt-relaxed-constexpr)
template <class T>
Q4_DEV T q4_min(T a, T b) {
    return b < a ? b : a;
}

template <class T>
Q4_DEV T q4_max(T a, T b) {
    return a < b ? b : a;
}

// Finite-safe check for IEEE-754 binary32 values (no vendor math header dependency).
Q4_DEV bool q4_isfinite_f32(float x) {
    return (q4_as_u32(x) & 0x7f800000u) != 0x7f800000u;
}

// Inspect one input element before block amax reduction: non-finite values set nonfinite_flag = 1
// (never silently accepted as zero) and return 0.0f so amax reduction stays free of NaN/Inf UB.
Q4_DEV float q4_q8_finite_or_zero(float x, uint32_t & nonfinite_flag) {
    if (!q4_isfinite_f32(x)) {
        nonfinite_flag = 1u;
        return 0.0f;
    }
    return x;
}

// Compute block scale and reciprocal scale for symmetric Q8_1 ([-127, 127]) with explicit non-finite
// block rejection (d_out = NaN when any element in the block is non-finite), explicit zero,
// subnormal scale underflow guard, and overflow-safe fallback marker (inv_out == 0 when 127/amax overflows).
Q4_DEV void q4_q8_block_scale(float amax, uint32_t has_nonfinite, float & d_out, float & inv_out) {
    if (has_nonfinite != 0u || !q4_isfinite_f32(amax)) {
        d_out   = q4_as_f32(0x7fc00000u);  // explicit quiet NaN rejecting non-finite block
        inv_out = 0.0f;
        return;
    }
    if (amax <= 0.0f) {
        d_out   = 0.0f;
        inv_out = 0.0f;
        return;
    }
    const float d = amax / 127.0f;
    if (!q4_isfinite_f32(d) || d <= 0.0f) {
        d_out   = 0.0f;
        inv_out = 0.0f;
        return;
    }
    const float inv = 127.0f / amax;
    d_out           = d;
    inv_out         = q4_isfinite_f32(inv) ? inv : 0.0f;
}

// Quantize one finite float to [-127, 127] with explicit zero/rejected-block guard, reciprocal-overflow
// fallback ((v / amax) * 127), and floating-point clamp before integer conversion (no float-to-int UB).
Q4_DEV int q4_q8_quant_val(float v, float amax, float d, float inv) {
    if (!q4_isfinite_f32(d) || d <= 0.0f || v == 0.0f || !q4_isfinite_f32(v)) {
        return 0;
    }
    const float scaled = (inv > 0.0f) ? (v * inv) : ((v / amax) * 127.0f);
    if (!q4_isfinite_f32(scaled)) {
        return (v > 0.0f) ? 127 : -127;
    }
    float rf = q4_rintf(scaled);
    if (!q4_isfinite_f32(rf)) {
        return 0;
    }
    if (rf > 127.0f) {
        rf = 127.0f;
    } else if (rf < -127.0f) {
        rf = -127.0f;
    }
    return (int) rf;
}

// The activation functions, written as the CPU reference writes them (q4_ref.cpp: op_sigmoid, op_silu, op_softplus),
// on the vendor's accurate library exp: for fast paths only. Canonical paths use q4x_sigmoid, q4x_silu,
// q4x_softplus (q4_exact.h), whose bits do not depend on the device.
Q4_DEV float q4_sigmoid(float x) {
    return 1.0f / (1.0f + q4_expf(-x));
}

Q4_DEV float q4_silu(float x) {
    return x / (1.0f + q4_expf(-x));
}

Q4_DEV float q4_softplus(float x) {
    return x > 20.0f ? x : q4_log1pf(q4_expf(x));
}

// Pure capability predicate shared by the CUDA kernel capability probe, SYCL/host headers, and CPU unit tests (A10 / B06):
// true when device CC, compiled binary version, and PTX version all meet min_cc (and stay below
// max_cc_excl when non-zero). Checking both binaryVersion and ptxVersion catches an older PTX image
// JIT-compiled on newer hardware with empty device bodies or an out-of-range PTX image.
#if !defined(__METAL_VERSION__)
inline bool q4g_cuda_cap_version_ok(int dev_cc, int binary_version, int ptx_version, int min_cc,
                                    int max_cc_excl = 0) {
    if (dev_cc < min_cc || (max_cc_excl > 0 && dev_cc >= max_cc_excl)) {
        return false;
    }
    if (binary_version < min_cc || ptx_version < min_cc ||
        (max_cc_excl > 0 && (binary_version >= max_cc_excl || ptx_version >= max_cc_excl))) {
        return false;
    }
    return true;
}

// B06: Pure launch-attribute capability predicate checking CC/binary/PTX range, maxThreadsPerBlock against
// the requested block size `req_nt`, and total shared memory (dynamic `req_smem` + `static_smem`) against limit.
inline bool q4g_cuda_cap_attrs_ok(int dev_cc, int binary_version, int ptx_version, int min_cc, int max_cc_excl,
                                  int max_threads_per_block, int req_nt, size_t smem_limit, size_t static_smem,
                                  size_t req_smem) {
    if (!q4g_cuda_cap_version_ok(dev_cc, binary_version, ptx_version, min_cc, max_cc_excl)) {
        return false;
    }
    if (req_nt > 0 && max_threads_per_block < req_nt) {
        return false;
    }
    if (req_smem > 0u) {
        if (req_smem > SIZE_MAX - static_smem) {
            return false;
        }
        if (smem_limit < req_smem + static_smem) {
            return false;
        }
    }
    return true;
}

// B06: Pure cache key matcher rejecting zero-generation wildcards (ctx_gen == 0 never hits cached slots).
inline bool q4g_cuda_cap_cache_key_matches(uint64_t cached_gen, const void * cached_fn, size_t cached_smem,
                                           int cached_nt, uint64_t req_gen, const void * req_fn, size_t req_smem,
                                           int req_nt) noexcept {
    if (req_gen == 0u || cached_gen == 0u || req_fn == nullptr) {
        return false;
    }
    return cached_gen == req_gen && cached_fn == req_fn && cached_smem == req_smem && cached_nt == req_nt;
}
#endif

// ----------------------------------------------------------------------------------------------------------------
// host side (CUDA, HIP, emulation): the runtime API under one prefix, errors, device facts. The SYCL runtime side is
// in maya-core/sycl/, the Metal one in maya-core/metal/.

#if !defined(Q4_GPU_SYCL) && !defined(Q4_GPU_METAL)

#    if defined(Q4_GPU_CUDA)
#        define Q4G(name) cuda##name
using q4g_device_prop_t = cudaDeviceProp;
#    else
#        define Q4G(name) hip##name  // HIP, and the emulation (which implements the subset the engine uses)
using q4g_device_prop_t = hipDeviceProp_t;
#    endif

using q4g_error_t  = Q4G(Error_t);
using q4g_stream_t = Q4G(Stream_t);
using q4g_event_t  = Q4G(Event_t);

[[noreturn]] inline void q4g_fail(const char * call, q4g_error_t e, const char * file, int line) {
    throw std::runtime_error(std::string(file) + ":" + std::to_string(line) + ": " + call + ": " +
                             Q4G(GetErrorString)(e));
}

#    define Q4G_CHECK(call)                                  \
        do {                                                 \
            const q4g_error_t q4g_e_ = (call);               \
            if (q4g_e_ != Q4G(Success)) {                    \
                q4g_fail(#call, q4g_e_, __FILE__, __LINE__); \
            }                                                \
        } while (0)

// pinned host memory (the names differ between CUDA and HIP; newer HIP releases deprecate some of the host
// allocation names, and -Werror is on, hence the pragmas)
#    if defined(__clang__)
#        pragma clang diagnostic push
#        pragma clang diagnostic ignored "-Wdeprecated-declarations"
#    endif
inline q4g_error_t q4g_malloc_host(void ** p, size_t n) {
#    if defined(Q4_GPU_CUDA)
    return cudaHostAlloc(p, n, cudaHostAllocPortable);
#    elif defined(_WIN32) && defined(Q4_GPU_HIP)
    // Windows WDDM AMD HIP (amdhip64_7.dll): hipHostMallocPortable locks and cross-maps
    // D3DKMTMakeResident across every active adapter's paging fence, which can deadlock
    // after multi-GiB VRAM slab allocation. Device-scoped host_pinned buffers never query
    // a device pointer (zero-copy uses q4g_malloc_host_mapped).
    return hipHostMalloc(p, n, hipHostMallocDefault);
#    else
    return hipHostMalloc(p, n, hipHostMallocPortable);
#    endif
}

inline q4g_error_t q4g_free_host(void * p) {
#    if defined(Q4_GPU_CUDA)
    return cudaFreeHost(p);
#    else
    return hipHostFree(p);
#    endif
}
#    if defined(__clang__)
#        pragma clang diagnostic pop
#    endif

// mapped (zero-copy) host memory, and its device address (CUDA: cudaHostAlloc with cudaHostAllocMapped |
// cudaHostAllocPortable; HIP: hipHostMalloc with hipHostMallocMapped | hipHostMallocPortable)
inline q4g_error_t q4g_malloc_host_mapped(void ** p, size_t n) {
#    if defined(Q4_GPU_CUDA)
    return cudaHostAlloc(p, n, cudaHostAllocMapped | cudaHostAllocPortable);
#    else
#        if defined(__clang__)
#            pragma clang diagnostic push
#            pragma clang diagnostic ignored "-Wdeprecated-declarations"
#        endif
    return hipHostMalloc(p, n, hipHostMallocMapped | hipHostMallocPortable);
#        if defined(__clang__)
#            pragma clang diagnostic pop
#        endif
#    endif
}

inline q4g_error_t q4g_host_device_ptr(void ** dev, void * host) {
    return Q4G(HostGetDevicePointer)(dev, host, 0);
}

// graphs (6.3): the types, and the one call whose signature differs (CUDA 12 dropped the error-node arguments)
using q4g_graph_t      = Q4G(Graph_t);
using q4g_graph_exec_t = Q4G(GraphExec_t);

inline q4g_error_t q4g_graph_instantiate(q4g_graph_exec_t * exec, q4g_graph_t graph) {
#    if defined(Q4_GPU_CUDA)
    return cudaGraphInstantiate(exec, graph, 0);
#    else
    return hipGraphInstantiate(exec, graph, nullptr, nullptr, 0);
#    endif
}

// What the host needs to know about a device to pick kernels and launch shapes.
struct q4g_device_info {
    int         index          = 0;
    std::string name;
    std::string arch;                    // "sm_86", "gfx1100", "emu64"
    int         cc             = 0;      // CUDA compute capability as major * 10 + minor (e.g. 70, 80, 86, 120); 0 off CUDA
    int         warp           = 32;     // from the device: what the kernels were compiled with must agree (q4g_probe)
    int         n_sm           = 0;      // multiprocessors / compute units
    size_t      smem_per_block = 0;
    size_t      smem_per_sm    = 0;      // max shared memory per multiprocessor
    size_t      smem_optin     = 0;      // max opt-in shared memory per block
    size_t      l2_bytes       = 0;      // L2 / LLC / MALL cache size, bytes (0 when unknown)
    size_t      total_mem      = 0;
    bool        integrated     = false;  // shares host memory (APU): pinned host buffers are as fast as device ones
    q4_gpu_caps caps{};                  // unified scaling caps (with env overrides applied)
};

// ISA feature bits reported by q4g_probe_kernel (out[2]) from the device code compiled for each GPU.
constexpr int q4g_probe_isa_hmma884   = 1 << 0;  // mma.sync.aligned.m8n8k4
constexpr int q4g_probe_isa_hmma1688  = 1 << 1;  // mma.sync.aligned.m16n8k8 + ldmatrix
constexpr int q4g_probe_isa_hmma16816 = 1 << 2;  // mma.sync.aligned.m16n8k16 + ldmatrix

#    if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU)
inline std::atomic<int> * q4g_cuda_probe_isa_table() {
    static std::atomic<int> table[64];
    return table;
}

inline int q4g_cuda_probe_isa_bits_dev(int dev) {
    if (dev < 0 || dev >= 64) {
        return -1;
    }
    const int v = q4g_cuda_probe_isa_table()[dev].load(std::memory_order_acquire);
    return v == 0 ? -1 : (v - 1);
}

inline void q4g_cuda_record_probe_isa_bits(int dev, int bits) {
    if (dev >= 0 && dev < 64) {
        q4g_cuda_probe_isa_table()[dev].store((bits & 0x7fffffff) + 1, std::memory_order_release);
    }
}
#    endif

#    if defined(Q4_GPU_HIP) && defined(__linux__) && !defined(Q4_GPU_EMU)
// Reads physical CU count (simd_count / simd_per_cu) and L3 / MALL / Infinity Cache size from Linux KFD sysfs
// topology for the GPU at (pci_domain, pci_bus, pci_dev). Leaves outputs 0 when KFD sysfs is unavailable.
inline void q4g_hip_query_kfd(int pci_domain, int pci_bus, int pci_dev, int & out_cu, size_t & out_l3_bytes) {
    out_cu       = 0;
    out_l3_bytes = 0u;
    const uint32_t want_loc =
        (((uint32_t) pci_bus & 0xffu) << 8) | (((uint32_t) pci_dev & 0x1fu) << 3);
    const uint32_t want_dom = (uint32_t) pci_domain;
    DIR *          ndir     = opendir("/sys/class/kfd/kfd/topology/nodes");
    if (ndir == nullptr) {
        return;
    }
    while (struct dirent * ent = readdir(ndir)) {
        if (ent->d_name[0] < '0' || ent->d_name[0] > '9') {
            continue;
        }
        const std::string npath = std::string("/sys/class/kfd/kfd/topology/nodes/") + ent->d_name;
        std::FILE *       fp    = std::fopen((npath + "/properties").c_str(), "r");
        if (fp == nullptr) {
            continue;
        }
        uint32_t dom = 0, loc = 0, simd_cnt = 0, simd_per_cu = 0;
        bool     has_dom = false, has_loc = false;
        char     line[256];
        char     key[64];
        uint64_t val = 0;
        while (std::fgets(line, sizeof line, fp) != nullptr) {
            if (std::sscanf(line, "%63s %" SCNu64, key, &val) != 2) {
                continue;
            }
            if (std::strcmp(key, "domain") == 0) {
                dom     = (uint32_t) val;
                has_dom = true;
            } else if (std::strcmp(key, "location_id") == 0) {
                loc     = (uint32_t) val;
                has_loc = true;
            } else if (std::strcmp(key, "simd_count") == 0) {
                simd_cnt = (uint32_t) val;
            } else if (std::strcmp(key, "simd_per_cu") == 0) {
                simd_per_cu = (uint32_t) val;
            }
        }
        std::fclose(fp);
        if (!has_dom || !has_loc || dom != want_dom || loc != want_loc || simd_cnt == 0u || simd_per_cu == 0u) {
            continue;
        }
        out_cu = (int) (simd_cnt / simd_per_cu);
        DIR * cdir = opendir((npath + "/caches").c_str());
        if (cdir != nullptr) {
            while (struct dirent * ce = readdir(cdir)) {
                if (ce->d_name[0] < '0' || ce->d_name[0] > '9') {
                    continue;
                }
                std::FILE * cf = std::fopen((npath + "/caches/" + ce->d_name + "/properties").c_str(), "r");
                if (cf == nullptr) {
                    continue;
                }
                uint32_t level = 0;
                uint64_t sz_kb = 0;
                char     cline[256];
                char     ckey[64];
                uint64_t cval = 0;
                while (std::fgets(cline, sizeof cline, cf) != nullptr) {
                    if (std::sscanf(cline, "%63s %" SCNu64, ckey, &cval) != 2) {
                        continue;
                    }
                    if (std::strcmp(ckey, "level") == 0) {
                        level = (uint32_t) cval;
                    } else if (std::strcmp(ckey, "size") == 0) {
                        sz_kb = cval;
                    }
                }
                std::fclose(cf);
                if (level == 3u && sz_kb > 0u) {
                    const size_t bytes = (size_t) (sz_kb * 1024u);
                    if (bytes > out_l3_bytes) {
                        out_l3_bytes = bytes;
                    }
                }
            }
            closedir(cdir);
        }
        break;
    }
    closedir(ndir);
}
#    endif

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
    int      hw_wgp  = 0;
    int      lanes   = 0;
    size_t   llc     = 0u;
    uint32_t bw_gbps = 0u;
#    if defined(Q4_GPU_CUDA)
    d.cc          = p.major * 10 + p.minor;
    d.smem_per_sm = p.sharedMemPerMultiprocessor;
    {
        int optin = 0;
        if (Q4G(DeviceGetAttribute)(&optin, Q4G(DevAttrMaxSharedMemoryPerBlockOptin), dev) == Q4G(Success) &&
            optin > 0) {
            d.smem_optin = (size_t) optin;
        } else {
            d.smem_optin = d.smem_per_block;
        }
        int mem_khz = 0, bus_bits = 0;
        if (cudaDeviceGetAttribute(&mem_khz, cudaDevAttrMemoryClockRate, dev) == cudaSuccess &&
            cudaDeviceGetAttribute(&bus_bits, cudaDevAttrGlobalMemoryBusWidth, dev) == cudaSuccess &&
            mem_khz > 0 && bus_bits > 0) {
            bw_gbps = (uint32_t) (((uint64_t) mem_khz * 2u * (uint64_t) bus_bits) / 8000000u);
        }
    }
    d.l2_bytes = p.l2CacheSize > 0 ? (size_t) p.l2CacheSize : 0u;
    llc        = d.l2_bytes;
    d.arch     = "sm_" + std::to_string(p.major) + std::to_string(p.minor);
#    elif defined(Q4_GPU_HIP)
    d.smem_per_sm      = p.maxSharedMemoryPerMultiProcessor;
    d.smem_optin       = d.smem_per_block;
    d.l2_bytes         = p.l2CacheSize > 0 ? (size_t) p.l2CacheSize : 0u;
    d.arch             = p.gcnArchName;
    const size_t colon = d.arch.find(':');  // "gfx90a:sramecc+:xnack-"
    if (colon != std::string::npos) {
        d.arch.resize(colon);
    }
    {
        int    phys_cu = 0;
        size_t kfd_l3  = 0u;
#        if defined(__linux__) && !defined(Q4_GPU_EMU)
        q4g_hip_query_kfd(p.pciDomainID, p.pciBusID, p.pciDeviceID, phys_cu, kfd_l3);
#        endif
#        if defined(HIP_VERSION_MAJOR) && HIP_VERSION_MAJOR >= 6 && !defined(Q4_GPU_EMU)
        if (phys_cu <= 0) {
            int attr_cu = 0;
            if (hipDeviceGetAttribute(&attr_cu, hipDeviceAttributePhysicalMultiProcessorCount, dev) == hipSuccess &&
                attr_cu > 0) {
                phys_cu = attr_cu;
            }
        }
#        endif
        int resolved_cu = 0;
        q4_gpu_hip_resolve_units(d.arch.c_str(), p.multiProcessorCount, phys_cu, resolved_cu, hw_wgp);
        d.n_sm = resolved_cu;
        lanes  = 64;  // 64 FP32 lanes per AMD CU (128 per dual-CU WGP)
        llc    = kfd_l3 > d.l2_bytes ? kfd_l3 : d.l2_bytes;
        if (!d.integrated && p.memoryClockRate > 0 && p.memoryBusWidth > 0) {
            bw_gbps = (uint32_t) (((uint64_t) p.memoryClockRate * 2u * (uint64_t) p.memoryBusWidth) / 8000000u);
        }
    }
#    else
    d.smem_per_sm = d.smem_per_block;
    d.smem_optin  = d.smem_per_block;
    d.l2_bytes    = 0u;
    llc           = 0u;
    d.arch        = "emu" + std::to_string(Q4_WARP);
#    endif
    q4_gpu_caps c{};
    c.hw_n_cu        = d.n_sm;
    c.n_cu           = d.n_sm;
    c.hw_n_wgp       = hw_wgp;
    c.lanes_per_cu   = lanes;
    c.warp           = d.warp;
    c.cc             = d.cc;
    c.smem_per_block = d.smem_per_block;
    c.smem_per_sm    = d.smem_per_sm;
    c.smem_optin     = d.smem_optin;
    c.l2_bytes       = d.l2_bytes;
    c.llc_bytes      = llc;
    c.mem_bw_gbps    = bw_gbps;
    c.integrated     = d.integrated;
#    if defined(Q4_GPU_HIP) && !defined(Q4_GPU_EMU)
    c.is_rdna_wmma   = (d.warp == 32) &&
                       ((std::strncmp(d.arch.c_str(), "gfx11", 5) == 0) ||
                        (std::strncmp(d.arch.c_str(), "gfx12", 5) == 0));
#    endif
#    if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU)
    {
        const int probed_isa = q4g_cuda_probe_isa_bits_dev(dev);
        c.has_hmma884  = (d.cc >= 70 && d.cc < 75) && (probed_isa < 0 || (probed_isa & q4g_probe_isa_hmma884) != 0);
        c.has_hmma1688 = (d.cc >= 75 && d.cc < 80) && (probed_isa < 0 || (probed_isa & q4g_probe_isa_hmma1688) != 0);
    }
#    endif
    d.caps           = q4_gpu_caps_finalize(c);
    return d;
}

// Pure dispatch gate for the four CUDA cc >= 70 multi-token projection specialisations in
// q4g_dec_mixed_v2_multi (#1756). Returning false falls through to q4k_dec_mixed_v2_multi.
inline bool q4g_dec_mixed_v2_multi_use_fast(int n_cu, int tc, int g32, bool cap_ok) {
    return n_cu > 0 && tc >= 2 && (g32 == 1 || g32 == 8) && cap_ok;
}

#    if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU)
// B06: Distinguish genuine optional-image/attribute capability misses from fatal runtime/driver errors
// (never classify insufficient-driver or sticky context failures as a silent capability miss).
inline bool q4g_cuda_is_cap_miss_error(q4g_error_t e) noexcept {
    return e == Q4G(ErrorInvalidDeviceFunction) || e == Q4G(ErrorNoKernelImageForDevice) ||
           e == Q4G(ErrorInvalidValue) || e == Q4G(ErrorNotSupported);
}

// Uncached probe for a specific CUDA device ordinal `dev`: true when the device and the kernel's compiled binary
// fall in compute-capability range [min_cc, max_cc_excl) (max_cc_excl == 0 means unbounded above), PTX version is
// in range, maxThreadsPerBlock meets `req_nt` (when > 0), and dynamic+static shared memory fits device limits.
// Propagates non-capability runtime errors (B06).
template <class Kernel>
inline bool q4g_cuda_kernel_capable_range_dev(int dev, Kernel * kernel, int min_cc, int max_cc_excl,
                                              size_t req_smem = 0, int req_nt = 0) {
    int major = 0, minor = 0;
    const q4g_error_t emaj = Q4G(DeviceGetAttribute)(&major, Q4G(DevAttrComputeCapabilityMajor), dev);
    if (emaj != Q4G(Success)) {
        if (q4g_cuda_is_cap_miss_error(emaj)) {
            (void) Q4G(GetLastError)();
            return false;
        }
        Q4G_CHECK(emaj);
    }
    const q4g_error_t emin = Q4G(DeviceGetAttribute)(&minor, Q4G(DevAttrComputeCapabilityMinor), dev);
    if (emin != Q4G(Success)) {
        if (q4g_cuda_is_cap_miss_error(emin)) {
            (void) Q4G(GetLastError)();
            return false;
        }
        Q4G_CHECK(emin);
    }
    const int dev_cc = major * 10 + minor;
    if (dev_cc < min_cc || (max_cc_excl > 0 && dev_cc >= max_cc_excl)) {
        return false;
    }
    Q4G(FuncAttributes) attr{};
    const q4g_error_t fa = Q4G(FuncGetAttributes)(&attr, (const void *) kernel);
    if (fa != Q4G(Success)) {
        if (q4g_cuda_is_cap_miss_error(fa)) {
            (void) Q4G(GetLastError)();
            return false;
        }
        Q4G_CHECK(fa);
    }
    size_t smem_lim = 49152u;
    if (req_smem > 0u) {
        int optin = 0;
        const q4g_error_t oe = Q4G(DeviceGetAttribute)(&optin, Q4G(DevAttrMaxSharedMemoryPerBlockOptin), dev);
        if (oe != Q4G(Success)) {
            if (q4g_cuda_is_cap_miss_error(oe)) {
                (void) Q4G(GetLastError)();
                optin = 0;
            } else {
                Q4G_CHECK(oe);
            }
        }
        int base_smem = 0;
        const q4g_error_t be = Q4G(DeviceGetAttribute)(&base_smem, Q4G(DevAttrMaxSharedMemoryPerBlock), dev);
        if (be != Q4G(Success)) {
            if (q4g_cuda_is_cap_miss_error(be)) {
                (void) Q4G(GetLastError)();
                base_smem = 0;
            } else {
                Q4G_CHECK(be);
            }
        }
        const size_t optin_sz = optin > 0 ? (size_t) optin : 0u;
        const size_t base_sz  = base_smem > 0 ? (size_t) base_smem : 0u;
        smem_lim = (optin_sz > base_sz) ? optin_sz : base_sz;
    }
    return q4g_cuda_cap_attrs_ok(dev_cc, attr.binaryVersion, attr.ptxVersion, min_cc, max_cc_excl,
                                 attr.maxThreadsPerBlock, req_nt, smem_lim, attr.sharedSizeBytes, req_smem);
}

// Uncached probe for a specific CUDA device ordinal `dev`: true when the device meets compute capability `min_cc`,
// the kernel entry carries code/PTX built for at least `min_cc` (so a JIT from older PTX does not enter an empty
// stub), maxThreadsPerBlock meets `req_nt`, and dynamic+static shared memory fits device limits.
template <class Kernel>
inline bool q4g_cuda_kernel_capable_dev(int dev, Kernel * kernel, int min_cc, size_t req_smem = 0, int req_nt = 0) {
    return q4g_cuda_kernel_capable_range_dev(dev, kernel, min_cc, 0, req_smem, req_nt);
}

template <class Kernel>
inline bool q4g_cuda_kernel_capable(Kernel * kernel, int min_cc, size_t req_smem = 0, int req_nt = 0) {
    int dev = 0;
    Q4G_CHECK(Q4G(GetDevice)(&dev));
    return q4g_cuda_kernel_capable_dev(dev, kernel, min_cc, req_smem, req_nt);
}

// Per-device mutex-synchronized capability cache keyed by (dev, ctx_gen, fn_ptr, req_smem, req_nt) (B06).
// Zero ctx_gen is never accepted as a wildcard: callers omitting a live generation probe fresh.
struct q4g_cuda_cap_cache {
    struct slot_t {
        uint64_t     ctx_gen  = 0;
        const void * fn       = nullptr;
        size_t       req_smem = 0;
        int          req_nt   = 0;
        int8_t       state    = 0;  // 0 = unknown, 1 = no, 2 = yes
    };
    std::mutex mu;
    slot_t     slots[64] = {};

    template <class Kernel>
    bool query(Kernel * kernel, int min_cc, size_t req_smem = 0, uint64_t ctx_gen = 0, int req_nt = 0) {
        int dev = 0;
        Q4G_CHECK(Q4G(GetDevice)(&dev));
        const void * const fn_ptr = reinterpret_cast<const void *>(kernel);
        if (ctx_gen != 0u && dev >= 0 && dev < 64) {
            std::lock_guard<std::mutex> lk(mu);
            const slot_t & s = slots[dev];
            if (s.state != 0 &&
                q4g_cuda_cap_cache_key_matches(s.ctx_gen, s.fn, s.req_smem, s.req_nt, ctx_gen, fn_ptr, req_smem,
                                               req_nt)) {
                return s.state == 2;
            }
        }
        const bool ok = q4g_cuda_kernel_capable_dev(dev, kernel, min_cc, req_smem, req_nt);
        if (ctx_gen != 0u && dev >= 0 && dev < 64) {
            std::lock_guard<std::mutex> lk(mu);
            slots[dev].ctx_gen  = ctx_gen;
            slots[dev].fn       = fn_ptr;
            slots[dev].req_smem = req_smem;
            slots[dev].req_nt   = req_nt;
            slots[dev].state    = ok ? 2 : 1;
        }
        return ok;
    }
};
#    endif

// At context creation, once for every kernel the backend launches (rule R4 of the design): the device must run a
// work-group of nt threads of this kernel with the registers and group-local memory it was compiled with. Without
// this check such a kernel would fail at its first launch ("too many resources requested for launch").
//   q4g_check_kernel(&q4g_rmsnorm<256>, 256, "q4g_rmsnorm<256>");
template <class Kernel>
inline void q4g_check_kernel(Kernel * kernel, int nt, const char * name) {
    Q4G(FuncAttributes) a{};
    Q4G_CHECK(Q4G(FuncGetAttributes)(&a, (const void *) kernel));
    if (a.maxThreadsPerBlock < nt) {
        throw std::runtime_error(std::string("q4g_check_kernel: ") + name + " runs at most " +
                                 std::to_string(a.maxThreadsPerBlock) + " threads per work-group on this device, not " +
                                 std::to_string(nt));
    }
}

// The sub-group width the device runs and the one the kernels were compiled with, read on the device. A mismatch (an
// RDNA build with -mwavefrontsize64, or a fat binary without this architecture) must stop the backend. Defined in the
// one .cu file that launches it (q4g_ctx.cu defines Q4_GPU_PROBE_IMPL before including this header).
// out[0] = Q4_WARP, out[1] = the device's warpSize, out[2] = compiled ISA feature mask (q4g_probe_isa_*).
// Launched with one work-group of 64 threads.
#    if defined(Q4_GPU_PROBE_IMPL)
__global__ void Q4_LAUNCH_BOUNDS(64) q4g_probe_kernel(int * out) {
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        out[0] = Q4_WARP;
        out[1] = (int) warpSize;
        int isa = 0;
#        if defined(Q4_GPU_CUDA) && defined(__CUDA_ARCH__)
#            if __CUDA_ARCH__ >= 800
        isa |= q4g_probe_isa_hmma16816;
#            elif __CUDA_ARCH__ >= 750
        isa |= q4g_probe_isa_hmma1688;
#            elif __CUDA_ARCH__ >= 700
        isa |= q4g_probe_isa_hmma884;
#            endif
#        endif
        out[2] = isa;
    }
}
#    endif

#endif  // !Q4_GPU_SYCL
