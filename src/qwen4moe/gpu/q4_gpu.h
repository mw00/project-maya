// Project Maya - qwen4moe
//
// q4_gpu.h - the portability layer of the qwen4moe GPU kernels. A kernel body is written once, against this header
// only, and compiles four ways:
//   - CUDA: nvcc 12.0 or newer; sm_70 and newer (sm_60/61 experimental, compile-checked only);
//   - HIP: clang (hipcc), gfx906 and newer, HIP 5.7 to 7.x, Linux and Windows;
//   - SYCL: icpx / icx with -fsycl, Intel GPUs, sub-group 16 or 32 (the SYCL half is src/qwen4moe/sycl/q4_sycl.h);
//   - the CPU emulation (-DQ4_GPU_EMU, q4_gpu_emu.h): plain C++, for the parity tests on machines without a GPU.
// The rules and the reasons are in docs/qwen4moe/GPU_DESIGN.md, section 5 (portability). In short, a kernel body:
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
//     src/qwen4moe/q4_exact.h (the same bits on every device and on the host), never __expf, native_* or rsqrt;
//     a*b + c is two roundings (the builds turn contraction off) and an fma is written as q4_fma / q4x_fma.
// Q4_WARP, the sub-group width, is a compile-time constant of the device code: 32 (NVIDIA, RDNA), 64 (gfx9), 16 or 32
// (Intel), 16, 32 or 64 (emulation). Host code never uses it: launch shapes and group-local memory sizes never depend
// on it (Q4_RED_FLOATS(NT) sizes the scratch of the block reductions for every width), and the host reads the width
// from the device (q4g_device_info::warp). In a HIP host pass Q4_WARP is a placeholder, 16, the narrowest width, so a
// size computed from it by mistake is too large rather than too small; tools/qwen4/gpu_compile_check.sh rejects
// Q4_WARP in launch code (q4g_*.cu, q4s_*.cpp, q4a_*.h).

#pragma once

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <functional>
#include <stdexcept>
#include <vector>
#include <string>

// ----------------------------------------------------------------------------------------------------------------
// backend

#if defined(Q4_GPU_EMU)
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
    (defined(Q4_GPU_SYCL) && defined(__SYCL_DEVICE_ONLY__)) || defined(Q4_GPU_EMU)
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
#endif

static_assert(Q4_WARP == 16 || Q4_WARP == 32 || Q4_WARP == 64, "q4_gpu.h: the sub-group width must be 16, 32 or 64");

// ----------------------------------------------------------------------------------------------------------------
// function attributes, launches, group-local memory

// device helper functions; in the emulation and in SYCL they are ordinary inline C++ functions
#if defined(Q4_GPU_EMU) || defined(Q4_GPU_SYCL)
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
// A launch with more than NT threads fails; the launchers launch exactly NT.
#if !defined(Q4_GPU_SYCL)
#    define Q4_LAUNCH_BOUNDS(...) __launch_bounds__(__VA_ARGS__)
#endif

#if !defined(Q4_GPU_SYCL)
// Q4_LAUNCH(kernel, grid, block, lds_bytes, stream, args...), in launch code only (never in a kernel body). A template
// kernel with several template arguments is launched through a function pointer: `auto * k = &my_kernel<128, 4>;`.
// SYCL launches through q4_sycl.h (q4s_range, q4s_lds_ptr).
// While a run of decode-graph segments is open on the stream (q4g_seg_rec), the launch is recorded, not issued.
#    define Q4_LAUNCH(kernel, grid, block, smem, stream, ...) \
        q4g_launch((kernel), dim3(grid), dim3(block), (size_t) (smem), (stream), __VA_ARGS__)

// The group-local memory of a kernel, 16-byte aligned, in an entry point only: Q4_DYNAMIC_SMEM(unsigned char, lds);
// then pass lds to the body. Its size is the lds_bytes of the launch (at most Q4_LDS_MAX).
#    if defined(Q4_GPU_EMU)
#        define Q4_DYNAMIC_SMEM(type, name) HIP_DYNAMIC_SHARED(type, name)
#    elif defined(Q4_GPU_HIP)
#        define Q4_DYNAMIC_SMEM(type, name)                                            \
            extern __shared__ __attribute__((aligned(16))) unsigned char q4_dsmem_[]; \
            type * name = reinterpret_cast<type *>(q4_dsmem_)
#    else
#        define Q4_DYNAMIC_SMEM(type, name)                           \
            extern __shared__ __align__(16) unsigned char q4_dsmem_[]; \
            type * name = reinterpret_cast<type *>(q4_dsmem_)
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

#if !defined(Q4_GPU_SYCL)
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
#else
    (void) it;
    __syncthreads();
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
#elif defined(Q4_GPU_EMU)
    (void) it;
    return __shfl_xor(v, mask, Q4_WARP);
#else
    (void) it;
    (void) mask;
    return v;
#endif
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
#elif defined(Q4_GPU_EMU)
    (void) it;
    return __shfl(v, src, Q4_WARP);
#else
    (void) it;
    (void) src;
    return v;
#endif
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

// The canonical sum (docs/qwen4moe/GPU_DESIGN.md 5.3): a butterfly over aligned groups of 16 lanes (xor 8, 4, 2, 1).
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
    const uint32_t u = 0xff800000u;
    float          f;
    memcpy(&f, &u, sizeof f);
    return f;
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
// 16-group gets the result, the same bits as q4c_dot16 (src/qwen4moe/q4_canon.h). a and b in global or group-local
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

// math through these names (SYCL device code takes sycl:: math; CUDA, HIP and the emulation the C names)
#if defined(Q4_GPU_SYCL)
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

// ----------------------------------------------------------------------------------------------------------------
// fast-path vector loads, bit-packing and NVIDIA Ampere+ (sm_80+) MMA / async-copy / system-scope helpers.
// Canonical paths never rely on these; every helper compiles on CUDA sm_70..120, HIP, SYCL and the CPU emulation.

struct q4_u4 {
    uint32_t x, y, z, w;
};

struct q4_f4 {
    float x, y, z, w;
};

struct q4_i4 {
    int32_t x, y, z, w;
};

Q4_DEV q4_u4 q4_ld_u4(const void * p) {
#if defined(Q4_GPU_CUDA) && defined(__CUDA_ARCH__)
    const uint4 v = *reinterpret_cast<const uint4 *>(p);
    return q4_u4{ v.x, v.y, v.z, v.w };
#elif defined(Q4_GPU_HIP) && defined(__HIP_DEVICE_COMPILE__)
    const uint4 v = *reinterpret_cast<const uint4 *>(p);
    return q4_u4{ v.x, v.y, v.z, v.w };
#else
    q4_u4 v;
    memcpy(&v, p, sizeof(v));
    return v;
#endif
}

Q4_DEV q4_u4 q4_ldg_stream_u4(const void * p) {
#if defined(Q4_GPU_CUDA) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    q4_u4 r;
    asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w)
                 : "l"(p));
    return r;
#elif defined(Q4_GPU_CUDA) && defined(__CUDA_ARCH__)
    const uint4 v = __ldg(reinterpret_cast<const uint4 *>(p));
    return q4_u4{ v.x, v.y, v.z, v.w };
#else
    return q4_ld_u4(p);
#endif
}

Q4_DEV q4_u4 q4_ldg_u4(const void * p) {
#if defined(Q4_GPU_CUDA) && defined(__CUDA_ARCH__)
    const uint4 v = __ldg(reinterpret_cast<const uint4 *>(p));
    return q4_u4{ v.x, v.y, v.z, v.w };
#else
    return q4_ld_u4(p);
#endif
}

struct q4_u2 { uint32_t x, y; };

Q4_DEV q4_u2 q4_ld_u2(const void * p) {
#if defined(Q4_GPU_CUDA) && defined(__CUDA_ARCH__)
    const uint2 v = *reinterpret_cast<const uint2 *>(p);
    return q4_u2{ v.x, v.y };
#elif defined(Q4_GPU_HIP) && defined(__HIP_DEVICE_COMPILE__)
    const uint2 v = *reinterpret_cast<const uint2 *>(p);
    return q4_u2{ v.x, v.y };
#else
    q4_u2 v;
    memcpy(&v, p, sizeof(v));
    return v;
#endif
}

Q4_DEV q4_u2 q4_ldg_u2(const void * p) {
#if defined(Q4_GPU_CUDA) && defined(__CUDA_ARCH__)
    const uint2 v = __ldg(reinterpret_cast<const uint2 *>(p));
    return q4_u2{ v.x, v.y };
#else
    q4_u2 v;
    memcpy(&v, p, sizeof(v));
    return v;
#endif
}

Q4_DEV float q4_ldg_f32(const float * p) {
#if defined(Q4_GPU_CUDA) && defined(__CUDA_ARCH__)
    return __ldg(p);
#else
    return *p;
#endif
}

Q4_DEV void q4_st_u4(void * p, q4_u4 v) {
#if defined(Q4_GPU_CUDA) && defined(__CUDA_ARCH__)
    *reinterpret_cast<uint4 *>(p) = make_uint4(v.x, v.y, v.z, v.w);
#elif defined(Q4_GPU_HIP) && defined(__HIP_DEVICE_COMPILE__)
    *reinterpret_cast<uint4 *>(p) = make_uint4(v.x, v.y, v.z, v.w);
#else
    memcpy(p, &v, sizeof(v));
#endif
}

Q4_DEV q4_f4 q4_ld_f4(const void * p) {
#if defined(Q4_GPU_CUDA) && defined(__CUDA_ARCH__)
    const float4 v = *reinterpret_cast<const float4 *>(p);
    return q4_f4{ v.x, v.y, v.z, v.w };
#elif defined(Q4_GPU_HIP) && defined(__HIP_DEVICE_COMPILE__)
    const float4 v = *reinterpret_cast<const float4 *>(p);
    return q4_f4{ v.x, v.y, v.z, v.w };
#else
    q4_f4 v;
    memcpy(&v, p, sizeof(v));
    return v;
#endif
}

Q4_DEV void q4_st_f4(void * p, q4_f4 v) {
#if defined(Q4_GPU_CUDA) && defined(__CUDA_ARCH__)
    *reinterpret_cast<float4 *>(p) = make_float4(v.x, v.y, v.z, v.w);
#elif defined(Q4_GPU_HIP) && defined(__HIP_DEVICE_COMPILE__)
    *reinterpret_cast<float4 *>(p) = make_float4(v.x, v.y, v.z, v.w);
#else
    memcpy(p, &v, sizeof(v));
#endif
}

Q4_DEV q4_i4 q4_ld_i4(const void * p) {
#if defined(Q4_GPU_CUDA) && defined(__CUDA_ARCH__)
    const int4 v = *reinterpret_cast<const int4 *>(p);
    return q4_i4{ v.x, v.y, v.z, v.w };
#elif defined(Q4_GPU_HIP) && defined(__HIP_DEVICE_COMPILE__)
    const int4 v = *reinterpret_cast<const int4 *>(p);
    return q4_i4{ v.x, v.y, v.z, v.w };
#else
    q4_i4 v;
    memcpy(&v, p, sizeof(v));
    return v;
#endif
}

Q4_DEV void q4_st_i4(void * p, q4_i4 v) {
#if defined(Q4_GPU_CUDA) && defined(__CUDA_ARCH__)
    *reinterpret_cast<int4 *>(p) = make_int4(v.x, v.y, v.z, v.w);
#elif defined(Q4_GPU_HIP) && defined(__HIP_DEVICE_COMPILE__)
    *reinterpret_cast<int4 *>(p) = make_int4(v.x, v.y, v.z, v.w);
#else
    memcpy(p, &v, sizeof(v));
#endif
}

Q4_DEV uint32_t q4_funnelshift_l(uint32_t lo, uint32_t hi, int s) {
#if defined(Q4_GPU_CUDA) && defined(__CUDA_ARCH__)
    return __funnelshift_l(lo, hi, (unsigned) s);
#else
    const int k = s & 31;
    return k == 0 ? hi : ((hi << k) | (lo >> (32 - k)));
#endif
}

Q4_DEV uint32_t q4_byte_perm(uint32_t a, uint32_t b, uint32_t sel) {
#if defined(Q4_GPU_CUDA) && defined(__CUDA_ARCH__)
    return __byte_perm(a, b, sel);
#else
    const uint64_t ab = (uint64_t) a | ((uint64_t) b << 32);
    uint32_t       r  = 0;
    for (int i = 0; i < 4; ++i) {
        const uint32_t idx = (sel >> (4 * i)) & 7u;
        r |= (uint32_t) ((ab >> (8 * idx)) & 0xffu) << (8 * i);
    }
    return r;
#endif
}

// Fast FP32 -> F16 / BF16 without NaN canonicalisation overhead (for fast paths only)
Q4_DEV uint16_t q4_f32_to_f16_fast(float f) {
#if defined(Q4_GPU_CUDA) && defined(__CUDA_ARCH__)
    return __half_as_ushort(__float2half_rn(f));
#else
    return q4_f32_to_f16(f);
#endif
}

Q4_DEV uint32_t q4_pack_f16x2_fast(float a, float b) {
#if defined(Q4_GPU_CUDA) && defined(__CUDA_ARCH__)
    const uint16_t lo = __half_as_ushort(__float2half_rn(a));
    const uint16_t hi = __half_as_ushort(__float2half_rn(b));
    return (uint32_t) lo | ((uint32_t) hi << 16);
#else
    return (uint32_t) q4_f32_to_f16(a) | ((uint32_t) q4_f32_to_f16(b) << 16);
#endif
}

Q4_DEV uint32_t q4_pack_bf16x2_fast(float a, float b) {
#if defined(Q4_GPU_CUDA) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    uint32_t r;
    asm("cvt.rn.bf16x2.f32 %0, %2, %1;" : "=r"(r) : "f"(a), "f"(b));
    return r;
#else
    return (uint32_t) q4_f32_to_bf16(a) | ((uint32_t) q4_f32_to_bf16(b) << 16);
#endif
}

Q4_DEV float q4_f16_lo(uint32_t w) {
    return q4_f16_to_f32((uint16_t) (w & 0xffffu));
}

Q4_DEV float q4_f16_hi(uint32_t w) {
    return q4_f16_to_f32((uint16_t) (w >> 16));
}

Q4_DEV float q4_bf16_lo(uint32_t w) {
    return q4_as_f32(w << 16);
}

Q4_DEV float q4_bf16_hi(uint32_t w) {
    return q4_as_f32(w & 0xffff0000u);
}

Q4_DEV float q4_expf_fast(float x) {
#if defined(Q4_GPU_CUDA) && defined(__CUDA_ARCH__)
    return __expf(x);
#else
    return q4_expf(x);
#endif
}

Q4_DEV float q4_rsqrtf_fast(float x) {
#if defined(Q4_GPU_CUDA) && defined(__CUDA_ARCH__)
    return rsqrtf(x);
#else
    return 1.0f / q4_sqrtf(x);
#endif
}

Q4_DEV float q4_sigmoid_fast(float x) {
    return 1.0f / (1.0f + q4_expf_fast(-x));
}

// Hardware float -> int8 round-to-nearest-even via 12582912.0f magic bias (|x| <= 127)
Q4_DEV uint32_t q4_f2i8_bias(float v) {
#if defined(Q4_GPU_CUDA) && defined(__CUDA_ARCH__)
    return __float_as_uint(__fadd_rn(v, 12582912.0f));
#else
    return q4_as_u32(v + 12582912.0f);
#endif
}

#if defined(Q4_GPU_CUDA) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
#    define Q4_CUDA_MMA_SM80 1

Q4_DEV void q4_mma_f16_m16n8k16(float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

Q4_DEV void q4_mma_f16_m16n8k16(float (&d)[4], const uint32_t (&a)[4], const uint32_t (&b)[2]) {
    q4_mma_f16_m16n8k16(d, a, b[0], b[1]);
}

Q4_DEV void q4_mma_bf16_m16n8k16(float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

Q4_DEV void q4_mma_bf16_m16n8k16(float (&d)[4], const uint32_t (&a)[4], const uint32_t (&b)[2]) {
    q4_mma_bf16_m16n8k16(d, a, b[0], b[1]);
}

Q4_DEV void q4_ldmatrix4(uint32_t (&r)[4], const void * p) {
    const uint32_t s = (uint32_t) __cvta_generic_to_shared(p);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(s));
}

Q4_DEV void q4_ldmatrix4_trans(uint32_t (&r)[4], const void * p) {
    const uint32_t s = (uint32_t) __cvta_generic_to_shared(p);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(s));
}

Q4_DEV void q4_mma_u8s8_m16n8k32(int (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.u8.s8.s32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

Q4_DEV void q4_mma_s8_m16n8k32(int (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

Q4_DEV void q4_cp_async16(void * sdst, const void * gsrc, int bytes) {
    const uint32_t s = (uint32_t) __cvta_generic_to_shared(sdst);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(s), "l"(gsrc), "r"(bytes) : "memory");
}

Q4_DEV void q4_cp_async_commit() {
    asm volatile("cp.async.commit_group;" ::: "memory");
}

Q4_DEV void q4_cp_async_wait0() {
    asm volatile("cp.async.wait_group 0;" ::: "memory");
}

Q4_DEV void q4_cp_async_wait1() {
    asm volatile("cp.async.wait_group 1;" ::: "memory");
}

Q4_DEV void q4_red_add_i32(int * p, int v) {
    asm volatile("red.global.add.s32 [%0], %1;" ::"l"(p), "r"(v) : "memory");
}

Q4_DEV q4_i4 q4_ld_cg_i4(const int * p) {
    q4_i4 r;
    asm volatile("ld.global.cg.v4.s32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w)
                 : "l"(p)
                 : "memory");
    return r;
}

Q4_DEV void q4_st_cg_i4(int * p, q4_i4 v) {
    asm volatile("st.global.cg.v4.s32 [%0], {%1,%2,%3,%4};" ::"l"(p), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w)
                 : "memory");
}

Q4_DEV unsigned q4_arrive_acq_rel_u32(unsigned * p, unsigned v) {
    unsigned old;
    asm volatile("atom.add.acq_rel.gpu.global.u32 %0, [%1], %2;" : "=r"(old) : "l"(p), "r"(v) : "memory");
    return old;
}

Q4_DEV void q4_st_release_sys_u32(uint32_t * p, uint32_t v) {
    asm volatile("st.release.sys.global.u32 [%0], %1;" ::"l"(p), "r"(v) : "memory");
}

Q4_DEV uint32_t q4_ld_acquire_sys_u32(const uint32_t * p) {
    uint32_t v;
    asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
    return v;
}

Q4_DEV uint32_t q4_ld_relaxed_gpu_u32(const uint32_t * p) {
    uint32_t v;
    asm volatile("ld.relaxed.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
    return v;
}

Q4_DEV void q4_st_release_gpu_u32(uint32_t * p, uint32_t v) {
    asm volatile("st.release.gpu.global.u32 [%0], %1;" ::"l"(p), "r"(v) : "memory");
}

Q4_DEV q4_u4 q4_ld_relaxed_sys_u4(const void * p) {
    q4_u4 v;
    asm volatile("ld.relaxed.sys.global.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(p)
                 : "memory");
    return v;
}

Q4_DEV uint32_t q4_ld_relaxed_sys_u32(const uint32_t * p) {
    uint32_t v;
    asm volatile("ld.relaxed.sys.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
    return v;
}

Q4_DEV uint32_t q4_ld_relaxed_sys_u8(const uint8_t * p) {
    uint32_t v;
    asm volatile("ld.relaxed.sys.global.u8 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
    return v;
}

Q4_DEV void q4_st_relaxed_sys_u32(uint32_t * p, uint32_t v) {
    asm volatile("st.relaxed.sys.global.u32 [%0], %1;" ::"l"(p), "r"(v) : "memory");
}

Q4_DEV void q4_fence_acq_rel_sys() {
    asm volatile("fence.acq_rel.sys;" ::: "memory");
}

Q4_DEV uint32_t q4_atom_cas_gpu_u32(uint32_t * p, uint32_t cmp, uint32_t v) {
    uint32_t old;
    asm volatile("atom.relaxed.gpu.global.cas.b32 %0, [%1], %2, %3;" : "=r"(old) : "l"(p), "r"(cmp), "r"(v) : "memory");
    return old;
}

Q4_DEV uint64_t q4_globaltimer_ns() {
    uint64_t t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    return t;
}
#endif

// whole-warp (32-lane on NVIDIA/RDNA, 64 on gfx9, 16/32 on SYCL) float sum for fast paths
Q4_DEV float q4_warp_sum_fast(const q4_item & it, float v) {
    Q4_UNROLL
    for (int o = Q4_WARP / 2; o > 0; o >>= 1) {
        v = v + q4_shfl_xor(it, v, o);
    }
    return v;
}

// integer atomics (counters, work queues); never on floats that reach a result
Q4_DEV int q4_atomic_add(int * p, int v) {
#if defined(Q4_GPU_SYCL)
    return sycl::atomic_ref<int, sycl::memory_order::relaxed, sycl::memory_scope::device>(*p).fetch_add(v);
#else
    return atomicAdd(p, v);
#endif
}

Q4_DEV unsigned q4_atomic_add(unsigned * p, unsigned v) {
#if defined(Q4_GPU_SYCL)
    return sycl::atomic_ref<unsigned, sycl::memory_order::relaxed, sycl::memory_scope::device>(*p).fetch_add(v);
#else
    return atomicAdd(p, v);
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

// ----------------------------------------------------------------------------------------------------------------
// host side (CUDA, HIP, emulation): the runtime API under one prefix, errors, device facts. The SYCL runtime side is
// in src/qwen4moe/sycl/.

#if !defined(Q4_GPU_SYCL)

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
    return cudaMallocHost(p, n);
#    else
    return hipHostMalloc(p, n, hipHostMallocDefault);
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

// mapped (zero-copy) host memory, and its device address (CUDA: cudaHostAlloc with cudaHostAllocMapped; HIP:
// hipHostMalloc with hipHostMallocMapped)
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

// the nodes a captured graph holds
inline size_t q4g_graph_nodes(q4g_graph_t graph) {
#    if defined(Q4_GPU_EMU)
    return graph->nodes.size();
#    else
    size_t n = 0;
    if (Q4G(GraphGetNodes)(graph, nullptr, &n) != Q4G(Success)) {
        (void) Q4G(GetLastError)();
        return 0;
    }
    return n;
#    endif
}

// An instantiated graph made to run another graph of the same shape (the nodes' parameters updated in place, far
// cheaper than instantiating); false when the shapes differ (then instantiate the new one)
inline bool q4g_graph_update(q4g_graph_exec_t exec, q4g_graph_t graph) {
#    if defined(Q4_GPU_EMU)
    exec->nodes = graph->nodes;
    return true;
#    elif defined(Q4_GPU_CUDA)
    cudaGraphExecUpdateResultInfo info{};
    const bool ok = cudaGraphExecUpdate(exec, graph, &info) == cudaSuccess;
#    else
    hipGraphNode_t           bad = nullptr;
    hipGraphExecUpdateResult r   = hipGraphExecUpdateSuccess;
    const bool               ok  = hipGraphExecUpdate(exec, graph, &bad, &r) == hipSuccess;
#    endif
#    if !defined(Q4_GPU_EMU)
    if (!ok) {
        (void) Q4G(GetLastError)();
    }
    return ok;
#    endif
}

// ---- decode graphs (q4g_ctx.cu seg_begin): while a run of segments is open on a queue, the launches on it, and its
// copies and fills between memory the context allocated, are recorded here instead of issued, with their kernels,
// shapes and argument bytes. At a cut the context replays the segment's graph of an earlier run when the record is
// that run's, byte for byte; else it runs the recorded work (captured into the graph once the same record came twice
// in a row). Issued in the same order with the same arguments either way: the same results.
struct q4g_seg_rec {
    q4g_stream_t                       s = nullptr;
    std::vector<std::function<void()>> run;
    std::vector<unsigned char>         sig;
    template <class T> void put(const T & v) {
        const unsigned char * b = reinterpret_cast<const unsigned char *>(&v);
        sig.insert(sig.end(), b, b + sizeof(T));
    }
};

// this thread's open record (null: none)
inline q4g_seg_rec *& q4g_seg_cur() {
    static thread_local q4g_seg_rec * p = nullptr;
    return p;
}

#    if defined(__CUDACC__) || defined(__HIP__) || defined(Q4_GPU_EMU)
template <class K, class... A>
inline void q4g_launch_now(K k, dim3 g, dim3 b, size_t smem, q4g_stream_t s, A... a) {
#        if defined(Q4_GPU_EMU)
    q4emu::launch(k, g, b, smem, s, a...);
#        else
    k<<<g, b, smem, s>>>(a...);
#        endif
}

template <class K, class... A>
inline void q4g_launch(K k, dim3 g, dim3 b, size_t smem, q4g_stream_t s, A... a) {
    q4g_seg_rec * r = q4g_seg_cur();
    if (r == nullptr || r->s != s) {
        q4g_launch_now(k, g, b, smem, s, a...);
        return;
    }
    r->put(k);
    r->put(g);
    r->put(b);
    r->put(smem);
    (r->put(a), ...);
    r->run.emplace_back([=]() { q4g_launch_now(k, g, b, smem, s, a...); });
}
#    endif

// a fill of device memory on s, recorded as a launch is
inline void q4g_memset_async(void * p, int v, size_t n, q4g_stream_t s) {
    q4g_seg_rec * r = q4g_seg_cur();
    if (r == nullptr || r->s != s) {
        Q4G_CHECK(Q4G(MemsetAsync)(p, v, n, s));
        return;
    }
    r->put('F');
    r->put(p);
    r->put(v);
    r->put(n);
    r->run.emplace_back([=]() { Q4G_CHECK(Q4G(MemsetAsync)(p, v, n, s)); });
}

// What the host needs to know about a device to pick kernels and launch shapes.
struct q4g_device_info {
    int         index          = 0;
    std::string name;
    std::string arch;                    // "sm_86", "gfx1100", "emu64"
    int         warp           = 32;     // from the device: what the kernels were compiled with must agree (q4g_probe)
    int         n_sm           = 0;      // multiprocessors / compute units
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
#    if defined(Q4_GPU_CUDA)
    d.arch = "sm_" + std::to_string(p.major) + std::to_string(p.minor);
#    elif defined(Q4_GPU_HIP)
    d.arch             = p.gcnArchName;
    const size_t colon = d.arch.find(':');  // "gfx90a:sramecc+:xnack-"
    if (colon != std::string::npos) {
        d.arch.resize(colon);
    }
#    else
    d.arch = "emu" + std::to_string(Q4_WARP);
#    endif
    return d;
}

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

// Hint CUDA sm_80+ to prefer maximum shared memory carveout (100 KiB on sm_86/sm_89, 164+ KiB on sm_80/sm_90)
// for high-SMEM Tensor Core kernels so 2-3 CTAs/SM fit instead of being capped at 1 CTA/SM by the default 64 KiB split.
template <class Kernel>
inline void q4g_prefer_max_smem(Kernel * kernel) {
#    if defined(Q4_GPU_CUDA)
    (void) cudaFuncSetAttribute((const void *) kernel, cudaFuncAttributePreferredSharedMemoryCarveout,
                                cudaSharedmemCarveoutMaxShared);
    (void) cudaGetLastError();
#    else
    (void) kernel;
#    endif
}

// The sub-group width the device runs and the one the kernels were compiled with, read on the device. A mismatch (an
// RDNA build with -mwavefrontsize64, or a fat binary without this architecture) must stop the backend. Defined in the
// one .cu file that launches it (q4g_ctx.cu defines Q4_GPU_PROBE_IMPL before including this header).
// out[0] = Q4_WARP, out[1] = the device's warpSize. Launched with one work-group of 64 threads.
#    if defined(Q4_GPU_PROBE_IMPL)
__global__ void Q4_LAUNCH_BOUNDS(64) q4g_probe_kernel(int * out) {
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        out[0] = Q4_WARP;
        out[1] = (int) warpSize;
    }
}
#    endif

#endif  // !Q4_GPU_SYCL
