#pragma once
// CUDA's device intrinsics and vector types for the Intel build (included from this folder's cuda_runtime.h only).
// Plain C++ throughout: the same value on the device and on the host.

struct alignas(8) float2 {
    float x, y;
};
struct float3 {
    float x, y, z;
};
struct alignas(16) float4 {
    float x, y, z, w;
};
struct alignas(8) uint2 {
    unsigned x, y;
};
struct alignas(16) uint4 {
    unsigned x, y, z, w;
};
struct alignas(8) int2 {
    int x, y;
};
struct alignas(16) int4 {
    int x, y, z, w;
};
inline float2 make_float2(float x, float y) { return float2{x, y}; }
inline float3 make_float3(float x, float y, float z) { return float3{x, y, z}; }
inline float4 make_float4(float x, float y, float z, float w) { return float4{x, y, z, w}; }
inline uint2 make_uint2(unsigned x, unsigned y) { return uint2{x, y}; }
inline uint4 make_uint4(unsigned x, unsigned y, unsigned z, unsigned w) { return uint4{x, y, z, w}; }
inline int2 make_int2(int x, int y) { return int2{x, y}; }
inline int4 make_int4(int x, int y, int z, int w) { return int4{x, y, z, w}; }

namespace maya::sycl_compat {

// CUDA's __byte_perm (default mode): result byte i is byte s.nibble[i] & 7 of the pair {y:x}, x the low word.
__forceinline__ uint32_t byte_perm(uint32_t x, uint32_t y, uint32_t s) {
    const uint64_t v = ((uint64_t) y << 32) | x;
    return (uint32_t) ((v >> ((s & 7u) * 8)) & 0xffu) | ((uint32_t) ((v >> (((s >> 4) & 7u) * 8)) & 0xffu) << 8) |
           ((uint32_t) ((v >> (((s >> 8) & 7u) * 8)) & 0xffu) << 16) |
           ((uint32_t) ((v >> (((s >> 12) & 7u) * 8)) & 0xffu) << 24);
}
__forceinline__ int signed_byte(uint32_t word, int lane) { return (int) (int8_t) (word >> (lane * 8)); }
// CUDA's signed __dp4a: four signed byte products accumulated modulo 2^32.
__forceinline__ int dp4a(int a, int b, int c) {
    uint32_t sum = (uint32_t) c;
    for (int l = 0; l < 4; ++l) sum += (uint32_t) (signed_byte((uint32_t) a, l) * signed_byte((uint32_t) b, l));
    return (int) sum;
}
// CUDA's packed byte operations, all four lanes at once (as include/maya/hip_compat/intrinsics.hpp has them)
constexpr uint32_t kHigh = 0x80808080u;
__forceinline__ int vsub4(int a, int b) {
    const uint32_t ua = (uint32_t) a, ub = (uint32_t) b;
    return (int) (((ua | kHigh) - (ub & ~kHigh)) ^ ((ua ^ ~ub) & kHigh));
}
__forceinline__ int vsubss4(int a, int b) {
    const uint32_t ua = (uint32_t) a, ub = (uint32_t) b, d = (uint32_t) vsub4(a, b);
    const uint32_t overflow = (ua ^ ub) & (ua ^ d) & kHigh;
    const uint32_t mask = (overflow >> 7) * 0xffu;
    const uint32_t bound = 0x7f7f7f7fu + ((ua & kHigh) >> 7);
    return (int) ((d & ~mask) | (bound & mask));
}
__forceinline__ int vcmpne4(int a, int b) {
    const uint32_t t = (uint32_t) a ^ (uint32_t) b;
    const uint32_t nonzero = (((t & ~kHigh) + ~kHigh) | t) & kHigh;
    return (int) ((nonzero >> 7) * 0xffu);
}
// a warp's votes: bit l is lane l's predicate
__forceinline__ unsigned ballot(int predicate) {
    const auto sg = item().get_sub_group();
    return sycl::reduce_over_group(sg, predicate ? 1u << (unsigned) sg.get_local_linear_id() : 0u,
                                   sycl::bit_or<unsigned>());
}
template <class T, class V>
__forceinline__ T atomic_add(T* p, V v) {
    return sycl::atomic_ref<T, sycl::memory_order::relaxed, sycl::memory_scope::device>(*p).fetch_add((T) v);
}
__forceinline__ unsigned funnelshift_r(unsigned lo, unsigned hi, unsigned shift) {
    return (unsigned) (((((uint64_t) hi) << 32) | lo) >> (shift & 31u));
}

}  // namespace maya::sycl_compat

#define __dp4a(a, b, c) (::maya::sycl_compat::dp4a((a), (b), (c)))
#define __byte_perm(x, y, s) (::maya::sycl_compat::byte_perm((x), (y), (s)))
#define __vsub4(a, b) (::maya::sycl_compat::vsub4((a), (b)))
#define __vsubss4(a, b) (::maya::sycl_compat::vsubss4((a), (b)))
#define __vcmpne4(a, b) (::maya::sycl_compat::vcmpne4((a), (b)))
#define __ballot_sync(mask, predicate) (::maya::sycl_compat::ballot((predicate)))
#define __syncwarp(...) ::sycl::group_barrier(::maya::sycl_compat::item().get_sub_group())
#define __popc(x) __builtin_popcount((unsigned) (x))
#define __ffs(x) __builtin_ffs((int) (x))
#define __funnelshift_r(lo, hi, s) (::maya::sycl_compat::funnelshift_r((lo), (hi), (s)))
// (the build has contraction off: a product and a sum stay two rounded steps, a fused one is asked for by name)
#define __fmaf_rn(a, b, c) __builtin_fmaf((a), (b), (c))
#define __fmul_rn(a, b) ((float) (a) * (float) (b))
#define __fadd_rn(a, b) ((float) (a) + (float) (b))
#define __expf(x) expf(x)
#define __uint_as_float(u) __builtin_bit_cast(float, (unsigned) (u))
#define __int_as_float(i) __builtin_bit_cast(float, (int) (i))
#define __float_as_uint(f) __builtin_bit_cast(unsigned, (float) (f))
#define __float_as_int(f) __builtin_bit_cast(int, (float) (f))
#define __ldcv(p) (*(const volatile std::remove_reference_t<decltype(*(p))>*) (p))
#define __trap() ((void) 0)   // (the compiled-out paths of other cards)
#define __launch_bounds__(...)
#define __noinline__ __attribute__((noinline))
// (a nap in a wait on memory another agent writes: on Xe a volatile load sees the host's later write to pinned memory,
//  or another block's, only past an acquire fence at system scope - so the nap is that fence, no sleep)
#define __nanosleep(ns) ::sycl::atomic_fence(::sycl::memory_order::acquire, ::sycl::memory_scope::system)
#define __threadfence() ::sycl::atomic_fence(::sycl::memory_order::seq_cst, ::sycl::memory_scope::device)
#define __threadfence_system() ::sycl::atomic_fence(::sycl::memory_order::seq_cst, ::sycl::memory_scope::system)
#define __cvta_generic_to_shared(p) ((size_t) (uintptr_t) (p))
#define atomicAdd(p, v) (::maya::sycl_compat::atomic_add((p), (v)))
inline float rsqrtf(float x) { return 1.0f / sqrtf(x); }
inline void sincosf(float x, float* s, float* c) { *s = sinf(x), *c = cosf(x); }
// CUDA's global min / max (mixed int and unsigned: unsigned, as CUDA's)
inline int min(int a, int b) { return a < b ? a : b; }
inline int max(int a, int b) { return a > b ? a : b; }
inline unsigned min(unsigned a, unsigned b) { return a < b ? a : b; }
inline unsigned max(unsigned a, unsigned b) { return a > b ? a : b; }
inline unsigned min(int a, unsigned b) { return min((unsigned) a, b); }
inline unsigned min(unsigned a, int b) { return min(a, (unsigned) b); }
inline unsigned max(int a, unsigned b) { return max((unsigned) a, b); }
inline unsigned max(unsigned a, int b) { return max(a, (unsigned) b); }
inline long long min(long long a, long long b) { return a < b ? a : b; }
inline long long max(long long a, long long b) { return a > b ? a : b; }
inline unsigned long long min(unsigned long long a, unsigned long long b) { return a < b ? a : b; }
inline unsigned long long max(unsigned long long a, unsigned long long b) { return a > b ? a : b; }
inline float min(float a, float b) { return fminf(a, b); }
inline float max(float a, float b) { return fmaxf(a, b); }
