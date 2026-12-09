#pragma once
// CUDA's <cuda_fp16.h> for the Intel build of the GLM engine.  The compat layer's own cuda_fp16.h (the same
// conversions, to nearest even), with what the GLM engine's kernels use besides: a float becomes an FP16 value and
// back without a call, as in CUDA, and FP16 values add, subtract, multiply and divide in FP16.  The GLM targets
// find this file first (CMakeLists.txt); the Inkling engine's build keeps the compat layer's.
#include <cuda_runtime.h>

struct __half {
    _Float16 v;
    __half() = default;
    constexpr explicit __half(_Float16 x) : v(x) {}
    inline __half(float f);
    inline __half(double f);
    inline __half(int i);
    operator float() const { return (float) v; }
};
struct alignas(4) __half2 {   // (CUDA's is 4-byte aligned: the weight blocks' layouts count on it)
    __half x, y;
};
inline __half __ushort_as_half(unsigned short u) { return __half(__builtin_bit_cast(_Float16, u)); }
inline unsigned short __half_as_ushort(__half h) { return __builtin_bit_cast(unsigned short, h.v); }
inline float __half2float(__half h) { return (float) h.v; }
// Float to FP16, to nearest even.  In a kernel this is integer work on the float's bits, not the compiler's
// conversion: a driver's compiler may take "to FP16 and back" of a value in registers for the value itself (seen:
// Intel's Linux runtime 25.18, IGC 2.11.12 - x - h2f(f2h(x)) came out 0, the low limb of the FP16 limb split lost).
// The bits are the conversion's own for every float (tests/sycl_compat_test.cpp checks all 2^32 on the host).
inline unsigned short maya_sycl_f2h_bits(float f) {
    const unsigned x = __builtin_bit_cast(unsigned, f), sign = (x >> 16) & 0x8000u, m = x & 0x7FFFFFFFu;
    if (m >= 0x47800000u)   // 2^16 and up, infinity, NaN (a NaN: quiet, the top of its payload kept)
        return (unsigned short) (sign | (m > 0x7F800000u ? 0x7E00u | ((m >> 13) & 0x1FFu) : 0x7C00u));
    if (m < 0x38800000u) {   // under 2^-14: FP16's subnormals (steps of 2^-24) and zero
        if (m < 0x33000000u) return (unsigned short) sign;   // (under 2^-25; 2^-25 itself is a tie that goes to 0)
        const unsigned sh = 126u - (m >> 23), frac = (m & 0x7FFFFFu) | 0x800000u;   // value = frac * 2^-(sh + 24)
        const unsigned h = frac >> sh, rem = frac & ((1u << sh) - 1u), half = 1u << (sh - 1u);
        return (unsigned short) (sign | (h + (rem > half || (rem == half && (h & 1u)))));
    }
    const unsigned h = (m - 0x38000000u) >> 13, rem = m & 0x1FFFu;   // (a carry runs into the exponent, up to infinity)
    return (unsigned short) (sign | (h + (rem > 0x1000u || (rem == 0x1000u && (h & 1u)))));
}
#ifdef __SYCL_DEVICE_ONLY__
inline _Float16 maya_sycl_f2h(float f) { return __builtin_bit_cast(_Float16, maya_sycl_f2h_bits(f)); }
#else
inline _Float16 maya_sycl_f2h(float f) { return (_Float16) f; }
#endif
inline __half::__half(float f) : v(maya_sycl_f2h(f)) {}
inline __half::__half(double f) : v(maya_sycl_f2h((float) f)) {}
inline __half::__half(int i) : v(maya_sycl_f2h((float) i)) {}
inline __half operator+(__half a, __half b) { return __half((_Float16) (a.v + b.v)); }
inline __half operator-(__half a, __half b) { return __half((_Float16) (a.v - b.v)); }
inline __half operator*(__half a, __half b) { return __half((_Float16) (a.v * b.v)); }
inline __half operator/(__half a, __half b) { return __half((_Float16) (a.v / b.v)); }
inline __half operator-(__half a) { return __half((_Float16) -a.v); }
inline __half __float2half_rn(float f) { return __half(maya_sycl_f2h(f)); }
inline __half __float2half(float f) { return __half(maya_sycl_f2h(f)); }
inline __half2 __halves2half2(__half a, __half b) { return __half2{a, b}; }
inline __half __low2half(__half2 h) { return h.x; }
inline __half __high2half(__half2 h) { return h.y; }
inline float2 __half22float2(__half2 h) { return make_float2((float) h.x.v, (float) h.y.v); }
inline __half2 __float22half2_rn(float2 f) { return __half2{__half(maya_sycl_f2h(f.x)), __half(maya_sycl_f2h(f.y))}; }
