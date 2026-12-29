/* SPDX-License-Identifier: MIT */
#pragma once
/* Portable CUDA (nvcc sm_80+) + AMD HIP (hipcc RDNA3 gfx11xx) GPU intrinsics & WMMA primitives for maya-glimmer.
   WMMA tiles keep wave32 fragment layout on both backends so loads/stores share identical code. */

#include <cuda_runtime.h>
#if defined(__HIP__) || defined(MAYA_USE_HIP)
#include <hip/hip_fp16.h>
#else
#include <cuda_fp16.h>
#endif

#include <cstdint>
#include <cstring>
#include <type_traits>

/* GCC's and clang's names where they compile; cl.exe and nvcc's MSVC mode (Windows) know none of them. a lambda takes
   no forced inline there */
#if defined(__GNUC__) || defined(__clang__)
#define gl_always_inline __attribute__((always_inline))
#define gl_inline_lambda __attribute__((always_inline))
#define gl_noinline __attribute__((noinline))
#define gl_memcpy __builtin_memcpy
#define gl_fabsf __builtin_fabsf
#else
#define gl_always_inline __forceinline
#define gl_inline_lambda
#define gl_noinline __declspec(noinline)
#define gl_memcpy memcpy
#define gl_fabsf fabsf
#endif

template <class To, class From>
__host__ __device__ __forceinline__ To gl_bit_cast(const From &src)
{
  static_assert(sizeof(To) == sizeof(From), "gl_bit_cast size mismatch");
  To dst;
  memcpy(&dst, &src, sizeof(To));
  return dst;
}

#if defined(__HIP__) || defined(MAYA_USE_HIP)

typedef _Float16 gl_f16;

#define gl_waves_per_eu(...) __attribute__((amdgpu_waves_per_eu(__VA_ARGS__)))
#define gl_launch_256_2 __launch_bounds__(256, 2)
#define gl_cuda_inline
#define gl_sleep(n) __builtin_amdgcn_s_sleep(n)
#define gl_keep(x) asm("" : "+v"(x))
#define gl_keep3(a, b, c) asm("" : "+v"(a), "+v"(b), "+v"(c))
__device__ inline void gl_wave_barrier() { __builtin_amdgcn_wave_barrier(); }
__device__ inline void gl_s_barrier() { __builtin_amdgcn_s_barrier(); }
__device__ inline int gl_readfirstlane(int v) { return __builtin_amdgcn_readfirstlane(v); }
__device__ inline float gl_other_half(float v)
{
  return gl_bit_cast<float>(__builtin_amdgcn_permlanex16(0, gl_bit_cast<int>(v), 0x76543210u, 0xfedcba98u, false, false));
}
__device__ inline uint32_t gl_other_half_u(uint32_t v)
{
  return (uint32_t)__builtin_amdgcn_permlanex16(0, (int)v, 0x76543210u, 0xfedcba98u, false, false);
}
__device__ inline float gl_exp2f(float x) { return __builtin_amdgcn_exp2f(x); }
__device__ inline uint32_t gl_cvt_pkrtz_u32(float a, float b)
{
  return gl_bit_cast<uint32_t>(__builtin_amdgcn_cvt_pkrtz(a, b));
}
__device__ inline void gl_wave_fence()
{
  __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup");
  __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup");
}
__device__ inline uint32_t gl_perm(uint32_t a, uint32_t b, uint32_t sel) { return __builtin_amdgcn_perm(a, b, sel); }
__device__ inline int gl_sudot4(int a, int b, int c) { return __builtin_amdgcn_sudot4(true, a, true, b, c, false); }
__device__ inline uint32_t gl_load_acquire_system(const uint32_t *p)
{
  return __hip_atomic_load(p, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM);
}
__device__ inline uint64_t gl_wall_clock() { return wall_clock64(); }

typedef gl_f16 gl_h2 __attribute__((ext_vector_type(2)));
typedef gl_f16 gl_h8 __attribute__((ext_vector_type(8)));
typedef gl_f16 gl_h16 __attribute__((ext_vector_type(16)));
typedef uint32_t gl_u4 __attribute__((ext_vector_type(4)));
typedef uint32_t gl_u32x8 __attribute__((ext_vector_type(8)));
typedef float gl_f4 __attribute__((ext_vector_type(4)));
typedef float gl_f8 __attribute__((ext_vector_type(8)));
typedef int gl_i2 __attribute__((ext_vector_type(2)));
typedef int gl_i4 __attribute__((ext_vector_type(4)));
typedef int gl_i8 __attribute__((ext_vector_type(8)));

__device__ inline gl_f8 gl_wmma_f16(gl_h16 a, gl_h16 b, gl_f8 c)
{
  return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, c);
}
__device__ inline gl_i8 gl_wmma_iu8(gl_i4 a, gl_i4 b, gl_i8 c)
{
  return __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(false, a, true, b, c, false);
}
constexpr float kGlDotBias = 0x1.8p23f;
__device__ inline gl_i8 gl_dot_start() { return (gl_i8)__float_as_int(kGlDotBias); }
__device__ inline float gl_dot_f32(int v) { return __int_as_float(v) - kGlDotBias; }
__device__ inline gl_i8 gl_wmma_i4(gl_i2 a, gl_i2 b, gl_i8 c)
{
  return __builtin_amdgcn_wmma_i32_16x16x16_iu4_w32(true, a, true, b, c, false);
}

constexpr bool gl_cuda = false;
#define GL_CUDA_UNROLL
typedef gl_h16 gl_fa;
typedef gl_h16 gl_fb;
__device__ inline gl_fa gl_load_a(const gl_f16 *rows, int stride)
{
  return *(const gl_h16 *)(rows + (threadIdx.x % 32 % 16) * stride);
}
__device__ inline gl_fa gl_load_a_lds(const gl_f16 *rows, int stride) { return gl_load_a(rows, stride); }
__device__ inline gl_fb gl_load_b(const gl_f16 *frag) { return *(const gl_h16 *)(frag + threadIdx.x % 32 % 16 * 16); }
__device__ inline gl_f8 gl_mma(gl_fa a, gl_fb b, gl_f8 c) { return gl_wmma_f16(a, b, c); }
__device__ inline int gl_acc_row(int j) { return 2 * j + threadIdx.x % 32 / 16; }
__device__ inline int gl_acc_col(int) { return threadIdx.x % 32 % 16; }
__device__ inline gl_fb gl_load_b_s(const gl_f16 *frag, int stride)
{
  return *(const gl_h16 *)(frag + threadIdx.x % 32 % 16 * stride);
}
__device__ inline gl_fb gl_load_b_s_lds(const gl_f16 *frag, int stride) { return gl_load_b_s(frag, stride); }
constexpr int gl_slots = 8;
__device__ constexpr int gl_slot(int j) { return j; }
__device__ inline int gl_slot_row(int s) { return 2 * s + threadIdx.x % 32 / 16; }
template <int O>
__device__ inline float gl_xor16(float v)
{
  static_assert(O > 0 && O < 16, "within a row of 16");
  return gl_bit_cast<float>(__builtin_amdgcn_update_dpp(0, gl_bit_cast<int>(v), 0x160 + O, 0xf, 0xf, false));
}
template <int O>
__device__ inline float gl_max_xor16(float v)
{
  static_assert(O > 0 && O < 16, "within a row of 16");
  float r;
  asm volatile("v_max_f32_dpp %0, %1, %1 row_xmask:%2 row_mask:0xf bank_mask:0xf bound_ctrl:1" : "=v"(r) : "v"(v), "i"(O));
  return r;
}
__device__ inline float gl_row_max(float v)
{
  v = fmaxf(v, gl_xor16<1>(v)), v = fmaxf(v, gl_xor16<2>(v));
  v = fmaxf(v, gl_xor16<4>(v)), v = fmaxf(v, gl_xor16<8>(v));
  return v;
}
__device__ inline float gl_row_sum(float v)
{
  v += gl_xor16<1>(v), v += gl_xor16<2>(v), v += gl_xor16<4>(v), v += gl_xor16<8>(v);
  return v;
}
__device__ inline uint32_t gl_xor1_u32(uint32_t v)
{
  return (uint32_t)__builtin_amdgcn_update_dpp(0, (int)v, 0x161, 0xf, 0xf, false);
}
__device__ inline float gl_shfl_xor_f(float v, int mask) { return __shfl_xor(v, mask, 32); }
__device__ inline uint32_t gl_shfl_xor_u32(uint32_t v, int mask) { return (uint32_t)__shfl_xor((int)v, mask, 32); }
__device__ inline float gl_shfl_f(float v, int lane) { return __shfl(v, lane, 32); }
__device__ inline int32_t gl_shfl_up_i32(int32_t v, int delta) { return __shfl_up(v, delta, 32); }
template <typename T>
__device__ __forceinline__ T gl_shfl_down(T v, unsigned int delta, int w = 32) { return __shfl_down(v, delta, w); }
template <typename T>
__device__ __forceinline__ T gl_shfl_up(T v, unsigned int delta, int w = 32) { return __shfl_up(v, delta, w); }
template <typename T>
__device__ __forceinline__ T gl_shfl_xor(T v, int mask, int w = 32) { return __shfl_xor(v, mask, w); }
template <typename T>
__device__ __forceinline__ T gl_shfl(T v, int lane, int w = 32) { return __shfl(v, lane, w); }
__device__ __forceinline__ int gl_any(int pred) { return __any(pred); }
__device__ __forceinline__ uint32_t gl_ballot(int pred) { return (uint32_t)__ballot(pred); }
__device__ inline uint32_t gl_f16_splat(uint16_t scale_bits)
{
  return gl_bit_cast<uint32_t>(__half2half2(gl_bit_cast<__half>(scale_bits)));
}
__device__ inline void gl_q8_dequant4_u32(uint32_t q4, uint32_t d2_bits, uint32_t &lo, uint32_t &hi)
{
  const __half2 d2 = gl_bit_cast<__half2>(d2_bits);
  const __half2 bias = __halves2half2(__float2half(-1152.0f), __float2half(-1152.0f));
  const uint32_t ux = q4 ^ 0x80808080u;
  const uint32_t h0 = __builtin_amdgcn_perm(0x64006400u, ux, 0x05010500u);
  const uint32_t h1 = __builtin_amdgcn_perm(0x64006400u, ux, 0x05030502u);
  lo = gl_bit_cast<uint32_t>(__hmul2(__hadd2(gl_bit_cast<__half2>(h0), bias), d2));
  hi = gl_bit_cast<uint32_t>(__hmul2(__hadd2(gl_bit_cast<__half2>(h1), bias), d2));
}
__device__ inline void gl_q4_dequant4_u32(uint32_t nib4, uint32_t d2_bits, uint32_t &lo, uint32_t &hi)
{
  const __half2 d2 = gl_bit_cast<__half2>(d2_bits);
  const __half2 bias = __halves2half2(__float2half(-1032.0f), __float2half(-1032.0f));
  const uint32_t h0 = __builtin_amdgcn_perm(0x64006400u, nib4, 0x05010500u);
  const uint32_t h1 = __builtin_amdgcn_perm(0x64006400u, nib4, 0x05030502u);
  lo = gl_bit_cast<uint32_t>(__hmul2(__hadd2(gl_bit_cast<__half2>(h0), bias), d2));
  hi = gl_bit_cast<uint32_t>(__hmul2(__hadd2(gl_bit_cast<__half2>(h1), bias), d2));
}
__device__ inline void gl_q4_1_dequant4_u32(uint32_t nib4, uint32_t d2_bits, uint32_t m2_bits, uint32_t &lo, uint32_t &hi)
{
  const __half2 d2 = gl_bit_cast<__half2>(d2_bits);
  const __half2 m2 = gl_bit_cast<__half2>(m2_bits);
  const __half2 bias = __halves2half2(__float2half(-1024.0f), __float2half(-1024.0f));
  const uint32_t h0 = __builtin_amdgcn_perm(0x64006400u, nib4, 0x05010500u);
  const uint32_t h1 = __builtin_amdgcn_perm(0x64006400u, nib4, 0x05030502u);
  lo = gl_bit_cast<uint32_t>(__hfma2(__hadd2(gl_bit_cast<__half2>(h0), bias), d2, m2));
  hi = gl_bit_cast<uint32_t>(__hfma2(__hadd2(gl_bit_cast<__half2>(h1), bias), d2, m2));
}

#else // CUDA (nvcc)

typedef __half gl_f16;

/* nvcc-compatible trivially-copyable fixed-size vector types (replaces clang ext_vector_type). */
template <typename T, int N>
struct alignas((sizeof(T) * N <= 16) ? (sizeof(T) * N) : 16) gl_vec
{
  T v[N];
  __host__ __device__ __forceinline__ gl_vec() = default;
  template <typename... Args, typename = typename std::enable_if<sizeof...(Args) == N>::type>
  __host__ __device__ __forceinline__ constexpr gl_vec(Args... args) : v{static_cast<T>(args)...}
  {
  }
  __host__ __device__ __forceinline__ T &operator[](int i) { return v[i]; }
  __host__ __device__ __forceinline__ const T &operator[](int i) const { return v[i]; }
};

template <typename T, int N>
__host__ __device__ __forceinline__ gl_vec<T, N> operator*(const gl_vec<T, N> &a, T s)
{
  gl_vec<T, N> r;
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
#pragma unroll
#endif
  for (int i = 0; i < N; i++)
    r.v[i] = a.v[i] * s;
  return r;
}

template <typename T, int N>
__host__ __device__ __forceinline__ gl_vec<T, N> operator*(const gl_vec<T, N> &a, const gl_vec<T, N> &b)
{
  gl_vec<T, N> r;
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
#pragma unroll
#endif
  for (int i = 0; i < N; i++)
    r.v[i] = a.v[i] * b.v[i];
  return r;
}

template <typename T, int N>
__host__ __device__ __forceinline__ gl_vec<T, N> operator+(const gl_vec<T, N> &a, const gl_vec<T, N> &b)
{
  gl_vec<T, N> r;
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
#pragma unroll
#endif
  for (int i = 0; i < N; i++)
    r.v[i] = a.v[i] + b.v[i];
  return r;
}

template <typename T, int N>
__host__ __device__ __forceinline__ gl_vec<T, N> operator-(const gl_vec<T, N> &a, const gl_vec<T, N> &b)
{
  gl_vec<T, N> r;
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
#pragma unroll
#endif
  for (int i = 0; i < N; i++)
    r.v[i] = a.v[i] - b.v[i];
  return r;
}

template <typename T, int N>
__host__ __device__ __forceinline__ gl_vec<T, N> operator^(const gl_vec<T, N> &a, const gl_vec<T, N> &b)
{
  gl_vec<T, N> r;
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
#pragma unroll
#endif
  for (int i = 0; i < N; i++)
    r.v[i] = a.v[i] ^ b.v[i];
  return r;
}

typedef gl_vec<gl_f16, 2> gl_h2;
typedef gl_vec<gl_f16, 8> gl_h8;
typedef gl_vec<gl_f16, 16> gl_h16;
typedef gl_vec<uint32_t, 4> gl_u4;
typedef gl_vec<uint32_t, 8> gl_u32x8;
typedef gl_vec<float, 4> gl_f4;
typedef gl_vec<float, 8> gl_f8;
typedef gl_vec<int, 2> gl_i2;
typedef gl_vec<int, 4> gl_i4;
typedef gl_vec<int, 8> gl_i8;

#define gl_waves_per_eu(...)
#define gl_launch_256_2 __launch_bounds__(256)
#define gl_cuda_inline gl_inline_lambda
#define gl_sleep(n) __nanosleep(64u * (n))
#define gl_keep(x) ((void)(x))
#define gl_keep3(a, b, c) ((void)(a), (void)(b), (void)(c))
__device__ inline void gl_wave_barrier() { __syncwarp(); }
__device__ inline void gl_s_barrier() { __syncthreads(); }
__device__ inline int gl_readfirstlane(int v) { return v; }
__device__ inline float gl_other_half(float v) { return __shfl_xor_sync(0xFFFFFFFFu, v, 16); }
__device__ inline uint32_t gl_other_half_u(uint32_t v) { return __shfl_xor_sync(0xFFFFFFFFu, v, 16); }
__device__ inline float gl_exp2f(float x) { return exp2f(x); }
__device__ inline uint32_t gl_cvt_pkrtz_u32(float a, float b)
{
  uint16_t ha, hb;
  asm("cvt.rz.f16.f32 %0, %1;" : "=h"(ha) : "f"(a));
  asm("cvt.rz.f16.f32 %0, %1;" : "=h"(hb) : "f"(b));
  return (uint32_t)ha | ((uint32_t)hb << 16);
}
__device__ inline void gl_wave_fence() { __syncwarp(); }

__device__ inline uint32_t gl_perm(uint32_t a, uint32_t b, uint32_t sel)
{
  if ((sel & 0xF8F8F8F8u) == 0u)
  {
    const uint32_t t = (sel | (sel >> 4)) & 0x00FF00FFu;
    return __byte_perm(b, a, t | (t >> 8));
  }
  const uint64_t v = (uint64_t)a << 32 | b;
  uint32_t r = 0;
#pragma unroll
  for (int i = 0; i < 4; i++)
  {
    const uint32_t s = (sel >> (8 * i)) & 0xFFu;
    uint32_t byte;
    if (s < 8)
      byte = (uint32_t)(v >> (8 * s)) & 0xFFu;
    else if (s < 12)
      byte = ((v >> (16 * (s - 8) + 15)) & 1) ? 0xFFu : 0u;
    else
      byte = s == 12 ? 0u : 0xFFu;
    r |= byte << (8 * i);
  }
  return r;
}

__device__ inline int gl_sudot4(int a, int b, int c) { return __dp4a(a, b, c); }
__device__ inline uint32_t gl_load_acquire_system(const uint32_t *p)
{
  uint32_t v;
  asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
  return v;
}
__device__ inline uint64_t gl_wall_clock()
{
  uint64_t t;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
  return t;
}

__device__ inline gl_i8 gl_dot_start() { return gl_i8{0, 0, 0, 0, 0, 0, 0, 0}; }
__device__ inline float gl_dot_f32(int v) { return (float)v; }

__device__ inline gl_i8 gl_wmma_iu8(gl_i4 a, gl_i4 b, gl_i8 c)
{
  const int lane = threadIdx.x & 31, half = lane >> 4;
  gl_i8 d = c;
#pragma unroll
  for (int j = 0; j < 8; j++)
  {
    const int m = 2 * j + half;
    int acc = d[j];
#pragma unroll
    for (int w = 0; w < 4; w++)
      acc = __dp4a(__shfl_sync(0xFFFFFFFFu, a[w], m), b[w], acc);
    d[j] = acc;
  }
  return d;
}

__device__ inline int gl_i4_sext4(uint32_t u) { return (int)(u | ((u & 0x08080808u) * 0x1Eu)); }

__device__ inline gl_i8 gl_wmma_i4(gl_i2 a, gl_i2 b, gl_i8 c)
{
  const int lane = threadIdx.x & 31, half = lane >> 4;
  const int b0l = gl_i4_sext4((uint32_t)b[0] & 0x0F0F0F0Fu);
  const int b0h = gl_i4_sext4(((uint32_t)b[0] >> 4) & 0x0F0F0F0Fu);
  const int b1l = gl_i4_sext4((uint32_t)b[1] & 0x0F0F0F0Fu);
  const int b1h = gl_i4_sext4(((uint32_t)b[1] >> 4) & 0x0F0F0F0Fu);
  gl_i8 d = c;
#pragma unroll
  for (int j = 0; j < 8; j++)
  {
    const int m = 2 * j + half;
    const uint32_t a0 = (uint32_t)__shfl_sync(0xFFFFFFFFu, a[0], m);
    const uint32_t a1 = (uint32_t)__shfl_sync(0xFFFFFFFFu, a[1], m);
    int acc = d[j];
    acc = __dp4a(gl_i4_sext4(a0 & 0x0F0F0F0Fu), b0l, acc);
    acc = __dp4a(gl_i4_sext4((a0 >> 4) & 0x0F0F0F0Fu), b0h, acc);
    acc = __dp4a(gl_i4_sext4(a1 & 0x0F0F0F0Fu), b1l, acc);
    acc = __dp4a(gl_i4_sext4((a1 >> 4) & 0x0F0F0F0Fu), b1h, acc);
    d[j] = acc;
  }
  return d;
}

__device__ __forceinline__ gl_f8 gl_wmma_f16(gl_h16 a, gl_h16 b, gl_f8 c)
{
  const int lane = threadIdx.x & 31, half = lane >> 4;
  uint32_t aw[8], bw[8];
#pragma unroll
  for (int w = 0; w < 8; w++)
  {
    aw[w] = gl_bit_cast<uint32_t>(gl_h2{a[2 * w], a[2 * w + 1]});
    bw[w] = gl_bit_cast<uint32_t>(gl_h2{b[2 * w], b[2 * w + 1]});
  }
  float d0 = c[0], d1 = c[1], d2 = c[2], d3 = c[3], d4 = c[4], d5 = c[5], d6 = c[6], d7 = c[7];
#pragma unroll 1
  for (int j = 0; j < 8; j++)
  {
    const int m = 2 * j + half;
    float acc = j == 0 ? d0 : j == 1 ? d1 : j == 2 ? d2 : j == 3 ? d3 : j == 4 ? d4 : j == 5 ? d5 : j == 6 ? d6 : d7;
#pragma unroll
    for (int w = 0; w < 8; w++)
    {
      const gl_h2 x = gl_bit_cast<gl_h2>(__shfl_sync(0xFFFFFFFFu, aw[w], m));
      const gl_h2 y = gl_bit_cast<gl_h2>(bw[w]);
      acc = __fmaf_rn((float)x[0], (float)y[0], acc);
      acc = __fmaf_rn((float)x[1], (float)y[1], acc);
    }
    if (j == 0) d0 = acc;
    else if (j == 1) d1 = acc;
    else if (j == 2) d2 = acc;
    else if (j == 3) d3 = acc;
    else if (j == 4) d4 = acc;
    else if (j == 5) d5 = acc;
    else if (j == 6) d6 = acc;
    else d7 = acc;
  }
  return gl_f8{d0, d1, d2, d3, d4, d5, d6, d7};
}

constexpr bool gl_cuda = true;
#define GL_CUDA_UNROLL _Pragma("unroll")
struct gl_fa
{
  uint32_t r[4];
};
struct gl_fb
{
  uint32_t r[4];
};
struct gl_fb4
{
  uint32_t r[2];
};

__device__ inline uint32_t gl_pair(const gl_f16 *p) { return *(const uint32_t *)p; }
__device__ inline gl_fa gl_load_a(const gl_f16 *rows, int stride)
{
  const int g = threadIdx.x % 32 / 4, q = threadIdx.x % 4;
  return {{gl_pair(rows + g * stride + 2 * q), gl_pair(rows + (g + 8) * stride + 2 * q),
           gl_pair(rows + g * stride + 2 * q + 8), gl_pair(rows + (g + 8) * stride + 2 * q + 8)}};
}
__device__ inline gl_fa gl_load_a_lds(const gl_f16 *rows, int stride)
{
  const int l = threadIdx.x & 31;
  const uint32_t saddr = (uint32_t)__cvta_generic_to_shared(rows + (l & 15) * stride + ((l >> 4) << 3));
  gl_fa a;
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
               : "=r"(a.r[0]), "=r"(a.r[1]), "=r"(a.r[2]), "=r"(a.r[3])
               : "r"(saddr)
               : "memory");
  return a;
}
__device__ inline gl_fb4 gl_load_b_n8(const gl_f16 *frag)
{
  const int g = threadIdx.x % 32 / 4, q = threadIdx.x % 4;
  return {{gl_pair(frag + g * 16 + 2 * q), gl_pair(frag + g * 16 + 2 * q + 8)}};
}
__device__ inline gl_f4 gl_mma_n8(gl_fa a, gl_fb4 b, gl_f4 c)
{
  float d0 = c[0], d1 = c[1], d2 = c[2], d3 = c[3];
  asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
      : "r"(a.r[0]), "r"(a.r[1]), "r"(a.r[2]), "r"(a.r[3]), "r"(b.r[0]), "r"(b.r[1]));
  return gl_f4{d0, d1, d2, d3};
}
__device__ inline gl_fb gl_load_b(const gl_f16 *frag)
{
  const int g = threadIdx.x % 32 / 4, q = threadIdx.x % 4;
  return {{gl_pair(frag + g * 16 + 2 * q), gl_pair(frag + g * 16 + 2 * q + 8),
           gl_pair(frag + (8 + g) * 16 + 2 * q), gl_pair(frag + (8 + g) * 16 + 2 * q + 8)}};
}
__device__ inline gl_f8 gl_mma(gl_fa a, gl_fb b, gl_f8 c)
{
  float d[8];
#pragma unroll
  for (int e = 0; e < 8; e++)
    d[e] = c[e];
#pragma unroll
  for (int h = 0; h < 2; h++)
    asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(d[4 * h]), "+f"(d[4 * h + 1]), "+f"(d[4 * h + 2]), "+f"(d[4 * h + 3])
        : "r"(a.r[0]), "r"(a.r[1]), "r"(a.r[2]), "r"(a.r[3]), "r"(b.r[2 * h]), "r"(b.r[2 * h + 1]));
  return gl_f8{d[0], d[1], d[2], d[3], d[4], d[5], d[6], d[7]};
}
__device__ inline int gl_acc_row(int j) { return threadIdx.x % 32 / 4 + 8 * (j % 4 / 2); }
__device__ inline int gl_acc_col(int j) { return j / 4 * 8 + 2 * (threadIdx.x % 4) + j % 2; }
__device__ inline gl_fb gl_load_b_s(const gl_f16 *frag, int stride)
{
  const int g = threadIdx.x % 32 / 4, q = threadIdx.x % 4;
  return {{gl_pair(frag + g * stride + 2 * q), gl_pair(frag + g * stride + 2 * q + 8),
           gl_pair(frag + (8 + g) * stride + 2 * q), gl_pair(frag + (8 + g) * stride + 2 * q + 8)}};
}
__device__ inline gl_fb gl_load_b_s_lds(const gl_f16 *frag, int stride)
{
  const int l = threadIdx.x & 31;
  const uint32_t saddr = (uint32_t)__cvta_generic_to_shared(frag + (l & 15) * stride + ((l >> 4) << 3));
  gl_fb b;
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
               : "=r"(b.r[0]), "=r"(b.r[2]), "=r"(b.r[1]), "=r"(b.r[3])
               : "r"(saddr)
               : "memory");
  return b;
}
constexpr int gl_slots = 2;
__device__ constexpr int gl_slot(int j) { return j % 4 / 2; }
__device__ inline int gl_slot_row(int s) { return threadIdx.x % 32 / 4 + 8 * s; }
template <int O>
__device__ inline float gl_xor16(float v)
{
  static_assert(O > 0 && O < 16, "within a row of 16");
  return __shfl_xor_sync(0xFFFFFFFFu, v, O);
}
template <int O>
__device__ inline float gl_max_xor16(float v)
{
  static_assert(O > 0 && O < 16, "within a row of 16");
  return fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, O));
}
__device__ inline float gl_row_max(float v)
{
#pragma unroll
  for (int o = 1; o < 4; o <<= 1)
    v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, o));
  return v;
}
__device__ inline float gl_row_sum(float v)
{
#pragma unroll
  for (int o = 1; o < 4; o <<= 1)
    v += __shfl_xor_sync(0xFFFFFFFFu, v, o);
  return v;
}
__device__ inline uint32_t gl_xor1_u32(uint32_t v) { return __shfl_xor_sync(0xFFFFFFFFu, v, 1); }
__device__ inline float gl_shfl_xor_f(float v, int mask) { return __shfl_xor_sync(0xFFFFFFFFu, v, mask); }
__device__ inline uint32_t gl_shfl_xor_u32(uint32_t v, int mask) { return __shfl_xor_sync(0xFFFFFFFFu, v, mask); }
__device__ inline float gl_shfl_f(float v, int lane) { return __shfl_sync(0xFFFFFFFFu, v, lane); }
__device__ inline int32_t gl_shfl_up_i32(int32_t v, int delta) { return __shfl_up_sync(0xFFFFFFFFu, v, delta); }
template <typename T>
__device__ __forceinline__ T gl_shfl_down(T v, unsigned int delta, int w = 32)
{
  return __shfl_down_sync(0xFFFFFFFFu, v, delta, w);
}
template <typename T>
__device__ __forceinline__ T gl_shfl_up(T v, unsigned int delta, int w = 32)
{
  return __shfl_up_sync(0xFFFFFFFFu, v, delta, w);
}
template <typename T>
__device__ __forceinline__ T gl_shfl_xor(T v, int mask, int w = 32)
{
  return __shfl_xor_sync(0xFFFFFFFFu, v, mask, w);
}
template <typename T>
__device__ __forceinline__ T gl_shfl(T v, int lane, int w = 32)
{
  return __shfl_sync(0xFFFFFFFFu, v, lane, w);
}
__device__ __forceinline__ int gl_any(int pred) { return __any_sync(0xFFFFFFFFu, pred); }
__device__ __forceinline__ uint32_t gl_ballot(int pred) { return __ballot_sync(0xFFFFFFFFu, pred); }
__device__ inline uint32_t gl_f16_splat(uint16_t scale_bits)
{
  return (uint32_t)scale_bits | ((uint32_t)scale_bits << 16);
}
__device__ inline void gl_q8_dequant4_u32(uint32_t q4, uint32_t d2_bits, uint32_t &lo, uint32_t &hi)
{
  const uint32_t ux = q4 ^ 0x80808080u;
  uint32_t h0 = __byte_perm(ux, 0x64006400u, 0x5150u);
  uint32_t h1 = __byte_perm(ux, 0x64006400u, 0x5352u);
  asm("add.rn.f16x2 %0, %0, %1;" : "+r"(h0) : "r"(0xE480E480u));
  asm("add.rn.f16x2 %0, %0, %1;" : "+r"(h1) : "r"(0xE480E480u));
  asm("mul.rn.f16x2 %0, %1, %2;" : "=r"(lo) : "r"(h0), "r"(d2_bits));
  asm("mul.rn.f16x2 %0, %1, %2;" : "=r"(hi) : "r"(h1), "r"(d2_bits));
}
__device__ inline void gl_q4_dequant4_u32(uint32_t nib4, uint32_t d2_bits, uint32_t &lo, uint32_t &hi)
{
  uint32_t h0 = __byte_perm(nib4, 0x64006400u, 0x5150u);
  uint32_t h1 = __byte_perm(nib4, 0x64006400u, 0x5352u);
  asm("add.rn.f16x2 %0, %0, %1;" : "+r"(h0) : "r"(0xE408E408u));
  asm("add.rn.f16x2 %0, %0, %1;" : "+r"(h1) : "r"(0xE408E408u));
  asm("mul.rn.f16x2 %0, %1, %2;" : "=r"(lo) : "r"(h0), "r"(d2_bits));
  asm("mul.rn.f16x2 %0, %1, %2;" : "=r"(hi) : "r"(h1), "r"(d2_bits));
}
__device__ inline void gl_q4_1_dequant4_u32(uint32_t nib4, uint32_t d2_bits, uint32_t m2_bits, uint32_t &lo, uint32_t &hi)
{
  const float d = __half2float(gl_bit_cast<__half>((uint16_t)d2_bits));
  const float m = __half2float(gl_bit_cast<__half>((uint16_t)m2_bits));
  lo = gl_bit_cast<uint32_t>(gl_h2{__float2half(fmaf(d, (float)((nib4 >> 0) & 0x0Fu), m)),
                                   __float2half(fmaf(d, (float)((nib4 >> 8) & 0x0Fu), m))});
  hi = gl_bit_cast<uint32_t>(gl_h2{__float2half(fmaf(d, (float)((nib4 >> 16) & 0x0Fu), m)),
                                   __float2half(fmaf(d, (float)((nib4 >> 24) & 0x0Fu), m))});
}

#endif
