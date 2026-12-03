// What maya-hy4 (src/hy4, and src/ds4's ds4_iq / ds4_lt it runs on) needs on Intel beyond the compat layer and the
// GLM engine's Intel header (include/maya/sycl_compat/glm/maya_glm_sycl.h, taken whole: the same CUDA spellings).
// Put in front of every maya-hy4 GPU source by the Intel build alone (CMakeLists.txt, MAYA_ENABLE_SYCL); the NVIDIA
// and AMD builds never read it.
#pragma once

#include "maya_glm_sycl.h"

#include <sycl/sycl.hpp>

// ---- value types
struct alignas(2) char2 {
    signed char x, y;
};

// ---- a block's "any thread's predicate" and AMD's spelling of a shuffle within groups of `width` lanes
namespace maya::sycl_compat::hy4 {
__forceinline__ int syncthreads_or(int pred) { return sycl::any_of_group(item().get_group(), pred != 0) ? 1 : 0; }
}  // namespace maya::sycl_compat::hy4
#define __syncthreads_or(pred) ::maya::sycl_compat::hy4::syncthreads_or((pred))
#define __shfl_up(v, d, w) ::maya::sycl_compat::shfl_up_w((v), (unsigned) (d), (unsigned) (w))

// ---- a kernel's own variables in device memory (CUDA's `__device__ T name;` at namespace scope).  SYCL kernels take
// no non-const globals; a device_global is the form they take.  The Intel copy of the source names each through a
// #define on the declaration's line (tools/intel_src_pass.py, LINE_PATCH), so every use reads as before.
namespace maya::sycl_compat::hy4 {
namespace dg = sycl::ext::oneapi::experimental;
// hy4_kernels.cu, the token's top over several blocks: the parts and the blocks done
inline constexpr int kTop1Parts = 64 * 3;
static dg::device_global<unsigned> top1_done;
static dg::device_global<float[kTop1Parts]> top1_part;
// hy4_kernels.cu, the cross-device flag waits (tensor parallel only - not on one Intel GPU): their give-ups
static dg::device_global<unsigned> wait_timeouts;
}  // namespace maya::sycl_compat::hy4

// ---- host: whether the CPU has F16C and AVX2 (hy4_tp.cpp's __builtin_cpu_supports: on Windows that builtin needs
// compiler-rt's runtime library, which the Intel build does not link - the CPU's own answer, cpuid)
#if defined(_WIN32)
#include <intrin.h>
#include <immintrin.h>
#endif
namespace maya::sycl_compat::hy4 {
inline bool cpu_f16c_avx2() {
#if defined(_WIN32)
    int r[4];
    __cpuid(r, 1);
    const bool f16c = (r[2] >> 29) & 1, osx = (r[2] >> 27) & 1, avx = (r[2] >> 28) & 1;
    if (!f16c || !osx || !avx || (_xgetbv(0) & 6) != 6) return false;
    __cpuidex(r, 7, 0);
    return (r[1] >> 5) & 1;
#else
    return __builtin_cpu_supports("f16c") && __builtin_cpu_supports("avx2");
#endif
}
}  // namespace maya::sycl_compat::hy4
// Windows' old pointer words (minwindef.h: `far`, `near` as empty macros) - the sources use them as names
#if defined(_WIN32)
#undef far
#undef near
#endif
