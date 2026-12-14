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
// ---- host: the prompt route's measuring (hy4_model.cu route_add, the Intel copy).  Two windows settle when their
// break-evens agree within 8 % - or, here, when both put this PC's prompt chunks clearly on one side: the window's
// typical lane entries a MB of unique experts (its lane turns' entries a call over its streamed turns' MB a call -
// the same layers' chunks, in turns) at least twice both break-evens, or at most half of both.  On an Arc card the
// two routes differ several times over (streamed 2.6x the lane's speed on a B580 PC), and the timings of the turns
// themselves move by more than 8 % from window to window - the route would take both until the windows ran out.
inline bool route_clear(double lane_entries, double lane_calls, double stream_mb, double stream_calls, double be,
                        double prev_be) {
    if (lane_calls <= 0 || stream_calls <= 0 || stream_mb <= 0 || be <= 0 || prev_be <= 0) return false;
    const double per_mb = (lane_entries / lane_calls) / (stream_mb / stream_calls);
    return (per_mb >= 2.0 * be && per_mb >= 2.0 * prev_be) || (per_mb <= 0.5 * be && per_mb <= 0.5 * prev_be);
}
}  // namespace maya::sycl_compat::hy4
// Windows' old pointer words (minwindef.h: `far`, `near` as empty macros) - the sources use them as names
#if defined(_WIN32)
#undef far
#undef near
#endif

// ---- what the Intel pass (tools/intel_src_pass.py, LINE_PATCH of ds4_iq.cu) names in ds4_iq.cu, for every build that
// compiles that file: maya-ds4, and maya-hy4 with its tests (MAYA_DS4_IQ_ONLY).
// A warp sum's xor shuffle in the order written (ds4_iq.cu's lanes_sum, by tools/intel_src_pass.py): IGC's
// SubGroupReductionPattern (no switch to turn it off) replaces a chain of float xor shuffles and adds with a sub-group
// reduction in its own order, which for a 16-lane cluster is xor 1, 2, 4, 8, not the 8, 4, 2, 1 CUDA runs.  The pattern
// wants the add to take the shuffle itself; the value moved as its integer bits is the same value and is not matched.
template <int M>
inline float ds4_lane_xor_bits(float v) {
    return __builtin_bit_cast(float, ::maya::sycl_compat::shfl_xor(__builtin_bit_cast(unsigned, v), (unsigned) M));
}
// The prompt sets' light kernels on the hardware's dp4a (DS4_XMX_LIGHT) are maya-ds4's
// (include/maya/sycl_compat/ds4/ds4_xmx_light.h); maya-hy4 keeps them off: the compat layer's __dp4a, as before.
#if defined(MAYA_DS4_IQ_ONLY) && !defined(MAYA_DS4_XMX_LIGHT)
namespace maya::sycl_compat::ds4 {
inline bool xmx_light_on() { return false; }
template <bool HW>
inline int light_dp4a(int a, int b, int c) {
    return __dp4a(a, b, c);
}
}  // namespace maya::sycl_compat::ds4
#endif

// ---- the kernel tests' streams (MAYA_HY4_SYCL_LEGACY_SYNC: set for the two test targets alone, never for maya-hy4)
// CUDA's legacy default stream: a stream made by cudaStreamCreate (a "blocking" one) is waited for by cudaMemcpy,
// cudaMemset and cudaDeviceSynchronize.  The tests rely on it (a result copied back right after the kernels on their
// stream); the compat layer's calls wait for its default queue alone.  The engine makes only non-blocking streams and
// waits explicitly - it never reads this.
#if defined(MAYA_HY4_SYCL_LEGACY_SYNC)
#include <algorithm>
#include <vector>
namespace maya::sycl_compat::hy4 {
inline std::vector<sycl::queue*>& blocking_streams() {
    static std::vector<sycl::queue*> v;
    return v;
}
inline void wait_blocking() {
    for (sycl::queue* q : blocking_streams()) q->wait_and_throw();
}
inline cudaError_t legacy_stream_create(cudaStream_t* s) {
    const cudaError_t e = ::cudaStreamCreate(s);
    blocking_streams().push_back(*s);
    return e;
}
inline cudaError_t legacy_stream_destroy(cudaStream_t s) {
    auto& v = blocking_streams();
    v.erase(std::remove(v.begin(), v.end(), s), v.end());
    return ::cudaStreamDestroy(s);
}
inline cudaError_t legacy_memcpy(void* d, const void* s, size_t b, cudaMemcpyKind k) {
    wait_blocking();
    return ::cudaMemcpy(d, s, b, k);
}
inline cudaError_t legacy_memset(void* d, int v, size_t b) {
    wait_blocking();
    return ::cudaMemset(d, v, b);
}
inline cudaError_t legacy_device_sync() {
    wait_blocking();
    return ::cudaDeviceSynchronize();
}
}  // namespace maya::sycl_compat::hy4
#define cudaStreamCreate maya::sycl_compat::hy4::legacy_stream_create
#define cudaStreamDestroy maya::sycl_compat::hy4::legacy_stream_destroy
#define cudaMemcpy maya::sycl_compat::hy4::legacy_memcpy
#define cudaMemset maya::sycl_compat::hy4::legacy_memset
#define cudaDeviceSynchronize maya::sycl_compat::hy4::legacy_device_sync
#endif
