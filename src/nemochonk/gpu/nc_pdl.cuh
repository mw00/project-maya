// Project Maya - nemochonk
//
// Programmatic Dependent Launch (PDL) for CUDA compute capability 9.0+ (Hopper / Blackwell),
// ported from src/ds4/ds4_pdl.cuh. On sm_90+ GPUs, pdl_launch allows the next kernel in the
// stream to launch onto SMs while the preceding kernel finishes, hiding inter-kernel launch
// latency; each kernel calls nc_pdl_wait() before touching memory written by its predecessor
// and nc_pdl_trigger() once ready to overlap its successor. On older CUDA architectures
// (including Volta sm_70, Turing, Ampere, Ada), HIP, SYCL, or MAYA_NC_PDL=0, nc_pdl_wait()
// and nc_pdl_trigger() compile to nothing and pdl_launch falls back to a plain kernel launch.
//
// IMPORTANT: Never call nc_pdl_trigger() before a cross-stream, cross-device, or host spin
// wait finishes (e.g. AllReduce/broadcast kernels must never use pdl_launch / nc_pdl_trigger).
#pragma once

#include <cuda_runtime.h>

#include <cstdlib>
#include <utility>

namespace nc {

__device__ __forceinline__ void nc_pdl_wait() {
#if !defined(MAYA_USE_HIP) && !defined(MAYA_USE_SYCL) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.wait;" ::: "memory");
#endif
}

__device__ __forceinline__ void nc_pdl_trigger() {
#if !defined(MAYA_USE_HIP) && !defined(MAYA_USE_SYCL) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
}

inline bool nc_pdl_on() {
#if !defined(MAYA_USE_HIP) && !defined(MAYA_USE_SYCL) && defined(CUDART_VERSION) && CUDART_VERSION >= 12000
    static const bool env_ok = []() {
        const char * e = std::getenv("MAYA_NC_PDL");
        return (e == nullptr || *e == '\0' || std::atoi(e) != 0);
    }();
    if (!env_ok) { return false; }
    static int8_t dev_cc9[32] = {};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 32) { return false; }
    if (dev_cc9[dev] == 0) {
        int maj = 0;
        if (cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess && maj >= 9) {
            dev_cc9[dev] = 1;
        } else {
            dev_cc9[dev] = -1;
        }
    }
    return dev_cc9[dev] > 0;
#else
    return false;
#endif
}

#if !defined(MAYA_USE_SYCL)
template <typename... P, typename... A>
inline void pdl_launch(void (*kernel)(P...), dim3 grid, dim3 block, size_t smem, cudaStream_t s, A &&... args) {
#if !defined(MAYA_USE_HIP) && defined(CUDART_VERSION) && CUDART_VERSION >= 12000
    if (nc_pdl_on()) {
        cudaLaunchConfig_t cfg = {};
        cfg.gridDim = grid;
        cfg.blockDim = block;
        cfg.dynamicSmemBytes = smem;
        cfg.stream = s;
        cudaLaunchAttribute at[1];
        at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
        at[0].val.programmaticStreamSerializationAllowed = 1;
        cfg.attrs = at;
        cfg.numAttrs = 1;
        (void) cudaLaunchKernelEx(&cfg, kernel, static_cast<P>(std::forward<A>(args))...);
        return;
    }
#endif
    kernel<<<grid, block, smem, s>>>(static_cast<P>(std::forward<A>(args))...);
}
#endif

}  // namespace nc
