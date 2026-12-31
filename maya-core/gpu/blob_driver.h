// SPDX-License-Identifier: Apache-2.0
// Spec: docs/maya-core/spec/blobs.md
#pragma once
#include "src/backend/blobs.h"

#if defined(Q4_GPU_CUDA)
#include <cuda.h>
#endif

namespace maya::backend {
#if defined(Q4_GPU_CUDA)
// Resolve once, before capture, through the pack's existing runtime. No
// driver import is required to load a pack on a system without a driver.
template<class Fn>
Fn driver_entry(const char *name) {
    void *p = nullptr;
#if CUDART_VERSION >= 12050
    auto status = cudaGetDriverEntryPointByVersion(name, &p, 11030, cudaEnableDefault);
#else
    auto status = cudaGetDriverEntryPoint(name, &p, cudaEnableDefault);
#endif
    if (status != cudaSuccess || !p) throw q4::error(std::string("missing CUDA driver entry ") + name);
    return reinterpret_cast<Fn>(p);
}

struct cuda_driver {
    decltype(&cuModuleLoadDataEx) load = driver_entry<decltype(load)>("cuModuleLoadDataEx");
    decltype(&cuModuleGetFunction) find = driver_entry<decltype(find)>("cuModuleGetFunction");
    decltype(&cuLaunchKernel) submit = driver_entry<decltype(submit)>("cuLaunchKernel");
    decltype(&cuModuleUnload) unload = driver_entry<decltype(unload)>("cuModuleUnload");
};

inline void check_driver(CUresult r, const char *call) {
    if (r != CUDA_SUCCESS) throw q4::error(std::string(call) + " failed, CUDA code " + std::to_string(r));
}

struct gpu_blobs : q4::blob_store<CUmodule, CUfunction> {
    std::unique_ptr<cuda_driver> driver;

    CUmodule load(const void *image) {
        if (!driver) driver = std::make_unique<cuda_driver>();
        CUmodule result{};
        check_driver(driver->load(&result, image, 0, nullptr, nullptr), "cuModuleLoadDataEx");
        return result;
    }
    CUfunction find(CUmodule m, const char *name) {
        CUfunction result{};
        check_driver(driver->find(&result, m, name), "cuModuleGetFunction");
        return result;
    }
    void launch(CUfunction f, uint32_t grid, uint32_t block, const void *args,
                size_t bytes, uint32_t lds, cudaStream_t stream) {
        void *params[] = {CU_LAUNCH_PARAM_BUFFER_POINTER, const_cast<void *>(args),
                          CU_LAUNCH_PARAM_BUFFER_SIZE, &bytes, CU_LAUNCH_PARAM_END};
        check_driver(driver->submit(f, grid, 1, 1, block, 1, 1, lds, stream, nullptr, params), "cuLaunchKernel");
    }
    void unload(CUmodule m) { (void)driver->unload(m); }
};
#else
inline void check_module(hipError_t status, const char *call) {
    if (status != hipSuccess) throw q4::error(std::string(call) + ": " + hipGetErrorString(status));
}

struct gpu_blobs : q4::blob_store<hipModule_t, hipFunction_t> {
    hipModule_t load(const void *image) {
        hipModule_t result{};
        check_module(hipModuleLoadData(&result, image), "hipModuleLoadData");
        return result;
    }
    hipFunction_t find(hipModule_t m, const char *name) {
        hipFunction_t result{};
        check_module(hipModuleGetFunction(&result, m, name), "hipModuleGetFunction");
        return result;
    }
    void launch(hipFunction_t f, uint32_t grid, uint32_t block, const void *args,
                size_t bytes, uint32_t lds, hipStream_t stream) {
        void *params[] = {HIP_LAUNCH_PARAM_BUFFER_POINTER, const_cast<void *>(args),
                          HIP_LAUNCH_PARAM_BUFFER_SIZE, &bytes, HIP_LAUNCH_PARAM_END};
        check_module(hipModuleLaunchKernel(f, grid, 1, 1, block, 1, 1, lds, stream, nullptr, params),
                     "hipModuleLaunchKernel");
    }
    void unload(hipModule_t m) { (void)hipModuleUnload(m); }
};
#endif
} // namespace maya::backend
