// What maya-nemochonk (src/nemochonk/gpu/nc_gpu_backend.cu) needs on Intel GPUs beyond the shared SYCL compat layer
// (include/maya/sycl_compat/ds4/maya_ds4_sycl.h). Force-included only by the Intel (MAYA_ENABLE_SYCL) build of
// maya-nemochonk; NVIDIA and AMD builds never read it.
#pragma once

#include "maya_ds4_sycl.h"

constexpr unsigned cudaHostRegisterReadOnly = 8;

#include <cstdlib>
#include <string>

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#ifdef small
#undef small
#endif
#include <malloc.h>
#else
#include <fstream>
#endif

namespace maya::sycl_compat::nc {

// Discrete Arc GPUs only: refuse integrated processor graphics cleanly in plain words.
inline bool discrete_ok(std::string& err) {
    cudaDeviceProp p{};
    if (cudaGetDeviceProperties(&p, 0) != cudaSuccess) return true;
    if (p.integrated == 0) return true;
    err = std::string("the Intel GPU found (") + p.name + ") is the processor's integrated GPU: not supported - "
          "maya-nemochonk on Intel needs a discrete Arc card (A-series or B-series)";
    return false;
}

// Available physical host RAM on Windows and Linux.
inline uint64_t host_avail_bytes() {
#if defined(_WIN32)
    MEMORYSTATUSEX ms{};
    ms.dwLength = sizeof(ms);
    if (GlobalMemoryStatusEx(&ms) && ms.ullAvailPhys > 0) {
        return (uint64_t) ms.ullAvailPhys;
    }
    return 8ull << 30;
#else
    std::ifstream f("/proc/meminfo");
    std::string key;
    uint64_t kb = 0;
    std::string unit;
    while (f >> key >> kb >> unit) {
        if (key == "MemAvailable:") return kb * 1024ull;
    }
    return 8ull << 30;
#endif
}

// Plain aligned host memory for Tier-1 experts on Intel Arc.
// Avoids Windows WDDM USM host pinning caps (~50-75% of RAM) and slow kernel-side PCIe reads; active experts are
// staged into VRAM via fast queue DMA copies before MoE kernels run.
inline void* plain_ram_alloc(size_t bytes) {
    const size_t n = bytes ? ((bytes + 4095u) & ~(size_t) 4095u) : 4096u;
#if defined(_WIN32)
    return _aligned_malloc(n, 4096);
#else
    return std::aligned_alloc(4096, n);
#endif
}

inline void plain_ram_free(void* p) {
    if (!p) return;
#if defined(_WIN32)
    _aligned_free(p);
#else
    std::free(p);
#endif
}

// Report which GEMM product path (oneMKL vs compat kernels) is active.
inline const std::string& gemm_product_line() {
    return ::maya::sycl_compat::product_path().line;
}

}  // namespace maya::sycl_compat::nc
