// SPDX-License-Identifier: LicenseRef-Maya-Attribution-1.0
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
#include <sys/mman.h>
#include <unistd.h>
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
    void* p = std::aligned_alloc(4096, n);
#if defined(__linux__) && defined(MADV_HUGEPAGE)
    if (p && n >= (2ull << 20)) { (void) ::madvise(p, n, MADV_HUGEPAGE); }
#endif
    return p;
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

// Release clean file-backed mmap pages after copying into VRAM or plain RAM so Linux/WSL2 page
// cache does not duplicate Tier-0/Tier-1 experts and stays available for Tier-2 experts.
inline void drop_clean_pages(const void* src, size_t bytes) {
#if !defined(_WIN32) && defined(MADV_DONTNEED)
    if (!src || bytes == 0) return;
    static const size_t ps = []() {
        const long r = ::sysconf(_SC_PAGESIZE);
        return r > 0 ? (size_t) r : (size_t) 4096u;
    }();
    const uintptr_t a0 = reinterpret_cast<uintptr_t>(src);
    const uintptr_t a1 = a0 + (uintptr_t) bytes;
    const uintptr_t p0 = (a0 + ps - 1u) & ~(uintptr_t) (ps - 1u);
    const uintptr_t p1 = a1 & ~(uintptr_t) (ps - 1u);
    if (p1 > p0) {
        (void) ::madvise(reinterpret_cast<void*>(p0), (size_t) (p1 - p0), MADV_DONTNEED);
    }
#else
    (void) src;
    (void) bytes;
#endif
}

// Report which GEMM product path (oneMKL vs compat kernels) is active.
inline const std::string& gemm_product_line() {
    return ::maya::sycl_compat::product_path().line;
}

// True only when oneMKL SYCL BLAS actually loaded (forms == 8), never on "oneMKL not found" fallback text.
inline bool onemkl_active() {
    return ::maya::sycl_compat::product_path().forms == 8;
}

// True on Linux under WSL2 GPU-PV (/dev/dxg), where Level Zero sysman free_memory is unavailable and WDDM
// shares physical GDDR6 with the Windows host desktop/driver.
inline bool is_wsl_gpupv() {
#if defined(__linux__)
    static const bool wsl = (::access("/dev/dxg", F_OK) == 0);
    return wsl;
#else
    return false;
#endif
}

}  // namespace maya::sycl_compat::nc
