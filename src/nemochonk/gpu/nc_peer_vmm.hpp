// Project Maya - nemochonk
//
// Per-allocation CUDA Virtual Memory Management (VMM) peer memory (cuMemCreate + cuMemSetAccess),
// ported from src/ds4/ds4_peer_vmm.hpp. Grants peer read/write access ONLY to AllReduce buffers
// rather than mapping a GPU's entire context through BAR1 (cudaDeviceEnablePeerAccess), preventing
// BAR1 exhaustion / OOM on multi-GPU systems with smaller BAR1 apertures (e.g. RTX 4090 D 32 GiB).
//
// Driver entry points are resolved dynamically at runtime via cudaGetDriverEntryPoint* (zero
// link dependency on libcuda).
//
// Controls:
//   MAYA_NC_PEER_VMM=1 : prefer VMM peer memory (skip cudaDeviceEnablePeerAccess)
//   MAYA_NC_PEER_VMM=0 : disable VMM peer memory (never fall back to VMM)
//   unset              : use native P2P when available, auto-fallback to VMM if EnablePeerAccess fails
#pragma once

#if !defined(MAYA_USE_HIP) && !defined(MAYA_USE_SYCL)
#include <cuda.h>
#include <cuda_runtime.h>

#include <cstdlib>
#include <mutex>
#include <string>
#include <vector>

namespace nc::vmm {

struct Api {
    CUresult (*granularity)(size_t *, const CUmemAllocationProp *, CUmemAllocationGranularity_flags) = nullptr;
    CUresult (*create)(CUmemGenericAllocationHandle *, size_t, const CUmemAllocationProp *, unsigned long long) = nullptr;
    CUresult (*reserve)(CUdeviceptr *, size_t, size_t, CUdeviceptr, unsigned long long) = nullptr;
    CUresult (*map)(CUdeviceptr, size_t, size_t, CUmemGenericAllocationHandle, unsigned long long) = nullptr;
    CUresult (*set_access)(CUdeviceptr, size_t, const CUmemAccessDesc *, size_t) = nullptr;
    CUresult (*unmap)(CUdeviceptr, size_t) = nullptr;
    CUresult (*release)(CUmemGenericAllocationHandle) = nullptr;
    CUresult (*addr_free)(CUdeviceptr, size_t) = nullptr;
    bool ok = false;
    std::string why;
};

inline const Api & api() {
    static Api a;
    static std::once_flag once;
    std::call_once(once, [] {
        auto get = [](const char * name, void ** fn, std::string & why) {
            cudaDriverEntryPointQueryResult q = cudaDriverEntryPointSymbolNotFound;
#if defined(CUDART_VERSION) && CUDART_VERSION >= 12050
            const cudaError_t e = cudaGetDriverEntryPointByVersion(name, fn, 12000, cudaEnableDefault, &q);
#elif defined(CUDART_VERSION) && CUDART_VERSION >= 11030
            const cudaError_t e = cudaGetDriverEntryPoint(name, fn, cudaEnableDefault, &q);
#else
            (void) name; (void) fn; (void) q;
            const cudaError_t e = cudaErrorNotSupported;
#endif
            if (e != cudaSuccess || q != cudaDriverEntryPointSuccess || *fn == nullptr) {
                (void) cudaGetLastError();
                if (why.empty()) { why = std::string("driver lacks ") + name; }
                return false;
            }
            return true;
        };
        bool ok = true;
        ok = get("cuMemGetAllocationGranularity", reinterpret_cast<void **>(&a.granularity), a.why) && ok;
        ok = get("cuMemCreate",                   reinterpret_cast<void **>(&a.create),      a.why) && ok;
        ok = get("cuMemAddressReserve",           reinterpret_cast<void **>(&a.reserve),     a.why) && ok;
        ok = get("cuMemMap",                      reinterpret_cast<void **>(&a.map),         a.why) && ok;
        ok = get("cuMemSetAccess",                reinterpret_cast<void **>(&a.set_access),  a.why) && ok;
        ok = get("cuMemUnmap",                    reinterpret_cast<void **>(&a.unmap),       a.why) && ok;
        ok = get("cuMemRelease",                  reinterpret_cast<void **>(&a.release),     a.why) && ok;
        ok = get("cuMemAddressFree",              reinterpret_cast<void **>(&a.addr_free),   a.why) && ok;
        a.ok = ok;
    });
    return a;
}

struct Buf {
    void * ptr = nullptr;
    size_t size = 0;
    CUmemGenericAllocationHandle h = 0;
    int dev = -1;
    bool reserved = false;
    bool mapped = false;
};

inline void release(Buf & b) {
    const Api & a = api();
    if (!a.ok) { b = Buf{}; return; }
    if (b.mapped && b.ptr != nullptr) { (void) a.unmap(reinterpret_cast<CUdeviceptr>(b.ptr), b.size); }
    if (b.h != 0)                     { (void) a.release(b.h); }
    if (b.reserved && b.ptr != nullptr) { (void) a.addr_free(reinterpret_cast<CUdeviceptr>(b.ptr), b.size); }
    b = Buf{};
}

// Allocate `bytes` on GPU `dev` (zeroed) with read/write access granted to `dev` and every GPU in `peers`.
inline bool alloc(int dev, const std::vector<int> & peers, size_t bytes, Buf & b, std::string & why) {
    const Api & a = api();
    if (!a.ok) {
        why = a.why;
        return false;
    }
    int cur = 0;
    (void) cudaGetDevice(&cur);
    if (cudaSetDevice(dev) != cudaSuccess) {
        (void) cudaGetLastError();
        why = "cudaSetDevice failed on GPU" + std::to_string(dev);
        (void) cudaSetDevice(cur);
        return false;
    }
    (void) cudaFree(nullptr);  // ensure primary context is current
    auto fail = [&](const char * step, CUresult r) {
        why = std::string(step) + " failed (CUresult " + std::to_string((int) r) + ") on GPU" + std::to_string(dev);
        release(b);
        (void) cudaSetDevice(cur);
        return false;
    };
    b = Buf{};
    b.dev = dev;
    CUmemAllocationProp prop{};
    prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
    prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    prop.location.id = dev;
    size_t gran = 0;
    CUresult r = a.granularity(&gran, &prop, CU_MEM_ALLOC_GRANULARITY_RECOMMENDED);
    if (r != CUDA_SUCCESS || gran == 0) { return fail("cuMemGetAllocationGranularity", r); }
    const size_t req = bytes ? bytes : gran;
    b.size = ((req + gran - 1u) / gran) * gran;
    if ((r = a.create(&b.h, b.size, &prop, 0)) != CUDA_SUCCESS) {
        b.h = 0;
        return fail("cuMemCreate", r);
    }
    CUdeviceptr p = 0;
    if ((r = a.reserve(&p, b.size, gran, 0, 0)) != CUDA_SUCCESS) { return fail("cuMemAddressReserve", r); }
    b.ptr = reinterpret_cast<void *>(p);
    b.reserved = true;
    if ((r = a.map(p, b.size, 0, b.h, 0)) != CUDA_SUCCESS) { return fail("cuMemMap", r); }
    b.mapped = true;
    std::vector<CUmemAccessDesc> acc(1u + peers.size());
    for (size_t i = 0; i < acc.size(); ++i) {
        acc[i].location.type = CU_MEM_LOCATION_TYPE_DEVICE;
        acc[i].location.id = (i == 0) ? dev : peers[i - 1u];
        acc[i].flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
    }
    if ((r = a.set_access(p, b.size, acc.data(), acc.size())) != CUDA_SUCCESS) { return fail("cuMemSetAccess", r); }
    if (cudaMemset(b.ptr, 0, b.size) != cudaSuccess || cudaDeviceSynchronize() != cudaSuccess) {
        (void) cudaGetLastError();
        return fail("cudaMemset", CUDA_ERROR_UNKNOWN);
    }
    (void) cudaSetDevice(cur);
    return true;
}

// Returns: 1 = explicit opt-in, 0 = explicit opt-out, -1 = auto (fallback if EnablePeerAccess fails)
inline int mode() {
    const char * e = std::getenv("MAYA_NC_PEER_VMM");
    if (e == nullptr || *e == '\0') { return -1; }
    return (std::atoi(e) != 0) ? 1 : 0;
}

}  // namespace nc::vmm
#endif
