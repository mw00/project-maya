// src/ds4/ds4_kv_pool_vmm.hpp - CUDA VMM chunk backend for the shared KV pool.
//
// Wraps ds4_peer_vmm.hpp's runtime driver entry points (cuMemCreate / cuMemAddressReserve /
// cuMemMap / cuMemSetAccess / cuMemUnmap / cuMemRelease / cuMemAddressFree) for fixed-size
// 2 MiB-ish chunks that are mapped into a slot's reserved virtual address range and unmapped
// when a lease shrinks. The mapping is the slot's own VA range, so kernels address KV rows by
// the same base pointer and row stride as before. Not built for HIP.
#pragma once
#if !defined(MAYA_USE_HIP)
#include <cuda.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "ds4_peer_vmm.hpp"

namespace maya::ds4::kvpool {

struct VmmApi {
    // Allocation granularity (bytes) of a device-local pinned CU_MEM_ALLOCATION_TYPE_PINNED block on dev.
    static bool granularity(int dev, size_t& gran, std::string& why) {
        const vmm::Api& a = vmm::api();
        if (!a.ok) { why = a.why; return false; }
        int cur = 0;
        cudaGetDevice(&cur);
        cudaSetDevice(dev);
        (void) cudaFree(nullptr);
        CUmemAllocationProp prop{};
        prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
        prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
        prop.location.id = dev;
        CUresult r = a.granularity(&gran, &prop, CU_MEM_ALLOC_GRANULARITY_RECOMMENDED);
        cudaSetDevice(cur);
        if (r != CUDA_SUCCESS || gran == 0) {
            why = "cuMemGetAllocationGranularity failed (CUresult " + std::to_string((int) r) + ") on GPU" +
                  std::to_string(dev);
            return false;
        }
        return true;
    }

    // Reserve `bytes` (a multiple of gran) of virtual address space without backing it.
    static bool reserve(int dev, size_t bytes, size_t gran, CUdeviceptr& va, std::string& why) {
        const vmm::Api& a = vmm::api();
        if (!a.ok) { why = a.why; return false; }
        int cur = 0;
        cudaGetDevice(&cur);
        cudaSetDevice(dev);
        CUresult r = a.reserve(&va, bytes, gran, 0, 0);
        cudaSetDevice(cur);
        if (r != CUDA_SUCCESS) {
            why = "cuMemAddressReserve failed (CUresult " + std::to_string((int) r) + ") on GPU" + std::to_string(dev);
            return false;
        }
        return true;
    }

    static void free_va(int dev, CUdeviceptr va, size_t bytes) {
        const vmm::Api& a = vmm::api();
        if (!a.ok || va == 0) return;
        int cur = 0;
        cudaGetDevice(&cur);
        cudaSetDevice(dev);
        (void) a.addr_free(va, bytes);
        cudaSetDevice(cur);
    }

    // Create one physical chunk handle of `bytes` on dev.
    static bool create(int dev, size_t bytes, CUmemGenericAllocationHandle& h, std::string& why) {
        const vmm::Api& a = vmm::api();
        if (!a.ok) { why = a.why; return false; }
        int cur = 0;
        cudaGetDevice(&cur);
        cudaSetDevice(dev);
        (void) cudaFree(nullptr);
        CUmemAllocationProp prop{};
        prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
        prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
        prop.location.id = dev;
        CUresult r = a.create(&h, bytes, &prop, 0);
        cudaSetDevice(cur);
        if (r != CUDA_SUCCESS) {
            h = 0;
            why = "cuMemCreate failed (CUresult " + std::to_string((int) r) + ") on GPU" + std::to_string(dev);
            return false;
        }
        return true;
    }

    static void release(int dev, CUmemGenericAllocationHandle& h) {
        const vmm::Api& a = vmm::api();
        if (!a.ok || h == 0) return;
        int cur = 0;
        cudaGetDevice(&cur);
        cudaSetDevice(dev);
        (void) a.release(h);
        cudaSetDevice(cur);
        h = 0;
    }

    // Map a physical chunk at VA offset `va`; grant read/write to `devs` (the local device and any peer
    // that reads this source). Unmapped VA stays reserved.
    static bool map(int dev, CUdeviceptr va, size_t bytes, CUmemGenericAllocationHandle h,
                    const std::vector<int>& devs, cudaStream_t zero_st, std::string& why) {
        const vmm::Api& a = vmm::api();
        if (!a.ok) { why = a.why; return false; }
        int cur = 0;
        cudaGetDevice(&cur);
        cudaSetDevice(dev);
        CUresult r = a.map(va, bytes, 0, h, 0);
        if (r != CUDA_SUCCESS) {
            cudaSetDevice(cur);
            why = "cuMemMap failed (CUresult " + std::to_string((int) r) + ") on GPU" + std::to_string(dev);
            return false;
        }
        std::vector<int> all;
        all.push_back(dev);
        for (int d : devs)
            if (d != dev && d >= 0) all.push_back(d);
        std::vector<CUmemAccessDesc> acc(all.size());
        for (size_t i = 0; i < all.size(); ++i) {
            acc[i].location.type = CU_MEM_LOCATION_TYPE_DEVICE;
            acc[i].location.id = all[i];
            acc[i].flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
        }
        r = a.set_access(va, bytes, acc.data(), acc.size());
        if (r != CUDA_SUCCESS) {
            (void) a.unmap(va, bytes);
            cudaSetDevice(cur);
            why = "cuMemSetAccess failed (CUresult " + std::to_string((int) r) + ") on GPU" + std::to_string(dev);
            return false;
        }
        // Zero the newly mapped chunk on the device's compute stream, as dalloc does: the engine's streams are
        // non-blocking, so a legacy-stream cudaMemset would not be ordered against the kernels that first write or
        // read these rows.  The caller's stream is the first user's (the layer work runs on d.st; ATTN_OL's st2 work is
        // ordered after it through the ol_go event), so the zeroing completes before any read.
        cudaError_t ze = cudaMemsetAsync((void*) va, 0, bytes, zero_st);
        if (ze != cudaSuccess) {
            (void) cudaGetLastError();
            (void) a.unmap(va, bytes);
            cudaSetDevice(cur);
            why = std::string("cudaMemsetAsync after cuMemMap failed: ") + cudaGetErrorString(ze);
            return false;
        }
        cudaSetDevice(cur);
        return true;
    }

    static void unmap(int dev, CUdeviceptr va, size_t bytes) {
        const vmm::Api& a = vmm::api();
        if (!a.ok || va == 0 || bytes == 0) return;
        int cur = 0;
        cudaGetDevice(&cur);
        cudaSetDevice(dev);
        (void) a.unmap(va, bytes);
        (void) cudaGetLastError();
        cudaSetDevice(cur);
    }
};

}  // namespace maya::ds4::kvpool

#endif  // !MAYA_USE_HIP
