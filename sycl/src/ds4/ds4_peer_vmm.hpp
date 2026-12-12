#define DPCT_COMPAT_RT_VERSION 12080
// src/ds4/ds4_peer_vmm.hpp - device memory that another GPU of the same PC
// reaches by peer stores and loads, granted per allocation (CUDA's virtual
// memory management: cuMemCreate + cuMemSetAccess) instead of per context
// (cudaDeviceEnablePeerAccess).
//
// Why: the per-context grant maps the peer's whole context through its BAR1
// aperture.  On cards whose BAR1 is smaller than what the engine holds on them
// (an RTX 4090 D: 32 GiB, DeepSeek EXL3 45-48 GB a GPU) it fails at the end of
// the load ("out of memory"), and once enabled no more than BAR1 can be
// allocated at all.  Granted per allocation, only these buffers are mapped for
// the peer - a few hundred MiB - and every other allocation stays the GPU's
// own.
//
// MAYA_DS4_PEER_VMM=1 (CUDA builds; HIP keeps its own path): the
// tensor-parallel pair's peer prompt all-reduce (MAYA_DS4_HIP_PEER_AR) and
// DS4_AR_P2P's buffers take this memory and never call
// cudaDeviceEnablePeerAccess.  The driver entry points are looked up at run
// time (the engine does not link libcuda).
#pragma once
#if !defined(MAYA_USE_HIP)
#define DPCT_PROFILING_ENABLED
#include <sycl/sycl.hpp>
#include <dpct/dpct.hpp>

#include <cstdlib>
#include <mutex>
#include <string>
#include <vector>

namespace maya::ds4::vmm {

struct Api {
    int (*granularity)(size_t *, const dpct::experimental::mem_prop *,
                       sycl::ext::oneapi::experimental::granularity_mode) =
        nullptr;
    int (*create)(dpct::experimental::physical_mem_ptr *, size_t,
                  const dpct::experimental::mem_prop *,
                  unsigned long long) = nullptr;
    int (*reserve)(dpct::device_ptr *, size_t, size_t, dpct::device_ptr,
                   unsigned long long) = nullptr;
    int (*map)(dpct::device_ptr, size_t, size_t,
               dpct::experimental::physical_mem_ptr,
               unsigned long long) = nullptr;
    int (*set_access)(dpct::device_ptr, size_t,
                      const dpct::experimental::mem_access_desc *,
                      size_t) = nullptr;
    int (*unmap)(dpct::device_ptr, size_t) = nullptr;
    int (*release)(dpct::experimental::physical_mem_ptr) = nullptr;
    int (*addr_free)(dpct::device_ptr, size_t) = nullptr;
    bool ok = false;
    std::string why;
};

inline const Api &api() try {
    static Api a;
    static std::once_flag once;
    std::call_once(once, [] {
        auto get = [](const char* name, void** fn, std::string& why) {
            if (why.empty()) why = std::string("the driver has no ") + name;
            return false;
        };
        bool ok = true;
        ok = get("cuMemGetAllocationGranularity", (void**) &a.granularity, a.why) && ok;
        ok = get("cuMemCreate", (void**) &a.create, a.why) && ok;
        ok = get("cuMemAddressReserve", (void**) &a.reserve, a.why) && ok;
        ok = get("cuMemMap", (void**) &a.map, a.why) && ok;
        ok = get("cuMemSetAccess", (void**) &a.set_access, a.why) && ok;
        ok = get("cuMemUnmap", (void**) &a.unmap, a.why) && ok;
        ok = get("cuMemRelease", (void**) &a.release, a.why) && ok;
        ok = get("cuMemAddressFree", (void**) &a.addr_free, a.why) && ok;
        a.ok = ok;
    });
    return a;
}
catch (sycl::exception const &exc) {
  std::cerr << exc.what() << "Exception caught at file:" << __FILE__
            << ", line:" << __LINE__ << std::endl;
  std::exit(1);
}

struct Buf {
    void* ptr = nullptr;
    size_t size = 0;
    dpct::experimental::physical_mem_ptr h = 0;
    int dev = -1;
    bool reserved = false, mapped = false;
};

inline void release(Buf& b) {
    const Api& a = api();
    if (!a.ok) return;
    if (b.mapped)(void) a.unmap((dpct::device_ptr)b.ptr, b.size);
    if (b.h != 0) (void) a.release(b.h);
    if (b.reserved)(void) a.addr_free((dpct::device_ptr)b.ptr, b.size);
    b = Buf{};
}

// `bytes` of device memory on GPU `dev`, read and written by `dev` and by every GPU in `peers` (nothing else of either
// GPU's memory is mapped for the other), zeroed.  Leaves the current device as it found it.  On failure: false, `why`
// says which step, nothing left allocated.
inline bool alloc(int dev, const std::vector<int> &peers, size_t bytes, Buf &b,
                  std::string &why) try {
    const Api& a = api();
    if (!a.ok) {
        why = a.why;
        return false;
    }
    int cur = 0;
    cur = dpct::get_current_device_id();
    /*
    DPCT1093: The "dev" device may be not the one intended for use. Adjust
    the selected device if needed.
    */
    dpct::select_device(dev);
    (void)DPCT_CHECK_ERROR(sycl::free(
        nullptr, dpct::get_in_order_queue())); // (the device's primary context
                                               // current for the driver calls)
    auto fail = [&](const char *step, int r) {
        why = std::string(step) + " failed (CUresult " + std::to_string((int) r) + ") on GPU" + std::to_string(dev);
        release(b);
        /*
        DPCT1093: The "cur" device may be not the one intended for use.
        Adjust the selected device if needed.
        */
        dpct::select_device(cur);
        return false;
    };
    b = Buf{};
    b.dev = dev;
    dpct::experimental::mem_prop prop{};
    prop.type = 0;
    prop.location.type = 1;
    prop.location.id = dev;
    size_t gran = 0;
    int r = a.granularity(
        &gran, &prop,
        sycl::ext::oneapi::experimental::granularity_mode::recommended);
    if (r != 0 || gran == 0) return fail("cuMemGetAllocationGranularity", r);
    b.size = (bytes + gran - 1) / gran * gran;
    if ((r = a.create(&b.h, b.size, &prop, 0)) != 0) {
        b.h = 0;
        return fail("cuMemCreate", r);
    }
    dpct::device_ptr p = 0;
    if ((r = a.reserve(&p, b.size, gran, 0, 0)) !=
        0) return fail("cuMemAddressReserve", r);
    b.ptr = (void*) p;
    b.reserved = true;
    if ((r = a.map(p, b.size, 0, b.h, 0)) != 0) return fail("cuMemMap", r);
    b.mapped = true;
    std::vector<dpct::experimental::mem_access_desc> acc(1 + peers.size());
    for (size_t i = 0; i < acc.size(); ++i) {
        acc[i].location.type = 1;
        acc[i].location.id = i == 0 ? dev : peers[i - 1];
        acc[i].flags =
            sycl::ext::oneapi::experimental::address_access_mode::read_write;
    }
    if ((r = a.set_access(p, b.size, acc.data(), acc.size())) !=
        0) return fail("cuMemSetAccess", r);
    if (DPCT_CHECK_ERROR(
            dpct::get_in_order_queue().memset(b.ptr, 0, b.size).wait()) != 0 ||
        DPCT_CHECK_ERROR(dpct::get_current_device().queues_wait_and_throw()) !=
            0) {
        /*
        DPCT1010: SYCL uses exceptions to report errors and does not use
        the error codes. The cudaGetLastError function call was replaced with 0.
        You need to rewrite this code.
        */
        (void)0;
        return fail("cudaMemset", 999);
    }
    /*
    DPCT1093: The "cur" device may be not the one intended for use. Adjust
    the selected device if needed.
    */
    dpct::select_device(cur);
    return true;
}
catch (sycl::exception const &exc) {
  std::cerr << exc.what() << "Exception caught at file:" << __FILE__
            << ", line:" << __LINE__ << std::endl;
  std::exit(1);
}

inline bool wanted() {
    const char* e = std::getenv("MAYA_DS4_PEER_VMM");
    if (e == nullptr) e = std::getenv("DS4_PEER_VMM");
    return e != nullptr && std::atoi(e) != 0;
}

}  // namespace maya::ds4::vmm
#endif
