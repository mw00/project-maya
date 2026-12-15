#pragma once

#include <cuda.h>
#include <cuda_runtime_api.h>

#include <algorithm>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <vector>

namespace ik2::kv_pages {

inline void check(CUresult result, const char* operation) {
    if (result == CUDA_SUCCESS) return;
    const char* reason = nullptr;
    cuGetErrorString(result, &reason);
    std::fprintf(stderr, "inkling KV pages: %s: %s\n", operation, reason ? reason : "driver error");
    std::_Exit(1);
}

using Pages = std::vector<unsigned>;

// Each physical page has a fixed DMA address. Active tensors also map the same
// pages at their original contiguous addresses, which are held by CUDA graphs.
class Pool {
public:
    Pool() = default;
    Pool(const Pool&) = delete;
    Pool& operator=(const Pool&) = delete;
    ~Pool() {
        if (!alias_) return;
        cudaSetDevice(properties_.location.id);
        for (unsigned i = 0; i < handles_.size(); ++i) {
            cuMemUnmap(alias_ + i * page_bytes_, page_bytes_);
            cuMemRelease(handles_[i]);
        }
        cuMemAddressFree(alias_, limit_ * page_bytes_);
    }

    void init(int device, size_t total_bytes, size_t requested_page_bytes = 16ull << 20) {
        properties_.type = CU_MEM_ALLOCATION_TYPE_PINNED;
        properties_.location = {CU_MEM_LOCATION_TYPE_DEVICE, device};
        access_ = {properties_.location, CU_MEM_ACCESS_FLAGS_PROT_READWRITE};
        size_t granularity = 0;
        check(cuMemGetAllocationGranularity(&granularity, &properties_, CU_MEM_ALLOC_GRANULARITY_MINIMUM),
              "get page granularity");
        page_bytes_ = (requested_page_bytes + granularity - 1) / granularity * granularity;
        limit_ = total_bytes / page_bytes_;
        check(cuMemAddressReserve(&alias_, limit_ * page_bytes_, 0, 0, 0), "reserve DMA addresses");
        handles_.reserve(limit_);
        refs_.reserve(limit_);
        free_.reserve(limit_);
    }

    size_t add(size_t count) {
        const size_t first = handles_.size();
        count = std::min(count, limit_ - first);
        while (handles_.size() < first + count) {
            CUmemGenericAllocationHandle handle;
            const auto result = cuMemCreate(&handle, page_bytes_, &properties_, 0);
            if (result == CUDA_ERROR_OUT_OF_MEMORY) break;
            check(result, "allocate physical page");
            const auto page = static_cast<unsigned>(handles_.size());
            handles_.push_back(handle);
            refs_.push_back(0);
            map(alias_ + page * page_bytes_, page);
            free_.push_back(page);
        }
        const size_t added = handles_.size() - first;
        allow(alias_ + first * page_bytes_, added);
        return added;
    }

    size_t bytes() const { return page_bytes_; }
    size_t count(size_t bytes) const { return (bytes + page_bytes_ - 1) / page_bytes_; }
    size_t available() const { return free_.size(); }
    size_t capacity() const { return handles_.size(); }
    CUdeviceptr dma(unsigned page) const { return alias_ + page * page_bytes_; }

    unsigned take() {
        if (free_.empty()) check(CUDA_ERROR_OUT_OF_MEMORY, "get a free page");
        const unsigned page = free_.back();
        free_.pop_back();
        refs_[page] = 1;
        return page;
    }
    void retain(unsigned page) { ++refs_[page]; }
    void give(unsigned page) {
        if (--refs_[page] == 0) free_.push_back(page);
    }
    void map(CUdeviceptr address, unsigned page) const {
        check(cuMemMap(address, page_bytes_, 0, handles_[page], 0), "map physical page");
    }
    void unmap(CUdeviceptr address) const { check(cuMemUnmap(address, page_bytes_), "unmap physical page"); }
    void allow(CUdeviceptr address, size_t count, bool writable = true) const {
        if (!count) return;
        CUmemAccessDesc access = access_;
        if (!writable) access.flags = CU_MEM_ACCESS_FLAGS_PROT_READ;
        check(cuMemSetAccess(address, count * page_bytes_, &access, 1), "set page access");
    }

private:
    CUmemAllocationProp properties_{};
    CUmemAccessDesc access_{};
    size_t page_bytes_ = 0, limit_ = 0;
    CUdeviceptr alias_ = 0;
    std::vector<CUmemGenericAllocationHandle> handles_;
    std::vector<unsigned> refs_;
    Pages free_;
};

// A range has a stable address for its lifetime; it owns the pages currently
// mapped there. A detached page list can be parked without a device copy.
class Range {
public:
    Range(Pool& pool, size_t bytes) : pool_(pool), limit_(pool.count(bytes)) {
        pages_.reserve(limit_);
        check(cuMemAddressReserve(&address_, limit_ * pool_.bytes(), 0, 0, 0), "reserve KV addresses");
    }
    Range(const Range&) = delete;
    Range& operator=(const Range&) = delete;
    ~Range() {
        trim(0);
        cuMemAddressFree(address_, limit_ * pool_.bytes());
    }

    unsigned char* data() const { return reinterpret_cast<unsigned char*>(address_); }
    size_t size() const { return pages_.size(); }
    const Pages& pages() const { return pages_; }

    void trim(size_t count) {
        while (pages_.size() > count) {
            pool_.unmap(address_ + (pages_.size() - 1) * pool_.bytes());
            pool_.give(pages_.back());
            pages_.pop_back();
        }
    }

    void grow(size_t count) {
        const size_t first = pages_.size();
        if (count <= first) return;
        if (count > limit_) check(CUDA_ERROR_INVALID_VALUE, "grow KV range");
        while (pages_.size() < count) append(pool_.take());
        pool_.allow(address_ + first * pool_.bytes(), count - first);
    }

    Pages detach(size_t count) {
        trim(count);
        if (count != pages_.size()) check(CUDA_ERROR_INVALID_VALUE, "detach KV range");
        for (size_t i = 0; i < count; ++i) pool_.unmap(address_ + i * pool_.bytes());
        Pages parked;
        parked.swap(pages_);
        return parked;
    }

    void attach(Pages& parked) {
        if (!pages_.empty() || parked.size() > limit_) check(CUDA_ERROR_INVALID_VALUE, "attach KV range");
        for (unsigned page : parked) append(page);
        pool_.allow(address_, parked.size());
        parked.clear();
    }

    // The scheduler supplies only complete pages before the restored write position.
    void share_prefix(const Pages& parked, size_t count) {
        if (!pages_.empty() || count > limit_ || count > parked.size())
            check(CUDA_ERROR_INVALID_VALUE, "share KV prefix");
        for (size_t i = 0; i < count; ++i) {
            pool_.retain(parked[i]);
            append(parked[i]);
        }
        pool_.allow(address_, count, false);
    }

private:
    void append(unsigned page) {
        pool_.map(address_ + pages_.size() * pool_.bytes(), page);
        pages_.push_back(page);
    }

    Pool& pool_;
    size_t limit_;
    CUdeviceptr address_ = 0;
    Pages pages_;
};

}  // namespace ik2::kv_pages
