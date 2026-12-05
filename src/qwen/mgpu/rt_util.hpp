// src/mgpu/rt_util.hpp - small owning wrappers over streams, events and buffers for the mgpu GPU sources.  Each one remembers its device and
// frees on that device (a DeviceGuard around the destructor), so a buffer made on card 1 is never freed with card 0 current.
#pragma once

#include "rt.hpp"
#include "maya/qwen/mgpu/device_guard.hpp"

#include <cstddef>
#include <utility>

namespace maya::qwen::mgpu::rt {

class Stream {
public:
    Stream() = default;
    Stream(const Stream&) = delete;
    Stream& operator=(const Stream&) = delete;
    Stream(Stream&& o) noexcept { swap(o); }
    Stream& operator=(Stream&& o) noexcept { if (this != &o) { reset(); swap(o); } return *this; }
    ~Stream() { reset(); }
    bool create(int dev) {
        reset();
        DeviceGuard g(dev);
        if (!g.ok()) return false;
        if (cudaStreamCreateWithFlags(&s_, cudaStreamNonBlocking) != cudaSuccess) { (void) cudaGetLastError(); s_ = nullptr; return false; }
        dev_ = dev;
        return true;
    }
    void reset() {
        if (s_ == nullptr) return;
        DeviceGuard g(dev_);
        (void) cudaStreamSynchronize(s_);
        (void) cudaStreamDestroy(s_);
        (void) cudaGetLastError();
        s_ = nullptr;
    }
    cudaStream_t get() const { return s_; }
    int device() const { return dev_; }
    bool sync() const { const bool ok = cudaStreamSynchronize(s_) == cudaSuccess; if (!ok) (void) cudaGetLastError(); return ok; }
    void swap(Stream& o) noexcept { std::swap(s_, o.s_); std::swap(dev_, o.dev_); }

private:
    cudaStream_t s_ = nullptr;
    int dev_ = -1;
};

class Event {
public:
    Event() = default;
    Event(const Event&) = delete;
    Event& operator=(const Event&) = delete;
    Event(Event&& o) noexcept { swap(o); }
    Event& operator=(Event&& o) noexcept { if (this != &o) { reset(); swap(o); } return *this; }
    ~Event() { reset(); }
    bool create(int dev, bool timing) {
        reset();
        DeviceGuard g(dev);
        if (!g.ok()) return false;
        if (cudaEventCreateWithFlags(&e_, timing ? 0u : (unsigned) cudaEventDisableTiming) != cudaSuccess) { (void) cudaGetLastError(); e_ = nullptr; return false; }
        dev_ = dev;
        return true;
    }
    void reset() {
        if (e_ == nullptr) return;
        DeviceGuard g(dev_);
        (void) cudaEventDestroy(e_);
        (void) cudaGetLastError();
        e_ = nullptr;
    }
    cudaEvent_t get() const { return e_; }
    int device() const { return dev_; }
    void swap(Event& o) noexcept { std::swap(e_, o.e_); std::swap(dev_, o.dev_); }

private:
    cudaEvent_t e_ = nullptr;
    int dev_ = -1;
};

class DevBuf {
public:
    DevBuf() = default;
    DevBuf(const DevBuf&) = delete;
    DevBuf& operator=(const DevBuf&) = delete;
    DevBuf(DevBuf&& o) noexcept { swap(o); }
    DevBuf& operator=(DevBuf&& o) noexcept { if (this != &o) { reset(); swap(o); } return *this; }
    ~DevBuf() { reset(); }
    bool alloc(int dev, size_t n) {
        reset();
        DeviceGuard g(dev);
        if (!g.ok()) return false;
        if (cudaMalloc(&p_, n) != cudaSuccess) { (void) cudaGetLastError(); p_ = nullptr; return false; }
        dev_ = dev;
        n_ = n;
        return true;
    }
    void reset() {
        if (p_ == nullptr) return;
        DeviceGuard g(dev_);
        (void) cudaFree(p_);
        (void) cudaGetLastError();
        p_ = nullptr;
        n_ = 0;
    }
    void* get() const { return p_; }
    int device() const { return dev_; }
    size_t size() const { return n_; }
    void swap(DevBuf& o) noexcept { std::swap(p_, o.p_); std::swap(dev_, o.dev_); std::swap(n_, o.n_); }

private:
    void* p_ = nullptr;
    int dev_ = -1;
    size_t n_ = 0;
};

// pinned host memory; `mapped` makes it addressable from kernels (zero-copy), always portable across the devices' contexts
class HostBuf {
public:
    HostBuf() = default;
    HostBuf(const HostBuf&) = delete;
    HostBuf& operator=(const HostBuf&) = delete;
    HostBuf(HostBuf&& o) noexcept { swap(o); }
    HostBuf& operator=(HostBuf&& o) noexcept { if (this != &o) { reset(); swap(o); } return *this; }
    ~HostBuf() { reset(); }
    bool alloc(size_t n, bool mapped) {
        reset();
        unsigned flags = cudaHostAllocPortable;
        if (mapped) flags |= cudaHostAllocMapped;
        void* p = nullptr;
        if (cudaHostAlloc(&p, n, flags) != cudaSuccess) { (void) cudaGetLastError(); return false; }
        p_ = p;
        n_ = n;
        return true;
    }
    void reset() {
        if (p_ == nullptr) return;
        (void) cudaFreeHost(p_);
        (void) cudaGetLastError();
        p_ = nullptr;
        n_ = 0;
    }
    void* get() const { return p_; }
    size_t size() const { return n_; }
    // the device-side address of mapped memory as seen from `dev` (nullptr when it cannot be mapped)
    void* device_ptr(int dev) const {
        DeviceGuard g(dev);
        void* d = nullptr;
        if (!g.ok() || cudaHostGetDevicePointer(&d, p_, 0) != cudaSuccess) { (void) cudaGetLastError(); return nullptr; }
        return d;
    }
    void swap(HostBuf& o) noexcept { std::swap(p_, o.p_); std::swap(n_, o.n_); }

private:
    void* p_ = nullptr;
    size_t n_ = 0;
};

}  // namespace strata::mgpu::rt
