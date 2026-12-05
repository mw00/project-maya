// src/mgpu/device_guard.cpp - DeviceGuard (GPU builds).
#include "maya/qwen/mgpu/device_guard.hpp"

#include "rt.hpp"

namespace maya::qwen::mgpu {

int DeviceGuard::current() {
    int d = -1;
    if (cudaGetDevice(&d) != cudaSuccess) { (void) cudaGetLastError(); return -1; }
    return d;
}

int DeviceGuard::count() {
    int n = 0;
    if (cudaGetDeviceCount(&n) != cudaSuccess) { (void) cudaGetLastError(); return 0; }
    return n;
}

DeviceGuard::DeviceGuard(int ordinal) {
    prev_ = current();
    if (prev_ == ordinal) { ok_ = true; return; }
    const cudaError_t e = cudaSetDevice(ordinal);
    if (e != cudaSuccess) {
        (void) cudaGetLastError();
        err_ = cudaGetErrorString(e);
        return;
    }
    ok_ = true;
    switched_ = prev_ >= 0;   // no previous device to go back to when the runtime had none current
}

DeviceGuard::~DeviceGuard() {
    if (ok_ && switched_) (void) cudaSetDevice(prev_);
}

}  // namespace strata::mgpu
