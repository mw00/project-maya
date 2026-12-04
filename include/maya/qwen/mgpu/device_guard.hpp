// include/strata/mgpu/device_guard.hpp - RAII current-device switching, so an engine stops assuming device 0.
//
// Replaces three private copies (On in core/peer_experts.cpp, OnDevice in core/verify.cpp, ScopedDev in core/native_head.cpp) once P1 migrates them;
// in P0 nothing calls it but the mgpu layer itself.  Public header, no GPU header included: the definition is in device_guard.cpp (GPU builds).
#pragma once

namespace maya::qwen::mgpu {

class DeviceGuard {
public:
    // Makes `ordinal` the calling thread's current device (a no-op when it already is) and restores the previous one in the destructor.
    // A failed switch is not an exception: ok() is false, error() says why, and the destructor then restores nothing.
    explicit DeviceGuard(int ordinal);
    ~DeviceGuard();
    DeviceGuard(const DeviceGuard&) = delete;
    DeviceGuard& operator=(const DeviceGuard&) = delete;

    bool ok() const { return ok_; }
    int previous() const { return prev_; }
    const char* error() const { return err_; }

    static int current();   // the calling thread's current device, -1 when the runtime cannot say
    static int count();     // devices the runtime enumerates, 0 when none or no runtime

private:
    int prev_ = -1;
    bool ok_ = false;
    bool switched_ = false;
    const char* err_ = "";
};

}  // namespace strata::mgpu
