// GLM link mode helper health (header-only, no GPU or CUDA required).
//
//  * mark_failed():  records the first failure, prints one "glm helper link: FAILED: <error>"
//                    line to stderr (relayed by serve/server.py), and stays sticky until restart.
//  * ok():           returns false with the prefixed error; checked before verify-window and DFlash
//                    success returns because no later boundary follows them.
//  * Fault:          MAYA_GLM_HELPER_FAULT_INJECT=<n> (test-only; disabled unless > 0) fails the
//                    n-th helper call to exercise the failure path end-to-end.
#pragma once

#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <string>

namespace maya::core::glmhh {

// Prefix shared between the stderr log line and the request error string so serve/server.py can
// distinguish helper link failures (EngineFault, HTTP 422/503) from request-shape errors (HTTP 400).
inline constexpr const char* kFailedPrefix = "glm helper link: FAILED: ";

/// Thread-safe, sticky failure marker shared by all helper call sites. Only the first call sets
/// `slot` (storing before setting `failed` with release ordering), logs one FAILED line to `out`,
/// and returns true. Passing `error` referencing `slot` is allowed, though callers should prefer a
/// local error string so nothing writes `slot` without holding this mutex.
inline bool mark_failed(std::atomic<bool>& failed, std::string& slot, const std::string& error, std::FILE* out = stderr) {
    static std::mutex mu;
    std::lock_guard<std::mutex> lk(mu);
    if (failed.load(std::memory_order_acquire)) return false;
    if (&error != &slot) slot = error;
    if (slot.empty()) slot = "(the helper gave no reason)";
    failed.store(true, std::memory_order_release);
    std::fprintf(out, "%s%s\n", kFailedPrefix, slot.c_str());
    std::fflush(out);
    return true;
}

/// Returns true while the helper is healthy; otherwise populates `err` with the prefixed failure.
inline bool ok(const std::atomic<bool>& failed, const std::string& error, std::string& err) {
    if (!failed.load(std::memory_order_acquire)) return true;
    err = std::string(kFailedPrefix) + (error.empty() ? "(the helper gave no reason)" : error);
    return false;
}

/// Test-only fault injector: returns true on the n-th 1-based hit() call; disabled when n <= 0.
struct Fault {
    int64_t at = 0;
    std::atomic<uint64_t> calls{0};
    Fault() = default;
    explicit Fault(const char* v) { set(v); }
    void set(const char* v) { at = (v != nullptr && *v != '\0') ? std::atoll(v) : 0; }
    bool hit() {
        if (at <= 0) return false;
        return calls.fetch_add(1, std::memory_order_relaxed) + 1 == (uint64_t) at;
    }
};

}  // namespace maya::core::glmhh
