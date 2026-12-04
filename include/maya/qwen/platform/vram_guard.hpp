// strata/platform/vram_guard.hpp - live VRAM pressure monitor for the elastic expert / K/V pool
//
// MIT License
// Copyright (c) 2026 Niko1221 and the Strata contributors
// (the idea and the first draft are from the Inkling 2 Mini ElasticVMM kit, MIT; this version is reviewed and reworked)
//
// What it does: tells the runner how much room the card has left RIGHT NOW and, with hysteresis, when to give VRAM back
// (Shed: unmap cold experts so a browser / the desktop does not push the engine into an allocation failure or WDDM paging)
// and when it may take it back (MayReclaim: the other program left).
//
//   - Linux / TCC / any driver without a WDDM adapter: the driver's free / total (cudaMemGetInfo / hipMemGetInfo), given by the
//     caller as a plain function pointer (so this header needs neither the CUDA nor the HIP headers).
//   - Windows (WDDM): additionally IDXGIAdapter3::QueryVideoMemoryInfo(local segment) of the adapter whose LUID equals the
//     CUDA / HIP device's LUID, and the adapter-wide "GPU Adapter Memory" performance counters of the same LUID. dxgi.dll and pdh.dll
//     are loaded at run time (LoadLibraryExW from System32): no link dependency, no windows.h here.
//     The headroom is the SMALLEST of the readings: the driver's free bytes, the DXGI budget minus this process's usage (what the OS
//     lets this process still hold), and the adapter's size minus what ALL programs hold. On WDDM the first two are this process's own
//     view: measured on an RTX 5070, another process took 7.7 GiB and both stayed where they were until the OS cut the budget for the
//     last 1.2 GiB; only the adapter counters (the same numbers as nvidia-smi) follow other programs at once. Without the counters
//     (no LUID, counters off) the first two are all there is.
//   - One guard per GPU. Several cards: several guards, each with its own device's LUID and driver query.
//
// Cost: poll() on the hot path is ONE steady_clock read (about 20 ns) until the period has passed; only then it samples
// (QueryVideoMemoryInfo is a few microseconds, cudaMemGetInfo tens of microseconds). poll_now() / spare_for_growth() sample at once,
// meant for the rare K/V growth step, not for every decode step.
//
// VramPolicy is the pure decision (no OS call, no clock of its own): the unit test drives it with made-up snapshots.
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <memory>

namespace maya::qwen::platform {

// The caller's driver query: true when it filled *free_b and *total_b. It must not change the caller's current device
// (the make_cuda_config / make_hip_config helpers in vram_guard_driver.hpp save and restore it).
using VramDriverMemFn = bool (*)(void* ctx, size_t* free_b, size_t* total_b);
using VramClockFn = uint64_t (*)(void* ctx);       // milliseconds, monotonic; null = std::chrono::steady_clock (tests set their own)

struct VramGuardConfig {
    int device = 0;                                // only for the log line
    unsigned char luid[8] = {0, 0, 0, 0, 0, 0, 0, 0};   // cudaDeviceProp::luid / hipDeviceProp_t::luid (Windows); all zero = not known
    bool has_luid = false;
    bool use_adapter_counters = true;              // Windows: also the adapter-wide "GPU Adapter Memory" counters (the only source that sees other programs' VRAM at once on WDDM)
    bool match_by_size = true;                    // no LUID: take the one hardware adapter whose dedicated memory is within 5% of the driver's total (never when two are alike)
    VramDriverMemFn driver_mem = nullptr;
    void* driver_ctx = nullptr;
    uint64_t low_mib = 192;                        // below this much headroom: shed
    uint64_t target_mib = 352;                     // shed and reclaim both aim here (low < target < high: no flapping)
    uint64_t high_mib = 512;                       // above this much headroom for reclaim_dwell_ms: may reclaim
    uint32_t period_ms = 500;                      // poll() samples at most this often
    uint64_t chunk_bytes = 2ull << 20;             // advice is a multiple of this (the VMM chunk)
    uint64_t max_reclaim_step_mib = 256;           // one MayReclaim never offers more than this
    uint32_t reclaim_dwell_ms = 3000;              // headroom must stay above high this long before the first MayReclaim
    uint32_t reclaim_step_gap_ms = 1000;           // between two MayReclaim steps
    uint32_t quiet_after_pressure_ms = 5000;       // no MayReclaim this soon after the last sample below low
    VramClockFn now_ms = nullptr;
    void* clock_ctx = nullptr;
    bool read_env = true;                          // STRATA_INK_VRAM_GUARD=0 (off), STRATA_INK_VRAM_LOW_MIB (64..4096), STRATA_INK_VRAM_HIGH_MIB (128..8192)
};

struct VramSnapshot {
    enum Source : int { None = 0, Driver = 1, Dxgi = 2, Both = 3, Adapter = 4 };    // a bit set: Both = Driver | Dxgi
    uint64_t budget_bytes = 0;      // the room this process may use: the DXGI budget when known, else the adapter's size, else the driver's total
    uint64_t used_bytes = 0;        // budget - headroom
    uint64_t headroom_bytes = 0;    // the smallest of: driver free, DXGI budget - this process's usage, adapter size - adapter-wide usage (never above the budget)
    uint64_t driver_free = 0, driver_total = 0;
    uint64_t dxgi_budget = 0, dxgi_usage = 0;     // this process's budget / usage in the adapter's local segment (0 when not read)
    uint64_t adapter_total = 0, adapter_used = 0; // the whole adapter's dedicated memory and what all programs hold of it (0 when not read)
    int source = None;
};

struct VramAdvice {
    enum Kind : int { None = 0, Shed = 1, MayReclaim = 2 };
    int kind = None;
    uint64_t bytes = 0;             // multiple of the chunk size: Shed = give back this much; MayReclaim = may take back up to this much
    bool sampled = false;           // false: the period had not passed, nothing was read
    VramSnapshot snap;
};

struct VramPolicyConfig {
    uint64_t low = 192ull << 20, target = 352ull << 20, high = 512ull << 20;
    uint64_t chunk = 2ull << 20;
    uint64_t max_reclaim_step = 256ull << 20;
    uint32_t reclaim_dwell_ms = 3000, reclaim_step_gap_ms = 1000, quiet_after_pressure_ms = 5000;
};

// The decision. low < target < high; Shed brings the headroom up to target at once, MayReclaim brings it down to target in steps,
// only after it was above high for a while, with a quiet time after any pressure. Both land in the middle of the band.
class VramPolicy {
public:
    VramPolicy() = default;
    explicit VramPolicy(const VramPolicyConfig& c) { configure(c); }
    void configure(const VramPolicyConfig& c) {
        c_ = c;
        if (c_.chunk == 0) c_.chunk = 1;
        if (c_.high < c_.low + 2 * c_.chunk) c_.high = c_.low + 2 * c_.chunk;
        if (c_.target <= c_.low || c_.target >= c_.high) c_.target = c_.low + (c_.high - c_.low) / 2;
        reset();
    }
    void reset() { above_ = false; have_pressure_ = have_reclaim_ = false; }
    const VramPolicyConfig& config() const { return c_; }

    // can_reclaim: how much the runner could take back (what it shed and has not re-taken); 0 = nothing, so no MayReclaim is offered
    VramAdvice advise(const VramSnapshot& s, uint64_t now_ms, uint64_t can_reclaim = ~0ull) {
        VramAdvice a;
        a.snap = s;
        a.sampled = true;
        if (s.source == VramSnapshot::None) return a;
        const uint64_t h = s.headroom_bytes;
        if (h < c_.low) {
            above_ = false;
            have_pressure_ = true;
            pressure_ms_ = now_ms;
            const uint64_t need = c_.target - h;
            a.kind = VramAdvice::Shed;
            a.bytes = (need + c_.chunk - 1) / c_.chunk * c_.chunk;
            return a;
        }
        if (h <= c_.high) {                       // inside the band (or exactly on its edge): nothing, and the dwell starts over
            above_ = false;
            return a;
        }
        if (!above_) { above_ = true; above_since_ms_ = now_ms; }
        if (now_ms - above_since_ms_ < c_.reclaim_dwell_ms) return a;
        if (have_pressure_ && now_ms - pressure_ms_ < c_.quiet_after_pressure_ms) return a;
        if (have_reclaim_ && now_ms - reclaim_ms_ < c_.reclaim_step_gap_ms) return a;
        const uint64_t room = std::min<uint64_t>(std::min<uint64_t>(h - c_.target, c_.max_reclaim_step), can_reclaim);
        const uint64_t bytes = room / c_.chunk * c_.chunk;
        if (bytes == 0) return a;
        a.kind = VramAdvice::MayReclaim;
        a.bytes = bytes;
        return a;
    }

    // What the runner did with the advice (0 / 0 when it did nothing). A reclaim restarts the step gap; a shed counts as pressure.
    void applied(uint64_t shed_bytes, uint64_t reclaimed_bytes, uint64_t now_ms) {
        if (shed_bytes) { have_pressure_ = true; pressure_ms_ = now_ms; above_ = false; }
        if (reclaimed_bytes) { have_reclaim_ = true; reclaim_ms_ = now_ms; }
    }

    // Bytes that may be newly taken from the OS without the headroom going below `low` (0 when there is no room).
    uint64_t spare(const VramSnapshot& s) const {
        if (s.source == VramSnapshot::None || s.headroom_bytes <= c_.low) return 0;
        return (s.headroom_bytes - c_.low) / c_.chunk * c_.chunk;
    }

private:
    VramPolicyConfig c_{};
    bool above_ = false, have_pressure_ = false, have_reclaim_ = false;
    uint64_t above_since_ms_ = 0, pressure_ms_ = 0, reclaim_ms_ = 0;
};

class VramGuard {
public:
    VramGuard();
    ~VramGuard();
    VramGuard(const VramGuard&) = delete;
    VramGuard& operator=(const VramGuard&) = delete;

    // True when the guard is on and has at least one source. False: STRATA_INK_VRAM_GUARD=0, no driver query and no DXGI adapter, or a
    // UMA adapter (an integrated GPU shares system memory: there is no VRAM to shed). Every call below is then a no-op returning None / 0.
    bool init(const VramGuardConfig& cfg);
    void shutdown();
    bool enabled() const;

    // can_reclaim: the bytes the runner could take back now (evicted experts it has not re-loaded); the default says "any", 0 says "none, offer nothing"
    VramAdvice poll(uint64_t can_reclaim = ~0ull);        // hot path: samples only when the period has passed
    VramAdvice poll_now(uint64_t can_reclaim = ~0ull);    // samples and decides now
    uint64_t spare_for_growth();          // samples now; bytes the K/V may newly take from the OS (0: none)
    VramSnapshot sample();                // samples now, no decision, no state change except last_snapshot()
    void report_applied(uint64_t shed_bytes, uint64_t reclaimed_bytes);
    VramSnapshot last_snapshot() const;
    const char* status() const;           // one short line: which sources are in use, or why not
    uint64_t low_bytes() const;
    uint64_t target_bytes() const;
    uint64_t high_bytes() const;

private:
    struct Impl;
    std::unique_ptr<Impl> p_;
};

}  // namespace strata::platform
