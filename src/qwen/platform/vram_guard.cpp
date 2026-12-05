// strata/platform/vram_guard.hpp: the guard (driver query, WDDM / DXGI query, the throttle). MIT, Copyright (c) 2026 Niko1221 and the Strata contributors.
#include "maya/qwen/platform/vram_guard.hpp"

#include <atomic>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <mutex>

#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <dxgi1_4.h>
#include <pdh.h>
#include <pdhmsg.h>
#include <cwchar>
#include <vector>
#endif

namespace maya::qwen::platform {

namespace {

uint64_t steady_ms(void*) {
    return static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::milliseconds>(
                                     std::chrono::steady_clock::now().time_since_epoch()).count());
}

#if defined(_WIN32)
bool luid_is_zero(const unsigned char* l) {
    for (int i = 0; i < 8; ++i) if (l[i]) return false;
    return true;
}
#endif

bool env_u64(const char* name, uint64_t lo, uint64_t hi, uint64_t* out) {
    const char* v = std::getenv(name);
    if (!v || !*v) return false;
    char* end = nullptr;
    const unsigned long long x = std::strtoull(v, &end, 10);
    if (end == v || x < lo || x > hi) return false;
    *out = x;
    return true;
}

}  // namespace

struct VramGuard::Impl {
    VramGuardConfig cfg;
    VramPolicy policy;
    bool enabled = false;
    const char* status = "not started";
    std::mutex mu;                               // the slow path only
    std::atomic<uint64_t> next_due_ms{0};
    VramSnapshot last;
#if defined(_WIN32)
    HMODULE dxgi_mod = nullptr;
    IDXGIAdapter3* adapter3 = nullptr;
    uint64_t adapter_total = 0;                  // DedicatedVideoMemory of the matched adapter
    LUID adapter_luid{};
    // The adapter-wide dedicated memory in use, from the "GPU Adapter Memory" performance counters (what Task Manager shows; every vendor, keyed by the LUID).
    // On WDDM neither cuMemGetInfo nor QueryVideoMemoryInfo sees what OTHER programs hold until the OS cuts this process's budget (measured, RTX 5070: a
    // second process took 7.7 GiB and both stayed unchanged until the last 1.2 GiB); this one does at once. Absent (counters off, old Windows): the other two.
    HMODULE pdh_mod = nullptr;
    PDH_HQUERY pdh_q = nullptr;
    PDH_HCOUNTER pdh_c = nullptr;
    decltype(&PdhCollectQueryData) pdh_collect = nullptr;
    decltype(&PdhGetFormattedCounterArrayW) pdh_array = nullptr;
    decltype(&PdhCloseQuery) pdh_close = nullptr;
    std::vector<unsigned char> pdh_buf;
    wchar_t pdh_tag[40] = {0};

    void open_pdh() {
        pdh_mod = LoadLibraryExW(L"pdh.dll", nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32);
        if (!pdh_mod) return;
        auto open = reinterpret_cast<decltype(&PdhOpenQueryW)>(reinterpret_cast<void*>(GetProcAddress(pdh_mod, "PdhOpenQueryW")));
        auto add = reinterpret_cast<decltype(&PdhAddEnglishCounterW)>(reinterpret_cast<void*>(GetProcAddress(pdh_mod, "PdhAddEnglishCounterW")));
        pdh_collect = reinterpret_cast<decltype(&PdhCollectQueryData)>(reinterpret_cast<void*>(GetProcAddress(pdh_mod, "PdhCollectQueryData")));
        pdh_array = reinterpret_cast<decltype(&PdhGetFormattedCounterArrayW)>(reinterpret_cast<void*>(GetProcAddress(pdh_mod, "PdhGetFormattedCounterArrayW")));
        pdh_close = reinterpret_cast<decltype(&PdhCloseQuery)>(reinterpret_cast<void*>(GetProcAddress(pdh_mod, "PdhCloseQuery")));
        if (!open || !add || !pdh_collect || !pdh_array || !pdh_close) { close_pdh(); return; }
        if (open(nullptr, 0, &pdh_q) != ERROR_SUCCESS ||
            add(pdh_q, L"\\GPU Adapter Memory(*)\\Dedicated Usage", 0, &pdh_c) != ERROR_SUCCESS) { close_pdh(); return; }
        pdh_collect(pdh_q);
        // the instance names read luid_0x<high>_0x<low>_phys_<n>
        swprintf(pdh_tag, sizeof(pdh_tag) / sizeof(pdh_tag[0]), L"luid_0x%08lX_0x%08lX", static_cast<unsigned long>(adapter_luid.HighPart),
                 static_cast<unsigned long>(adapter_luid.LowPart));
        uint64_t used = 0;
        if (!read_pdh(&used)) close_pdh();       // no instance for this adapter: the counters are not there
    }
    void close_pdh() {
        if (pdh_q && pdh_close) pdh_close(pdh_q);
        pdh_q = nullptr;
        pdh_c = nullptr;
        if (pdh_mod) { FreeLibrary(pdh_mod); pdh_mod = nullptr; }
    }
    bool read_pdh(uint64_t* used) {
        if (!pdh_q) return false;
        if (pdh_collect(pdh_q) != ERROR_SUCCESS) return false;
        DWORD bytes = static_cast<DWORD>(pdh_buf.size()), count = 0;
        PDH_STATUS st = pdh_array(pdh_c, PDH_FMT_LARGE, &bytes, &count, reinterpret_cast<PPDH_FMT_COUNTERVALUE_ITEM_W>(pdh_buf.data()));
        if (st == PDH_MORE_DATA) {
            pdh_buf.resize(bytes + 4096);
            bytes = static_cast<DWORD>(pdh_buf.size());
            st = pdh_array(pdh_c, PDH_FMT_LARGE, &bytes, &count, reinterpret_cast<PPDH_FMT_COUNTERVALUE_ITEM_W>(pdh_buf.data()));
        }
        if (st != ERROR_SUCCESS) return false;
        const size_t n = wcslen(pdh_tag);
        const auto* items = reinterpret_cast<const PDH_FMT_COUNTERVALUE_ITEM_W*>(pdh_buf.data());
        for (DWORD i = 0; i < count; ++i) {
            if (items[i].szName && _wcsnicmp(items[i].szName, pdh_tag, n) == 0 && items[i].FmtValue.CStatus == 0) {
                *used = static_cast<uint64_t>(items[i].FmtValue.largeValue);
                return true;
            }
        }
        return false;
    }
#endif

    uint64_t now() const { return cfg.now_ms ? cfg.now_ms(cfg.clock_ctx) : steady_ms(nullptr); }

    void release() {
#if defined(_WIN32)
        close_pdh();
        pdh_buf.clear();
        if (adapter3) { adapter3->Release(); adapter3 = nullptr; }
        if (dxgi_mod) { FreeLibrary(dxgi_mod); dxgi_mod = nullptr; }
        adapter_total = 0;
#endif
    }

#if defined(_WIN32)
    // The adapter whose LUID is the device's. Sets `uma` when it is an integrated GPU on shared memory. No match leaves adapter3 null.
    void open_dxgi(bool* uma) {
        *uma = false;
        // System32 only: no DLL planted beside the program or in the working folder can stand in for it
        dxgi_mod = LoadLibraryExW(L"dxgi.dll", nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32);
        if (!dxgi_mod) { status = "driver only (dxgi.dll not available)"; return; }
        using CreateFn = HRESULT(WINAPI*)(REFIID, void**);
        auto fn = reinterpret_cast<CreateFn>(reinterpret_cast<void*>(GetProcAddress(dxgi_mod, "CreateDXGIFactory1")));
        IDXGIFactory1* fac = nullptr;
        if (!fn || FAILED(fn(__uuidof(IDXGIFactory1), reinterpret_cast<void**>(&fac))) || !fac) {
            status = "driver only (no DXGI factory)";
            return;
        }
        const bool use_luid = cfg.has_luid && !luid_is_zero(cfg.luid);
        LUID want{};
        if (use_luid) std::memcpy(&want, cfg.luid, 8);
        IDXGIAdapter1* found = nullptr;
        bool by_luid = false;
        // no LUID (a HIP device that does not report one, an old driver): the one hardware adapter whose dedicated memory is within 5% of
        // the driver's total, only when exactly one is; two alike cards (or none) say nothing rather than guess
        uint64_t drv_total = 0;
        if (!use_luid && cfg.match_by_size && cfg.driver_mem) { size_t f = 0, t = 0; if (cfg.driver_mem(cfg.driver_ctx, &f, &t)) drv_total = t; }
        int size_hits = 0;
        IDXGIAdapter1* size_hit = nullptr;
        IDXGIAdapter1* ad = nullptr;
        for (UINT i = 0; fac->EnumAdapters1(i, &ad) != DXGI_ERROR_NOT_FOUND; ++i) {
            DXGI_ADAPTER_DESC1 d{};
            if (SUCCEEDED(ad->GetDesc1(&d)) && !(d.Flags & DXGI_ADAPTER_FLAG_SOFTWARE)) {
                if (use_luid) {
                    if (d.AdapterLuid.LowPart == want.LowPart && d.AdapterLuid.HighPart == want.HighPart) {
                        found = ad; by_luid = true; ad = nullptr;
                        break;
                    }
                } else if (drv_total) {
                    const uint64_t ded = d.DedicatedVideoMemory;
                    const uint64_t diff = ded > drv_total ? ded - drv_total : drv_total - ded;
                    if (ded >= (1ull << 30) && diff * 100 <= drv_total * 5) {
                        ++size_hits;
                        if (size_hit) size_hit->Release();
                        size_hit = ad; ad = nullptr;
                        continue;
                    }
                }
            }
            if (ad) { ad->Release(); ad = nullptr; }
        }
        if (!found && size_hits == 1) found = size_hit, size_hit = nullptr;
        if (size_hit) size_hit->Release();
        fac->Release();
        if (!found) {
            status = use_luid ? "driver only (the device's adapter is not in DXGI: TCC / compute mode)"
                              : (size_hits > 1 ? "driver only (no LUID, several adapters alike)" : "driver only (no LUID)");
            return;
        }
        DXGI_ADAPTER_DESC1 d{};
        found->GetDesc1(&d);
        // an integrated GPU (a few hundred MiB of dedicated memory, the rest shared system RAM) has no VRAM of its own to shed
        if (d.DedicatedVideoMemory < (1ull << 30) && d.SharedSystemMemory > 0) {
            found->Release();
            *uma = true;
            return;
        }
        if (FAILED(found->QueryInterface(__uuidof(IDXGIAdapter3), reinterpret_cast<void**>(&adapter3)))) adapter3 = nullptr;
        found->Release();
        adapter_total = d.DedicatedVideoMemory;
        adapter_luid = d.AdapterLuid;
        if (cfg.use_adapter_counters) open_pdh();
        if (!adapter3) status = "driver only (IDXGIAdapter3 missing)";
        else if (pdh_q) status = by_luid ? "driver + dxgi + adapter counters (LUID match)" : "driver + dxgi + adapter counters (size match)";
        else status = by_luid ? "driver + dxgi (LUID match; no adapter counters)" : "driver + dxgi (size match; no adapter counters)";
    }
#endif

    VramSnapshot read() {
        VramSnapshot s;
        size_t f = 0, t = 0;
        bool drv = false;
        if (cfg.driver_mem && cfg.driver_mem(cfg.driver_ctx, &f, &t) && t > 0) {
            drv = true;
            s.driver_free = f > t ? t : f;
            s.driver_total = t;
        }
        bool dx = false, ad = false;
#if defined(_WIN32)
        if (adapter3) {
            DXGI_QUERY_VIDEO_MEMORY_INFO info{};
            if (SUCCEEDED(adapter3->QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_LOCAL, &info)) && info.Budget > 0) {
                dx = true;
                s.dxgi_budget = info.Budget;
                s.dxgi_usage = info.CurrentUsage;
            }
        }
        if (pdh_q && adapter_total > 0) {
            uint64_t used = 0;
            if (read_pdh(&used)) {
                ad = true;
                s.adapter_total = adapter_total;
                s.adapter_used = used;
            }
        }
#endif
        // the headroom is the smallest of what each source says is left; the budget is the room this process may use (the OS budget when known)
        uint64_t head = ~0ull;
        if (drv) { s.source |= VramSnapshot::Driver; head = std::min(head, s.driver_free); }
        if (dx) {
            s.source |= VramSnapshot::Dxgi;
            head = std::min(head, s.dxgi_budget > s.dxgi_usage ? s.dxgi_budget - s.dxgi_usage : uint64_t{0});
        }
        if (ad) {
            s.source |= VramSnapshot::Adapter;
            head = std::min(head, s.adapter_total > s.adapter_used ? s.adapter_total - s.adapter_used : uint64_t{0});
        }
        if (s.source == VramSnapshot::None) return s;
        s.budget_bytes = dx ? s.dxgi_budget : (ad ? s.adapter_total : s.driver_total);
        s.headroom_bytes = std::min(head, s.budget_bytes);
        s.used_bytes = s.budget_bytes - s.headroom_bytes;
        return s;
    }
};

VramGuard::VramGuard() : p_(new Impl) {}
VramGuard::~VramGuard() { shutdown(); }

bool VramGuard::init(const VramGuardConfig& in) {
    shutdown();
    Impl& m = *p_;
    m.cfg = in;
    VramGuardConfig& c = m.cfg;
    if (c.read_env) {
        const char* on = std::getenv("MAYA_INK_VRAM_GUARD");
        if (on && on[0] == '0') { m.status = "off (MAYA_INK_VRAM_GUARD=0)"; return false; }
        uint64_t v = 0;
        bool moved = false;
        if (env_u64("MAYA_INK_VRAM_LOW_MIB", 64, 4096, &v)) { c.low_mib = v; moved = true; }
        if (env_u64("MAYA_INK_VRAM_HIGH_MIB", 128, 8192, &v)) { c.high_mib = v; moved = true; }
        if (moved && (c.target_mib <= c.low_mib || c.target_mib >= c.high_mib)) c.target_mib = 0;   // the policy takes the middle
    }
    VramPolicyConfig pc;
    pc.low = c.low_mib << 20;
    pc.high = c.high_mib << 20;
    pc.target = c.target_mib << 20;
    pc.chunk = c.chunk_bytes ? c.chunk_bytes : (2ull << 20);
    pc.max_reclaim_step = c.max_reclaim_step_mib << 20;
    pc.reclaim_dwell_ms = c.reclaim_dwell_ms;
    pc.reclaim_step_gap_ms = c.reclaim_step_gap_ms;
    pc.quiet_after_pressure_ms = c.quiet_after_pressure_ms;
    m.policy.configure(pc);
    m.status = c.driver_mem ? "driver only (not Windows or no DXGI)" : "no source";
#if defined(_WIN32)
    bool uma = false;
    m.open_dxgi(&uma);
    if (uma) { m.release(); m.status = "off (integrated GPU on shared memory: no VRAM to shed)"; return false; }
#endif
    const VramSnapshot first = m.read();
    if (first.source == VramSnapshot::None) {
        m.release();
        m.status = "no source (the driver query failed and DXGI has no adapter)";
        return false;
    }
    m.last = first;
    m.next_due_ms.store(0, std::memory_order_relaxed);
    m.enabled = true;
    return true;
}

void VramGuard::shutdown() {
    Impl& m = *p_;
    std::lock_guard<std::mutex> g(m.mu);
    m.release();
    m.enabled = false;
}

bool VramGuard::enabled() const { return p_->enabled; }

VramAdvice VramGuard::poll(uint64_t can_reclaim) {
    Impl& m = *p_;
    if (!m.enabled) return VramAdvice{};
    const uint64_t now = m.now();
    if (now < m.next_due_ms.load(std::memory_order_relaxed)) return VramAdvice{};     // the hot path ends here
    std::lock_guard<std::mutex> g(m.mu);
    if (now < m.next_due_ms.load(std::memory_order_relaxed)) return VramAdvice{};     // another thread sampled meanwhile
    m.next_due_ms.store(now + m.cfg.period_ms, std::memory_order_relaxed);
    m.last = m.read();
    return m.policy.advise(m.last, now, can_reclaim);
}

VramAdvice VramGuard::poll_now(uint64_t can_reclaim) {
    Impl& m = *p_;
    if (!m.enabled) return VramAdvice{};
    std::lock_guard<std::mutex> g(m.mu);
    const uint64_t now = m.now();
    m.next_due_ms.store(now + m.cfg.period_ms, std::memory_order_relaxed);
    m.last = m.read();
    return m.policy.advise(m.last, now, can_reclaim);
}

VramSnapshot VramGuard::sample() {
    Impl& m = *p_;
    if (!m.enabled) return VramSnapshot{};
    std::lock_guard<std::mutex> g(m.mu);
    m.last = m.read();
    return m.last;
}

uint64_t VramGuard::spare_for_growth() {
    Impl& m = *p_;
    if (!m.enabled) return 0;
    std::lock_guard<std::mutex> g(m.mu);
    m.last = m.read();                       // exactly one sample per call
    return m.policy.spare(m.last);
}

void VramGuard::report_applied(uint64_t shed_bytes, uint64_t reclaimed_bytes) {
    Impl& m = *p_;
    if (!m.enabled) return;
    std::lock_guard<std::mutex> g(m.mu);
    m.policy.applied(shed_bytes, reclaimed_bytes, m.now());
}

VramSnapshot VramGuard::last_snapshot() const {
    Impl& m = *p_;
    std::lock_guard<std::mutex> g(m.mu);
    return m.last;
}

const char* VramGuard::status() const { return p_->status; }
uint64_t VramGuard::low_bytes() const { return p_->policy.config().low; }
uint64_t VramGuard::target_bytes() const { return p_->policy.config().target; }
uint64_t VramGuard::high_bytes() const { return p_->policy.config().high; }

}  // namespace strata::platform
