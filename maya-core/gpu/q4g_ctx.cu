// SPDX-License-Identifier: Apache-2.0
// Spec: docs/maya-core/spec/backend-table.md
// Project Maya - Maya-Core
//
// gpu/q4g_ctx.cu - the CUDA/HIP device contexts (q4g_ctx.h; docs/maya-core/GPU_DESIGN.md 3.2 and 3.8): per device the
// probe, a compute and a copy queue, memory, copies, events and graphs, written against q4_gpu.h's runtime names
// (Q4G), so the same source builds as CUDA, as HIP and under the CPU emulation. Event and graph handles are small
// integers into tables kept here; idle events are reused per device. Every allocation is kept in a table (address
// range, kind, device): a host address outside it is pageable memory, which the copy contract of q4_dev.h treats as
// synchronous.

#define Q4_GPU_PROBE_IMPL 1  // q4g_probe_kernel is defined in this file (q4_gpu.h)
#include "q4_gpu.h"
#include "q4_os.h"
#include "q4g_ctx.h"
#if defined(Q4_GPU_HIP) && !defined(Q4_GPU_EMU)
#include "q4g_rdna_h41i.h"
#endif
#if !defined(Q4_GPU_EMU)
#include "blob_driver.h"
#endif

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cinttypes>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <mutex>
#include <new>
#include <set>
#include <string>
#include <thread>
#include <utility>
#if defined(__linux__) && defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU)
#include <sys/mman.h>
#include <sys/syscall.h>
#include <unistd.h>
#endif
#if defined(_WIN32) && defined(Q4_GPU_HIP) && !defined(Q4_GPU_EMU)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#include <dxgi1_4.h>
#endif

namespace {

#if defined(_WIN32) && defined(Q4_GPU_HIP) && !defined(Q4_GPU_EMU)
// Query Windows WDDM per-adapter local VRAM headroom via DXGI (dynamically loaded so zero link changes are needed).
// WDDM Budget already subtracts DWM/desktop and other processes' VRAM usage, preventing silent shared-memory spill
// across 1/2/4/8+ GPU rigs and reporting real free/usable VRAM during --probe without creating a HIP context.
bool q4g_win_pdh_adapter_ded_bytes(const LUID & luid, uint64_t & out_used) {
    out_used = 0ull;
    if (luid.LowPart == 0 && luid.HighPart == 0) {
        return false;
    }
    using PdhOpenQueryAFn     = long(WINAPI *)(const char *, DWORD_PTR, HANDLE *);
    using PdhAddEngCounterAFn = long(WINAPI *)(HANDLE, const char *, DWORD_PTR, HANDLE *);
    using PdhCollectFn        = long(WINAPI *)(HANDLE);
    using PdhGetFmtValFn      = long(WINAPI *)(HANDLE, DWORD, LPDWORD, void *);
    struct PdhFmtVal {
        long     CStatus;
        long     pad;
        LONGLONG largeValue;
    };
    struct PdhCache {
        std::mutex                        mu;
        bool                              init_tried = false;
        PdhOpenQueryAFn                   p_open     = nullptr;
        PdhAddEngCounterAFn               p_add      = nullptr;
        PdhCollectFn                      p_collect  = nullptr;
        PdhGetFmtValFn                    p_get      = nullptr;
        HANDLE                            query      = nullptr;
        std::map<uint64_t, HANDLE>        counters;
    };
    static PdhCache cache;
    std::lock_guard<std::mutex> lk(cache.mu);
    if (!cache.init_tried) {
        cache.init_tried = true;
        if (HMODULE h = ::LoadLibraryA("pdh.dll")) {
            auto load_fn = [h](auto & dst, const char * sym) {
                if (const FARPROC p = ::GetProcAddress(h, sym)) {
                    std::memcpy(&dst, &p, sizeof(dst));
                }
            };
            load_fn(cache.p_open, "PdhOpenQueryA");
            load_fn(cache.p_add, "PdhAddEnglishCounterA");
            load_fn(cache.p_collect, "PdhCollectQueryData");
            load_fn(cache.p_get, "PdhGetFormattedCounterValue");
            if (cache.p_open && cache.p_add && cache.p_collect && cache.p_get) {
                if (cache.p_open(nullptr, 0, &cache.query) != 0) {
                    cache.query = nullptr;
                }
            }
        }
    }
    if (!cache.query) return false;
    const uint64_t key =
        (static_cast<uint64_t>(static_cast<uint32_t>(luid.HighPart)) << 32) | static_cast<uint64_t>(luid.LowPart);
    HANDLE hc = nullptr;
    auto it = cache.counters.find(key);
    if (it == cache.counters.end()) {
        char path[160] = {};
        std::snprintf(path, sizeof(path), "\\GPU Adapter Memory(luid_0x%08lx_0x%08lx_phys_0)\\Dedicated Usage",
                      static_cast<unsigned long>(static_cast<uint32_t>(luid.HighPart)),
                      static_cast<unsigned long>(luid.LowPart));
        if (cache.p_add(cache.query, path, 0, &hc) != 0 || hc == nullptr) {
            cache.counters.emplace(key, nullptr);
            return false;
        }
        cache.counters.emplace(key, hc);
    } else {
        hc = it->second;
        if (hc == nullptr) return false;
    }
    if (cache.p_collect(cache.query) != 0) return false;
    PdhFmtVal val{};
    if (cache.p_get(hc, 0x00000400u /*PDH_FMT_LARGE*/, nullptr, &val) != 0 || val.largeValue < 0) {
        return false;
    }
    out_used = static_cast<uint64_t>(val.largeValue);
    return true;
}

}  // namespace

bool q4g_win_pdh_luid_ded_bytes(const char luid_bytes[8], uint64_t & out_used) {
    out_used = 0ull;
    if (luid_bytes == nullptr) return false;
    LUID luid{};
    std::memcpy(&luid, luid_bytes, sizeof(luid));
    return q4g_win_pdh_adapter_ded_bytes(luid, out_used);
}

bool q4g_win_dxgi_local_free_bytes(int rt_dev, const char luid_bytes[8], uint64_t total_mem, bool integrated,
                                   uint64_t & out_free) {
    out_free = 0ull;
    using CreateDXGIFactory1Fn = HRESULT(WINAPI *)(REFIID, void **);
    static const CreateDXGIFactory1Fn p_create = []() -> CreateDXGIFactory1Fn {
        HMODULE h = ::LoadLibraryA("dxgi.dll");
        if (!h) return nullptr;
        const FARPROC proc = ::GetProcAddress(h, "CreateDXGIFactory1");
        CreateDXGIFactory1Fn fn = nullptr;
        if (proc != nullptr) {
            std::memcpy(&fn, &proc, sizeof(fn));
        }
        return fn;
    }();
    if (!p_create) return false;

    struct dxgi_rel {
        void operator()(IUnknown * p) const noexcept {
            if (p != nullptr) p->Release();
        }
    };
    using fac1_ptr = std::unique_ptr<IDXGIFactory1, dxgi_rel>;
    using ad1_ptr  = std::unique_ptr<IDXGIAdapter1, dxgi_rel>;
    using ad3_ptr  = std::unique_ptr<IDXGIAdapter3, dxgi_rel>;

    IDXGIFactory4 * raw_fac4 = nullptr;
    IDXGIFactory1 * raw_fac1 = nullptr;
    if (SUCCEEDED(p_create(__uuidof(IDXGIFactory4), reinterpret_cast<void **>(&raw_fac4))) && raw_fac4 != nullptr) {
        raw_fac1 = raw_fac4;
    } else if (FAILED(p_create(__uuidof(IDXGIFactory1), reinterpret_cast<void **>(&raw_fac1))) || raw_fac1 == nullptr) {
        return false;
    }
    fac1_ptr fac1(raw_fac1);

    ad3_ptr ad3;
    bool has_luid = false;
    if (luid_bytes != nullptr) {
        for (int b = 0; b < 8; ++b) {
            if (luid_bytes[b] != 0) {
                has_luid = true;
                break;
            }
        }
    }
    if (has_luid && raw_fac4 != nullptr) {
        LUID luid{};
        std::memcpy(&luid, luid_bytes, sizeof(luid));
        IDXGIAdapter3 * by_luid = nullptr;
        if (SUCCEEDED(raw_fac4->EnumAdapterByLuid(luid, __uuidof(IDXGIAdapter3), reinterpret_cast<void **>(&by_luid))) &&
            by_luid != nullptr) {
            ad3.reset(by_luid);
        }
    }

    if (!ad3) {
        std::vector<ad3_ptr> all_amd;
        std::vector<size_t>  exact_idx;
        for (UINT idx = 0;; ++idx) {
            IDXGIAdapter1 * raw_ad1 = nullptr;
            if (fac1->EnumAdapters1(idx, &raw_ad1) == DXGI_ERROR_NOT_FOUND || raw_ad1 == nullptr) break;
            ad1_ptr ad1(raw_ad1);
            DXGI_ADAPTER_DESC1 desc{};
            if (!SUCCEEDED(ad1->GetDesc1(&desc)) || (desc.Flags & DXGI_ADAPTER_FLAG_SOFTWARE) != 0 ||
                desc.VendorId != 0x1002u) {
                continue;
            }
            if (!integrated && desc.DedicatedVideoMemory < (512ULL << 20)) continue;
            IDXGIAdapter3 * cand = nullptr;
            if (SUCCEEDED(ad1->QueryInterface(__uuidof(IDXGIAdapter3), reinterpret_cast<void **>(&cand))) &&
                cand != nullptr) {
                const uint64_t dv = static_cast<uint64_t>(desc.DedicatedVideoMemory);
                if (total_mem > 0u && dv * 5u >= total_mem * 4u && dv * 4u <= total_mem * 5u) {
                    exact_idx.push_back(all_amd.size());
                }
                all_amd.emplace_back(cand);
            }
        }
        if (rt_dev >= 0) {
            if (!exact_idx.empty()) {
                const size_t pick =
                    (static_cast<size_t>(rt_dev) < exact_idx.size()) ? static_cast<size_t>(rt_dev) : (exact_idx.size() - 1u);
                ad3 = std::move(all_amd[exact_idx[pick]]);
            } else if (!all_amd.empty()) {
                const size_t pick =
                    (static_cast<size_t>(rt_dev) < all_amd.size()) ? static_cast<size_t>(rt_dev) : (all_amd.size() - 1u);
                ad3 = std::move(all_amd[pick]);
            }
        }
    }
    if (!ad3) return false;

    DXGI_ADAPTER_DESC1 ad_desc{};
    const bool have_desc = SUCCEEDED(ad3->GetDesc1(&ad_desc));
    DXGI_QUERY_VIDEO_MEMORY_INFO vmi{};
    if (!SUCCEEDED(ad3->QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_LOCAL, &vmi)) || vmi.Budget == 0u) {
        return false;
    }
    uint64_t raw_free = (vmi.Budget > vmi.CurrentUsage) ? (vmi.Budget - vmi.CurrentUsage) : 0ull;
    bool     pdh_ok   = false;
    if (have_desc) {
        uint64_t global_ded_used = 0ull;
        const uint64_t phys_ded  = (ad_desc.DedicatedVideoMemory > 0u)
                                       ? static_cast<uint64_t>(ad_desc.DedicatedVideoMemory)
                                       : total_mem;
        if (phys_ded > 0u && q4g_win_pdh_adapter_ded_bytes(ad_desc.AdapterLuid, global_ded_used)) {
            // DXGI vmi.CurrentUsage only tracks the calling process, while vmi.Budget can transiently
            // contract under heavy host DDR pressure even when gigabytes of physical GDDR remain free.
            // Derive physical pool directly from DedicatedVideoMemory minus proportional WDDM kernel guard
            // and live system-wide PDH Dedicated Usage (DWM + peer ranks + external apps).
            const uint64_t os_kguard = std::min<uint64_t>(phys_ded / 32u, 768ULL << 20);
            const uint64_t phys_pool = (phys_ded > os_kguard) ? (phys_ded - os_kguard) : phys_ded;
            raw_free                 = (phys_pool > global_ded_used) ? (phys_pool - global_ded_used) : 0ull;
            pdh_ok                   = true;
        }
    }
    uint64_t wddm_margin = pdh_ok
                         ? ((vmi.Budget >= (4ULL << 30)) ? (256ULL << 20) : 0ull)
                         : ((vmi.Budget >= (32ULL << 30)) ? (1024ULL << 20)
                          : (vmi.Budget >= (8ULL << 30))  ? (512ULL << 20)
                          : (vmi.Budget >= (4ULL << 30))  ? (256ULL << 20) : 0ull);
    if (const char * env = std::getenv("MAYA_WDDM_RESERVE_MIB"); env && env[0]) {
        char * end = nullptr;
        const long long mb = std::strtoll(env, &end, 10);
        if (end != env && mb >= 0 && mb <= 32768) {
            wddm_margin = static_cast<uint64_t>(mb) << 20;
        }
    }
    out_free = (raw_free > wddm_margin) ? (raw_free - wddm_margin) : 0ull;
    return true;
}

namespace {
#endif

std::atomic<int>      g_nostall_override{-1};
std::atomic<uint64_t> g_nostall_mmap_ok{0};
std::atomic<uint64_t> g_nostall_reg_fb{0};
std::atomic<uint64_t> g_nostall_mmap_fb{0};
std::atomic<uint64_t> g_nostall_live_bytes{0};

#if defined(__linux__) && defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU)
// MAYA_HOST_ALLOC=nostall (or MAYA_NC_HOST_ALLOC=nostall): allocate pinned host memory via page-aligned anonymous
// mmap with MADV_NOHUGEPAGE + cudaHostRegister instead of cudaHostAlloc, avoiding Linux THP compaction stalls when
// allocating multi-GiB pinned host KV caches under heavy page-cache pressure. Opt-in, Linux CUDA only.
int q4g_host_alloc_nostall_mode() {
    const int ov = g_nostall_override.load(std::memory_order_relaxed);
    if (ov >= 0) {
        return ov;
    }
    static const int env_on = []() {
        const char * v = std::getenv("MAYA_HOST_ALLOC");
        if (v != nullptr && std::strcmp(v, "nostall") == 0) {
            return 1;
        }
        const char * nc = std::getenv("MAYA_NC_HOST_ALLOC");
        return (nc != nullptr && std::strcmp(nc, "nostall") == 0) ? 1 : 0;
    }();
    return env_on;
}

size_t q4g_nostall_align_pages(size_t n) {
    static const size_t page_sz = []() -> size_t {
        const long ps = ::sysconf(_SC_PAGESIZE);
        return (ps > 0) ? static_cast<size_t>(ps) : 4096u;
    }();
    const size_t rem = n % page_sz;
    return rem == 0 ? n : (n + (page_sz - rem));
}

// Multi-socket NUMA page-interleaving mask for large (>= 16 MiB) host_mapped allocations on Linux CUDA.
// Uses raw SYS_mbind(MPOL_INTERLEAVE) so zero libnuma dependency is introduced and DDR4/DDR5 channels across
// all allowed NUMA sockets share host read bandwidth evenly without starving remote sockets over UPI/xGMI.
uint64_t q4g_numa_interleave_mask() noexcept {
    if (const char * env = std::getenv("MAYA_NUMA_INTERLEAVE_PINNED"); env != nullptr && env[0] != '\0') {
        if (std::strcmp(env, "0") == 0 || std::strcmp(env, "off") == 0 || std::strcmp(env, "false") == 0) {
            return 0u;
        }
    }
    q4::os::cpu_list allowed;
    const bool       has_allowed = q4::os::thread_affinity(allowed);
    uint64_t         mask        = 0u;
    int              n_active    = 0;
    for (const auto & nd : q4::os::numa_nodes()) {
        if (nd.id < 0 || nd.id >= 64) continue;
        bool active = !has_allowed;
        if (has_allowed) {
            for (int c : nd.cpus) {
                if (std::binary_search(allowed.begin(), allowed.end(), c)) {
                    active = true;
                    break;
                }
            }
        }
        if (active) {
            mask |= (1ULL << static_cast<unsigned>(nd.id));
            ++n_active;
        }
    }
    return (n_active >= 2) ? mask : 0u;
}

void q4g_mbind_interleave_touch(void * mp, size_t mmap_n, uint64_t nodemask) noexcept {
    if (mp == nullptr || mmap_n == 0u || nodemask == 0u) return;
#ifdef SYS_mbind
    unsigned long mask = static_cast<unsigned long>(nodemask);
    // mode 3 = MPOL_INTERLEAVE; flags = 0 (policy applies on first-touch page faults below).
    (void) ::syscall(SYS_mbind, mp, static_cast<unsigned long>(mmap_n), 3UL, &mask, 64UL, 0UL);
#endif
    static const size_t page_sz = []() -> size_t {
        const long ps = ::sysconf(_SC_PAGESIZE);
        return (ps > 0) ? static_cast<size_t>(ps) : 4096u;
    }();
    volatile uint8_t * vp = static_cast<volatile uint8_t *>(mp);
    for (size_t off = 0u; off < mmap_n; off += page_sz) {
        vp[off] = 0u;
    }
}
#endif

#if defined(Q4_GPU_CUDA)
constexpr std::align_val_t k_q4g_kv_alignment{4096};
#endif

std::mutex        g_first_fault_mu;
std::atomic<bool> g_has_first_fault{false};
char              g_first_fault_buf[512] = {};

// Unified directed peer-capability registry and context-generation tracking (W2 / #1772 / B02 / B03 / N03 / W3 / W5).
// Edge key orientation is uniformly (physical_id(exec_rt_dev), physical_id(remote_rt_dev)).
std::mutex                                                               g_peer_mu;
std::mutex                                                               g_peer_probe_mu;
q4g_rw_mutex                                                             g_peer_admission_mu;
std::atomic<uint64_t>                                                    g_peer_ctx_gen{1};
std::map<std::pair<std::string, std::string>, q4g_peer_edge_caps>        g_peer_edges;
struct q4g_peer_inv_cb_entry {
    uint64_t           id = 0u;
    q4g_peer_inv_cb_fn fn = nullptr;
    void *             ud = nullptr;
};
std::mutex                          g_peer_inv_cb_mu;
uint64_t                            g_peer_inv_cb_next_id = 1u;
std::vector<q4g_peer_inv_cb_entry>  g_peer_inv_cbs;
std::set<std::pair<int, int>>                                            g_peer_forced_fails;
std::set<std::pair<int, int>>                                            g_peer_forced_copy_fails;
std::set<std::pair<int, int>>                                            g_peer_forced_pull_copy_fails;
std::set<std::pair<int, int>>                                            g_peer_forced_d2d_pull_fails;
std::atomic<uint64_t>                                                    g_peer_diag_can_access{0};
std::atomic<uint64_t>                                                    g_peer_diag_enable{0};
std::atomic<uint64_t>                                                    g_peer_diag_disable{0};
std::atomic<uint64_t>                                                    g_peer_diag_probe{0};
std::atomic<uint64_t>                                                    g_peer_diag_peer_copy{0};
std::atomic<uint64_t>                                                    g_peer_diag_staged_copy{0};
std::atomic<uint64_t>                                                    g_peer_diag_pruned{0};
std::atomic<int>                                                         g_ctx_fail_event_op{0};
std::atomic<int>                                                         g_ctx_fail_stage_op{0};
std::atomic<bool>                                                        g_ctx_fail_free_once{false};
std::atomic<bool>                                                        g_ctx_fail_reclaim_free_once{false};
std::atomic<int>                                                         g_ctx_fail_probe_wait_mode{0};
std::atomic<uint64_t>                                                    g_ctx_probe_setup_delay_ms{0};
std::mutex                                                               g_ctx_launch_hook_mu;
q4g_ctx_test_hook_fn                                                     g_ctx_launch_hook = nullptr;
void *                                                                   g_ctx_launch_hook_ud = nullptr;
q4g_ctx_test_hook_fn                                                     g_ctx_graph_end_hook = nullptr;
void *                                                                   g_ctx_graph_end_hook_ud = nullptr;
q4g_ctx_test_hook_fn                                                     g_ctx_post_lookup_hook = nullptr;
void *                                                                   g_ctx_post_lookup_hook_ud = nullptr;
q4g_ctx_test_hook_fn                                                     g_ctx_post_free_hook = nullptr;
void *                                                                   g_ctx_post_free_hook_ud = nullptr;
std::atomic<uint64_t>                                                    g_next_graph_exec_uid{1};
std::atomic<uint64_t>                                                    g_next_capture_uid{1};
std::mutex                                                               g_ctx_delayed_streams_mu;
std::set<uintptr_t>                                                      g_ctx_delayed_streams;

bool q4g_ctx_is_stream_delayed(q4g_stream_t s) noexcept {
    if (s == nullptr) return false;
    try {
        std::lock_guard<std::mutex> lk(g_ctx_delayed_streams_mu);
        return g_ctx_delayed_streams.find(reinterpret_cast<uintptr_t>(s)) != g_ctx_delayed_streams.end();
    } catch (...) {
        return true;
    }
}

bool q4g_ctx_any_stream_delayed() noexcept {
    try {
        std::lock_guard<std::mutex> lk(g_ctx_delayed_streams_mu);
        return !g_ctx_delayed_streams.empty();
    } catch (...) {
        return true;
    }
}

void q4g_peer_notify_invalidation_cbs() noexcept {
    // B02: Hold g_peer_inv_cb_mu across leaf callbacks so unregister cannot race into UAF.
    try {
        std::lock_guard<std::mutex> clk(g_peer_inv_cb_mu);
        for (const auto & e : g_peer_inv_cbs) {
            if (e.fn != nullptr) {
                try {
                    e.fn(e.ud);
                } catch (...) {}
            }
        }
    } catch (...) {}
}

// B03: Typed wait/drain outcome so fatal runtime/query/device-select errors are never conflated with timeout.
enum class q4g_probe_wait_status : uint8_t {
    Completed  = 0,
    TimedOut   = 1,
    FatalError = 2,
};

// B03: Pre-allocated intrusive quarantine node for timed-out/unretired probe resources (zero alloc inside noexcept).
struct q4g_quarantined_probe_node {
    int                          src_rt = -1;
    int                          dst_rt = -1;
    void *                       d_src  = nullptr;
    void *                       d_dst  = nullptr;
    void *                       h_pat  = nullptr;
    void *                       h_back = nullptr;
    q4g_stream_t                 s_src  = nullptr;
    q4g_stream_t                 s_dst  = nullptr;
    q4g_event_t                  ev_src = nullptr;
    q4g_event_t                  ev_dst = nullptr;
    q4g_quarantined_probe_node * next   = nullptr;
};
std::mutex                   g_quarantined_probes_mu;
q4g_quarantined_probe_node * g_quarantined_probes_head = nullptr;
std::atomic<uint64_t>        g_quarantined_probes_count{0};

void q4g_quarantine_push_probe_node(q4g_quarantined_probe_node * node) noexcept {
    if (node == nullptr) return;
    std::lock_guard<std::mutex> qlk(g_quarantined_probes_mu);
    node->next                = g_quarantined_probes_head;
    g_quarantined_probes_head = node;
    g_quarantined_probes_count.fetch_add(1, std::memory_order_relaxed);
}

}  // namespace

// A03 / B03 / R36: Pre-allocated intrusive quarantine owner for unretired allocations, slabs, streams, events, and graphs.
// Defined at named linkage scope so q4g_ops_base::impl can hold pointers without -Werror=subobject-linkage.
struct q4g_stream_watch {
    int          rt_dev = -1;
    q4g_stream_t stream = nullptr;
};

struct q4g_quarantined_resource {
    static constexpr size_t    kMaxWatches      = 16u;
    static constexpr size_t    kMaxFenceDevs    = 8u;
    int                        rt_dev           = -1;
    void *                     ptr              = nullptr;
    size_t                     bytes            = 0;
    size_t                     nostall_bytes    = 0;
    bool                       nostall_counted  = false;
    q4_mem                     kind             = q4_mem::device;
    bool                       is_registered_kv = false;
    q4g_stream_t               stream           = nullptr;
    q4g_stream_t               owning_stream    = nullptr;
    q4g_stream_watch           watches[kMaxWatches] = {};
    size_t                     watch_count      = 0;
    int                        fence_rt_devs[kMaxFenceDevs] = {};
    size_t                     fence_dev_count  = 0;
    bool                       require_device_fence = false;
    bool                       proof_missing    = false;
    q4g_event_t                event            = nullptr;
    q4g_graph_exec_t           graph_exec       = nullptr;
    bool                       is_stage_slab    = false;
    q4g_quarantined_resource * next             = nullptr;

    void add_fence_dev(int dev_rt) noexcept {
        if (dev_rt < 0) {
            proof_missing = true;
            return;
        }
        require_device_fence = true;
        for (size_t i = 0; i < fence_dev_count; ++i) {
            if (fence_rt_devs[i] == dev_rt) return;
        }
        if (fence_dev_count < kMaxFenceDevs) {
            fence_rt_devs[fence_dev_count++] = dev_rt;
        } else {
            proof_missing = true;
        }
    }

    void add_watch(int watch_rt_dev, q4g_stream_t watch_stream) noexcept {
        if (watch_rt_dev < 0) {
            proof_missing = true;
            return;
        }
        if (watch_stream == nullptr) {
            add_fence_dev(watch_rt_dev);
            return;
        }
        for (size_t i = 0; i < watch_count; ++i) {
            if (watches[i].rt_dev == watch_rt_dev && watches[i].stream == watch_stream) {
                return;
            }
        }
        if (watch_count < kMaxWatches) {
            watches[watch_count++] = q4g_stream_watch{ watch_rt_dev, watch_stream };
        } else {
            // R52: On watch overflow, require a covering device fence before reclamation.
            add_fence_dev(watch_rt_dev);
        }
    }
};

namespace {
std::mutex                 g_quarantined_res_mu;
q4g_quarantined_resource * g_quarantined_res_head = nullptr;
std::atomic<uint64_t>      g_quarantined_res_count{0};

void q4g_quarantine_push_resource_node(q4g_quarantined_resource * node) noexcept {
    if (node == nullptr) return;
    std::lock_guard<std::mutex> lk(g_quarantined_res_mu);
    node->next             = g_quarantined_res_head;
    g_quarantined_res_head = node;
    g_quarantined_res_count.fetch_add(1, std::memory_order_relaxed);
}

// N09: Local RAII handle guards so host std::bad_alloc or runtime errors never leak native handles.
struct q4g_event_guard {
    int                rt_dev  = -1;
    q4g_event_t        ev      = nullptr;
    std::atomic<int> * counter = nullptr;
    ~q4g_event_guard() noexcept {
        if (ev != nullptr) {
            if (rt_dev >= 0) (void) Q4G(SetDevice)(rt_dev);
            (void) Q4G(EventDestroy)(ev);
            if (counter != nullptr) counter->fetch_sub(1, std::memory_order_relaxed);
            ev = nullptr;
        }
    }
    q4g_event_t release() noexcept {
        q4g_event_t out = ev;
        ev              = nullptr;
        return out;
    }
};

struct q4g_graph_guard {
    int         rt_dev = -1;
    q4g_graph_t g      = nullptr;
    ~q4g_graph_guard() noexcept {
        if (g != nullptr) {
            if (rt_dev >= 0) (void) Q4G(SetDevice)(rt_dev);
            (void) Q4G(GraphDestroy)(g);
            g = nullptr;
        }
    }
};

struct q4g_graph_exec_guard {
    int              rt_dev = -1;
    q4g_graph_exec_t x      = nullptr;
    ~q4g_graph_exec_guard() noexcept {
        if (x != nullptr) {
            if (rt_dev >= 0) (void) Q4G(SetDevice)(rt_dev);
            (void) Q4G(GraphExecDestroy)(x);
            x = nullptr;
        }
    }
    q4g_graph_exec_t release() noexcept {
        q4g_graph_exec_t out = x;
        x                    = nullptr;
        return out;
    }
};

uint64_t q4g_ctx_probe_timeout_ms() noexcept {
    const char * raw = std::getenv("MAYA_TP_P2P_PROBE_TIMEOUT_MS");
    if (raw == nullptr || raw[0] < '0' || raw[0] > '9') return 2000ull;
    errno = 0;
    char * end = nullptr;
    const unsigned long long v = std::strtoull(raw, &end, 10);
    if (errno != 0 || end == nullptr || end == raw || *end != '\0' || v == 0ull || v > 60000ull) {
        return 2000ull;
    }
    return static_cast<uint64_t>(v);
}

bool q4g_ctx_is_forced_edge_fail(int exec_rt_dev, int remote_rt_dev) {
    std::lock_guard<std::mutex> lk(g_peer_mu);
    return g_peer_forced_fails.count({ exec_rt_dev, remote_rt_dev }) != 0u;
}

bool q4g_ctx_ascii_ieq(const char * s, const char * lit) {
    if (s == nullptr || lit == nullptr) return false;
    while (*s != '\0' && *lit != '\0') {
        char a = *s++;
        char b = *lit++;
        if (a >= 'A' && a <= 'Z') a = (char) (a - 'A' + 'a');
        if (b >= 'A' && b <= 'Z') b = (char) (b - 'A' + 'a');
        if (a != b) return false;
    }
    return *s == '\0' && *lit == '\0';
}

bool q4g_ctx_is_peer_cap_error(q4g_error_t e) {
#if defined(Q4_GPU_CUDA)
#if !defined(Q4_GPU_EMU)
    return e == cudaErrorTooManyPeers || e == cudaErrorPeerAccessUnsupported ||
           e == cudaErrorNotSupported || e == cudaErrorInvalidDevice ||
           e == cudaErrorPeerAccessNotEnabled;
#else
    return e == Q4G(ErrorInvalidDevice) || e == Q4G(ErrorPeerAccessNotEnabled);
#endif
#else
    return e == Q4G(ErrorInvalidDevice) || e == Q4G(ErrorPeerAccessNotEnabled);
#endif
}

[[noreturn]] void ctx_fail(const char * call, q4g_error_t e) {
    const char * txt = Q4G(GetErrorString)(e);
    q4g_record_first_fault(call, static_cast<int>(e), txt != nullptr ? txt : "unknown");
    throw q4::error(std::string("q4g_ctx: ") + call + ": " + (txt != nullptr ? txt : "unknown"));
}

#define Q4G_CTX(call)                                  \
    do {                                               \
        q4g_error_t q4g_ctx_e_ = (call);               \
        if (q4g_ctx_e_ != Q4G(Success)) {              \
            (void) Q4G(GetLastError)();                \
            ctx_fail(#call, q4g_ctx_e_);               \
        }                                              \
    } while (0)

// capability hints for the fast paths (G3, G4 decide; the canonical paths need none of them)
void set_caps(q4_dev_info & d, int major, int minor) {
#if defined(Q4_GPU_CUDA)
    const int cc = major * 10 + minor;
    d.dot_i8     = cc >= 61;
    d.mma_f16    = cc >= 70;
    d.mma_bf16   = cc >= 80;
#elif defined(Q4_GPU_HIP)
    (void) major;
    (void) minor;
    const std::string & a = d.arch;
    const auto          is = [&](const char * p) { return a.rfind(p, 0) == 0; };
    const bool cdna = is("gfx908") || is("gfx90a") || is("gfx94") || is("gfx95");
    const bool rdna3 = is("gfx11") || is("gfx12");
    d.mma_f16  = cdna || rdna3;
    d.mma_bf16 = cdna || rdna3;
    d.dot_i8   = cdna || rdna3 || is("gfx906") || is("gfx1011") || is("gfx1012") || is("gfx103");
#else
    (void) d;
    (void) major;
    (void) minor;
#endif
}

#if !defined(Q4_GPU_EMU)
// a sysfs file that holds one number; false when it is missing or unreadable
bool read_u64(const std::string & path, uint64_t & v) {
    std::FILE * f = std::fopen(path.c_str(), "r");
    if (f == nullptr) {
        return false;
    }
    uint64_t   x  = 0;
    const bool ok = std::fscanf(f, "%" SCNu64, &x) == 1;
    std::fclose(f);
    v = ok ? x : 0;
    return ok;
}
#endif

#if defined(Q4_GPU_HIP) && !defined(Q4_GPU_EMU)
// Tiny streaming-read probe used once at heterogeneous multi-GPU startup to measure each device's actual memory
// bandwidth (APUs do not report memory clock/bus width reliably). Never compiled on CUDA or CPU emulation.
__global__ void Q4_LAUNCH_BOUNDS(256) q4g_hip_bw_probe_kernel(float * out, const uint4 * in, size_t n4) {
    const size_t idx    = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    const size_t stride = (size_t) gridDim.x * blockDim.x;
    uint32_t     acc    = 0u;
    for (size_t i = idx; i < n4; i += stride) {
        const uint4 v = in[i];
        acc ^= v.x ^ v.y ^ v.z ^ v.w;
    }
    if (idx < 256u) {
        out[idx] = (float) (acc & 0xffffu);
    }
}
#endif

}  // namespace

struct q4g_ops_base::impl {
    struct cap_write_span {
        uintptr_t addr  = 0u;
        size_t    bytes = 0u;
    };
    struct cap_record {
        std::vector<cap_write_span> writes;
        bool                        writes_overflow = false;
    };

    // A08 / C01 / R36: Immutable per-generation replay completion record with pre-allocated quarantine node.
    struct replay_record {
        uint64_t                        gen                       = 0;
        uint64_t                        graph_instance_id         = 0;
        uint32_t                        participating_queues_mask = 0u;
        int                             launch_queue              = q4_queue_compute;
        int                             rt_dev                    = -1;
        bool                            complete_ok               = false;
        bool                            failed                    = false;
        std::mutex                      ev_mu;
        bool                            ev_completed              = false;
        q4g_event_t                     ev                        = nullptr;
        q4g_quarantined_resource *      ev_qnode                  = nullptr;
        std::shared_ptr<std::atomic<int>> live_private_evs;

        ~replay_record() noexcept {
            if (ev != nullptr) {
                if (rt_dev >= 0) (void) Q4G(SetDevice)(rt_dev);
                (void) Q4G(EventDestroy)(ev);
                if (live_private_evs != nullptr) {
                    live_private_evs->fetch_sub(1, std::memory_order_relaxed);
                }
                ev = nullptr;
            }
            delete ev_qnode;
            ev_qnode = nullptr;
        }
    };

    struct idle_replay_ev {
        q4g_event_t                ev    = nullptr;
        q4g_quarantined_resource * qnode = nullptr;
    };

    // A08: Per-executable graph replay binding so launching an unrelated graph G2 never marks G1's event complete.
    struct graph_replay_state {
        uint64_t                       graph_instance_id = 0;
        std::shared_ptr<replay_record> last_replay;
        bool                           last_failed       = false;
    };

    struct dev_ctx {
        int                                         rt = 0;  // the runtime's id
        q4_dev_info                                 info;
        std::string                                 sysfs;  // Linux: the device's PCI directory in sysfs (an integrated GPU's carve-out figures)
#if defined(_WIN32) && defined(Q4_GPU_HIP) && !defined(Q4_GPU_EMU)
        char                                        win_luid[8] = {};
#endif
        q4g_stream_t                                q[q4_n_queues]                = {};
        q4g_quarantined_resource *                  q_qnode[q4_n_queues]          = {};
        uint64_t                                    queue_sync_epoch[q4_n_queues] = {0u, 0u};
        uint64_t                                    cap_fitq_gen[q4_n_queues]     = {0u, 0u};
        uint64_t                                    cap_scratch_gen[q4_n_queues]  = {0u, 0u};
        bool                                        cap_active[q4_n_queues]       = {false, false};
        uint64_t                                    cap_id[q4_n_queues]           = {0u, 0u};
        double                                      sync_ema_us                   = 250.0;  // H29a adaptive EventQuery spin-poll EMA (microseconds)
        std::unique_ptr<std::mutex>                 replay_mu;               // serializes per-device graph replay/join/record & graph_free (A08)
        std::unique_ptr<std::atomic<bool>>          drain_unsafe;            // A03: latched noexcept on failed peer stream drain
        std::shared_ptr<replay_record>              active_replay;           // current generation completion record
        std::vector<std::shared_ptr<replay_record>> pending_replays;         // older in-flight replay records retired once ready
        std::vector<idle_replay_ev>                 idle_replay_evs;         // pre-reserved reuse pool (C01 / R36 non-allocating rollback)
        q4g_event_t                                 join_ev            = nullptr;
        q4g_quarantined_resource *                  join_ev_qnode      = nullptr;
        q4g_event_t                                 stage_d2h_ev[2]    = {};
        q4g_quarantined_resource *                  stage_d2h_qnode[2] = {};
        q4g_event_t                                 stage_h2d_ev[2]    = {};
        q4g_quarantined_resource *                  stage_h2d_qnode[2] = {};
#if defined(_WIN32) && defined(Q4_GPU_HIP) && !defined(Q4_GPU_EMU)
        void *                                      win_stage_buf[2]   = {};
        size_t                                      win_stage_bytes    = 0;
        void *                                      win_xdev_copy_buf  = nullptr;
        size_t                                      win_xdev_copy_cap  = 0;
        std::unique_ptr<std::mutex>                 win_xdev_copy_mu;
#endif
        bool                                        replay_armed       = false;
        bool                                        replay_failed      = false;
        uint32_t                                    failed_queues_mask = 0u;
        uint64_t                                    replay_gen         = 0;
        uint64_t                                    next_capture_id    = 1;
        uint64_t                                    active_capture_id[q4_n_queues] = {};
        bool                                        queue_capturing[q4_n_queues]   = {};
        uint64_t                                    capture_peer_gen[q4_n_queues]  = {};
        std::vector<int>                            cap_recorded_evs[q4_n_queues];
        static constexpr size_t                     kMaxPeerDeps           = 12u;
        q4g_stream_watch                            unsafe_peer_deps[kMaxPeerDeps] = {};
        size_t                                      unsafe_peer_dep_count          = 0u;
        bool                                        unsafe_peer_dep_overflow       = false;
        bool                                        unsafe_unknown_remote          = false;
        uint32_t                                    unsafe_queues_mask             = 0u;
        bool                                        unsafe_need_device_fence       = false;
    };
    struct ev_entry {
        q4g_event_t                         e                 = nullptr;
        q4g_quarantined_resource *          qnode             = nullptr;
        int                                 dev               = -1;
        int                                 queue             = q4_queue_compute;
        bool                                live              = false;
        bool                                from_cap          = false;
        uint64_t                            cap_id            = 0u;
        bool                                cap_unknown       = false;
        uint64_t                            replay_gen        = 0;
        uint64_t                            capture_id        = 0;
        uint64_t                            graph_instance_id = 0;
        std::shared_ptr<graph_replay_state> graph_state;
    };
    struct graph_entry {
        q4g_graph_exec_t                    x                 = nullptr;
        q4g_quarantined_resource *          qnode             = nullptr;
        int                                 dev               = -1;
        bool                                live              = false;
        uint64_t                            instance_id       = 0;
        uint64_t                            captured_peer_gen = 0;
        uint64_t                            capture_uid       = 0;
        int                                 capture_queue     = -1;
        std::shared_ptr<graph_replay_state> state;
        uint64_t                            fitq_gen          = 0u;
        uint64_t                            scratch_gen       = 0u;
        std::vector<cap_write_span>         recorded_writes;
        bool                                writes_overflow   = false;
    };
    static constexpr size_t k_shadow_max_bytes = 16384u;
    struct alloc_entry {
        uint64_t                   alloc_id        = 0;        // R47: unique allocation id across address reuse
        uintptr_t                  base            = 0;        // original allocation address
        void *                     registered_base = nullptr;  // unregister the original address, never its device alias
        uintptr_t                  end             = 0;        // one past the last byte
        size_t                     nostall_bytes   = 0;        // non-zero when allocated via Linux mmap + MADV_NOHUGEPAGE + HostRegister
        bool                       nostall_counted = false;    // true when accounted in g_nostall_live_bytes
        q4_mem                     kind            = q4_mem::device;
        int                        dev             = 0;
        q4g_quarantined_resource * qnode           = nullptr;  // A03: pre-allocated quarantine node for noexcept retention
        std::vector<uint8_t>       shadow;                     // host shadow for small device tables (<= k_shadow_max_bytes)
        std::vector<uint8_t>       shadow_known;               // 1 per byte whose value in `shadow` is current
        // R1.1: per-(dev, queue) required sync epoch (0 = no pending write on that queue); pre-sized at alloc()
        // so copy/fill/copy_peer/graph_launch never allocate or clear another queue's pending write.
        std::vector<uint64_t>      pending_sync_epoch;
        bool                       dirty_permanent   = false;
        void                     (*on_reclaimed)(void *) noexcept = nullptr;
        void *                     on_reclaimed_user = nullptr;
    };

#if !defined(Q4_GPU_EMU)
    maya::backend::gpu_blobs blobs;
#endif
    uint64_t                          ctx_gen          = 0;
    bool                              peer_disabled    = false;
    int                               active_captures  = 0;  // A09: in-flight graph captures before publication
    std::shared_ptr<std::atomic<int>> live_private_evs = std::make_shared<std::atomic<int>>(0);
    std::vector<dev_ctx>              devs;
    mutable std::mutex                mu;              // guards evs, ev_idle, graphs, graph_idle, allocs, replay state
    mutable std::mutex                unsafe_deps_mu;  // leaf mutex guarding dev_ctx::unsafe_peer_deps (A03)
    std::mutex                        peer_stage_mu;
    void *                            peer_stage_buf[2]         = { nullptr, nullptr };
    q4g_quarantined_resource *        peer_stage_qnode[2]       = { nullptr, nullptr };
    size_t                            peer_stage_bytes          = 0;
    int                               peer_stage_src_dev[2]     = { -1, -1 };
    int                               peer_stage_dst_dev[2]     = { -1, -1 };
    bool                              peer_stage_busy[2]        = { false, false };
    bool                              peer_stage_quarantined[2] = { false, false };
    int                               peer_stage_next           = 0;
    std::vector<ev_entry>             evs;
    std::vector<std::vector<int>>     ev_idle;      // per device: recorded-and-freed events, reused
    std::vector<std::vector<int>>     ev_cap_held;  // per device: events recorded during graph capture, recycled at graph_end
    std::vector<graph_entry>          graphs;
    std::vector<int>                  graph_idle;
    std::map<uint64_t, cap_record>    active_caps;
    uint64_t                          next_cap_id = 0u;
    uint64_t                          next_alloc_id = 1u;
    // R36 / R47: Uniform uint64_t key type across allocs & retiring_allocs enables zero-allocation
    // C++17 std::map::extract + node-handle re-insertion on both retirement and rollback!
    std::map<uint64_t, alloc_entry>   allocs;           // start address (as uint64_t) -> live allocation until release
    std::map<uint64_t, alloc_entry>   retiring_allocs;  // R47: alloc_id -> allocation currently undergoing native free
    std::atomic<bool>                 peer_quarantined{false};

    void mark_host_write_locked(alloc_entry & entry, int dev, int queue) noexcept {
        if (dev < 0 || static_cast<size_t>(dev) >= devs.size() || queue < 0 || queue >= q4_n_queues) {
            entry.dirty_permanent = true;
            return;
        }
        const size_t qidx = static_cast<size_t>(dev) * static_cast<size_t>(q4_n_queues) + static_cast<size_t>(queue);
        if (qidx >= entry.pending_sync_epoch.size()) {
            entry.dirty_permanent = true;
            return;
        }
        const uint64_t cur_ep = devs[static_cast<size_t>(dev)].queue_sync_epoch[queue];
        if (cur_ep == UINT64_MAX) {
            entry.dirty_permanent = true;
            return;
        }
        const uint64_t need_ep = cur_ep + 1u;
        if (entry.pending_sync_epoch[qidx] < need_ep) {
            entry.pending_sync_epoch[qidx] = need_ep;
        }
    }

    bool host_write_pending_locked(alloc_entry & entry) noexcept {
        if (entry.dirty_permanent) {
            return true;
        }
        const size_t expected = devs.size() * static_cast<size_t>(q4_n_queues);
        if (entry.pending_sync_epoch.size() < expected) {
            return true;
        }
        bool any_pending = false;
        for (size_t d = 0; d < devs.size(); ++d) {
            for (int q = 0; q < q4_n_queues; ++q) {
                const size_t qidx = d * static_cast<size_t>(q4_n_queues) + static_cast<size_t>(q);
                uint64_t &   need = entry.pending_sync_epoch[qidx];
                if (need != 0u) {
                    if (devs[d].queue_sync_epoch[q] >= need) {
                        need = 0u;
                    } else {
                        any_pending = true;
                    }
                }
            }
        }
        return any_pending;
    }

    void mark_all_caps_overflow_locked() noexcept {
        for (auto & kv : active_caps) {
            kv.second.writes_overflow = true;
            kv.second.writes.clear();
        }
    }

    void mark_cap_overflow_locked(int dev, int queue) noexcept {
        if (dev < 0 || static_cast<size_t>(dev) >= devs.size() || queue < 0 || queue >= q4_n_queues) {
            mark_all_caps_overflow_locked();
            return;
        }
        const uint64_t cid = devs[static_cast<size_t>(dev)].cap_id[queue];
        auto           it  = (cid != 0u) ? active_caps.find(cid) : active_caps.end();
        if (it == active_caps.end()) {
            mark_all_caps_overflow_locked();
            return;
        }
        it->second.writes_overflow = true;
        it->second.writes.clear();
    }

    void append_cap_span_locked(cap_record & rec, uintptr_t addr, size_t bytes) noexcept {
        if (rec.writes_overflow) {
            return;
        }
        for (const auto & ex : rec.writes) {
            if (ex.addr == addr && ex.bytes == bytes) {
                return;
            }
        }
        try {
            rec.writes.push_back(cap_write_span{addr, bytes});
        } catch (...) {
            rec.writes_overflow = true;
            rec.writes.clear();
        }
    }

    void record_cap_write_locked(int dev, int queue, uintptr_t addr, size_t bytes) noexcept {
        if (dev < 0 || static_cast<size_t>(dev) >= devs.size() || queue < 0 || queue >= q4_n_queues) {
            mark_all_caps_overflow_locked();
            return;
        }
        const uint64_t cid = devs[static_cast<size_t>(dev)].cap_id[queue];
        auto           it  = (cid != 0u) ? active_caps.find(cid) : active_caps.end();
        if (it == active_caps.end()) {
            mark_all_caps_overflow_locked();
            return;
        }
        append_cap_span_locked(it->second, addr, bytes);
    }

    void merge_cap_into_locked(uint64_t src_cid, uint64_t dst_cid) noexcept {
        if (src_cid == 0u || dst_cid == 0u || src_cid == dst_cid) {
            return;
        }
        auto sit = active_caps.find(src_cid);
        auto dit = active_caps.find(dst_cid);
        if (dit == active_caps.end()) {
            return;
        }
        if (sit == active_caps.end() || sit->second.writes_overflow) {
            dit->second.writes_overflow = true;
            dit->second.writes.clear();
            return;
        }
        for (const auto & ws : sit->second.writes) {
            append_cap_span_locked(dit->second, ws.addr, ws.bytes);
        }
    }

    void invalidate_span_locked(uintptr_t addr, size_t bytes, int dev, int queue) noexcept {
        auto it = allocs.upper_bound(static_cast<uint64_t>(addr));
        if (it == allocs.begin()) {
            return;
        }
        --it;
        if (addr >= it->second.end) {
            return;
        }
        if (it->second.kind == q4_mem::host_pinned || it->second.kind == q4_mem::host_mapped ||
            it->second.kind == q4_mem::host_registered) {
            mark_host_write_locked(it->second, dev, queue);
        } else if (it->second.kind == q4_mem::device) {
            if (it->second.shadow.size() != it->second.shadow_known.size()) {
                it->second.shadow.clear();
                it->second.shadow_known.clear();
            } else if (!it->second.shadow_known.empty()) {
                const size_t total = static_cast<size_t>(it->second.end - static_cast<uintptr_t>(it->first));
                const size_t off   = static_cast<size_t>(addr - static_cast<uintptr_t>(it->first));
                const size_t span  = std::min(bytes, total - off);
                if (off + span <= it->second.shadow_known.size()) {
                    std::memset(it->second.shadow_known.data() + off, 0u, span);
                }
            }
        }
    }

    void invalidate_all_locked(int dev, int queue) noexcept {
        for (auto & kv : allocs) {
            alloc_entry & ae = kv.second;
            if (ae.kind == q4_mem::host_pinned || ae.kind == q4_mem::host_mapped ||
                ae.kind == q4_mem::host_registered) {
                mark_host_write_locked(ae, dev, queue);
            } else if (!ae.shadow_known.empty()) {
                std::memset(ae.shadow_known.data(), 0u, ae.shadow_known.size());
            }
        }
    }

    // the allocation that holds p; nullptr for any other address (pageable host memory)
    const alloc_entry * owner(const void * p) const {
        std::lock_guard<std::mutex> lk(mu);
        const uint64_t              a  = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(p));
        auto                        it = allocs.upper_bound(a);
        if (it == allocs.begin()) {
            return nullptr;
        }
        --it;
        return a < static_cast<uint64_t>(it->second.end) ? &it->second : nullptr;
    }

    // whether work queued on s is being captured into a graph (then nothing may wait for it on the host)
    static bool capturing(q4g_stream_t s) {
        Q4G(StreamCaptureStatus) st = Q4G(StreamCaptureStatusNone);
        Q4G_CTX(Q4G(StreamIsCapturing)(s, &st));
        return st != Q4G(StreamCaptureStatusNone);
    }

    void use(int dev) const { Q4G_CTX(Q4G(SetDevice)(devs[(size_t) dev].rt)); }

    void check_dev(int dev) const {
        if (dev < 0 || dev >= (int) devs.size()) {
            throw q4::error("q4g_ctx: no device " + std::to_string(dev));
        }
    }

    static bool is_portable_host_kind(q4_mem kind) noexcept {
        return kind == q4_mem::host_pinned || kind == q4_mem::host_mapped || kind == q4_mem::host_registered;
    }

    bool is_dev_unsafe(int dev) const noexcept {
        if (dev < 0 || dev >= (int) devs.size()) return false;
        const auto & fl = devs[(size_t) dev].drain_unsafe;
        return fl != nullptr && fl->load(std::memory_order_acquire);
    }

    bool any_dev_unsafe() const noexcept {
        for (size_t di = 0; di < devs.size(); ++di) {
            if (is_dev_unsafe((int) di)) return true;
        }
        return false;
    }

    // A03: Record paired peer stream dependencies on BOTH endpoints before latching drain_unsafe.
    void record_unsafe_peer_pair(int src_dev, int rt_src, q4g_stream_t ss,
                                 int dst_dev, int rt_dst, q4g_stream_t sd) noexcept {
        auto add_dep = [&](int dev, int peer_rt, q4g_stream_t peer_s) noexcept {
            if (dev < 0 || dev >= (int) devs.size()) return;
            dev_ctx & d = devs[(size_t) dev];
            if (peer_rt < 0 || peer_s == nullptr) {
                d.unsafe_peer_dep_overflow = true;
                d.unsafe_unknown_remote    = true;
                return;
            }
            for (size_t i = 0; i < d.unsafe_peer_dep_count; ++i) {
                if (d.unsafe_peer_deps[i].rt_dev == peer_rt && d.unsafe_peer_deps[i].stream == peer_s) {
                    return;
                }
            }
            if (d.unsafe_peer_dep_count < dev_ctx::kMaxPeerDeps) {
                d.unsafe_peer_deps[d.unsafe_peer_dep_count++] = q4g_stream_watch{ peer_rt, peer_s };
            } else {
                d.unsafe_peer_dep_overflow = true;
                d.unsafe_unknown_remote    = true;
            }
        };
        try {
            std::lock_guard<std::mutex> dlk(unsafe_deps_mu);
            add_dep(src_dev, rt_dst, sd);
            add_dep(dst_dev, rt_src, ss);
            if (src_dev >= 0 && src_dev < (int) devs.size()) {
                devs[(size_t) src_dev].unsafe_queues_mask |= (1u << (unsigned) q4_queue_compute);
            }
            if (dst_dev >= 0 && dst_dev < (int) devs.size()) {
                devs[(size_t) dst_dev].unsafe_queues_mask |= (1u << (unsigned) q4_queue_compute);
            }
        } catch (...) {
            if (src_dev >= 0 && src_dev < (int) devs.size()) {
                devs[(size_t) src_dev].unsafe_peer_dep_overflow = true;
                devs[(size_t) src_dev].unsafe_unknown_remote    = true;
            }
            if (dst_dev >= 0 && dst_dev < (int) devs.size()) {
                devs[(size_t) dst_dev].unsafe_peer_dep_overflow = true;
                devs[(size_t) dst_dev].unsafe_unknown_remote    = true;
            }
        }
        if (src_dev >= 0 && src_dev < (int) devs.size() && devs[(size_t) src_dev].drain_unsafe != nullptr) {
            devs[(size_t) src_dev].drain_unsafe->store(true, std::memory_order_release);
        }
        if (dst_dev >= 0 && dst_dev < (int) devs.size() && devs[(size_t) dst_dev].drain_unsafe != nullptr) {
            devs[(size_t) dst_dev].drain_unsafe->store(true, std::memory_order_release);
        }
    }

    // A03 / R52: Attach EVERY affected/failed local queue (both compute AND copy, never compute alone!)
    // plus all paired unsafe peer endpoint streams. Whenever remote writers or dependencies are unknown
    // (unsafe_peer_dep_overflow or unsafe_unknown_remote), preserve a PERMANENT proof_missing hold
    // instead of downgrading unknown remote writers to a local-device-only DeviceSynchronize fence!
    void attach_dev_watches(q4g_quarantined_resource * qn, int dev, const q4g_stream_t * dev_queues,
                            uint32_t extra_queue_mask = 0u, bool set_primary_rt_dev = true) const noexcept {
        if (qn == nullptr) return;
        if (dev < 0 || dev >= (int) devs.size()) {
            qn->proof_missing = true;
            return;
        }
        const dev_ctx & d = devs[(size_t) dev];
        if (set_primary_rt_dev) {
            qn->rt_dev = d.rt;
        }
        constexpr uint32_t kAllQueuesMask = (1u << (unsigned) q4_n_queues) - 1u;
        uint32_t qmask          = extra_queue_mask;
        bool     need_dev_fence = false;
        bool     unknown_remote = false;
        try {
            std::lock_guard<std::mutex> dlk(unsafe_deps_mu);
            qmask          |= d.unsafe_queues_mask;
            unknown_remote  = d.unsafe_peer_dep_overflow || d.unsafe_unknown_remote;
            need_dev_fence  = d.unsafe_need_device_fence;
            for (size_t i = 0; i < d.unsafe_peer_dep_count; ++i) {
                qn->add_watch(d.unsafe_peer_deps[i].rt_dev, d.unsafe_peer_deps[i].stream);
            }
        } catch (...) {
            qmask          = kAllQueuesMask;
            unknown_remote = true;
        }
        if (qmask == 0u) {
            qmask = kAllQueuesMask;
        }
        if (dev_queues == nullptr) {
            qn->add_fence_dev(d.rt);
        } else {
            for (int k = 0; k < q4_n_queues; ++k) {
                if ((qmask & (1u << (unsigned) k)) == 0u) continue;
                if (dev_queues[k] != nullptr) {
                    if (qn->owning_stream == nullptr) qn->owning_stream = dev_queues[k];
                    qn->add_watch(d.rt, dev_queues[k]);
                } else {
                    need_dev_fence = true;
                }
            }
        }
        if (unknown_remote) {
            qn->proof_missing = true;
        } else if (need_dev_fence) {
            qn->add_fence_dev(d.rt);
        }
    }

    // R52: Protect portable host memory (host_pinned / host_mapped / host_registered) across ALL unsafe devices
    // in the context, attaching every unresolved queue from every unsafe device (never only alloc.dev!).
    void attach_portable_host_watches_live(q4g_quarantined_resource * qn, int owner_dev) const noexcept {
        if (qn == nullptr) return;
        qn->rt_dev = (owner_dev >= 0 && owner_dev < (int) devs.size()) ? devs[(size_t) owner_dev].rt : -1;
        bool attached_any = false;
        for (size_t di = 0; di < devs.size(); ++di) {
            if (!is_dev_unsafe((int) di)) continue;
            attach_dev_watches(qn, (int) di, devs[di].q, 0u, /*set_primary_rt_dev=*/false);
            attached_any = true;
        }
        if (!attached_any || (qn->watch_count == 0u && !qn->require_device_fence)) {
            qn->proof_missing = true;
        }
    }

    void check_healthy(int dev) const {
        check_dev(dev);
        if (is_dev_unsafe(dev)) {
            throw q4::error("q4g_ctx: device " + std::to_string(dev) +
                            " is quarantined after an unproved peer transfer drain");
        }
    }

    q4g_stream_t native(const q4_launch & l) const {
        if (peer_quarantined.load(std::memory_order_acquire)) {
            throw q4::error("q4g_ctx: context quarantined after unretired peer copy failure");
        }
        check_healthy(l.dev);
        if (l.queue < 0 || l.queue >= q4_n_queues) {
            throw q4::error("q4g_ctx: no queue " + std::to_string(l.queue));
        }
        use(l.dev);
        return devs[(size_t) l.dev].q[l.queue];
    }

    ev_entry & event(int ev) {
        if (ev < 0 || ev >= (int) evs.size() || !evs[(size_t) ev].live) {
            throw q4::error("q4g_ctx: no event " + std::to_string(ev));
        }
        return evs[(size_t) ev];
    }

    graph_entry & graph(int g) {
        if (g < 0 || g >= (int) graphs.size() || !graphs[(size_t) g].live) {
            throw q4::error("q4g_ctx: no graph " + std::to_string(g));
        }
        return graphs[(size_t) g];
    }

#if defined(Q4_GPU_CUDA)
    static constexpr std::align_val_t kv_alignment = k_q4g_kv_alignment;

    // The context owns failed unregistrations until shutdown, including partially constructed mappings.
    bool release_registered_checked(void * alias, int dev, std::string * err_out = nullptr,
                                    bool * cb_invoked_out = nullptr) noexcept {
        if (cb_invoked_out != nullptr) *cb_invoked_out = false;
        const uint64_t alias_key = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(alias));
        void * host = nullptr;
        {
            std::lock_guard<std::mutex> lk(mu);
            auto it = allocs.find(alias_key);
            if (it == allocs.end() || !it->second.registered_base || it->second.dev != dev) {
                if (err_out != nullptr) {
                    try { *err_out = "q4g_ctx: invalid registered KV mapping"; } catch (...) {}
                }
                return false;
            }
            if (is_dev_unsafe(dev) || any_dev_unsafe()) {
                q4g_quarantined_resource * qn = it->second.qnode;
                it->second.qnode              = nullptr;
                if (qn != nullptr) {
                    attach_portable_host_watches_live(qn, dev);
                    qn->ptr              = it->second.registered_base;
                    qn->bytes            = it->second.end > static_cast<uintptr_t>(it->first)
                                               ? (size_t) (it->second.end - static_cast<uintptr_t>(it->first))
                                               : 0u;
                    qn->kind             = q4_mem::host_registered;
                    qn->is_registered_kv = true;
                    q4g_quarantine_push_resource_node(qn);
                }
                allocs.erase(it);
                return true;
            }
            host = it->second.registered_base;
        }
        const q4g_error_t ue = Q4G(HostUnregister)(host);
        if (ue != Q4G(Success)) {
            (void) Q4G(GetLastError)();
            if (err_out != nullptr) {
                try { *err_out = std::string("q4g_ctx: HostUnregister: ") + Q4G(GetErrorString)(ue); } catch (...) {}
            }
            return false;
        }
        void (*on_reclaimed)(void *) noexcept = nullptr;
        void *                     on_reclaimed_user = nullptr;
        q4g_quarantined_resource * qn_del            = nullptr;
        {
            std::lock_guard<std::mutex> lk(mu);
            auto it = allocs.find(alias_key);
            if (it != allocs.end()) {
                on_reclaimed      = it->second.on_reclaimed;
                on_reclaimed_user = it->second.on_reclaimed_user;
                qn_del            = it->second.qnode;
                it->second.qnode  = nullptr;
                allocs.erase(it);
            }
        }
        delete qn_del;
        ::operator delete(host, kv_alignment);
        if (on_reclaimed != nullptr) {
            on_reclaimed(on_reclaimed_user);
            if (cb_invoked_out != nullptr) *cb_invoked_out = true;
        }
        return true;
    }

    void release_registered(void * alias, int dev) {
        std::string err;
        if (!release_registered_checked(alias, dev, &err)) {
            throw q4::error(!err.empty() ? err : "q4g_ctx: HostUnregister failed");
        }
    }
#endif

    void release_all() {
        constexpr uint32_t kAllQueuesMask = (1u << (unsigned) q4_n_queues) - 1u;
        const bool         was_quarantined = peer_quarantined.load(std::memory_order_acquire);
        bool               all_streams_synced = true;
        q4g_stream_t       saved_q[64][q4_n_queues] = {};
        uint32_t           failed_q_mask[64]        = {};
        for (size_t di = 0; di < devs.size(); ++di) {
            dev_ctx & d = devs[di];
            if (di < 64u) {
                for (int k = 0; k < q4_n_queues; ++k) saved_q[di][k] = d.q[k];
            }
            const q4g_error_t de = Q4G(SetDevice)(d.rt);
            if (de != Q4G(Success)) {
                all_streams_synced = false;
                if (di < 64u) failed_q_mask[di] |= kAllQueuesMask;
                try {
                    std::lock_guard<std::mutex> dlk(unsafe_deps_mu);
                    d.unsafe_queues_mask       |= kAllQueuesMask;
                    d.unsafe_need_device_fence  = true;
                } catch (...) {
                    d.unsafe_need_device_fence = true;
                }
                if (d.drain_unsafe != nullptr) d.drain_unsafe->store(true, std::memory_order_release);
                q4g_record_first_fault("release_all:SetDevice", static_cast<int>(de), Q4G(GetErrorString)(de));
                continue;
            }
            if (was_quarantined) {
                const q4g_error_t dse = Q4G(DeviceSynchronize)();
                if (dse != Q4G(Success)) {
                    all_streams_synced = false;
                    if (di < 64u) failed_q_mask[di] |= kAllQueuesMask;
                    try {
                        std::lock_guard<std::mutex> dlk(unsafe_deps_mu);
                        d.unsafe_queues_mask       |= kAllQueuesMask;
                        d.unsafe_need_device_fence  = true;
                    } catch (...) {
                        d.unsafe_need_device_fence = true;
                    }
                    if (d.drain_unsafe != nullptr) d.drain_unsafe->store(true, std::memory_order_release);
                    q4g_record_first_fault("release_all:DeviceSynchronize", static_cast<int>(dse),
                                           Q4G(GetErrorString)(dse));
                }
                continue;
            }
            for (int k = 0; k < q4_n_queues; ++k) {
                q4g_stream_t s = d.q[k];
                if (s != nullptr) {
                    const q4g_error_t se =
                        q4g_ctx_is_stream_delayed(s) ? Q4G(ErrorNotReady) : Q4G(StreamSynchronize)(s);
                    if (se != Q4G(Success)) {
                        all_streams_synced = false;
                        if (di < 64u) failed_q_mask[di] |= (1u << (unsigned) k);
                        try {
                            std::lock_guard<std::mutex> dlk(unsafe_deps_mu);
                            d.unsafe_queues_mask |= (1u << (unsigned) k);
                        } catch (...) {
                            d.unsafe_need_device_fence = true;
                        }
                        if (d.drain_unsafe != nullptr) d.drain_unsafe->store(true, std::memory_order_release);
                        q4g_record_first_fault("release_all:StreamSynchronize", static_cast<int>(se),
                                               Q4G(GetErrorString)(se));
                    }
                }
            }
        }
        auto saved_q_ptr = [&](int dev) noexcept -> const q4g_stream_t * {
            return (dev >= 0 && dev < 64) ? saved_q[(size_t) dev] : nullptr;
        };
        auto failed_q_for = [&](int dev) noexcept -> uint32_t {
            return (dev >= 0 && dev < 64) ? failed_q_mask[(size_t) dev] : kAllQueuesMask;
        };
        for (graph_entry & g : graphs) {
            if (g.x != nullptr) {
                if (g.dev >= 0 && g.dev < (int) devs.size() && is_dev_unsafe(g.dev)) {
                    if (g.qnode != nullptr) {
                        attach_dev_watches(g.qnode, g.dev, saved_q_ptr(g.dev), failed_q_for(g.dev));
                        g.qnode->graph_exec = g.x;
                        q4g_quarantine_push_resource_node(g.qnode);
                        g.qnode = nullptr;
                    }
                } else {
                    if (g.dev >= 0 && g.dev < (int) devs.size()) {
                        (void) Q4G(SetDevice)(devs[(size_t) g.dev].rt);
                    }
                    (void) Q4G(GraphExecDestroy)(g.x);
                    delete g.qnode;
                    g.qnode = nullptr;
                }
                g.x = nullptr;
            } else {
                delete g.qnode;
                g.qnode = nullptr;
            }
            g.state.reset();
        }
#if !defined(Q4_GPU_EMU)
        for (auto &m : blobs.images) {
            if (m.dev >= 0 && m.dev < (int) devs.size() && is_dev_unsafe(m.dev)) continue;
            (void) Q4G(SetDevice)(devs[(size_t)m.dev].rt);
            blobs.unload(m.native);
        }
#endif
        for (ev_entry & e : evs) {
            e.graph_state.reset();
            if (e.e != nullptr) {
                if (e.dev >= 0 && e.dev < (int) devs.size() && is_dev_unsafe(e.dev)) {
                    if (e.qnode != nullptr) {
                        attach_dev_watches(e.qnode, e.dev, saved_q_ptr(e.dev), failed_q_for(e.dev));
                        e.qnode->event = e.e;
                        q4g_quarantine_push_resource_node(e.qnode);
                        e.qnode = nullptr;
                    }
                } else {
                    if (e.dev >= 0 && e.dev < (int) devs.size()) {
                        (void) Q4G(SetDevice)(devs[(size_t) e.dev].rt);
                    }
                    (void) Q4G(EventDestroy)(e.e);
                    delete e.qnode;
                    e.qnode = nullptr;
                }
                e.e = nullptr;
            } else {
                delete e.qnode;
                e.qnode = nullptr;
            }
        }
        for (size_t di = 0; di < devs.size(); ++di) {
            dev_ctx &  d      = devs[di];
            const bool unsafe = is_dev_unsafe((int) di);
            (void) Q4G(SetDevice)(d.rt);
            if (unsafe) {
                // R36 / R52: Transfer pre-allocated quarantine nodes with ZERO heap allocations and FULL queue watches.
                auto quarantine_ev = [&](q4g_event_t & ev, q4g_quarantined_resource *& qn) noexcept {
                    if (ev != nullptr) {
                        if (qn != nullptr) {
                            attach_dev_watches(qn, (int) di, saved_q_ptr((int) di), failed_q_for((int) di));
                            qn->event = ev;
                            q4g_quarantine_push_resource_node(qn);
                            qn = nullptr;
                        }
                        ev = nullptr;
                    } else if (qn != nullptr) {
                        delete qn;
                        qn = nullptr;
                    }
                };
                if (d.active_replay != nullptr) {
                    std::lock_guard<std::mutex> elk(d.active_replay->ev_mu);
                    quarantine_ev(d.active_replay->ev, d.active_replay->ev_qnode);
                }
                d.active_replay.reset();
                for (auto & pr : d.pending_replays) {
                    if (pr != nullptr) {
                        std::lock_guard<std::mutex> elk(pr->ev_mu);
                        quarantine_ev(pr->ev, pr->ev_qnode);
                    }
                }
                d.pending_replays.clear();
                for (auto & ie : d.idle_replay_evs) {
                    quarantine_ev(ie.ev, ie.qnode);
                }
                d.idle_replay_evs.clear();
                quarantine_ev(d.join_ev, d.join_ev_qnode);
                for (int sl = 0; sl < 2; ++sl) {
                    quarantine_ev(d.stage_d2h_ev[sl], d.stage_d2h_qnode[sl]);
                    quarantine_ev(d.stage_h2d_ev[sl], d.stage_h2d_qnode[sl]);
                }
                for (int k = 0; k < q4_n_queues; ++k) {
                    if (d.q[k] != nullptr) {
                        if (d.q_qnode[k] != nullptr) {
                            d.q_qnode[k]->rt_dev = d.rt;
                            d.q_qnode[k]->stream = d.q[k];
                            d.q_qnode[k]->add_watch(d.rt, d.q[k]);
                            q4g_quarantine_push_resource_node(d.q_qnode[k]);
                            d.q_qnode[k] = nullptr;
                        }
                        d.q[k] = nullptr;
                    } else if (d.q_qnode[k] != nullptr) {
                        delete d.q_qnode[k];
                        d.q_qnode[k] = nullptr;
                    }
                }
            } else {
                d.active_replay.reset();
                d.pending_replays.clear();
                for (auto & ie : d.idle_replay_evs) {
                    if (ie.ev != nullptr) {
                        (void) Q4G(EventDestroy)(ie.ev);
                        if (live_private_evs != nullptr) {
                            live_private_evs->fetch_sub(1, std::memory_order_relaxed);
                        }
                        ie.ev = nullptr;
                    }
                    delete ie.qnode;
                    ie.qnode = nullptr;
                }
                d.idle_replay_evs.clear();
                if (d.join_ev != nullptr) {
                    (void) Q4G(EventDestroy)(d.join_ev);
                    if (live_private_evs != nullptr) {
                        live_private_evs->fetch_sub(1, std::memory_order_relaxed);
                    }
                    d.join_ev = nullptr;
                }
                delete d.join_ev_qnode;
                d.join_ev_qnode = nullptr;
                for (int sl = 0; sl < 2; ++sl) {
                    if (d.stage_d2h_ev[sl] != nullptr) {
                        (void) Q4G(EventDestroy)(d.stage_d2h_ev[sl]);
                        d.stage_d2h_ev[sl] = nullptr;
                    }
                    delete d.stage_d2h_qnode[sl];
                    d.stage_d2h_qnode[sl] = nullptr;
                    if (d.stage_h2d_ev[sl] != nullptr) {
                        (void) Q4G(EventDestroy)(d.stage_h2d_ev[sl]);
                        d.stage_h2d_ev[sl] = nullptr;
                    }
                    delete d.stage_h2d_qnode[sl];
                    d.stage_h2d_qnode[sl] = nullptr;
#if defined(_WIN32) && defined(Q4_GPU_HIP) && !defined(Q4_GPU_EMU)
                    if (d.win_stage_buf[sl] != nullptr) {
                        if (!peer_stage_quarantined[sl] && all_streams_synced) {
                            (void) q4g_free_host(d.win_stage_buf[sl]);
                        }
                        d.win_stage_buf[sl] = nullptr;
                    }
#endif
                }
#if defined(_WIN32) && defined(Q4_GPU_HIP) && !defined(Q4_GPU_EMU)
                if (d.win_xdev_copy_buf != nullptr) {
                    if (all_streams_synced) {
                        (void) q4g_free_host(d.win_xdev_copy_buf);
                    }
                    d.win_xdev_copy_buf = nullptr;
                }
                d.win_xdev_copy_cap = 0;
                d.win_stage_bytes   = 0;
#endif
                for (int k = 0; k < q4_n_queues; ++k) {
                    if (d.q[k] != nullptr) {
                        (void) Q4G(StreamDestroy)(d.q[k]);
                        d.q[k] = nullptr;
                    }
                    if (d.q_qnode[k] != nullptr) {
                        delete d.q_qnode[k];
                        d.q_qnode[k] = nullptr;
                    }
                }
            }
            d.replay_armed       = false;
            d.replay_failed      = false;
            d.failed_queues_mask = 0u;
            for (int k = 0; k < q4_n_queues; ++k) {
                d.active_capture_id[k] = 0;
                d.queue_capturing[k]   = false;
                d.capture_peer_gen[k]  = 0;
                d.cap_recorded_evs[k].clear();
            }
        }
        // A03: Never free or drop addresses of a host staging slab whose stream drain failed or was quarantined.
        // Pair BOTH producer (src) and consumer (dst) endpoint streams onto the slab quarantine node!
        for (int sl = 0; sl < 2; ++sl) {
            const bool slab_unsafe = peer_stage_quarantined[sl] || !all_streams_synced ||
                                     (peer_stage_src_dev[sl] >= 0 && is_dev_unsafe(peer_stage_src_dev[sl])) ||
                                     (peer_stage_dst_dev[sl] >= 0 && is_dev_unsafe(peer_stage_dst_dev[sl]));
            if (peer_stage_buf[sl] != nullptr) {
                if (slab_unsafe) {
                    if (peer_stage_qnode[sl] != nullptr) {
                        q4g_quarantined_resource * sqn = peer_stage_qnode[sl];
                        sqn->ptr           = peer_stage_buf[sl];
                        sqn->bytes         = peer_stage_bytes;
                        sqn->kind          = q4_mem::host_pinned;
                        sqn->is_stage_slab = true;
                        const int sdev = peer_stage_src_dev[sl];
                        const int ddev = peer_stage_dst_dev[sl];
                        if (sdev >= 0 && (size_t) sdev < devs.size()) {
                            attach_dev_watches(sqn, sdev, saved_q_ptr(sdev),
                                               failed_q_for(sdev) | (1u << (unsigned) q4_queue_compute));
                        } else if (peer_stage_quarantined[sl] && sqn->watch_count == 0u) {
                            sqn->proof_missing = true;
                        }
                        if (ddev >= 0 && (size_t) ddev < devs.size()) {
                            attach_dev_watches(sqn, ddev, saved_q_ptr(ddev),
                                               failed_q_for(ddev) | (1u << (unsigned) q4_queue_compute));
                        } else if (peer_stage_quarantined[sl] && sqn->watch_count < 2u && !sqn->require_device_fence) {
                            sqn->proof_missing = true;
                        }
                        if (!all_streams_synced) {
                            for (size_t di = 0; di < devs.size(); ++di) {
                                if (is_dev_unsafe((int) di)) {
                                    attach_dev_watches(sqn, (int) di, saved_q_ptr((int) di), failed_q_for((int) di));
                                }
                            }
                        }
                        if (sqn->watch_count == 0u && !sqn->require_device_fence) {
                            sqn->proof_missing = true;
                        }
                        q4g_quarantine_push_resource_node(sqn);
                        peer_stage_qnode[sl] = nullptr;
                    }
                } else {
                    (void) q4g_free_host(peer_stage_buf[sl]);
                    delete peer_stage_qnode[sl];
                    peer_stage_qnode[sl] = nullptr;
                }
            } else if (peer_stage_qnode[sl] != nullptr) {
                delete peer_stage_qnode[sl];
                peer_stage_qnode[sl] = nullptr;
            }
            peer_stage_buf[sl]         = nullptr;
            peer_stage_src_dev[sl]     = -1;
            peer_stage_dst_dev[sl]     = -1;
            peer_stage_busy[sl]        = false;
            peer_stage_quarantined[sl] = false;
        }
        peer_stage_bytes = 0;
        graphs.clear();
        evs.clear();
        // A03 / B03 / R52 / R36: Quarantine any remaining tracked allocations belonging to an unsafe device
        // with EVERY failed queue watch (both compute and copy), AND quarantine portable host allocations
        // (host_pinned / host_mapped / host_registered) against EVERY unsafe device in the context!
        const bool any_unsafe_host = !all_streams_synced || any_dev_unsafe();
        auto quarantine_alloc_entry = [&](uint64_t addr, alloc_entry & ae, bool all_unsafe_devs) noexcept {
            if (ae.qnode == nullptr) return;
            if (all_unsafe_devs) {
                ae.qnode->rt_dev = (ae.dev >= 0 && ae.dev < (int) devs.size()) ? devs[(size_t) ae.dev].rt : -1;
                bool attached = false;
                for (size_t di = 0; di < devs.size(); ++di) {
                    if (is_dev_unsafe((int) di) || failed_q_for((int) di) != 0u) {
                        attach_dev_watches(ae.qnode, (int) di, saved_q_ptr((int) di), failed_q_for((int) di),
                                           /*set_primary_rt_dev=*/false);
                        attached = true;
                    }
                }
                if (!attached || (ae.qnode->watch_count == 0u && !ae.qnode->require_device_fence)) {
                    ae.qnode->proof_missing = true;
                }
            } else {
                attach_dev_watches(ae.qnode, ae.dev, saved_q_ptr(ae.dev), failed_q_for(ae.dev));
            }
            ae.qnode->ptr              = ae.registered_base ? ae.registered_base
                                                            : reinterpret_cast<void *>(static_cast<uintptr_t>(addr));
            ae.qnode->bytes            = ae.end > static_cast<uintptr_t>(addr)
                                             ? (size_t) (ae.end - static_cast<uintptr_t>(addr))
                                             : 0u;
            ae.qnode->nostall_bytes    = ae.nostall_bytes;
            ae.qnode->nostall_counted  = ae.nostall_counted;
            ae.qnode->kind             = ae.kind;
            ae.qnode->is_registered_kv = (ae.registered_base != nullptr);
            q4g_quarantine_push_resource_node(ae.qnode);
            ae.qnode = nullptr;
        };
        for (auto it = allocs.begin(); it != allocs.end();) {
            auto       entry      = *it++;
            const bool dev_unsafe =
                entry.second.dev >= 0 && entry.second.dev < (int) devs.size() && is_dev_unsafe(entry.second.dev);
            const bool portable_host = is_portable_host_kind(entry.second.kind);
            if (dev_unsafe || (portable_host && any_unsafe_host)) {
                quarantine_alloc_entry(entry.first, entry.second, portable_host && any_unsafe_host);
                allocs.erase(entry.first);
                continue;
            }
#if defined(Q4_GPU_CUDA)
            if (entry.second.registered_base) {
                try {
                    use(entry.second.dev);
                    release_registered(reinterpret_cast<void *>(static_cast<uintptr_t>(entry.first)), entry.second.dev);
                } catch (const std::exception & e) {
                    std::fprintf(stderr, "maya-qwen4moe: retaining registered KV allocation until process exit: %s\n",
                                 e.what());
                }
                continue;
            }
#    if defined(__linux__) && !defined(Q4_GPU_EMU)
            if (entry.second.nostall_bytes > 0) {
                void * ptr = reinterpret_cast<void *>(static_cast<uintptr_t>(entry.first));
                (void) Q4G(SetDevice)(devs[(size_t) entry.second.dev].rt);
                const q4g_error_t ue = Q4G(HostUnregister)(ptr);
                if (ue == Q4G(Success)) {
                    ::munmap(ptr, entry.second.nostall_bytes);
                    if (entry.second.nostall_counted) {
                        g_nostall_live_bytes.fetch_sub(entry.second.nostall_bytes, std::memory_order_relaxed);
                    }
                    delete entry.second.qnode;
                    if (entry.second.on_reclaimed != nullptr) {
                        entry.second.on_reclaimed(entry.second.on_reclaimed_user);
                    }
                } else {
                    // R52: NEVER munmap pages if HostUnregister failed! Retain in quarantine permanently.
                    (void) Q4G(GetLastError)();
                    if (entry.second.qnode != nullptr) {
                        entry.second.qnode->rt_dev          = devs[(size_t) entry.second.dev].rt;
                        entry.second.qnode->ptr             = ptr;
                        entry.second.qnode->bytes           = entry.second.nostall_bytes;
                        entry.second.qnode->nostall_bytes   = entry.second.nostall_bytes;
                        entry.second.qnode->nostall_counted = entry.second.nostall_counted;
                        entry.second.qnode->kind            = entry.second.kind;
                        entry.second.qnode->proof_missing   = true;
                        q4g_quarantine_push_resource_node(entry.second.qnode);
                        entry.second.qnode = nullptr;
                    }
                }
                allocs.erase(entry.first);
                continue;
            }
#    endif
#endif
            // R36: On a safe device, also release any remaining tracked device/pinned/mapped allocation instead of
            // silently erasing its record and leaking the native pointer.
            void *      ptr = reinterpret_cast<void *>(static_cast<uintptr_t>(entry.first));
            q4g_error_t fe  = Q4G(Success);
            if (ptr != nullptr) {
                if (entry.second.dev >= 0 && entry.second.dev < (int) devs.size()) {
                    (void) Q4G(SetDevice)(devs[(size_t) entry.second.dev].rt);
                }
                if (entry.second.kind == q4_mem::device) {
                    fe = Q4G(Free)(ptr);
                } else if (entry.second.kind == q4_mem::host_pinned || entry.second.kind == q4_mem::host_mapped) {
                    fe = q4g_free_host(ptr);
                }
            }
            delete entry.second.qnode;
            allocs.erase(entry.first);
            if (fe == Q4G(Success) && entry.second.on_reclaimed != nullptr) {
                entry.second.on_reclaimed(entry.second.on_reclaimed_user);
            }
        }
        // R47: Also drain any allocations stranded in retiring_allocs.
        for (auto it = retiring_allocs.begin(); it != retiring_allocs.end();) {
            auto       entry      = *it++;
            const bool dev_unsafe =
                entry.second.dev >= 0 && entry.second.dev < (int) devs.size() && is_dev_unsafe(entry.second.dev);
            const bool portable_host = is_portable_host_kind(entry.second.kind);
            if (dev_unsafe || (portable_host && any_unsafe_host)) {
                quarantine_alloc_entry(static_cast<uint64_t>(entry.second.base), entry.second,
                                       portable_host && any_unsafe_host);
            } else {
                delete entry.second.qnode;
            }
            retiring_allocs.erase(entry.first);
        }
        (void) Q4G(GetLastError)();
    }
};

q4g_ops_base::q4g_ops_base(const std::vector<int> & devices) : p_(new impl) {
    int n_rt = 0;
    Q4G_CTX(Q4G(GetDeviceCount)(&n_rt));
    std::vector<int> ids = devices;
    if (ids.empty()) {
        for (int i = 0; i < n_rt; ++i) {
            ids.push_back(i);
        }
    }
    if (ids.empty()) {
        throw q4::error(std::string("q4g_ctx: no ") + Q4_GPU_BACKEND + " device");
    }
    for (size_t i = 0; i < ids.size(); ++i) {
        if (ids[i] < 0 || ids[i] >= n_rt || std::count(ids.begin(), ids.end(), ids[i]) != 1) {
            throw q4::error("q4g_ctx: device " + std::to_string(ids[i]) + " is not available (the runtime has " +
                            std::to_string(n_rt) + ")");
        }
    }
    try {
        p_->ctx_gen       = q4g_peer_context_generation();
        p_->peer_disabled = q4g_peer_disabled_by_env();
        p_->devs.resize(ids.size());
        p_->ev_idle.resize(ids.size());
        p_->ev_cap_held.resize(ids.size());
        for (size_t i = 0; i < ids.size(); ++i) {
            impl::dev_ctx & d = p_->devs[i];
            d.rt              = ids[i];
            d.replay_mu       = std::make_unique<std::mutex>();
            d.drain_unsafe    = std::make_unique<std::atomic<bool>>(false);
            d.idle_replay_evs.reserve(16u);
            d.pending_replays.reserve(16u);
            for (int k = 0; k < q4_n_queues; ++k) {
                d.q_qnode[k] = new q4g_quarantined_resource{};
                d.cap_recorded_evs[k].reserve(16u);
            }
            p_->use((int) i);
            q4g_device_info gi;
            q4g_device_prop_t pr{};
            try {
                gi = q4g_query_device(d.rt);
            } catch (const std::exception & ex) {
                throw q4::error(std::string("q4g_ctx: ") + ex.what());
            }
            Q4G_CTX(Q4G(GetDeviceProperties)(&pr, d.rt));
            q4_dev_info & di = d.info;
            di.index         = (int) i;
            di.backend       = Q4_GPU_BACKEND;
            di.name          = gi.name;
            di.arch          = gi.arch;
            di.warp          = gi.warp;
            di.n_cu          = gi.n_sm;
            di.mem_total     = gi.total_mem;
            di.max_alloc     = gi.total_mem;
            di.integrated    = gi.integrated;
            di.graphs        = true;
            di.lds_max       = gi.smem_per_block;
            di.cc            = gi.cc;
            di.smem_per_sm   = gi.smem_per_sm;
            di.smem_optin    = gi.smem_optin;
            di.l2_bytes      = gi.l2_bytes;
#if defined(Q4_GPU_HIP) && !defined(Q4_GPU_EMU)
            di.clock_khz     = pr.clockRate > 0 ? (uint32_t) pr.clockRate : 0u;
#if defined(_WIN32)
            std::memcpy(d.win_luid, pr.luid, sizeof(d.win_luid));
#endif
#endif
            di.caps          = gi.caps;
            set_caps(di, pr.major, pr.minor);
#if !defined(Q4_GPU_EMU)
            {
                char pbuf[32];
                std::snprintf(pbuf, sizeof pbuf, "%04x:%02x:%02x.0", (unsigned) pr.pciDomainID,
                              (unsigned) pr.pciBusID, (unsigned) pr.pciDeviceID);
                di.pci = pbuf;
            }
#endif
#if defined(__linux__) && !defined(Q4_GPU_EMU)
            char pci[64];
            std::snprintf(pci, sizeof pci, "/sys/bus/pci/devices/%04x:%02x:%02x.0/", (unsigned) pr.pciDomainID,
                          (unsigned) pr.pciBusID, (unsigned) pr.pciDeviceID);
            d.sysfs = pci;
#endif
            for (int k = 0; k < q4_n_queues; ++k) {
                Q4G_CTX(Q4G(StreamCreateWithFlags)(&d.q[k], Q4G(StreamNonBlocking)));
            }
#if defined(_WIN32) && defined(Q4_GPU_HIP) && !defined(Q4_GPU_EMU)
            // Pre-allocate each adapter's own 4 MiB WDDM aperture staging buffer at context creation so
            // post-idle pageable (e.g. upload_pages_dev std::vector) and cross-device host_pinned copies
            // bounce via explicit MemcpyHostToDevice/MemcpyDeviceToHost without lazy hipHostMalloc churn.
            d.win_xdev_copy_mu = std::make_unique<std::mutex>();
            {
                static constexpr size_t k_win_init_stage_bytes = 4ull << 20;
                void * stage_alloc = nullptr;
                if (q4g_malloc_host(&stage_alloc, k_win_init_stage_bytes) == Q4G(Success) && stage_alloc != nullptr) {
                    d.win_xdev_copy_buf = stage_alloc;
                    d.win_xdev_copy_cap = k_win_init_stage_bytes;
                } else {
                    (void) Q4G(GetLastError)();
                }
            }
#endif

            // the probe: the warp the kernels were compiled for must be the device's, plus compiled ISA feature bits
            int * dout = nullptr;
            Q4G_CTX(Q4G(Malloc)(reinterpret_cast<void **>(&dout), 3 * sizeof(int)));
            int  hout[3] = { 0, 0, 0 };
            auto probe   = [&] {
                Q4G_CTX(Q4G(MemsetAsync)(dout, 0, 3 * sizeof(int), d.q[q4_queue_compute]));
                Q4_LAUNCH(q4g_probe_kernel, dim3(1), dim3(64), 0, d.q[q4_queue_compute], dout);
                Q4G_CTX(Q4G(GetLastError)());
                Q4G_CTX(Q4G(MemcpyAsync)(hout, dout, sizeof hout, Q4G(MemcpyDeviceToHost), d.q[q4_queue_compute]));
                Q4G_CTX(Q4G(StreamSynchronize)(d.q[q4_queue_compute]));
            };
            try {
                probe();
            } catch (...) {
                (void) Q4G(Free)(dout);
                throw;
            }
            Q4G_CTX(Q4G(Free)(dout));
            if (hout[0] != hout[1] || hout[1] != di.warp) {
                throw q4::error("q4g_ctx: device " + std::to_string(d.rt) + " (" + di.name + ", " + di.arch +
                                ") runs warps of " + std::to_string(hout[1]) + " (reported " + std::to_string(di.warp) +
                                "), the kernels were built for " + std::to_string(hout[0]) +
                                ": rebuild for this architecture without a wave64 override");
            }
#if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU)
            q4g_cuda_record_probe_isa_bits(d.rt, hout[2]);
            di.caps.has_hmma884  = (di.cc >= 70 && di.cc < 75) && ((hout[2] & q4g_probe_isa_hmma884) != 0);
            di.caps.has_hmma1688 = (di.cc >= 75 && di.cc < 80) && ((hout[2] & q4g_probe_isa_hmma1688) != 0);
#endif
        }
#if defined(Q4_GPU_HIP) && !defined(Q4_GPU_EMU)
        // For heterogeneous HIP multi-GPU sets, measure each device's actual memory read bandwidth once (~1-2 ms
        // total) so the layer splitter adapts dynamically to the host's hardware without hardcoded device constants.
        if (ids.size() > 1) {
            bool hetero = false;
            for (size_t i = 1; i < ids.size(); ++i) {
                const q4_dev_info & a = p_->devs[0].info;
                const q4_dev_info & b = p_->devs[i].info;
                if (a.integrated != b.integrated || a.arch != b.arch || a.caps.hw_n_cu != b.caps.hw_n_cu ||
                    a.mem_total != b.mem_total) {
                    hetero = true;
                    break;
                }
            }
            if (hetero) {
                for (size_t i = 0; i < ids.size(); ++i) {
                    impl::dev_ctx & d = p_->devs[i];
                    p_->use((int) i);
                    // Exceed on-chip LLC so the probe measures true main-memory / VRAM bandwidth, not cache.
                    const size_t llc        = d.info.caps.cache_bytes();
                    const size_t k_bw_bytes = std::min<size_t>(std::max<size_t>(64ull << 20, llc * 2u), 256ull << 20);
                    const size_t k_bw_n4    = k_bw_bytes / sizeof(uint4);
                    uint4 * dbuf = nullptr;
                    float * dout = nullptr;
                    if (Q4G(Malloc)(reinterpret_cast<void **>(&dbuf), k_bw_bytes) == Q4G(Success) &&
                        Q4G(Malloc)(reinterpret_cast<void **>(&dout), 256 * sizeof(float)) == Q4G(Success)) {
                        (void) Q4G(MemsetAsync)(dbuf, 0, k_bw_bytes, d.q[q4_queue_compute]);
                        const dim3 grid(std::max(1, d.info.caps.sched_units() * 4));
                        const dim3 block(256);
                        // Warm up long enough for discrete eGPUs to leave idle P-state clocks (~10-15 ms).
                        for (int w = 0; w < 12; ++w) {
                            Q4_LAUNCH(q4g_hip_bw_probe_kernel, grid, block, 0, d.q[q4_queue_compute], dout, dbuf,
                                      k_bw_n4);
                        }
                        (void) Q4G(StreamSynchronize)(d.q[q4_queue_compute]);
                        const auto t0 = std::chrono::steady_clock::now();
                        constexpr int k_iters = 16;
                        for (int it = 0; it < k_iters; ++it) {
                            Q4_LAUNCH(q4g_hip_bw_probe_kernel, grid, block, 0, d.q[q4_queue_compute], dout, dbuf,
                                      k_bw_n4);
                        }
                        if (Q4G(StreamSynchronize)(d.q[q4_queue_compute]) == Q4G(Success)) {
                            const double sec =
                                std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
                            if (sec > 1e-7) {
                                d.info.measured_bw_gbps = ((double) k_bw_bytes * (double) k_iters) / sec / 1e9;
                            }
                        }
                    } else {
                        (void) Q4G(GetLastError)();
                    }
                    if (dout != nullptr) {
                        (void) Q4G(Free)(dout);
                    }
                    if (dbuf != nullptr) {
                        (void) Q4G(Free)(dbuf);
                    }
                }
            }
        }
#endif
        // W2 / #1772: Peer access is probed lazily per directed edge on first copy_peer() rather than an
        // eager N*(N-1) startup probe storm. When MAYA_Q4_GPU_PEER=0/off is active, peer_disabled stays true
        // for this instance so zero DeviceCanAccessPeer/Enable/Disable/probe calls run and live peer mappings
        // owned by other instances in the same process are never disturbed.
    } catch (...) {
        p_->release_all();
        throw;
    }
}

q4g_ops_base::~q4g_ops_base() {
    (void) retry_retained_releases();
    p_->release_all();
}

int q4g_ops_base::n_devices() const {
    return (int) p_->devs.size();
}

q4_dev_info q4g_ops_base::info(int dev) const {
    p_->check_dev(dev);
    q4_dev_info di = p_->devs[(size_t) dev].info;
    p_->use(dev);
    size_t fr = 0, tot = 0;
    Q4G_CTX(Q4G(MemGetInfo)(&fr, &tot));
    di.mem_free = fr;
#if defined(_WIN32) && defined(Q4_GPU_HIP) && !defined(Q4_GPU_EMU)
    if (!di.integrated) {
        uint64_t wddm_free = 0;
        if (q4g_win_dxgi_local_free_bytes(p_->devs[(size_t) dev].rt, p_->devs[(size_t) dev].win_luid,
                                          di.mem_total, di.integrated, wddm_free)) {
            di.mem_free = std::min<uint64_t>(di.mem_free, wddm_free);
        }
    }
#endif
#if !defined(Q4_GPU_EMU)
    // an integrated GPU (a 192 GB gfx1151 with a 512 MiB carve-out: the runtime reports 176 GiB that the GPU may map)
    if (di.integrated) {
        uint64_t carve_free = UINT64_MAX;
        const std::string & sy = p_->devs[(size_t) dev].sysfs;
        uint64_t vt = 0, vu = 0;
        if (!sy.empty() && read_u64(sy + "mem_info_vram_total", vt) && read_u64(sy + "mem_info_vram_used", vu)) {
            carve_free = vt > vu ? vt - vu : 0;
        }
        const q4::os::memory_info mi = q4::os::query_memory();
        const bool helper_attached = p_->devs.size() > 1u;
        di.mem_free = q4g_integrated_free(fr, tot, mi.ram_total, q4::os::usable_ram(mi), carve_free, helper_attached);
    }
#endif
    return di;
}

uint64_t q4g_integrated_free(uint64_t rt_free, uint64_t rt_total, uint64_t ram_total, uint64_t ram_usable,
                             uint64_t carve_free, bool helper_attached) {
    uint64_t keep = helper_attached
                        ? std::max<uint64_t>(16ull << 30, ram_total / 100 * 15)
                        : std::max<uint64_t>(8ull << 30, ram_total / 100 * 8);
    if (const char *env = std::getenv("MAYA_Q4_HOST_RAM_KEEP_GB"); env && env[0]) {
        char *end = nullptr;
        const double gb = std::strtod(env, &end);
        if (end != env && gb >= 0.0 && std::isfinite(gb)) {
            const double bytes_d = gb * static_cast<double>(1ull << 30);
            keep = (bytes_d >= static_cast<double>(UINT64_MAX)) ? UINT64_MAX : static_cast<uint64_t>(bytes_d);
        }
    }
    const uint64_t host = ram_usable > keep ? ram_usable - keep : 0;
    if (carve_free == UINT64_MAX) {
        return rt_total > ram_total ? rt_free : std::min(rt_free, host);
    }
    return std::min(rt_free, carve_free > UINT64_MAX - host ? UINT64_MAX : carve_free + host);
}

void * q4g_ops_base::alloc(int dev, size_t bytes, q4_mem kind) {
    if (p_->peer_quarantined.load(std::memory_order_acquire)) {
        throw q4::error("q4g_ctx: context quarantined after unretired peer copy failure");
    }
    p_->check_healthy(dev);
    p_->use(dev);
    const size_t n = bytes ? bytes : 1;
    void *       p = nullptr;
    q4g_error_t  e = Q4G(Success);
    impl::alloc_entry a;
    a.kind = kind;
    a.dev  = dev;
    std::unique_ptr<q4g_quarantined_resource> qn_guard(new q4g_quarantined_resource{});

    const char * const alloc_fault = std::getenv("MAYA_TEST_Q4G_ALLOC_FAULT");

    // F6.1.2: Size host metadata BEFORE acquiring any native device/pinned/mapped storage so vector growth
    // failure can never leak native pages or mapped-byte counters.
    if (kind != q4_mem::device) {
        if (alloc_fault != nullptr && std::strcmp(alloc_fault, "vec") == 0) {
            throw std::bad_alloc();
        }
        a.pending_sync_epoch.assign(p_->devs.size() * static_cast<size_t>(q4_n_queues), 0u);
    }

    // F6.1.2: Scoped owner guards native pages and mapped-byte charges until map publication succeeds.
    struct NativeAllocGuard {
        void *  ptr             = nullptr;
        q4_mem  kind            = q4_mem::device;
        size_t  nostall_bytes   = 0u;
        bool    nostall_counted = false;
        int     rt_dev          = -1;
        bool    armed           = false;
        ~NativeAllocGuard() noexcept {
            if (!armed || ptr == nullptr) return;
            if (rt_dev >= 0) (void) Q4G(SetDevice)(rt_dev);
            if (kind == q4_mem::device) {
                (void) Q4G(Free)(ptr);
            }
#if defined(__linux__) && defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU)
            else if (nostall_bytes > 0u) {
                if (Q4G(HostUnregister)(ptr) == Q4G(Success)) {
                    ::munmap(ptr, nostall_bytes);
                    if (nostall_counted) {
                        g_nostall_live_bytes.fetch_sub(nostall_bytes, std::memory_order_relaxed);
                    }
                }
            }
#endif
            else {
                (void) q4g_free_host(ptr);
            }
            (void) Q4G(GetLastError)();
        }
    } guard;
    guard.kind   = kind;
    guard.rt_dev = p_->devs[(size_t) dev].rt;
    switch (kind) {
        case q4_mem::device:
            e = Q4G(Malloc)(&p, n);
            break;
        case q4_mem::host_pinned:
#if defined(__linux__) && defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU)
            if (const int ns_mode = q4g_host_alloc_nostall_mode(); ns_mode > 0) {
                const size_t mmap_n = q4g_nostall_align_pages(n);
                void * mp = ::mmap(nullptr, mmap_n, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
                if (mp != MAP_FAILED) {
#    ifdef MADV_NOHUGEPAGE
                    (void) ::madvise(mp, mmap_n, MADV_NOHUGEPAGE);
#    endif
                    const q4g_error_t re =
                        (ns_mode == 2) ? Q4G(ErrorMemoryAllocation)
                                       : Q4G(HostRegister)(mp, mmap_n, Q4G(HostRegisterPortable));
                    if (re == Q4G(Success)) {
                        p                     = mp;
                        a.nostall_bytes       = mmap_n;
                        a.nostall_counted     = true;
                        guard.ptr             = mp;
                        guard.nostall_bytes   = mmap_n;
                        guard.nostall_counted = true;
                        guard.armed           = true;
                        g_nostall_mmap_ok.fetch_add(1, std::memory_order_relaxed);
                        g_nostall_live_bytes.fetch_add(mmap_n, std::memory_order_relaxed);
                        break;
                    }
                    g_nostall_reg_fb.fetch_add(1, std::memory_order_relaxed);
                    (void) Q4G(GetLastError)();
                    ::munmap(mp, mmap_n);
                } else {
                    g_nostall_mmap_fb.fetch_add(1, std::memory_order_relaxed);
                }
            }
#endif
            e = q4g_malloc_host(&p, n);
            break;
        case q4_mem::host_mapped:
#if defined(__linux__) && defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU)
            if (const int ns_mode = q4g_host_alloc_nostall_mode(); ns_mode > 0) {
                const size_t mmap_n = q4g_nostall_align_pages(n);
                void * mp = ::mmap(nullptr, mmap_n, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
                if (mp != MAP_FAILED) {
#    ifdef MADV_NOHUGEPAGE
                    (void) ::madvise(mp, mmap_n, MADV_NOHUGEPAGE);
#    endif
                    if (n >= (16ull << 20)) {
                        const uint64_t nodemask = q4g_numa_interleave_mask();
                        if (nodemask != 0u) {
                            q4g_mbind_interleave_touch(mp, mmap_n, nodemask);
                        }
                    }
                    const q4g_error_t re =
                        (ns_mode == 2)
                            ? Q4G(ErrorMemoryAllocation)
                            : Q4G(HostRegister)(mp, mmap_n, Q4G(HostRegisterMapped) | Q4G(HostRegisterPortable));
                    if (re == Q4G(Success)) {
                        p                     = mp;
                        a.nostall_bytes       = mmap_n;
                        a.nostall_counted     = true;
                        guard.ptr             = mp;
                        guard.nostall_bytes   = mmap_n;
                        guard.nostall_counted = true;
                        guard.armed           = true;
                        g_nostall_mmap_ok.fetch_add(1, std::memory_order_relaxed);
                        g_nostall_live_bytes.fetch_add(mmap_n, std::memory_order_relaxed);
                        break;
                    }
                    g_nostall_reg_fb.fetch_add(1, std::memory_order_relaxed);
                    (void) Q4G(GetLastError)();
                    ::munmap(mp, mmap_n);
                } else {
                    g_nostall_mmap_fb.fetch_add(1, std::memory_order_relaxed);
                }
            } else if (n >= (16ull << 20)) {
                const uint64_t nodemask = q4g_numa_interleave_mask();
                if (nodemask != 0u) {
                    const size_t mmap_n = q4g_nostall_align_pages(n);
                    void * mp = ::mmap(nullptr, mmap_n, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
                    if (mp != MAP_FAILED) {
#    ifdef MADV_NOHUGEPAGE
                        (void) ::madvise(mp, mmap_n, MADV_NOHUGEPAGE);
#    endif
                        q4g_mbind_interleave_touch(mp, mmap_n, nodemask);
                        const q4g_error_t re =
                            Q4G(HostRegister)(mp, mmap_n, Q4G(HostRegisterMapped) | Q4G(HostRegisterPortable));
                        if (re == Q4G(Success)) {
                            p                     = mp;
                            a.nostall_bytes       = mmap_n;
                            a.nostall_counted     = false;
                            guard.ptr             = mp;
                            guard.nostall_bytes   = mmap_n;
                            guard.nostall_counted = false;
                            guard.armed           = true;
                            break;
                        }
                        (void) Q4G(GetLastError)();
                        ::munmap(mp, mmap_n);
                    }
                }
            }
#endif
            e = q4g_malloc_host_mapped(&p, n);
            break;
        case q4_mem::host_registered:
#if defined(Q4_GPU_CUDA)
            // Reserve the tracking node before registration. Use the host key until the alias is known.
            a.registered_base = ::operator new(n, impl::kv_alignment);
            a.qnode = qn_guard.release();
            try {
                if (alloc_fault != nullptr && std::strcmp(alloc_fault, "reg_map") == 0) {
                    throw std::bad_alloc();
                }
                std::lock_guard<std::mutex> lk(p_->mu);
                a.alloc_id = p_->next_alloc_id++;
                p_->allocs.emplace(static_cast<uint64_t>(reinterpret_cast<uintptr_t>(a.registered_base)), std::move(a));
            } catch (...) {
                delete a.qnode;
                ::operator delete(a.registered_base, impl::kv_alignment);
                throw;
            }
            e = Q4G(HostRegister)(a.registered_base, n, Q4G(HostRegisterMapped) | Q4G(HostRegisterPortable));
            if (e != Q4G(Success)) {
                q4g_quarantined_resource * qn_del = nullptr;
                {
                    std::lock_guard<std::mutex> lk(p_->mu);
                    auto it = p_->allocs.find(static_cast<uint64_t>(reinterpret_cast<uintptr_t>(a.registered_base)));
                    if (it != p_->allocs.end()) {
                        qn_del = it->second.qnode;
                        p_->allocs.erase(it);
                    }
                }
                delete qn_del;
                ::operator delete(a.registered_base, impl::kv_alignment);
                (void) Q4G(GetLastError)();
                ctx_fail("KV host registration", e);
            }
            e = q4g_host_device_ptr(&p, a.registered_base);
            if (e != Q4G(Success) || !p) {
                p_->release_registered(a.registered_base, dev);
                ctx_fail("KV host mapping", e);
            }
            {
                std::lock_guard<std::mutex> lk(p_->mu);
                auto node = p_->allocs.extract(static_cast<uint64_t>(reinterpret_cast<uintptr_t>(a.registered_base)));
                node.key() = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(p));
                node.mapped().base = reinterpret_cast<uintptr_t>(p);
                node.mapped().end = node.mapped().base + n;
                p_->allocs.insert(std::move(node));
            }
            return p;
#else
            throw q4::error("q4g_ctx: registered KV backing requires CUDA");
#endif
    }
    if (e != Q4G(Success) || p == nullptr) {
        (void) Q4G(GetLastError)();
        throw q4::error("q4g_ctx: out of memory: " + std::to_string(bytes) + " bytes of " +
                        (kind == q4_mem::device ? "device" : kind == q4_mem::host_pinned ? "pinned" : "mapped") +
                        " memory on device " + std::to_string(dev) + " (" + p_->devs[(size_t) dev].info.name +
                        "): " + Q4G(GetErrorString)(e));
    }
    guard.ptr   = p;
    guard.armed = true;
    a.base      = reinterpret_cast<uintptr_t>(p);
    a.end       = reinterpret_cast<uintptr_t>(p) + n;
    a.kind      = kind;
    a.dev       = dev;
    {
        if (alloc_fault != nullptr && std::strcmp(alloc_fault, "map") == 0) {
            throw std::bad_alloc();
        }
        std::lock_guard<std::mutex> lk(p_->mu);
        a.alloc_id = p_->next_alloc_id++;
        a.qnode    = qn_guard.release();
        try {
            p_->allocs.insert_or_assign(static_cast<uint64_t>(reinterpret_cast<uintptr_t>(p)), std::move(a));
        } catch (...) {
            delete a.qnode;
            a.qnode = nullptr;
            throw;
        }
    }
    guard.armed = false;
    return p;
}

q4_release_outcome q4g_ops_base::release_checked(int dev, void * p, q4_mem kind,
                                                 std::string * err_out) noexcept {
    if (err_out != nullptr) {
        err_out->clear();
    }
    if (p == nullptr) {
        return {true, false};
    }
    if (p_->peer_quarantined.load(std::memory_order_acquire)) {
        if (err_out != nullptr) {
            try { *err_out = "q4g_ctx: context quarantined; refusing live buffer release/reuse"; } catch (...) {}
        }
        return {false, true};
    }
    if (dev < 0 || dev >= (int) p_->devs.size()) {
        if (err_out != nullptr) {
            try { *err_out = "q4g_ctx: no device " + std::to_string(dev); } catch (...) {}
        }
        return {false, true};
    }
    const q4g_error_t sde = Q4G(SetDevice)(p_->devs[(size_t) dev].rt);
    if (sde != Q4G(Success)) {
        (void) Q4G(GetLastError)();
        if (err_out != nullptr) {
            try { *err_out = std::string("q4g_ctx: SetDevice: ") + Q4G(GetErrorString)(sde); } catch (...) {}
        }
        return {false, true};
    }
    const char * const free_fault = std::getenv("MAYA_TEST_Q4G_FREE_FAIL");
    if (free_fault != nullptr && free_fault[0] == '1' && free_fault[1] == '\0') {
        if (err_out != nullptr) {
            try { *err_out = "q4g_ctx: injected native free failure"; } catch (...) {}
        }
        return {false, true};
    }
    const bool portable_host = impl::is_portable_host_kind(kind);
    const bool dev_unsafe    = p_->is_dev_unsafe(dev);
    const bool host_unsafe   = portable_host && p_->any_dev_unsafe();
#if defined(Q4_GPU_CUDA)
    if (kind == q4_mem::host_registered) {
        bool cb_invoked = false;
        const bool ok   = p_->release_registered_checked(p, dev, err_out, &cb_invoked);
        return {ok, !ok, cb_invoked};
    }
#endif
    const uint64_t addr_key = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(p));
    if (dev_unsafe || host_unsafe) {
        // A03 / R36 / R52: Transfer pre-allocated quarantine node without heap allocation; never free live unsafe memory.
        q4g_quarantined_resource * qn              = nullptr;
        size_t                     bytes           = 0;
        size_t                     nostall_bytes   = 0;
        bool                       nostall_counted = false;
        {
            std::lock_guard<std::mutex> lk(p_->mu);
            const auto it = p_->allocs.find(addr_key);
            if (it != p_->allocs.end()) {
                qn               = it->second.qnode;
                bytes            = it->second.end > static_cast<uintptr_t>(it->first)
                                       ? (size_t) (it->second.end - static_cast<uintptr_t>(it->first))
                                       : 0u;
                nostall_bytes    = it->second.nostall_bytes;
                nostall_counted  = it->second.nostall_counted;
                it->second.qnode = nullptr;
                p_->allocs.erase(it);
            }
        }
        if (qn != nullptr) {
            if (host_unsafe) {
                p_->attach_portable_host_watches_live(qn, dev);
            } else {
                p_->attach_dev_watches(qn, dev, p_->devs[(size_t) dev].q);
            }
            qn->ptr             = p;
            qn->bytes           = bytes;
            qn->nostall_bytes   = nostall_bytes;
            qn->nostall_counted = nostall_counted;
            qn->kind            = kind;
            q4g_quarantine_push_resource_node(qn);
        }
        return {true, false, false};
    }
    // R36 / R47: Move this exact allocation into retiring_allocs via zero-allocation C++17 std::map::extract
    // + node-handle insertion BEFORE releasing p_->mu and calling native Free!
    uint64_t retiring_id     = 0u;
#if defined(__linux__) && defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU)
    size_t   nostall_bytes   = 0u;
    bool     nostall_counted = false;
#endif
    {
        std::lock_guard<std::mutex> lk(p_->mu);
        const auto it = p_->allocs.find(addr_key);
        if (it != p_->allocs.end()) {
            retiring_id     = it->second.alloc_id;
#if defined(__linux__) && defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU)
            nostall_bytes   = it->second.nostall_bytes;
            nostall_counted = it->second.nostall_counted;
#endif
            auto nh       = p_->allocs.extract(it);
            nh.key()      = retiring_id;
            p_->retiring_allocs.insert(std::move(nh));
        }
    }
    q4g_error_t fe = Q4G(Success);
    if (g_ctx_fail_free_once.exchange(false, std::memory_order_acq_rel)) {
        fe = Q4G(ErrorInvalidValue);
    } else if (kind == q4_mem::device) {
        fe = Q4G(Free)(p);
#if defined(__linux__) && defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU)
    } else if (nostall_bytes > 0u) {
        fe = Q4G(HostUnregister)(p);
        if (fe == Q4G(Success)) {
            ::munmap(p, nostall_bytes);
            if (nostall_counted) {
                g_nostall_live_bytes.fetch_sub(nostall_bytes, std::memory_order_relaxed);
            }
        }
#endif
    } else {
#if defined(__linux__) && defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU)
        (void) nostall_bytes;
        (void) nostall_counted;
#endif
        fe = q4g_free_host(p);
    }
    if (fe != Q4G(Success)) {
        (void) Q4G(GetLastError)();
        // R36 / R47 / A09: Restore ownership to p_->allocs via zero-allocation extract/insert so rollback
        // can NEVER throw std::bad_alloc or lose ownership, AND adopt_deferred_release() can still find it!
        if (retiring_id != 0u) {
            std::lock_guard<std::mutex> lk(p_->mu);
            const auto rit = p_->retiring_allocs.find(retiring_id);
            if (rit != p_->retiring_allocs.end() && p_->allocs.find(addr_key) == p_->allocs.end()) {
                auto nh  = p_->retiring_allocs.extract(rit);
                nh.key() = addr_key;
                p_->allocs.insert(std::move(nh));
            }
        }
        if (err_out != nullptr) {
            try { *err_out = std::string("q4g_ctx: free failed: ") + Q4G(GetErrorString)(fe); } catch (...) {}
        }
        return {false, true, false};
    }
    // R47: Optional post-free test hook fires AFTER native free (when the runtime may reuse address p)
    // and BEFORE retiring_allocs[retiring_id] cleanup.
    {
        q4g_ctx_test_hook_fn hook = nullptr;
        void *               ud   = nullptr;
        {
            std::lock_guard<std::mutex> hlk(g_ctx_launch_hook_mu);
            hook = g_ctx_post_free_hook;
            ud   = g_ctx_post_free_hook_ud;
        }
        if (hook != nullptr) {
            hook(dev, static_cast<int>(kind), ud);
        }
    }
    q4g_quarantined_resource * qn                       = nullptr;
    void                     (*on_reclaimed)(void *) noexcept = nullptr;
    void *                     on_reclaimed_user        = nullptr;
    if (retiring_id != 0u) {
        std::lock_guard<std::mutex> lk(p_->mu);
        const auto rit = p_->retiring_allocs.find(retiring_id);
        if (rit != p_->retiring_allocs.end()) {
            qn                = rit->second.qnode;
            on_reclaimed      = rit->second.on_reclaimed;
            on_reclaimed_user = rit->second.on_reclaimed_user;
            p_->retiring_allocs.erase(rit);
        }
    }
    delete qn;
    bool cb_invoked = false;
    if (on_reclaimed != nullptr) {
        on_reclaimed(on_reclaimed_user);
        cb_invoked = true;
    }
    return {true, false, cb_invoked};
}

void q4g_ops_base::release(int dev, void * p, q4_mem kind) {
    if (p == nullptr) {
        return;
    }
    std::string              err;
    const q4_release_outcome r = release_checked(dev, p, kind, &err);
    if (!r.freed || r.had_error) {
        throw q4::error(!err.empty() ? err : "q4g_ctx: release failed");
    }
}

bool q4g_ops_base::adopt_deferred_release(int dev, void * p, q4_mem kind,
                                          maya_reclaim_cb_v1 on_reclaimed, void * user) noexcept {
    if (p == nullptr) {
        return false;
    }
    std::lock_guard<std::mutex> lk(p_->mu);
    const auto it = p_->allocs.find(static_cast<uint64_t>(reinterpret_cast<uintptr_t>(p)));
    if (it == p_->allocs.end() || it->second.dev != dev || it->second.kind != kind) {
        return false;
    }
    if (on_reclaimed != nullptr && it->second.on_reclaimed == nullptr) {
        it->second.on_reclaimed      = on_reclaimed;
        it->second.on_reclaimed_user = user;
    }
    return true;
}

void * q4g_ops_base::mapped_host_base(void * mapping) const {
    std::lock_guard<std::mutex> lk(p_->mu);
    const auto it = p_->allocs.find(static_cast<uint64_t>(reinterpret_cast<uintptr_t>(mapping)));
    if (it == p_->allocs.end()) throw q4::error("KV DMA: unknown host mapping");
    return it->second.registered_base ? it->second.registered_base : mapping;
}

void q4g_ops_base::copy(const q4_launch & l, void * dst, const void * src, size_t n) {
    if (n == 0) {
        return;
    }
    const q4g_stream_t s      = p_->native(l);
    const bool         in_cap = impl::capturing(s);

    // R1.1: Prepare any host shadow buffers BEFORE device submission and verify source queue ordering
    // so allocation failures never leave half-initialized shadow state or bypass HIP pageable waits.
    const uintptr_t da = reinterpret_cast<uintptr_t>(dst);
    const uintptr_t sa = reinterpret_cast<uintptr_t>(src);
#if !defined(Q4_GPU_CUDA)
    bool            dst_pageable      = true;
#endif
#if defined(_WIN32) && defined(Q4_GPU_HIP) && !defined(Q4_GPU_EMU)
    bool            win_xdev_pinned   = false;
    bool            win_xdev_synced   = false;
    bool            win_dst_is_dev    = false;
    bool            win_src_is_dev    = false;
    std::mutex *    win_copy_mu_ptr   = nullptr;
#endif
    bool            src_pageable      = true;
    bool            dst_small_dev     = false;
    size_t          dst_total         = 0u;
    bool            src_verified_host = false;
    bool            need_alloc_shadow = false;
    {
        std::lock_guard<std::mutex> lk(p_->mu);
        auto dit = p_->allocs.upper_bound(da);
        if (dit != p_->allocs.begin()) {
            --dit;
            if (da < dit->second.end) {
#if !defined(Q4_GPU_CUDA)
                dst_pageable = false;
#if defined(_WIN32) && defined(Q4_GPU_HIP) && !defined(Q4_GPU_EMU)
                if (dit->second.kind == q4_mem::host_pinned && dit->second.dev != l.dev) {
                    win_xdev_pinned = true;
                }
                if (dit->second.kind == q4_mem::device) {
                    win_dst_is_dev = true;
                }
#endif
#endif
                if (dit->second.kind == q4_mem::device) {
                    const size_t total = static_cast<size_t>(dit->second.end - dit->first);
                    if (total <= impl::k_shadow_max_bytes) {
                        dst_small_dev = true;
                        dst_total     = total;
                        if (dit->second.shadow.size() != total || dit->second.shadow_known.size() != total) {
                            need_alloc_shadow = true;
                        }
                    }
                }
            }
        }
        auto sit = p_->allocs.upper_bound(sa);
        if (sit != p_->allocs.begin()) {
            --sit;
            if (sa < sit->second.end) {
                src_pageable = false;
#if defined(_WIN32) && defined(Q4_GPU_HIP) && !defined(Q4_GPU_EMU)
                if (sit->second.kind == q4_mem::host_pinned && sit->second.dev != l.dev) {
                    win_xdev_pinned = true;
                }
                if (sit->second.kind == q4_mem::device) {
                    win_src_is_dev = true;
                }
#endif
                if (!in_cap && sit->second.kind == q4_mem::host_pinned) {
                    // R1.1: Pinned host memory is verified only if EVERY queue that wrote it has synced past its write.
                    src_verified_host = !p_->host_write_pending_locked(sit->second);
                }
                // host_mapped / host_registered may be written directly by GPU kernels; device memory is D2D.
                // Both stay unverified (src_verified_host = false).
            }
        }
        if (src_pageable && !in_cap) {
            src_verified_host = true;
        }
#if defined(_WIN32) && defined(Q4_GPU_HIP) && !defined(Q4_GPU_EMU)
        if ((win_xdev_pinned || dst_pageable || src_pageable) && l.dev >= 0 && (size_t) l.dev < p_->devs.size()) {
            auto & dc = p_->devs[(size_t) l.dev];
            if (!dc.win_xdev_copy_mu) {
                dc.win_xdev_copy_mu = std::make_unique<std::mutex>();
            }
            win_copy_mu_ptr = dc.win_xdev_copy_mu.get();
        }
#endif
    }

    std::vector<uint8_t> tmp_shadow;
    std::vector<uint8_t> tmp_known;
    bool                 shadow_oom = false;
    if (dst_small_dev && src_verified_host && need_alloc_shadow) {
        try {
            tmp_shadow.assign(dst_total, 0u);
            tmp_known.assign(dst_total, 0u);
        } catch (const std::bad_alloc &) {
            tmp_shadow.clear();
            tmp_known.clear();
            shadow_oom = true;
        }
    }

#if defined(_WIN32) && defined(Q4_GPU_HIP) && !defined(Q4_GPU_EMU)
    // Windows WDDM AMD HIP eliminates two driver deadlock paths in q4g_ops_base::copy:
    //   1. q4_mem::host_pinned uses hipHostMallocDefault (scoped exclusively to alloc.dev's WDDM aperture).
    //   2. Passing pageable host pointers (e.g. upload_pages_dev std::vector<int32_t>) with hipMemcpyDefault
    //      enters amdhip64's implicit pointer-probe and temporary WDDM host-lock path, which deadlocks inside
    //      D3DKMTWaitForSynchronizationObjectFromCpu on multi-GPU setups after an idle window.
    // Route ALL pageable and cross-device host_pinned H2D/D2H transfers through l.dev's pre-allocated
    // hipHostMallocDefault staging buffer with explicit MemcpyHostToDevice / MemcpyDeviceToHost directions
    // (and pure host memcpy for H2H), and pass explicit MemcpyKind for same-device tracked transfers.
    if (win_xdev_pinned && in_cap) {
        throw q4::error("GPU backend: cross-device host_pinned copy cannot be graph-captured on Windows HIP");
    }
    const bool win_need_host_stage = !in_cap && (win_xdev_pinned || dst_pageable || src_pageable);
    if (win_need_host_stage) {
        if (!win_dst_is_dev && !win_src_is_dev) {
            p_->use(l.dev);
            Q4G_CTX(Q4G(StreamSynchronize)(s));
            if (dst != src) {
                std::memcpy(dst, src, n);
            }
            win_xdev_synced = true;
        } else if (win_copy_mu_ptr != nullptr && (win_dst_is_dev != win_src_is_dev)) {
            static constexpr size_t k_win_xdev_stage_bytes = 4ull << 20;
            std::lock_guard<std::mutex> xlk(*win_copy_mu_ptr);
            auto & dc = p_->devs[(size_t) l.dev];
            if (dc.win_xdev_copy_buf == nullptr) {
                p_->use(l.dev);
                void * stage_alloc = nullptr;
                if (q4g_malloc_host(&stage_alloc, k_win_xdev_stage_bytes) == Q4G(Success) && stage_alloc != nullptr) {
                    dc.win_xdev_copy_buf = stage_alloc;
                    dc.win_xdev_copy_cap = k_win_xdev_stage_bytes;
                } else {
                    (void) Q4G(GetLastError)();
                }
            }
            uint8_t * stage_ptr = static_cast<uint8_t *>(dc.win_xdev_copy_buf);
            size_t    stage_cap = dc.win_xdev_copy_cap;
            if (stage_ptr != nullptr && stage_cap > 0u) {
                for (size_t off = 0; off < n; off += stage_cap) {
                    const size_t len = std::min(n - off, stage_cap);
                    p_->use(l.dev);
                    if (win_dst_is_dev) {
                        std::memcpy(stage_ptr, static_cast<const uint8_t *>(src) + off, len);
                        Q4G_CTX(Q4G(MemcpyAsync)(static_cast<uint8_t *>(dst) + off, stage_ptr, len,
                                                 Q4G(MemcpyHostToDevice), s));
                        Q4G_CTX(Q4G(StreamSynchronize)(s));
                    } else {
                        Q4G_CTX(Q4G(MemcpyAsync)(stage_ptr, static_cast<const uint8_t *>(src) + off, len,
                                                 Q4G(MemcpyDeviceToHost), s));
                        Q4G_CTX(Q4G(StreamSynchronize)(s));
                        std::memcpy(static_cast<uint8_t *>(dst) + off, stage_ptr, len);
                    }
                }
                win_xdev_synced = true;
            } else {
                p_->use(l.dev);
                Q4G_CTX(Q4G(MemcpyAsync)(dst, src, n,
                                         win_dst_is_dev ? Q4G(MemcpyHostToDevice) : Q4G(MemcpyDeviceToHost), s));
            }
        } else {
            p_->use(l.dev);
            const auto win_kind = (win_dst_is_dev && win_src_is_dev) ? Q4G(MemcpyDeviceToDevice)
                                  : win_dst_is_dev                   ? Q4G(MemcpyHostToDevice)
                                  : win_src_is_dev                   ? Q4G(MemcpyDeviceToHost)
                                                                     : Q4G(MemcpyHostToHost);
            Q4G_CTX(Q4G(MemcpyAsync)(dst, src, n, win_kind, s));
        }
    } else if (!in_cap && !win_dst_is_dev && !win_src_is_dev) {
        p_->use(l.dev);
        Q4G_CTX(Q4G(StreamSynchronize)(s));
        if (dst != src) {
            std::memcpy(dst, src, n);
        }
        win_xdev_synced = true;
    } else {
        p_->use(l.dev);
        const auto win_kind = (win_dst_is_dev && win_src_is_dev) ? Q4G(MemcpyDeviceToDevice)
                              : win_dst_is_dev                   ? Q4G(MemcpyHostToDevice)
                              : win_src_is_dev                   ? Q4G(MemcpyDeviceToHost)
                                                                 : Q4G(MemcpyHostToHost);
        Q4G_CTX(Q4G(MemcpyAsync)(dst, src, n, win_kind, s));
    }
#else
    {
        Q4G_CTX(Q4G(MemcpyAsync)(dst, src, n, Q4G(MemcpyDefault), s));
    }
#endif

    // All host metadata updates below are strictly noexcept so HIP pageable sync always executes.
    {
        std::lock_guard<std::mutex> lk(p_->mu);
        auto dit = p_->allocs.upper_bound(da);
        if (dit != p_->allocs.begin()) {
            --dit;
            if (da < dit->second.end) {
                if (in_cap) {
                    p_->record_cap_write_locked(l.dev, l.queue, da, n);
                }
                if (dit->second.kind == q4_mem::host_pinned || dit->second.kind == q4_mem::host_mapped ||
                    dit->second.kind == q4_mem::host_registered) {
                    p_->mark_host_write_locked(dit->second, l.dev, l.queue);
                } else if (dit->second.kind == q4_mem::device) {
                    const size_t total = static_cast<size_t>(dit->second.end - dit->first);
                    if (total <= impl::k_shadow_max_bytes) {
                        const size_t off  = static_cast<size_t>(da - dit->first);
                        const size_t span = std::min(n, total - off);
                        if (shadow_oom) {
                            dit->second.shadow.clear();
                            dit->second.shadow_known.clear();
                        } else if (src_verified_host) {
                            if (dit->second.shadow.size() != total || dit->second.shadow_known.size() != total) {
                                if (tmp_shadow.size() == total && tmp_known.size() == total) {
                                    dit->second.shadow.swap(tmp_shadow);
                                    dit->second.shadow_known.swap(tmp_known);
                                } else {
                                    dit->second.shadow.clear();
                                    dit->second.shadow_known.clear();
                                }
                            }
                            if (dit->second.shadow.size() == total && dit->second.shadow_known.size() == total) {
                                std::memcpy(dit->second.shadow.data() + off, src, span);
                                std::memset(dit->second.shadow_known.data() + off, 1u, span);
                            }
                        } else if (dit->second.shadow.size() != dit->second.shadow_known.size()) {
                            dit->second.shadow.clear();
                            dit->second.shadow_known.clear();
                        } else if (!dit->second.shadow_known.empty() && off + span <= dit->second.shadow_known.size()) {
                            std::memset(dit->second.shadow_known.data() + off, 0u, span);
                        }
                    }
                }
            }
        }
    }
#if !defined(Q4_GPU_CUDA)
    // pageable host memory on either side (q4_dev.h: synchronous). CUDA returns only once a pageable source is staged
    // or a pageable destination is written; HIP documents such a copy as synchronous, which the stream wait makes
    // certain whatever the release does (not yet seen on hardware). The emulation takes this path too.
#if defined(_WIN32) && defined(Q4_GPU_HIP) && !defined(Q4_GPU_EMU)
    if (!win_xdev_synced && (dst_pageable || src_pageable || win_xdev_pinned) && !in_cap) {
#else
    if ((dst_pageable || src_pageable) && !in_cap) {
#endif
        Q4G_CTX(Q4G(StreamSynchronize)(s));
    }
#endif
}

void q4g_ops_base::copy_peer(int dst_dev, void * dst, int src_dev, const void * src, size_t n) {
    if (p_->peer_quarantined.load(std::memory_order_acquire)) {
        throw q4::error("q4g_ctx: context quarantined after unretired peer copy failure");
    }
    p_->check_dev(dst_dev);
    p_->check_dev(src_dev);
    if (n == 0) {
        return;
    }
    const q4_launch    ls{ src_dev, q4_queue_compute };
    const q4_launch    ld{ dst_dev, q4_queue_compute };
    const q4g_stream_t sd = p_->native(ld);
    const q4g_stream_t ss = p_->native(ls);  // the source device is the current one for the copy
    // an event recorded in a capture and waited for outside it (or the other way round) would pull the other device's
    // queue into the capture or break it: a split step copies between its devices' graphs
    if (impl::capturing(ss) || impl::capturing(sd)) {
        throw q4::error("q4g_ctx: copy_peer while a compute queue of device " +
                        std::to_string(impl::capturing(ss) ? src_dev : dst_dev) +
                        " is being captured into a graph (copy between the graphs)");
    }
    // P2.1: Invalidate destination host mirrors and mark pending host writes BEFORE submitting peer transfer
    // so a failed completion event after the copy succeeded cannot leave stale bytes marked current.
    {
        std::lock_guard<std::mutex> lk(p_->mu);
        const uintptr_t da = reinterpret_cast<uintptr_t>(dst);
        p_->invalidate_span_locked(da, n, src_dev, q4_queue_compute);
        if (dst_dev != src_dev) {
            auto it = p_->allocs.upper_bound(static_cast<uint64_t>(da));
            if (it != p_->allocs.begin()) {
                --it;
                if (da < it->second.end &&
                    (it->second.kind == q4_mem::host_pinned || it->second.kind == q4_mem::host_mapped ||
                     it->second.kind == q4_mem::host_registered)) {
                    p_->mark_host_write_locked(it->second, dst_dev, q4_queue_compute);
                }
            }
        }
    }
    if (dst_dev == src_dev) {
        p_->use(src_dev);
        Q4G_CTX(Q4G(MemcpyAsync)(dst, src, n, Q4G(MemcpyDeviceToDevice), ss));
        return;
    }

    const int rt_dst = p_->devs[(size_t) dst_dev].rt;
    const int rt_src = p_->devs[(size_t) src_dev].rt;

    // Lazy directed peer probe + unified registry lookup (W2 / #1772 / B01 / B02 / B03 / R38).
    // Orientation is uniformly (exec_rt_dev = rt_src, remote_rt_dev = rt_dst).
    // Uses ONLY this instance's immutable peer_disabled snapshot (B01).
    bool                     direct_ok      = false;
    uint64_t                 admit_gen      = 0u;
    bool                     from_cache_hit = false;
    q4g_peer_admission_lease peer_lease;
    if (!p_->peer_disabled) {
        q4g_peer_edge_caps caps{};
        if (q4g_peer_get_edge(rt_src, rt_dst, caps) && caps.copy_probed) {
            direct_ok      = caps.copy_ok;
            admit_gen      = caps.ctx_gen;
            from_cache_hit = true;
        } else {
            std::lock_guard<std::mutex> plk(q4g_peer_probe_mutex());
            if (q4g_peer_get_edge(rt_src, rt_dst, caps) && caps.copy_probed) {
                direct_ok      = caps.copy_ok;
                admit_gen      = caps.ctx_gen;
                from_cache_hit = true;
            } else {
                q4g_peer_edge_caps new_caps{};
                new_caps.ctx_gen     = q4g_peer_context_generation();
                new_caps.probed      = true;
                new_caps.copy_probed = true;
                int can = 0;
                q4g_peer_note_diag(1, 0, 0, 0, 0, 0, 0);
                const q4g_error_t ce = Q4G(DeviceCanAccessPeer)(&can, rt_src, rt_dst);
                if (ce != Q4G(Success)) {
                    if (q4g_ctx_is_peer_cap_error(ce)) {
                        (void) Q4G(GetLastError)();
                        can = 0;
                    } else {
                        Q4G_CTX(ce);
                    }
                }
                new_caps.can_access_peer = (can != 0);
                // B02: Hold a peer admission lease across DeviceEnablePeerAccess / probe / DeviceDisablePeerAccess
                // so concurrent invalidation waits for native probe cleanup instead of racing side effects!
                q4g_peer_admission_lease probe_lease;
                if (new_caps.can_access_peer) {
                    probe_lease = q4g_peer_acquire_admission_lease(new_caps.ctx_gen);
                }
                if (new_caps.can_access_peer && probe_lease.ok()) {
                    p_->use(src_dev);
                    q4g_peer_note_diag(0, 1, 0, 0, 0, 0, 0);
                    const q4g_error_t ee           = Q4G(DeviceEnablePeerAccess)(rt_dst, 0);
                    bool              just_enabled = false;
                    bool              enable_ok    = false;
                    if (ee == Q4G(Success)) {
                        just_enabled = true;
                        enable_ok    = true;
                    } else if (ee == Q4G(ErrorPeerAccessAlreadyEnabled)) {
                        (void) Q4G(GetLastError)();
                        (void) q4g_peer_mark_edge_adopted_for_gen(rt_src, rt_dst, new_caps.ctx_gen);
                        new_caps.adopted = true;
                        enable_ok        = true;
                    } else if (q4g_ctx_is_peer_cap_error(ee)) {
                        (void) Q4G(GetLastError)();
                        q4g_peer_note_diag(0, 0, 0, 0, 0, 0, 1);
                    } else {
                        Q4G_CTX(ee);
                    }
                    if (enable_ok) {
                        // B03 / R38: Bounded directed copy probe with typed wait status and RAII-guarded qnode.
                        // Drain caller's in-flight compute streams on BOTH endpoints BEFORE allocating probe
                        // buffers or starting the retirement deadline. Otherwise a long async compute burst
                        // on src_dev (e.g. repeatable pipeline-split prefill) can make implicit cudaMalloc /
                        // cudaHostAlloc synchronization or PCIe bus saturation burn through the 2 s probe
                        // timeout before the 256 KiB probe transfer even starts.
                        const bool forced_probe_fail = q4g_ctx_is_forced_edge_fail(rt_src, rt_dst) ||
                                                       q4g_peer_is_force_copy_fail(rt_src, rt_dst);
                        if (!forced_probe_fail) {
                            p_->use(src_dev);
                            Q4G_CTX(Q4G(StreamSynchronize)(ss));
                            p_->use(dst_dev);
                            Q4G_CTX(Q4G(StreamSynchronize)(sd));
                        }
#if defined(Q4_GPU_EMU)
                        constexpr size_t k_probe_bytes = (size_t) 64u << 10;
#else
                        constexpr size_t k_probe_bytes = (size_t) 256u << 10;
#endif
                        constexpr size_t k_probe_n = k_probe_bytes / sizeof(float);
                        const auto       probe_timeout = std::chrono::milliseconds(q4g_ctx_probe_timeout_ms());
                        auto             deadline      = std::chrono::steady_clock::now() + probe_timeout;
                        const int    probe_fail_mode = g_ctx_fail_probe_wait_mode.load(std::memory_order_acquire);
                        float *      h_pat      = nullptr;
                        float *      h_back     = nullptr;
                        float *      d_psrc     = nullptr;
                        float *      d_pdst     = nullptr;
                        q4g_stream_t s_psrc     = nullptr;
                        q4g_stream_t s_pdst     = nullptr;
                        q4g_event_t  ev_psrc    = nullptr;
                        q4g_event_t  ev_pdst    = nullptr;
                        bool         timed_out  = false;
                        bool         fatal_err  = false;
                        bool         drained_ok = true;
                        // R38: Hold probe quarantine node in std::unique_ptr until intrusive-list transfer.
                        std::unique_ptr<q4g_quarantined_probe_node> qnode(new q4g_quarantined_probe_node{});

                        auto wait_ev = [&](int dev_rt, q4g_event_t ev) noexcept -> q4g_probe_wait_status {
                            if (probe_fail_mode == 1) {
                                fatal_err = true;
                                return q4g_probe_wait_status::FatalError;
                            }
                            if (probe_fail_mode == 2) {
                                timed_out = true;
                                return q4g_probe_wait_status::TimedOut;
                            }
#if defined(Q4_GPU_EMU)
                            (void) dev_rt;
                            (void) ev;
                            if (std::chrono::steady_clock::now() >= deadline) {
                                timed_out = true;
                                return q4g_probe_wait_status::TimedOut;
                            }
                            return q4g_probe_wait_status::Completed;
#else
                            if (Q4G(SetDevice)(dev_rt) != Q4G(Success)) {
                                fatal_err = true;
                                return q4g_probe_wait_status::FatalError;
                            }
                            for (;;) {
                                const q4g_error_t q = Q4G(EventQuery)(ev);
                                if (q == Q4G(Success)) return q4g_probe_wait_status::Completed;
                                if (q != Q4G(ErrorNotReady)) {
                                    fatal_err = true;
                                    return q4g_probe_wait_status::FatalError;
                                }
                                if (std::chrono::steady_clock::now() >= deadline) {
                                    timed_out = true;
                                    return q4g_probe_wait_status::TimedOut;
                                }
                                std::this_thread::sleep_for(std::chrono::microseconds(50));
                            }
#endif
                        };

                        auto drain_bounded = [&](int dev_rt, q4g_stream_t st, q4g_event_t ev) noexcept
                            -> q4g_probe_wait_status {
                            if (st == nullptr) return q4g_probe_wait_status::Completed;
                            if (probe_fail_mode == 1) {
                                fatal_err = true;
                                return q4g_probe_wait_status::FatalError;
                            }
                            if (probe_fail_mode == 2) {
                                timed_out = true;
                                return q4g_probe_wait_status::TimedOut;
                            }
#if defined(Q4_GPU_EMU)
                            (void) ev;
                            if (Q4G(SetDevice)(dev_rt) != Q4G(Success)) {
                                fatal_err = true;
                                return q4g_probe_wait_status::FatalError;
                            }
                            if (Q4G(StreamSynchronize)(st) != Q4G(Success)) {
                                fatal_err = true;
                                return q4g_probe_wait_status::FatalError;
                            }
                            return q4g_probe_wait_status::Completed;
#else
                            if (Q4G(SetDevice)(dev_rt) != Q4G(Success)) {
                                fatal_err = true;
                                return q4g_probe_wait_status::FatalError;
                            }
                            if (ev != nullptr && Q4G(EventRecord)(ev, st) == Q4G(Success)) {
                                return wait_ev(dev_rt, ev);
                            }
                            for (;;) {
                                const q4g_error_t sq = Q4G(StreamQuery)(st);
                                if (sq == Q4G(Success)) return q4g_probe_wait_status::Completed;
                                if (sq != Q4G(ErrorNotReady)) {
                                    fatal_err = true;
                                    return q4g_probe_wait_status::FatalError;
                                }
                                if (std::chrono::steady_clock::now() >= deadline) {
                                    timed_out = true;
                                    return q4g_probe_wait_status::TimedOut;
                                }
                                std::this_thread::sleep_for(std::chrono::microseconds(50));
                            }
#endif
                        };

                        auto cleanup_probe = [&]() noexcept {
                            if (!timed_out && !fatal_err) {
                                deadline = std::chrono::steady_clock::now() + probe_timeout;
                                if (drain_bounded(rt_src, s_psrc, ev_psrc) != q4g_probe_wait_status::Completed) {
                                    drained_ok = false;
                                }
                                if (drain_bounded(rt_dst, s_pdst, ev_pdst) != q4g_probe_wait_status::Completed) {
                                    drained_ok = false;
                                }
                            } else {
                                drained_ok = false;
                            }
                            if (timed_out || fatal_err || !drained_ok) {
                                // B03 / R38: Transfer ownership to intrusive quarantine list ONLY here.
                                if (qnode != nullptr) {
                                    qnode->src_rt = rt_src;
                                    qnode->dst_rt = rt_dst;
                                    qnode->d_src  = d_psrc;
                                    qnode->d_dst  = d_pdst;
                                    qnode->h_pat  = h_pat;
                                    qnode->h_back = h_back;
                                    qnode->s_src  = s_psrc;
                                    qnode->s_dst  = s_pdst;
                                    qnode->ev_src = ev_psrc;
                                    qnode->ev_dst = ev_pdst;
                                    q4g_quarantine_push_probe_node(qnode.release());
                                }
                                return;
                            }
                            // B03: Check EVERY normal probe destroy/free result; if ANY fails, retain surviving
                            // handles inside qnode so no handle or buffer is ever lost!
                            bool free_all_ok = true;
                            if (ev_psrc != nullptr) {
                                if (Q4G(SetDevice)(rt_src) == Q4G(Success) && Q4G(EventDestroy)(ev_psrc) == Q4G(Success)) {
                                    ev_psrc = nullptr;
                                } else {
                                    free_all_ok = false;
                                }
                            }
                            if (ev_pdst != nullptr) {
                                if (Q4G(SetDevice)(rt_dst) == Q4G(Success) && Q4G(EventDestroy)(ev_pdst) == Q4G(Success)) {
                                    ev_pdst = nullptr;
                                } else {
                                    free_all_ok = false;
                                }
                            }
                            if (s_psrc != nullptr) {
                                if (Q4G(SetDevice)(rt_src) == Q4G(Success) && Q4G(StreamDestroy)(s_psrc) == Q4G(Success)) {
                                    s_psrc = nullptr;
                                } else {
                                    free_all_ok = false;
                                }
                            }
                            if (s_pdst != nullptr) {
                                if (Q4G(SetDevice)(rt_dst) == Q4G(Success) && Q4G(StreamDestroy)(s_pdst) == Q4G(Success)) {
                                    s_pdst = nullptr;
                                } else {
                                    free_all_ok = false;
                                }
                            }
                            if (d_psrc != nullptr) {
                                if (Q4G(SetDevice)(rt_src) == Q4G(Success) && Q4G(Free)(d_psrc) == Q4G(Success)) {
                                    d_psrc = nullptr;
                                } else {
                                    free_all_ok = false;
                                }
                            }
                            if (d_pdst != nullptr) {
                                if (Q4G(SetDevice)(rt_dst) == Q4G(Success) && Q4G(Free)(d_pdst) == Q4G(Success)) {
                                    d_pdst = nullptr;
                                } else {
                                    free_all_ok = false;
                                }
                            }
                            if (h_pat != nullptr) {
                                if (q4g_free_host(h_pat) == Q4G(Success)) {
                                    h_pat = nullptr;
                                } else {
                                    free_all_ok = false;
                                }
                            }
                            if (h_back != nullptr) {
                                if (q4g_free_host(h_back) == Q4G(Success)) {
                                    h_back = nullptr;
                                } else {
                                    free_all_ok = false;
                                }
                            }
                            (void) Q4G(GetLastError)();
                            if (!free_all_ok && qnode != nullptr) {
                                qnode->src_rt = rt_src;
                                qnode->dst_rt = rt_dst;
                                qnode->d_src  = d_psrc;
                                qnode->d_dst  = d_pdst;
                                qnode->h_pat  = h_pat;
                                qnode->h_back = h_back;
                                qnode->s_src  = s_psrc;
                                qnode->s_dst  = s_pdst;
                                qnode->ev_src = ev_psrc;
                                qnode->ev_dst = ev_pdst;
                                q4g_quarantine_push_probe_node(qnode.release());
                                return;
                            }
                            qnode.reset();
                        };

                        q4g_peer_note_diag(0, 0, 0, 1, 0, 0, 0);
                        bool   ok       = true;
                        bool   all_zero = true;
                        double copy_us  = 0.0;
                        if (probe_fail_mode == 3) {
                            // R38: Injected allocation failure between qnode creation and list transfer (unique_ptr cleans up!).
                            g_ctx_fail_probe_wait_mode.store(0, std::memory_order_release);
                            throw std::bad_alloc();
                        }
                        if (forced_probe_fail) {
                            ok       = false;
                            all_zero = false;
                        } else {
                            try {
                                p_->use(src_dev);
                                Q4G_CTX(q4g_malloc_host(reinterpret_cast<void **>(&h_pat), k_probe_bytes));
                                Q4G_CTX(q4g_malloc_host(reinterpret_cast<void **>(&h_back), k_probe_bytes));
                                for (size_t t = 0; t < k_probe_n; ++t) {
                                    h_pat[t]  = (float) (t % 4096) * 0.5f + 1.0f;
                                    h_back[t] = 0.0f;
                                }
                                Q4G_CTX(Q4G(StreamCreateWithFlags)(&s_psrc, Q4G(StreamNonBlocking)));
                                Q4G_CTX(Q4G(EventCreateWithFlags)(&ev_psrc, Q4G(EventDisableTiming)));
                                Q4G_CTX(Q4G(Malloc)(reinterpret_cast<void **>(&d_psrc), k_probe_bytes));

                                p_->use(dst_dev);
                                Q4G_CTX(Q4G(StreamCreateWithFlags)(&s_pdst, Q4G(StreamNonBlocking)));
                                Q4G_CTX(Q4G(EventCreateWithFlags)(&ev_pdst, Q4G(EventDisableTiming)));
                                Q4G_CTX(Q4G(Malloc)(reinterpret_cast<void **>(&d_pdst), k_probe_bytes));

                                const uint64_t setup_delay_ms =
                                    g_ctx_probe_setup_delay_ms.load(std::memory_order_acquire);
                                if (setup_delay_ms > 0u) {
                                    std::this_thread::sleep_for(std::chrono::milliseconds(setup_delay_ms));
                                }

                                // Start the bounded retirement timer AFTER all host/device allocations and
                                // stream/event setup complete, so implicit allocator syncs never consume
                                // the transfer retirement window.
                                deadline = std::chrono::steady_clock::now() + probe_timeout;

                                p_->use(src_dev);
                                Q4G_CTX(Q4G(MemcpyAsync)(d_psrc, h_pat, k_probe_bytes, Q4G(MemcpyHostToDevice), s_psrc));
                                Q4G_CTX(Q4G(EventRecord)(ev_psrc, s_psrc));

                                p_->use(dst_dev);
                                Q4G_CTX(Q4G(MemsetAsync)(d_pdst, 0, k_probe_bytes, s_pdst));
                                Q4G_CTX(Q4G(EventRecord)(ev_pdst, s_pdst));

                                if (wait_ev(rt_src, ev_psrc) != q4g_probe_wait_status::Completed ||
                                    wait_ev(rt_dst, ev_pdst) != q4g_probe_wait_status::Completed) {
                                    ok = false;
                                } else {
                                    deadline = std::chrono::steady_clock::now() + probe_timeout;
                                    const auto t_copy0 = std::chrono::steady_clock::now();
                                    p_->use(src_dev);
                                    const q4g_error_t pe =
                                        Q4G(MemcpyPeerAsync)(d_pdst, rt_dst, d_psrc, rt_src, k_probe_bytes, s_psrc);
                                    if (pe != Q4G(Success)) {
                                        if (q4g_ctx_is_peer_cap_error(pe)) {
                                            (void) Q4G(GetLastError)();
                                            ok       = false;
                                            all_zero = false;
                                        } else {
                                            Q4G_CTX(pe);
                                        }
                                    }
                                    if (ok) {
                                        Q4G_CTX(Q4G(EventRecord)(ev_psrc, s_psrc));
                                        if (wait_ev(rt_src, ev_psrc) != q4g_probe_wait_status::Completed) {
                                            ok = false;
                                        } else {
                                            copy_us = std::chrono::duration<double, std::micro>(
                                                          std::chrono::steady_clock::now() - t_copy0)
                                                          .count();
                                            deadline = std::chrono::steady_clock::now() + probe_timeout;
                                            p_->use(dst_dev);
                                            Q4G_CTX(Q4G(MemcpyAsync)(h_back, d_pdst, k_probe_bytes,
                                                                     Q4G(MemcpyDeviceToHost), s_pdst));
                                            Q4G_CTX(Q4G(EventRecord)(ev_pdst, s_pdst));
                                            if (wait_ev(rt_dst, ev_pdst) != q4g_probe_wait_status::Completed) {
                                                ok = false;
                                            } else {
                                                for (size_t t = 0; t < k_probe_n; ++t) {
                                                    if (h_back[t] != 0.0f) all_zero = false;
                                                    if (h_back[t] != h_pat[t]) ok = false;
                                                }
                                            }
                                        }
                                    }
                                }
                            } catch (const q4::error &) {
                                cleanup_probe();
                                throw;
                            } catch (...) {
                                ok       = false;
                                all_zero = false;
                            }
                        }
                        cleanup_probe();
                        if (fatal_err) {
                            q4g_record_first_fault("copy_peer:probe_wait", -1,
                                                   "fatal runtime error waiting on peer copy probe");
                            throw q4::error("q4g_ctx::copy_peer: fatal runtime error during directed peer probe");
                        }
                        if (timed_out || !drained_ok) {
                            // B03: Never turn an unretired probe timeout or drain failure into a benign cached
                            // negative edge or normal fallback. Keep peer mapping intact, quarantine probe
                            // handles (already transferred by cleanup_probe), record fault, and throw!
                            q4g_record_first_fault("copy_peer:probe_timeout", -1,
                                                   timed_out
                                                       ? "directed peer copy probe timed out without retirement"
                                                       : "directed peer copy probe failed to drain");
                            throw q4::error(timed_out
                                                ? "q4g_ctx::copy_peer: directed peer probe timed out without retirement"
                                                : "q4g_ctx::copy_peer: directed peer probe failed to drain");
                        }
                        if (ok) {
                            new_caps.copy_ok      = true;
                            new_caps.copy_push_ok = true;
                            new_caps.latency_us   = copy_us > 0.0 ? copy_us : 0.001;
                            new_caps.bw_gbps      = (copy_us > 0.0) ? ((double) k_probe_bytes / (copy_us * 1e3)) : 0.0;
                            (void) q4g_peer_mark_edge_adopted_for_gen(rt_src, rt_dst, new_caps.ctx_gen);
                            new_caps.adopted      = true;
                        } else {
                            // B02 / B03: Never disable an adopted mapping or an invalidated epoch.
                            if (just_enabled && q4g_peer_context_generation() == new_caps.ctx_gen &&
                                !q4g_peer_is_edge_adopted(rt_src, rt_dst)) {
                                p_->use(src_dev);
                                q4g_peer_note_diag(0, 0, 1, 0, 0, 0, 0);
                                (void) Q4G(DeviceDisablePeerAccess)(rt_dst);
                                (void) Q4G(GetLastError)();
                            }
                            q4g_peer_note_diag(0, 0, 0, 0, 0, 0, 1);
                            std::fprintf(stderr,
                                         "maya-core: directed peer copy GPU %d -> GPU %d failed probe (%s); "
                                         "staging copies through pinned host memory\n",
                                         rt_src, rt_dst,
                                         all_zero ? "all-zero readback" : "mismatch or peer copy error");
                        }
                    }
                }
                probe_lease.release();
                const bool merged =
                    q4g_peer_merge_edge(rt_src, rt_dst, new_caps, /*update_copy=*/true, /*update_kernel=*/false);
                direct_ok = merged && new_caps.copy_ok;
                admit_gen = merged ? new_caps.ctx_gen : 0u;
            }
        }
        // B02: Optional post-lookup test hook + shared admission lease verification before direct submission.
        if (direct_ok) {
            q4g_ctx_test_hook_fn hook = nullptr;
            void *               ud   = nullptr;
            {
                std::lock_guard<std::mutex> hlk(g_ctx_launch_hook_mu);
                hook = g_ctx_post_lookup_hook;
                ud   = g_ctx_post_lookup_hook_ud;
            }
            if (hook != nullptr) {
                hook(src_dev, dst_dev, ud);
            }
            peer_lease = q4g_peer_acquire_admission_lease(admit_gen);
            if (!peer_lease.ok()) {
                if (from_cache_hit) {
                    throw q4::error("q4g_ctx::copy_peer: peer epoch invalidated after capability lookup; "
                                    "stale direct peer copy rejected");
                }
                direct_ok = false;
            }
        }
    }

    const int fail_stage = g_ctx_fail_stage_op.load(std::memory_order_acquire);
    const q4g_error_t inj_stage_err = Q4G(ErrorInvalidValue);

    if (!direct_ok) {
        // Explicit pinned double-buffered host staging (zero MemcpyPeerAsync calls, strict stream ordering, A03).
        std::lock_guard<std::mutex> slk(p_->peer_stage_mu);
#if defined(Q4_GPU_EMU)
        constexpr size_t k_stage_cap = (size_t) 256u << 10;
#else
        constexpr size_t k_stage_cap = (size_t) 4u << 20;
#endif
        if (p_->peer_stage_quarantined[0] && p_->peer_stage_quarantined[1]) {
            throw q4::error("q4g_ctx::copy_peer: both host staging slabs are quarantined after prior drain failure");
        }
        const size_t want_bytes = std::min(n, k_stage_cap);
        if (p_->peer_stage_bytes < want_bytes) {
            for (int sl = 0; sl < 2; ++sl) {
                if (p_->peer_stage_quarantined[sl]) continue;
                if (p_->peer_stage_busy[sl]) {
                    if (p_->peer_stage_src_dev[sl] >= 0) {
                        const int ls_prev = p_->peer_stage_src_dev[sl];
                        p_->use(ls_prev);
                        Q4G_CTX(Q4G(EventSynchronize)(p_->devs[(size_t) ls_prev].stage_d2h_ev[sl]));
                    }
                    if (p_->peer_stage_dst_dev[sl] >= 0) {
                        const int ld_prev = p_->peer_stage_dst_dev[sl];
                        p_->use(ld_prev);
                        Q4G_CTX(Q4G(EventSynchronize)(p_->devs[(size_t) ld_prev].stage_h2d_ev[sl]));
                    }
                    p_->peer_stage_busy[sl]    = false;
                    p_->peer_stage_src_dev[sl] = -1;
                    p_->peer_stage_dst_dev[sl] = -1;
                }
                if (p_->peer_stage_buf[sl] != nullptr) {
                    Q4G_CTX(q4g_free_host(p_->peer_stage_buf[sl]));
                    p_->peer_stage_buf[sl] = nullptr;
                }
                if (p_->peer_stage_qnode[sl] != nullptr) {
                    delete p_->peer_stage_qnode[sl];
                    p_->peer_stage_qnode[sl] = nullptr;
                }
            }
            p_->peer_stage_bytes = 0;
            const size_t alloc_bytes = k_stage_cap;
            p_->use(src_dev);
            if (!p_->peer_stage_quarantined[0]) {
                p_->peer_stage_qnode[0] = new q4g_quarantined_resource{};
                try {
                    Q4G_CTX(q4g_malloc_host(&p_->peer_stage_buf[0], alloc_bytes));
                } catch (...) {
                    delete p_->peer_stage_qnode[0];
                    p_->peer_stage_qnode[0] = nullptr;
                    throw;
                }
            }
            try {
                if (!p_->peer_stage_quarantined[1]) {
                    p_->peer_stage_qnode[1] = new q4g_quarantined_resource{};
                    Q4G_CTX(q4g_malloc_host(&p_->peer_stage_buf[1], alloc_bytes));
                }
            } catch (...) {
                if (!p_->peer_stage_quarantined[1] && p_->peer_stage_qnode[1] != nullptr) {
                    delete p_->peer_stage_qnode[1];
                    p_->peer_stage_qnode[1] = nullptr;
                }
                if (!p_->peer_stage_quarantined[0]) {
                    if (p_->peer_stage_buf[0] != nullptr) {
                        (void) q4g_free_host(p_->peer_stage_buf[0]);
                        p_->peer_stage_buf[0] = nullptr;
                    }
                    delete p_->peer_stage_qnode[0];
                    p_->peer_stage_qnode[0] = nullptr;
                }
                throw;
            }
            p_->peer_stage_bytes = alloc_bytes;
        }
        impl::dev_ctx & dsrc = p_->devs[(size_t) src_dev];
        impl::dev_ctx & ddst = p_->devs[(size_t) dst_dev];
        for (int sl = 0; sl < 2; ++sl) {
            if (dsrc.stage_d2h_ev[sl] == nullptr) {
                p_->use(src_dev);
                std::unique_ptr<q4g_quarantined_resource> qn(new q4g_quarantined_resource{});
                q4g_event_guard eg{ rt_src, nullptr, nullptr };
                Q4G_CTX(Q4G(EventCreateWithFlags)(&eg.ev, Q4G(EventDisableTiming)));
                dsrc.stage_d2h_ev[sl]    = eg.release();
                dsrc.stage_d2h_qnode[sl] = qn.release();
            }
            if (ddst.stage_h2d_ev[sl] == nullptr) {
                p_->use(dst_dev);
                std::unique_ptr<q4g_quarantined_resource> qn(new q4g_quarantined_resource{});
                q4g_event_guard eg{ rt_dst, nullptr, nullptr };
                Q4G_CTX(Q4G(EventCreateWithFlags)(&eg.ev, Q4G(EventDisableTiming)));
                ddst.stage_h2d_ev[sl]    = eg.release();
                ddst.stage_h2d_qnode[sl] = qn.release();
            }
        }
#if defined(_WIN32) && defined(Q4_GPU_HIP) && !defined(Q4_GPU_EMU)
        auto ensure_win_dev_stage = [&](int ldev, impl::dev_ctx & dctx) {
            if (dctx.win_stage_bytes >= p_->peer_stage_bytes &&
                (p_->peer_stage_quarantined[0] || dctx.win_stage_buf[0] != nullptr) &&
                (p_->peer_stage_quarantined[1] || dctx.win_stage_buf[1] != nullptr)) {
                return;
            }
            p_->use(ldev);
            for (int sl = 0; sl < 2; ++sl) {
                if (p_->peer_stage_quarantined[sl]) continue;
                if (dctx.stage_d2h_ev[sl] != nullptr) (void) Q4G(EventSynchronize)(dctx.stage_d2h_ev[sl]);
                if (dctx.stage_h2d_ev[sl] != nullptr) (void) Q4G(EventSynchronize)(dctx.stage_h2d_ev[sl]);
                if (dctx.win_stage_buf[sl] != nullptr) {
                    Q4G_CTX(q4g_free_host(dctx.win_stage_buf[sl]));
                    dctx.win_stage_buf[sl] = nullptr;
                }
                Q4G_CTX(q4g_malloc_host(&dctx.win_stage_buf[sl], p_->peer_stage_bytes));
            }
            dctx.win_stage_bytes = p_->peer_stage_bytes;
        };
        ensure_win_dev_stage(src_dev, dsrc);
        if (dst_dev != src_dev) {
            ensure_win_dev_stage(dst_dev, ddst);
        }
#endif
        const uint8_t * s_bytes = static_cast<const uint8_t *>(src);
        uint8_t *       d_bytes = static_cast<uint8_t *>(dst);
        size_t          off     = 0;
        while (off < n) {
            const size_t len  = std::min(n - off, p_->peer_stage_bytes);
            int          slot = p_->peer_stage_next & 1;
            p_->peer_stage_next ^= 1;
            if (p_->peer_stage_quarantined[slot]) {
                slot = 1 - slot;
            }
            if (p_->peer_stage_quarantined[slot] || p_->peer_stage_buf[slot] == nullptr) {
                throw q4::error("q4g_ctx::copy_peer: no healthy host staging slab available");
            }
            p_->use(src_dev);
            if (p_->peer_stage_busy[slot]) {
                if (p_->peer_stage_dst_dev[slot] >= 0) {
                    const int         ld_prev  = p_->peer_stage_dst_dev[slot];
                    const q4g_event_t prev_h2d = p_->devs[(size_t) ld_prev].stage_h2d_ev[slot];
                    if (prev_h2d != nullptr) {
#if defined(_WIN32) && defined(Q4_GPU_HIP) && !defined(Q4_GPU_EMU)
                        if (ld_prev != src_dev) {
                            p_->use(ld_prev);
                            Q4G_CTX(Q4G(EventSynchronize)(prev_h2d));
                            p_->use(src_dev);
                        } else {
                            Q4G_CTX(Q4G(StreamWaitEvent)(ss, prev_h2d, 0));
                        }
#else
                        Q4G_CTX(Q4G(StreamWaitEvent)(ss, prev_h2d, 0));
#endif
                    }
                }
                if (p_->peer_stage_src_dev[slot] >= 0 && p_->peer_stage_src_dev[slot] != src_dev) {
                    const int         ls_prev  = p_->peer_stage_src_dev[slot];
                    const q4g_event_t prev_d2h = p_->devs[(size_t) ls_prev].stage_d2h_ev[slot];
                    if (prev_d2h != nullptr) {
#if defined(_WIN32) && defined(Q4_GPU_HIP) && !defined(Q4_GPU_EMU)
                        p_->use(ls_prev);
                        Q4G_CTX(Q4G(EventSynchronize)(prev_d2h));
                        p_->use(src_dev);
#else
                        Q4G_CTX(Q4G(StreamWaitEvent)(ss, prev_d2h, 0));
#endif
                    }
                }
            }
            // A03: Mark slot in-flight and record BOTH endpoints BEFORE submitting D2H.
            p_->peer_stage_busy[slot]    = true;
            p_->peer_stage_src_dev[slot] = src_dev;
            p_->peer_stage_dst_dev[slot] = dst_dev;
            try {
#if defined(_WIN32) && defined(Q4_GPU_HIP) && !defined(Q4_GPU_EMU)
                void * const src_stage = (dsrc.win_stage_buf[slot] != nullptr) ? dsrc.win_stage_buf[slot] : p_->peer_stage_buf[slot];
                void * const dst_stage = (ddst.win_stage_buf[slot] != nullptr) ? ddst.win_stage_buf[slot] : p_->peer_stage_buf[slot];
                Q4G_CTX(Q4G(MemcpyAsync)(src_stage, s_bytes + off, len, Q4G(MemcpyDeviceToHost), ss));
                Q4G_CTX((fail_stage == 1 || fail_stage == 6) ? inj_stage_err
                                                             : Q4G(EventRecord)(dsrc.stage_d2h_ev[slot], ss));
                // Windows WDDM AMD HIP: synchronize D2H on owning src_dev, bounce between device-pinned
                // hipHostMallocDefault slabs on CPU, then submit true pinned H2D on owning dst_dev.
                Q4G_CTX((fail_stage == 2) ? inj_stage_err : Q4G(EventSynchronize)(dsrc.stage_d2h_ev[slot]));
                if (dst_stage != src_stage) {
                    std::memcpy(dst_stage, src_stage, len);
                }
                p_->use(dst_dev);
                Q4G_CTX(Q4G(MemcpyAsync)(d_bytes + off, dst_stage, len, Q4G(MemcpyHostToDevice), sd));
#else
                Q4G_CTX(Q4G(MemcpyAsync)(p_->peer_stage_buf[slot], s_bytes + off, len, Q4G(MemcpyDeviceToHost), ss));
                Q4G_CTX((fail_stage == 1 || fail_stage == 6) ? inj_stage_err
                                                             : Q4G(EventRecord)(dsrc.stage_d2h_ev[slot], ss));
                p_->use(dst_dev);
                Q4G_CTX((fail_stage == 2) ? inj_stage_err : Q4G(StreamWaitEvent)(sd, dsrc.stage_d2h_ev[slot], 0));
                Q4G_CTX(Q4G(MemcpyAsync)(d_bytes + off, p_->peer_stage_buf[slot], len, Q4G(MemcpyHostToDevice), sd));
#endif
                Q4G_CTX((fail_stage == 3) ? inj_stage_err : Q4G(EventRecord)(ddst.stage_h2d_ev[slot], sd));
            } catch (...) {
                // A03: Drain BOTH endpoint streams first, and latch quarantine + unsafe endpoint state BEFORE any
                // potentially allocating cleanup (edge invalidation or fault-message logging).
#if defined(_WIN32) && defined(Q4_GPU_HIP) && !defined(Q4_GPU_EMU)
                (void) Q4G(GetLastError)();
#endif
                bool drain_ok = (fail_stage != 6);
                if (Q4G(SetDevice)(rt_src) != Q4G(Success) || Q4G(StreamSynchronize)(ss) != Q4G(Success)) {
                    drain_ok = false;
                }
                if (Q4G(SetDevice)(rt_dst) != Q4G(Success) || Q4G(StreamSynchronize)(sd) != Q4G(Success)) {
                    drain_ok = false;
                }
                (void) Q4G(GetLastError)();
                if (drain_ok) {
                    p_->peer_stage_busy[slot]    = false;
                    p_->peer_stage_src_dev[slot] = -1;
                    p_->peer_stage_dst_dev[slot] = -1;
                } else {
                    p_->peer_stage_quarantined[slot] = true;
                    if (p_->peer_stage_qnode[slot] != nullptr) {
                        p_->peer_stage_qnode[slot]->add_watch(rt_src, ss);
                        p_->peer_stage_qnode[slot]->add_watch(rt_dst, sd);
                    }
                    p_->record_unsafe_peer_pair(src_dev, rt_src, ss, dst_dev, rt_dst, sd);
                }
                try {
                    if (!drain_ok) {
                        q4g_record_first_fault("copy_peer:staged_drain", -1,
                                               "failed to drain staged peer streams; slab and endpoints quarantined");
                    }
                } catch (...) {}
                try {
                    q4g_peer_invalidate_edge(rt_src, rt_dst);
                } catch (...) {}
                throw;
            }
            off += len;
        }
        q4g_peer_note_diag(0, 0, 0, 0, 0, 1, 0);
        return;
    }

    // Direct peer copy with strict destination-ready and copy-done fences + A03 failure drain & quarantine.
    const int ev_dst_ready = event_record(ld);
    try {
        event_wait(ls, ev_dst_ready);
    } catch (...) {
        peer_lease.release();
        try { event_free(ev_dst_ready); } catch (...) {}
        try { q4g_peer_invalidate_edge(rt_src, rt_dst); } catch (...) {}
        throw;
    }
    event_free(ev_dst_ready);
    int ev = -1;
    try {
        p_->use(src_dev);
        Q4G_CTX(Q4G(MemcpyPeerAsync)(dst, rt_dst, src, rt_src, n, ss));
        q4g_peer_note_diag(0, 0, 0, 0, 1, 0, 0);
        if (fail_stage == 4 || fail_stage == 7) {
            ctx_fail("copy_peer:post_record", inj_stage_err);
        }
        ev = event_record(ls);
        if (fail_stage == 5) {
            ctx_fail("copy_peer:post_wait", inj_stage_err);
        }
        event_wait(ld, ev);
    } catch (...) {
        // A03: Drain BOTH endpoint streams and latch unsafe endpoint state BEFORE releasing lease / invalidating.
#if defined(_WIN32) && defined(Q4_GPU_HIP) && !defined(Q4_GPU_EMU)
        (void) Q4G(GetLastError)();
#endif
        bool drain_ok = (fail_stage != 7);
        if (Q4G(SetDevice)(rt_src) != Q4G(Success) || Q4G(StreamSynchronize)(ss) != Q4G(Success)) {
            drain_ok = false;
        }
        if (Q4G(SetDevice)(rt_dst) != Q4G(Success) || Q4G(StreamSynchronize)(sd) != Q4G(Success)) {
            drain_ok = false;
        }
        (void) Q4G(GetLastError)();
        if (!drain_ok) {
            p_->record_unsafe_peer_pair(src_dev, rt_src, ss, dst_dev, rt_dst, sd);
        }
        peer_lease.release();
        if (ev >= 0) {
            try { event_free(ev); } catch (...) {}
        }
        if (!drain_ok) {
            q4g_record_first_fault("copy_peer:direct_drain", -1,
                                   "failed to drain direct peer streams; endpoints quarantined");
        }
        try {
            q4g_peer_invalidate_edge(rt_src, rt_dst);
        } catch (...) {}
        throw;
    }
    peer_lease.release();
    event_free(ev);
}

void q4g_ops_base::fill(const q4_launch & l, void * dst, int byte, size_t n) {
    if (n == 0) {
        return;
    }
    const q4g_stream_t s      = p_->native(l);
    const bool         in_cap = impl::capturing(s);
    const uintptr_t    da     = reinterpret_cast<uintptr_t>(dst);
    bool               dst_pageable      = true;
    bool               dst_small_dev     = false;
    size_t             dst_total         = 0u;
    bool               need_alloc_shadow = false;
    {
        std::lock_guard<std::mutex> lk(p_->mu);
        auto dit = p_->allocs.upper_bound(da);
        if (dit != p_->allocs.begin()) {
            --dit;
            if (da < dit->second.end) {
#if !defined(Q4_GPU_CUDA)
#if defined(_WIN32) && defined(Q4_GPU_HIP) && !defined(Q4_GPU_EMU)
                if (!(dit->second.kind == q4_mem::host_pinned && dit->second.dev != l.dev)) {
                    dst_pageable = false;
                }
#else
                dst_pageable = false;
#endif
#endif
                if (dit->second.kind == q4_mem::device) {
                    const size_t total = static_cast<size_t>(dit->second.end - dit->first);
                    if (total <= impl::k_shadow_max_bytes) {
                        dst_small_dev = true;
                        dst_total     = total;
                        if (dit->second.shadow.size() != total || dit->second.shadow_known.size() != total) {
                            need_alloc_shadow = true;
                        }
                    }
                }
            }
        }
    }
    std::vector<uint8_t> tmp_shadow;
    std::vector<uint8_t> tmp_known;
    bool                 shadow_oom = false;
    if (dst_small_dev && !in_cap && need_alloc_shadow) {
        try {
            tmp_shadow.assign(dst_total, 0u);
            tmp_known.assign(dst_total, 0u);
        } catch (const std::bad_alloc &) {
            tmp_shadow.clear();
            tmp_known.clear();
            shadow_oom = true;
        }
    }

#if defined(_WIN32) && defined(Q4_GPU_HIP) && !defined(Q4_GPU_EMU)
    bool win_host_filled = false;
    if (dst_pageable && !in_cap) {
        p_->use(l.dev);
        Q4G_CTX(Q4G(StreamSynchronize)(s));
        std::memset(dst, byte, n);
        win_host_filled = true;
    } else {
        Q4G_CTX(Q4G(MemsetAsync)(dst, byte, n, s));
    }
#else
    Q4G_CTX(Q4G(MemsetAsync)(dst, byte, n, s));
#endif
    {
        std::lock_guard<std::mutex> lk(p_->mu);
        auto dit = p_->allocs.upper_bound(da);
        if (dit != p_->allocs.begin()) {
            --dit;
            if (da < dit->second.end) {
                if (in_cap) {
                    p_->record_cap_write_locked(l.dev, l.queue, da, n);
                }
                if (dit->second.kind == q4_mem::host_pinned || dit->second.kind == q4_mem::host_mapped ||
                    dit->second.kind == q4_mem::host_registered) {
                    p_->mark_host_write_locked(dit->second, l.dev, l.queue);
                } else if (dit->second.kind == q4_mem::device) {
                    const size_t total = static_cast<size_t>(dit->second.end - dit->first);
                    if (total <= impl::k_shadow_max_bytes) {
                        const size_t off  = static_cast<size_t>(da - dit->first);
                        const size_t span = std::min(n, total - off);
                        if (shadow_oom) {
                            dit->second.shadow.clear();
                            dit->second.shadow_known.clear();
                        } else if (!in_cap) {
                            if (dit->second.shadow.size() != total || dit->second.shadow_known.size() != total) {
                                if (tmp_shadow.size() == total && tmp_known.size() == total) {
                                    dit->second.shadow.swap(tmp_shadow);
                                    dit->second.shadow_known.swap(tmp_known);
                                } else {
                                    dit->second.shadow.clear();
                                    dit->second.shadow_known.clear();
                                }
                            }
                            if (dit->second.shadow.size() == total && dit->second.shadow_known.size() == total) {
                                std::memset(dit->second.shadow.data() + off, byte, span);
                                std::memset(dit->second.shadow_known.data() + off, 1u, span);
                            }
                        } else if (dit->second.shadow.size() != dit->second.shadow_known.size()) {
                            dit->second.shadow.clear();
                            dit->second.shadow_known.clear();
                        } else if (!dit->second.shadow_known.empty() && off + span <= dit->second.shadow_known.size()) {
                            std::memset(dit->second.shadow_known.data() + off, 0u, span);
                        }
                    }
                }
            }
        }
    }
    // pageable host memory (a runtime with heterogeneous memory management takes it): synchronous, as copy
#if defined(_WIN32) && defined(Q4_GPU_HIP) && !defined(Q4_GPU_EMU)
    if (!win_host_filled && dst_pageable && !in_cap) {
#else
    if (dst_pageable && !in_cap) {
#endif
        Q4G_CTX(Q4G(StreamSynchronize)(s));
    }
}

bool q4g_ops_base::tracked_backing_bytes(const void * ptr, uint64_t & avail_bytes) const noexcept {
    avail_bytes = 0ull;
    if (ptr == nullptr) return false;
    std::lock_guard<std::mutex> lk(p_->mu);
    const uintptr_t a  = reinterpret_cast<uintptr_t>(ptr);
    auto            it = p_->allocs.upper_bound(a);
    if (it == p_->allocs.begin()) return false;
    --it;
    if (a >= it->second.end) return false;
    avail_bytes = static_cast<uint64_t>(it->second.end - a);
    return true;
}

void q4g_ops_base::check_expert_table_backing(const q4_launch & l, const uint8_t * const * d_tbl, int32_t n_expert,
                                              uint64_t min_slice_bytes, const void * out_ptr, uint64_t out_bytes,
                                              const char * who) const {
    if (d_tbl == nullptr || n_expert <= 0) return;
    const uint64_t need_tbl = static_cast<uint64_t>(n_expert) * sizeof(const uint8_t *);
    if (need_tbl > (64ull << 20)) {
        throw q4::error(std::string(who) + ": expert pointer table extent exceeds limit");
    }
    std::vector<const uint8_t *> entries;
    bool                         all_known = false;
    {
        std::lock_guard<std::mutex> lk(p_->mu);
        const uintptr_t ta = reinterpret_cast<uintptr_t>(d_tbl);
        auto            it = p_->allocs.upper_bound(ta);
        if (it != p_->allocs.begin()) {
            --it;
            if (ta < it->second.end) {
                const uint64_t avail = static_cast<uint64_t>(it->second.end - ta);
                if (avail < need_tbl) {
                    throw q4::error(std::string(who) + ": expert pointer table backing shorter than n_expert entries");
                }
                const size_t off = static_cast<size_t>(ta - it->first);
                if (it->second.shadow.size() == it->second.shadow_known.size() &&
                    it->second.shadow.size() >= off + static_cast<size_t>(need_tbl)) {
                    all_known = true;
                    entries.reserve(static_cast<size_t>(n_expert));
                    for (int32_t e = 0; e < n_expert; ++e) {
                        const size_t eoff = off + static_cast<size_t>(e) * sizeof(const uint8_t *);
                        bool known = true;
                        for (size_t b = 0; b < sizeof(const uint8_t *); ++b) {
                            if (it->second.shadow_known[eoff + b] == 0u) {
                                known = false;
                                break;
                            }
                        }
                        if (!known) {
                            all_known = false;
                            entries.clear();
                            break;
                        }
                        const uint8_t * ep = nullptr;
                        std::memcpy(&ep, it->second.shadow.data() + eoff, sizeof(ep));
                        if (ep != nullptr) entries.push_back(ep);
                    }
                }
            }
        }
    }
    if (!all_known) {
        // P2.1: Never silently skip unknown entries (D2D-copied, >16 KiB table, pinned with pending write,
        // or untracked table). Read back the device table on `l`'s stream and validate every entry.
        const q4g_stream_t s = p_->native(l);
        if (impl::capturing(s)) {
            throw q4::error(std::string(who) + ": cannot verify unknown expert pointer table during graph capture");
        }
        std::vector<const uint8_t *> readback(static_cast<size_t>(n_expert), nullptr);
        p_->use(l.dev);
#if defined(_WIN32) && defined(Q4_GPU_HIP) && !defined(Q4_GPU_EMU)
        bool staged_ok = false;
        if (l.dev >= 0 && (size_t) l.dev < p_->devs.size()) {
            auto & dc = p_->devs[(size_t) l.dev];
            if (dc.win_xdev_copy_mu && dc.win_xdev_copy_buf != nullptr && dc.win_xdev_copy_cap > 0u) {
                std::lock_guard<std::mutex> xlk(*dc.win_xdev_copy_mu);
                uint8_t *       dst_bytes = reinterpret_cast<uint8_t *>(readback.data());
                const uint8_t * src_bytes = reinterpret_cast<const uint8_t *>(d_tbl);
                const size_t    tot_bytes = static_cast<size_t>(need_tbl);
                for (size_t off = 0; off < tot_bytes; off += dc.win_xdev_copy_cap) {
                    const size_t len = std::min(tot_bytes - off, dc.win_xdev_copy_cap);
                    p_->use(l.dev);
                    Q4G_CTX(Q4G(MemcpyAsync)(dc.win_xdev_copy_buf, src_bytes + off, len, Q4G(MemcpyDeviceToHost), s));
                    Q4G_CTX(Q4G(StreamSynchronize)(s));
                    std::memcpy(dst_bytes + off, dc.win_xdev_copy_buf, len);
                }
                staged_ok = true;
            }
        }
        if (!staged_ok) {
            Q4G_CTX(Q4G(MemcpyAsync)(readback.data(), d_tbl, static_cast<size_t>(need_tbl), Q4G(MemcpyDeviceToHost), s));
            Q4G_CTX(Q4G(StreamSynchronize)(s));
        }
#else
        Q4G_CTX(Q4G(MemcpyAsync)(readback.data(), d_tbl, static_cast<size_t>(need_tbl), Q4G(MemcpyDeviceToHost), s));
        Q4G_CTX(Q4G(StreamSynchronize)(s));
#endif
        entries.reserve(static_cast<size_t>(n_expert));
        for (const uint8_t * ep : readback) {
            if (ep != nullptr) entries.push_back(ep);
        }
    }
    const uintptr_t o0 = reinterpret_cast<uintptr_t>(out_ptr);
    const bool      out_ok = (out_ptr != nullptr && out_bytes > 0ull &&
                              out_bytes <= static_cast<uint64_t>(UINTPTR_MAX - o0));
    const uintptr_t o1 = out_ok ? (o0 + static_cast<uintptr_t>(out_bytes)) : 0u;
    for (const uint8_t * ep : entries) {
        const uintptr_t e0 = reinterpret_cast<uintptr_t>(ep);
        if (min_slice_bytes > static_cast<uint64_t>(UINTPTR_MAX - e0)) {
            throw q4::error(std::string(who) + ": expert table entry slice extent wraps address space");
        }
        const uintptr_t e1 = e0 + static_cast<uintptr_t>(min_slice_bytes);
        if (out_ok && (e0 < o1) && (o0 < e1)) {
            throw q4::error(std::string(who) + ": expert table entry aliases output buffer");
        }
        uint64_t ep_avail = 0ull;
        if (tracked_backing_bytes(ep, ep_avail) && ep_avail < min_slice_bytes) {
            throw q4::error(std::string(who) + ": expert table entry backing shorter than slice extent");
        }
    }
}

int q4g_ops_base::event_record(const q4_launch & l) {
    const q4g_stream_t s      = p_->native(l);
    const bool         in_cap = impl::capturing(s);
    const int          rt_dev = p_->devs[(size_t) l.dev].rt;
    int                h      = -1;
    q4g_event_t        ev_obj = nullptr;
    {
        std::lock_guard<std::mutex> lk(p_->mu);
        std::vector<int> &          idle = p_->ev_idle[(size_t) l.dev];
        if (!in_cap) {
            const int fail_q = g_ctx_fail_event_op.load(std::memory_order_acquire);
            for (size_t i = 0; i < idle.size(); ++i) {
                const int         cand     = idle[i];
                const q4g_event_t cand_obj = p_->evs[(size_t) cand].e;
                const q4g_error_t qst      = (fail_q == 5) ? Q4G(ErrorInvalidValue) : Q4G(EventQuery)(cand_obj);
                if (qst == Q4G(Success)) {
                    h      = cand;
                    ev_obj = cand_obj;
                    idle.erase(idle.begin() + (ptrdiff_t) i);
                    break;
                }
                if (qst == Q4G(ErrorNotReady)) {
                    if (Q4G(PeekAtLastError)() == Q4G(ErrorNotReady)) {
                        (void) Q4G(GetLastError)();
                    }
                    continue;
                }
                // C01: Propagate unexpected EventQuery errors distinctly instead of hiding them.
                Q4G_CTX(qst);
            }
        }
        // N09: Pre-reserve rollback and capture tracking storage before creating/recording any native handle.
        idle.reserve(idle.size() + 1u);
        if (in_cap) {
            impl::dev_ctx & dc = p_->devs[(size_t) l.dev];
            int cap_q = l.queue;
            if (dc.active_capture_id[cap_q] == 0u) {
                for (int qi = 0; qi < q4_n_queues; ++qi) {
                    if (dc.active_capture_id[qi] != 0u) {
                        cap_q = qi;
                        break;
                    }
                }
            }
            dc.cap_recorded_evs[cap_q].reserve(dc.cap_recorded_evs[cap_q].size() + 1u);
        }
    }
    if (h < 0) {
        std::unique_ptr<q4g_quarantined_resource> qn(new q4g_quarantined_resource{});
        q4g_event_guard eg{ rt_dev, nullptr, nullptr };
        Q4G_CTX(Q4G(EventCreateWithFlags)(&eg.ev, Q4G(EventDisableTiming)));
        std::lock_guard<std::mutex> lk(p_->mu);
        const size_t need = p_->evs.empty() ? 2u : (p_->evs.size() + 1u);
        p_->evs.reserve(need);
        p_->ev_idle[(size_t) l.dev].reserve(p_->ev_idle[(size_t) l.dev].size() + 1u);
        if (p_->evs.empty()) {
            // Reserve handle 0 as the "no event" sentinel across all callers (matching mixed.cpp).
            p_->evs.push_back(impl::ev_entry{});
        }
        ev_obj = eg.release();
        h      = (int) p_->evs.size();
        impl::ev_entry en{};
        en.e     = ev_obj;
        en.qnode = qn.release();
        en.dev   = l.dev;
        en.queue = l.queue;
        p_->evs.push_back(std::move(en));
    }
    const q4g_error_t e = Q4G(EventRecord)(ev_obj, s);
    if (e != Q4G(Success)) {
        std::lock_guard<std::mutex> lk(p_->mu);
        p_->ev_idle[(size_t) l.dev].push_back(h);
        Q4G_CTX(e);
    }
    {
        std::lock_guard<std::mutex> lk(p_->mu);
        impl::dev_ctx &  dc = p_->devs[(size_t) l.dev];
        impl::ev_entry & en = p_->evs[(size_t) h];
        en.queue             = l.queue;
        en.live              = true;
        en.from_cap          = in_cap;
        const uint64_t cid   = in_cap ? dc.cap_id[l.queue] : 0u;
        en.cap_id            = cid;
        en.cap_unknown       = in_cap && (cid == 0u);
        en.replay_gen        = dc.replay_gen;
        en.capture_id        = 0u;
        en.graph_instance_id = 0u;
        en.graph_state.reset();
        if (in_cap) {
            int cap_q = l.queue;
            if (dc.active_capture_id[cap_q] == 0u) {
                for (int qi = 0; qi < q4_n_queues; ++qi) {
                    if (dc.active_capture_id[qi] != 0u) {
                        cap_q = qi;
                        break;
                    }
                }
            }
            en.capture_id = dc.active_capture_id[cap_q];
            if (en.capture_id != 0u) {
                dc.cap_recorded_evs[cap_q].push_back(h);
            }
        }
    }
    return h;
}

void q4g_ops_base::event_wait(const q4_launch & l, int ev) {
    const q4g_stream_t s           = p_->native(l);
    q4g_event_t        ev_obj      = nullptr;
#if defined(_WIN32) && defined(Q4_GPU_HIP) && !defined(Q4_GPU_EMU)
    int                ev_dev      = -1;
    bool               dst_in_cap  = false;
#endif
    bool               ev_from_cap = false;
    uint64_t           ev_cap_id   = 0u;
    bool               ev_cap_unk  = false;
    {
        std::lock_guard<std::mutex> lk(p_->mu);
        const impl::ev_entry & en = p_->event(ev);
        ev_obj      = en.e;
#if defined(_WIN32) && defined(Q4_GPU_HIP) && !defined(Q4_GPU_EMU)
        ev_dev      = en.dev;
        dst_in_cap  = p_->devs[(size_t) l.dev].queue_capturing[l.queue];
#endif
        ev_from_cap = en.from_cap;
        ev_cap_id   = en.cap_id;
        ev_cap_unk  = en.cap_unknown;
    }
#if defined(_WIN32) && defined(Q4_GPU_HIP) && !defined(Q4_GPU_EMU)
    if (ev_dev >= 0 && ev_dev != l.dev && !ev_from_cap && !dst_in_cap) {
        p_->use(ev_dev);
        const q4g_error_t sync_err = Q4G(EventSynchronize)(ev_obj);
        p_->use(l.dev);
        Q4G_CTX(sync_err);
    } else {
        Q4G_CTX(Q4G(StreamWaitEvent)(s, ev_obj, 0));
    }
#else
    Q4G_CTX(Q4G(StreamWaitEvent)(s, ev_obj, 0));
#endif
    // P2.1: Propagate capture identity across event-joined streams so writes submitted on a joined
    // queue are merged into the enclosing capture's recorded write list.
    if (ev_from_cap || ev_cap_id != 0u || ev_cap_unk) {
        std::lock_guard<std::mutex> lk(p_->mu);
        impl::dev_ctx & dc = p_->devs[(size_t) l.dev];
        if (ev_cap_id != 0u) {
            if (dc.cap_id[l.queue] == 0u) {
                dc.cap_id[l.queue] = ev_cap_id;
            } else if (dc.cap_id[l.queue] != ev_cap_id) {
                p_->merge_cap_into_locked(ev_cap_id, dc.cap_id[l.queue]);
            }
        } else {
            p_->mark_all_caps_overflow_locked();
        }
    }
}

bool q4g_ops_base::event_done(int ev) {
    q4g_event_t                                 ev_obj             = nullptr;
    bool                                        from_cap           = false;
    int                                         ev_dev             = -1;
    int                                         ev_queue           = q4_queue_compute;
    uint64_t                                    ev_graph_id        = 0u;
    uint32_t                                    failed_queues_mask = 0u;
    std::shared_ptr<impl::graph_replay_state>   gstate;
    std::shared_ptr<impl::replay_record>        rec;
    bool                                        g_last_failed      = true;
    q4g_stream_t                                launch_qs          = nullptr;
    {
        std::lock_guard<std::mutex> lk(p_->mu);
        const impl::ev_entry & en = p_->event(ev);
        ev_obj             = en.e;
        from_cap           = en.from_cap;
        ev_dev             = en.dev;
        ev_queue           = en.queue;
        ev_graph_id        = en.graph_instance_id;
        gstate             = en.graph_state;
        const impl::dev_ctx & dc = p_->devs[(size_t) ev_dev];
        failed_queues_mask = dc.failed_queues_mask;
        if (gstate != nullptr) {
            rec           = gstate->last_replay;
            g_last_failed = gstate->last_failed;
            if (rec != nullptr && rec->launch_queue >= 0 && rec->launch_queue < q4_n_queues) {
                launch_qs = dc.q[rec->launch_queue];
            }
        }
    }
    if (from_cap) {
        const q4g_stream_t qs = p_->native(q4_launch{ ev_dev, ev_queue, {} });
        // A08: Never certify capture before replay, while capturing, after this graph's launch failed,
        // or from an unrelated graph G2 launching on the same device.
        if (impl::capturing(qs)) {
            return false;
        }
        if (gstate == nullptr || ev_graph_id == 0u || g_last_failed || rec == nullptr) {
            return false;
        }
        if (!rec->complete_ok || rec->failed || rec->graph_instance_id != ev_graph_id) {
            return false;
        }
        const uint32_t relevant_mask = rec->participating_queues_mask | (1u << (unsigned) ev_queue);
        if ((failed_queues_mask & relevant_mask) != 0u) {
            return false;
        }
        const int fail_mode = g_ctx_fail_event_op.load(std::memory_order_acquire);
        {
            std::lock_guard<std::mutex> elk(rec->ev_mu);
            if (!rec->ev_completed) {
                if (rec->ev == nullptr) {
                    return false;
                }
                const q4g_error_t re =
                    (fail_mode == 5) ? Q4G(ErrorInvalidValue) : Q4G(EventQuery)(rec->ev);
                if (re == Q4G(ErrorNotReady)) {
                    if (Q4G(PeekAtLastError)() == Q4G(ErrorNotReady)) {
                        (void) Q4G(GetLastError)();
                    }
                    return false;
                }
                if (re != Q4G(Success)) {
                    Q4G_CTX(re);
                    return false;
                }
                rec->ev_completed = true;
            } else if (fail_mode == 5) {
                Q4G_CTX(Q4G(ErrorInvalidValue));
                return false;
            }
        }
        if (launch_qs != nullptr && launch_qs != qs) {
            const q4g_error_t lse = Q4G(StreamQuery)(launch_qs);
            if (lse == Q4G(ErrorNotReady)) {
                if (Q4G(PeekAtLastError)() == Q4G(ErrorNotReady)) {
                    (void) Q4G(GetLastError)();
                }
                return false;
            }
            if (lse != Q4G(Success)) {
                Q4G_CTX(lse);
                return false;
            }
        }
        const q4g_error_t se = Q4G(StreamQuery)(qs);
        if (se == Q4G(Success)) {
            return true;
        }
        if (se == Q4G(ErrorNotReady)) {
            if (Q4G(PeekAtLastError)() == Q4G(ErrorNotReady)) {
                (void) Q4G(GetLastError)();
            }
            return false;
        }
        Q4G_CTX(se);
        return false;
    }
#if defined(_WIN32) && defined(Q4_GPU_HIP) && !defined(Q4_GPU_EMU)
    if (ev_dev >= 0) {
        p_->use(ev_dev);
    }
#endif
    const q4g_error_t e = Q4G(EventQuery)(ev_obj);
    if (e == Q4G(Success)) {
        return true;
    }
    if (e == Q4G(ErrorNotReady)) {
        // not an error; a runtime that keeps it as the last error must not report it to the next launch check
        if (Q4G(PeekAtLastError)() == Q4G(ErrorNotReady)) {
            (void) Q4G(GetLastError)();
        }
        return false;
    }
    Q4G_CTX(e);
    return false;
}

void q4g_ops_base::event_free(int ev) {
    int  ev_dev   = -1;
    int  ev_queue = q4_queue_compute;
    bool from_cap = false;
    {
        std::lock_guard<std::mutex> lk(p_->mu);
        if (ev < 0 || ev >= (int) p_->evs.size() || !p_->evs[(size_t) ev].live) {
            return;
        }
        impl::ev_entry & e = p_->evs[(size_t) ev];
        e.live             = false;
        e.graph_state.reset();
        e.capture_id        = 0u;
        e.graph_instance_id = 0u;
        ev_dev              = e.dev;
        ev_queue            = e.queue;
        from_cap            = e.from_cap;
        if (p_->is_dev_unsafe(ev_dev)) {
            // A03: Do not recycle or destroy native event while its device drain is unproved; release_all quarantines it.
            return;
        }
        if (!from_cap) {
            p_->ev_idle[(size_t) ev_dev].push_back(ev);
            return;
        }
    }
    // Capture-origin event: defer recycling only while the originating stream is actively capturing;
    // outside capture, destroy and recreate cleanly so late frees do not stay held indefinitely.
    const q4g_stream_t s = p_->native(q4_launch{ ev_dev, ev_queue, {} });
    if (impl::capturing(s)) {
        std::lock_guard<std::mutex> lk(p_->mu);
        p_->ev_cap_held[(size_t) ev_dev].push_back(ev);
        return;
    }
    const int       rt_dev = p_->devs[(size_t) ev_dev].rt;
    q4g_event_guard fresh{ rt_dev, nullptr, nullptr };
    const bool      created = (Q4G(EventCreateWithFlags)(&fresh.ev, Q4G(EventDisableTiming)) == Q4G(Success));
    std::lock_guard<std::mutex> lk(p_->mu);
    impl::ev_entry & e = p_->evs[(size_t) ev];
    if (e.e != nullptr) {
        (void) Q4G(EventDestroy)(e.e);
        e.e = nullptr;
    }
    e.from_cap = false;
    if (created) {
        p_->ev_idle[(size_t) ev_dev].reserve(p_->ev_idle[(size_t) ev_dev].size() + 1u);
        e.e = fresh.release();
        p_->ev_idle[(size_t) ev_dev].push_back(ev);
    }
}

void q4g_ops_base::sync(const q4_launch & l) {
    if (p_->peer_quarantined.load(std::memory_order_acquire)) {
        throw q4::error("q4g_ctx: context quarantined after unretired peer copy failure");
    }
    const q4g_stream_t s = p_->native(l);
#if !defined(Q4_GPU_EMU)
    // H29a: Bounded adaptive EventQuery spin-poll on short decode/verify rounds (capped at 2x recent EMA,
    // [150 us, 2000 us]) to avoid ~300-400 us OS futex wake latency, falling back to blocking EventSynchronize
    // on longer prefill rounds. Disable via MAYA_Q4_SYNC_SPIN=0.
    static const bool spin_enabled = []() {
        const char * v = std::getenv("MAYA_Q4_SYNC_SPIN");
        return !(v != nullptr && v[0] == '0' && v[1] == '\0');
    }();
    if (spin_enabled && !impl::capturing(s)) {
        const int ev = event_record(l);
        struct ev_guard {
            q4g_ops_base * self;
            int            h;
            ~ev_guard() { self->event_free(h); }
        } guard{ this, ev };
        q4g_event_t ev_obj = nullptr;
        double      ema_us = 250.0;
        {
            std::lock_guard<std::mutex> lk(p_->mu);
            ev_obj = p_->event(ev).e;
            ema_us = p_->devs[(size_t) l.dev].sync_ema_us;
        }
        const double budget_us = std::clamp(2.0 * ema_us, 150.0, 2000.0);
        const auto   t0        = std::chrono::steady_clock::now();
        bool         ready     = false;
        for (;;) {
            const q4g_error_t e = Q4G(EventQuery)(ev_obj);
            if (e == Q4G(Success)) {
                ready = true;
                break;
            }
            if (e != Q4G(ErrorNotReady)) {
                Q4G_CTX(e);
            }
            if (Q4G(PeekAtLastError)() == Q4G(ErrorNotReady)) {
                (void) Q4G(GetLastError)();
            }
            const double elapsed_us =
                std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
            if (elapsed_us >= budget_us) {
                break;
            }
        }
        if (!ready) {
            Q4G_CTX(Q4G(EventSynchronize)(ev_obj));
        }
        const double total_us =
            std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
        const double clamped_us = std::clamp(total_us, 10.0, 4000.0);
        {
            std::lock_guard<std::mutex> lk(p_->mu);
            impl::dev_ctx & dc = p_->devs[(size_t) l.dev];
            double &        ema = dc.sync_ema_us;
            ema                 = 0.85 * ema + 0.15 * clamped_us;
            dc.queue_sync_epoch[l.queue] += 1u;
            // A08: Clear only this queue's failure bit; never let an unrelated idle queue clear a failed launch queue.
            dc.failed_queues_mask &= ~(1u << (unsigned) l.queue);
            if (dc.failed_queues_mask == 0u) {
                dc.replay_failed = false;
            }
        }
        return;
    }
#endif
    Q4G_CTX(Q4G(StreamSynchronize)(s));
    {
        std::lock_guard<std::mutex> lk(p_->mu);
        impl::dev_ctx & dc = p_->devs[(size_t) l.dev];
        dc.queue_sync_epoch[l.queue] += 1u;
        dc.failed_queues_mask &= ~(1u << (unsigned) l.queue);
        if (dc.failed_queues_mask == 0u) {
            dc.replay_failed = false;
        }
    }
}

void q4g_ops_base::graph_begin(const q4_launch & l) {
    const q4g_stream_t s = p_->native(l);
    const uint64_t fg = fitq_scratch_generation(l.dev);
    const uint64_t sg = graph_scratch_generation(l.dev);
    // A09 / B02: Track capture ownership per (dev, queue) and snapshot peer generation BEFORE StreamBeginCapture
    // so unmatched graph_end on another queue can never decrement this queue's active_captures!
    const uint64_t cap_peer_gen = q4g_peer_context_generation();
    {
        std::lock_guard<std::mutex> lk(p_->mu);
        impl::dev_ctx & dc = p_->devs[(size_t) l.dev];
        if (dc.queue_capturing[l.queue]) {
            throw q4::error("q4g_ctx::graph_begin: queue is already capturing");
        }
        dc.queue_capturing[l.queue]  = true;
        dc.capture_peer_gen[l.queue] = cap_peer_gen;
        ++p_->active_captures;
    }
    const q4g_error_t e = Q4G(StreamBeginCapture)(s, Q4G(StreamCaptureModeThreadLocal));
    if (e != Q4G(Success)) {
        {
            std::lock_guard<std::mutex> lk(p_->mu);
            impl::dev_ctx & dc = p_->devs[(size_t) l.dev];
            if (dc.queue_capturing[l.queue]) {
                dc.queue_capturing[l.queue]  = false;
                dc.capture_peer_gen[l.queue] = 0u;
                if (p_->active_captures > 0) --p_->active_captures;
            }
        }
#if !defined(Q4_GPU_EMU)
        Q4G(StreamCaptureStatus) st = Q4G(StreamCaptureStatusNone);
        if (Q4G(StreamIsCapturing)(s, &st) == Q4G(Success) && st == Q4G(StreamCaptureStatusNone)) {
            (void) Q4G(GetLastError)();
        }
#else
        (void) Q4G(GetLastError)();
#endif
        ctx_fail("StreamBeginCapture", e);
    }
    {
        std::lock_guard<std::mutex> lk(p_->mu);
        impl::dev_ctx & dc          = p_->devs[(size_t) l.dev];
        dc.active_capture_id[l.queue] = g_next_capture_uid.fetch_add(1u, std::memory_order_relaxed);
        dc.cap_recorded_evs[l.queue].clear();
        dc.cap_fitq_gen[l.queue]    = fg;
        dc.cap_scratch_gen[l.queue] = sg;
        dc.cap_active[l.queue]      = true;
        const uint64_t cid          = ++p_->next_cap_id;
        dc.cap_id[l.queue]          = cid;
        try {
            p_->active_caps[cid] = impl::cap_record{};
        } catch (...) {
            dc.cap_id[l.queue] = 0u;
            p_->mark_all_caps_overflow_locked();
        }
    }
}

int q4g_ops_base::graph_end(const q4_launch & l) {
    if (p_->peer_quarantined.load(std::memory_order_acquire)) {
        throw q4::error("q4g_ctx: context quarantined after unretired peer copy failure");
    }
    p_->check_dev(l.dev);
    if (l.queue < 0 || l.queue >= q4_n_queues) {
        throw q4::error("q4g_ctx: no queue " + std::to_string(l.queue));
    }
    p_->use(l.dev);
    const q4g_stream_t s      = p_->devs[(size_t) l.dev].q[l.queue];
    const int          rt_dev = p_->devs[(size_t) l.dev].rt;
    bool               had_queue_cap = false;
    uint64_t           cap_peer_gen  = 0u;
    {
        std::lock_guard<std::mutex> lk(p_->mu);
        impl::dev_ctx & dc = p_->devs[(size_t) l.dev];
        had_queue_cap      = dc.queue_capturing[l.queue];
        cap_peer_gen       = dc.capture_peer_gen[l.queue];
    }
    // A09: Decrement active_captures ONLY if THIS queue actually owned an active capture!
    struct cap_pin_guard {
        impl * p;
        int    dev;
        int    queue;
        bool   armed = false;
        ~cap_pin_guard() noexcept {
            if (!armed) return;
            std::lock_guard<std::mutex> lk(p->mu);
            impl::dev_ctx & dc = p->devs[(size_t) dev];
            if (dc.queue_capturing[queue]) {
                dc.queue_capturing[queue]   = false;
                dc.capture_peer_gen[queue]  = 0u;
                dc.active_capture_id[queue] = 0u;
                dc.cap_recorded_evs[queue].clear();
                if (p->active_captures > 0) --p->active_captures;
            }
        }
    } cap_guard{ p_.get(), l.dev, l.queue, had_queue_cap };

    q4g_graph_guard    gg{ rt_dev, nullptr };
    const q4g_error_t  ce = Q4G(StreamEndCapture)(s, &gg.g);
    uint64_t cap_fg = 0u, cap_sg = 0u;
    bool     had_cap  = false;
    bool     w_ovf    = false;
    std::vector<impl::cap_write_span> rec_writes;
    {
        std::lock_guard<std::mutex> lk(p_->mu);
        impl::dev_ctx & dc  = p_->devs[(size_t) l.dev];
        cap_fg              = dc.cap_fitq_gen[l.queue];
        cap_sg              = dc.cap_scratch_gen[l.queue];
        had_cap             = dc.cap_active[l.queue];
        const uint64_t cid_w = dc.cap_id[l.queue];
        dc.cap_active[l.queue] = false;
        if (cid_w != 0u) {
            auto cit = p_->active_caps.find(cid_w);
            if (cit != p_->active_caps.end()) {
                w_ovf = cit->second.writes_overflow;
                rec_writes.swap(cit->second.writes);
                p_->active_caps.erase(cit);
            } else {
                w_ovf = true;
            }
            for (impl::dev_ctx & d : p_->devs) {
                for (int q = 0; q < q4_n_queues; ++q) {
                    if (d.cap_id[q] == cid_w) {
                        d.cap_id[q] = 0u;
                    }
                }
            }
        } else if (had_cap) {
            w_ovf = true;
        }
        auto & held = p_->ev_cap_held[(size_t) l.dev];
        p_->ev_idle[(size_t) l.dev].reserve(p_->ev_idle[(size_t) l.dev].size() + held.size());
        for (int h : held) {
            impl::ev_entry & ev = p_->evs[(size_t) h];
            if (ev.e != nullptr) {
                (void) Q4G(EventDestroy)(ev.e);
                ev.e = nullptr;
            }
            ev.from_cap    = false;
            ev.cap_id      = 0u;
            ev.cap_unknown = false;
            q4g_event_guard eg{ rt_dev, nullptr, nullptr };
            if (Q4G(EventCreateWithFlags)(&eg.ev, Q4G(EventDisableTiming)) == Q4G(Success)) {
                ev.e = eg.release();
                p_->ev_idle[(size_t) l.dev].push_back(h);
            }
        }
        held.clear();
    }
    if (ce != Q4G(Success)) {
#if !defined(Q4_GPU_EMU)
        Q4G(StreamCaptureStatus) st = Q4G(StreamCaptureStatusNone);
        if (Q4G(StreamIsCapturing)(s, &st) == Q4G(Success) && st == Q4G(StreamCaptureStatusNone)) {
            (void) Q4G(GetLastError)();
        }
#else
        (void) Q4G(GetLastError)();
#endif
        ctx_fail("StreamEndCapture", ce);
    }
    p_->check_healthy(l.dev);
    const uint64_t end_fg = fitq_scratch_generation(l.dev);
    const uint64_t end_sg = graph_scratch_generation(l.dev);
    if (had_cap && (end_fg != cap_fg || end_sg != cap_sg) && retired_scratch_count(l.dev) == 0u) {
        throw q4::error("q4g_ctx: scratch storage generation changed during graph capture");
    }
    if (p_->devs.size() > 1u && !p_->peer_disabled && cap_peer_gen != 0u &&
        q4g_peer_context_generation() != cap_peer_gen) {
        throw q4::error("q4g_ctx::graph_end: peer context generation invalidated during graph capture");
    }
    q4g_graph_exec_guard xg{ rt_dev, nullptr };
    const q4g_error_t    e = q4g_graph_instantiate(&xg.x, gg.g);
    if (e != Q4G(Success)) {
        (void) Q4G(GetLastError)();
        ctx_fail("graph_instantiate", e);
    }
    // A09: Optional pre-publication test hook invoked while active_captures > 0 and BEFORE p_->graphs insert.
    {
        q4g_ctx_test_hook_fn hook = nullptr;
        void *               ud   = nullptr;
        {
            std::lock_guard<std::mutex> hlk(g_ctx_launch_hook_mu);
            hook = g_ctx_graph_end_hook;
            ud   = g_ctx_graph_end_hook_ud;
        }
        if (hook != nullptr) {
            hook(l.dev, l.queue, ud);
        }
    }
    // N09 / R36: Allocate graph_replay_state, pre-allocated quarantine node, and table space BEFORE releasing xg.
    auto gstate = std::make_shared<impl::graph_replay_state>();
    std::unique_ptr<q4g_quarantined_resource> gqnode(new q4g_quarantined_resource{});
    std::lock_guard<std::mutex> lk(p_->mu);
    if (p_->graph_idle.empty()) {
        p_->graphs.reserve(p_->graphs.size() + 1u);
        p_->graph_idle.reserve(p_->graphs.size() + 1u);
    }
    impl::dev_ctx & dc  = p_->devs[(size_t) l.dev];
    // B11 / A06: Process-global monotonic executable UID so cross-device frees never collide.
    const uint64_t  gid = g_next_graph_exec_uid.fetch_add(1u, std::memory_order_relaxed);
    gstate->graph_instance_id = gid;
    const uint64_t cid = dc.active_capture_id[l.queue];
    int h = -1;
    if (!p_->graph_idle.empty()) {
        h = p_->graph_idle.back();
        p_->graph_idle.pop_back();
    } else {
        h = (int) p_->graphs.size();
        p_->graphs.emplace_back();
    }
    const uint64_t pub_fg         = fitq_scratch_generation(l.dev);
    const uint64_t pub_sg         = graph_scratch_generation(l.dev);
    const uint64_t saved_peer_gen = (p_->devs.size() > 1u && !p_->peer_disabled) ? cap_peer_gen : 0u;
    p_->graphs[(size_t) h] = impl::graph_entry{ xg.release(), gqnode.release(), l.dev, true, gid, saved_peer_gen, cid,
                                                l.queue, gstate, pub_fg, pub_sg, std::move(rec_writes), w_ovf };
    for (int eh : dc.cap_recorded_evs[l.queue]) {
        if (eh >= 0 && eh < (int) p_->evs.size()) {
            impl::ev_entry & ev = p_->evs[(size_t) eh];
            if (ev.from_cap && ev.capture_id == cid) {
                ev.graph_instance_id = gid;
                ev.graph_state       = gstate;
            }
        }
    }
    if (dc.queue_capturing[l.queue]) {
        dc.queue_capturing[l.queue]   = false;
        dc.capture_peer_gen[l.queue]  = 0u;
        dc.active_capture_id[l.queue] = 0u;
        dc.cap_recorded_evs[l.queue].clear();
        if (p_->active_captures > 0) --p_->active_captures;
    }
    cap_guard.armed = false;
    return h;
}

void q4g_ops_base::graph_launch(const q4_launch & l, int graph) {
    if (p_->peer_quarantined.load(std::memory_order_acquire)) {
        throw q4::error("q4g_ctx: context quarantined after unretired peer copy failure");
    }
    const q4g_stream_t s = p_->native(l);
    // Validate scratch generations BEFORE taking replay_mu / mutating replay state so stale graph
    // replay fails cleanly without disarming a healthy active replay record.
    {
        uint64_t g_fg = 0u, g_sg = 0u;
        int      g_dev = -1;
        {
            std::lock_guard<std::mutex> lk(p_->mu);
            const impl::graph_entry & ge = p_->graph(graph);
            g_dev = ge.dev;
            g_fg  = ge.fitq_gen;
            g_sg  = ge.scratch_gen;
        }
        if (g_dev != l.dev) {
            throw q4::error("q4g_ctx::graph_launch: graph belongs to device " + std::to_string(g_dev) +
                            ", not device " + std::to_string(l.dev));
        }
        if (fitq_scratch_generation(l.dev) != g_fg) {
            throw q4::error("q4g_ctx: captured graph invalidated by FITQ scratch reallocation or recovery");
        }
        if (graph_scratch_generation(l.dev) != g_sg) {
            throw q4::error("q4g_ctx: captured graph invalidated by scratch storage reallocation");
        }
    }
    // W5 / A08: Serialize per-device replay, dependent-queue join, completion record, and graph_free.
    std::lock_guard<std::mutex> rlk(*p_->devs[(size_t) l.dev].replay_mu);
    const bool                  in_cap    = impl::capturing(s);
    const int                   fail_mode = g_ctx_fail_event_op.load(std::memory_order_acquire);
    const q4g_error_t           inj_err   = Q4G(ErrorInvalidValue);
    q4g_graph_exec_t            x          = nullptr;
    q4g_event_t                 rev        = nullptr;
    q4g_quarantined_resource *  rev_qnode  = nullptr;
    q4g_event_t                 jev        = nullptr;
    q4g_stream_t                other_q[q4_n_queues] = {};
    uint64_t                    gid                = 0u;
    uint64_t                    ge_peer_gen        = 0u;
    uint64_t                    outer_cap_peer_gen = 0u;
    std::shared_ptr<impl::graph_replay_state> gstate;
    std::shared_ptr<impl::replay_record>      new_rec;
    q4g_peer_admission_lease                  peer_lease;

    // C01 / N09 / R36: Non-allocating rollback guard owns rev and rev_qnode as soon as acquired/created.
    struct rev_return_guard {
        impl *                                    p;
        int                                       dev;
        q4g_event_t                               ev;
        q4g_quarantined_resource *                qnode;
        std::shared_ptr<impl::graph_replay_state> gstate;
        bool                                      armed;
        ~rev_return_guard() noexcept {
            if (!armed) return;
            std::lock_guard<std::mutex> lk(p->mu);
            impl::dev_ctx & dc = p->devs[(size_t) dev];
            if (ev != nullptr) {
                if (dc.idle_replay_evs.size() < dc.idle_replay_evs.capacity()) {
                    dc.idle_replay_evs.push_back(impl::idle_replay_ev{ ev, qnode });
                    qnode = nullptr;
                } else {
                    (void) Q4G(SetDevice)(dc.rt);
                    (void) Q4G(EventDestroy)(ev);
                    if (p->live_private_evs != nullptr) {
                        p->live_private_evs->fetch_sub(1, std::memory_order_relaxed);
                    }
                    delete qnode;
                    qnode = nullptr;
                }
                ev = nullptr;
            } else {
                delete qnode;
                qnode = nullptr;
            }
            dc.replay_armed  = false;
            dc.replay_failed = true;
            if (gstate != nullptr) {
                gstate->last_failed = true;
            }
        }
    } rguard{ p_.get(), l.dev, nullptr, nullptr, nullptr, false };

    {
        std::lock_guard<std::mutex> lk(p_->mu);
        const impl::graph_entry & ge = p_->graph(graph);
        if (ge.dev != l.dev) {
            throw q4::error("q4g_ctx::graph_launch: graph belongs to device " + std::to_string(ge.dev) +
                            ", not device " + std::to_string(l.dev));
        }
        x           = ge.x;
        gid         = ge.instance_id;
        ge_peer_gen = ge.captured_peer_gen;
        gstate      = ge.state;
        impl::dev_ctx & dc = p_->devs[(size_t) l.dev];
        if (in_cap) {
            outer_cap_peer_gen = dc.capture_peer_gen[l.queue];
        }
        if (!in_cap) {
            // Disarm BEFORE GraphLaunch so a failed join/record can never leave a stale armed event.
            dc.replay_armed        = false;
            dc.replay_failed       = true;
            dc.failed_queues_mask |= (1u << (unsigned) l.queue);
            if (gstate != nullptr) {
                gstate->last_failed = true;
            }

            // Retire completed pending replay records and immediately recycle completed native events.
            for (size_t i = 0; i < dc.pending_replays.size();) {
                auto & pr = dc.pending_replays[i];
                if (pr == nullptr) {
                    dc.pending_replays.erase(dc.pending_replays.begin() + (ptrdiff_t) i);
                    continue;
                }
                bool done = false;
                {
                    std::lock_guard<std::mutex> elk(pr->ev_mu);
                    if (pr->ev_completed || pr->ev == nullptr) {
                        done = true;
                    } else {
                        const q4g_error_t pq = (fail_mode == 5) ? inj_err : Q4G(EventQuery)(pr->ev);
                        if (pq == Q4G(Success)) {
                            pr->ev_completed = true;
                            done             = true;
                        } else if (pq == Q4G(ErrorNotReady)) {
                            if (Q4G(PeekAtLastError)() == Q4G(ErrorNotReady)) {
                                (void) Q4G(GetLastError)();
                            }
                        } else {
                            Q4G_CTX(pq);
                        }
                    }
                    if (done && pr->ev != nullptr) {
                        if (dc.idle_replay_evs.size() < dc.idle_replay_evs.capacity()) {
                            dc.idle_replay_evs.push_back(impl::idle_replay_ev{ pr->ev, pr->ev_qnode });
                            pr->ev_qnode = nullptr;
                        } else {
                            (void) Q4G(SetDevice)(dc.rt);
                            (void) Q4G(EventDestroy)(pr->ev);
                            p_->live_private_evs->fetch_sub(1, std::memory_order_relaxed);
                            delete pr->ev_qnode;
                            pr->ev_qnode = nullptr;
                        }
                        pr->ev = nullptr;
                    }
                }
                if (done) {
                    dc.pending_replays.erase(dc.pending_replays.begin() + (ptrdiff_t) i);
                } else {
                    ++i;
                }
            }
            dc.pending_replays.reserve(dc.pending_replays.size() + 1u);
            if (dc.active_replay != nullptr) {
                auto        prev      = std::move(dc.active_replay);
                bool        prev_done = false;
                q4g_error_t rq_err    = Q4G(Success);
                {
                    std::lock_guard<std::mutex> elk(prev->ev_mu);
                    if (prev->ev_completed || prev->ev == nullptr) {
                        prev_done = true;
                    } else {
                        const q4g_error_t rq = (fail_mode == 5) ? inj_err : Q4G(EventQuery)(prev->ev);
                        if (rq == Q4G(Success)) {
                            prev->ev_completed = true;
                            prev_done          = true;
                        } else if (rq == Q4G(ErrorNotReady)) {
                            if (Q4G(PeekAtLastError)() == Q4G(ErrorNotReady)) {
                                (void) Q4G(GetLastError)();
                            }
                        } else {
                            rq_err = rq;
                        }
                    }
                    if (prev_done && prev->ev != nullptr) {
                        rev           = prev->ev;
                        rev_qnode     = prev->ev_qnode;
                        prev->ev      = nullptr;
                        prev->ev_qnode = nullptr;
                    }
                }
                if (rq_err != Q4G(Success)) {
                    dc.pending_replays.push_back(std::move(prev));
                    Q4G_CTX(rq_err);
                }
                if (!prev_done) {
                    dc.pending_replays.push_back(std::move(prev));
                }
            }
            if (rev == nullptr && !dc.idle_replay_evs.empty()) {
                rev       = dc.idle_replay_evs.back().ev;
                rev_qnode = dc.idle_replay_evs.back().qnode;
                dc.idle_replay_evs.pop_back();
            }
            if (rev == nullptr) {
                std::unique_ptr<q4g_quarantined_resource> qn(new q4g_quarantined_resource{});
                q4g_event_guard eg{ dc.rt, nullptr, p_->live_private_evs.get() };
                Q4G_CTX(Q4G(EventCreateWithFlags)(&eg.ev, Q4G(EventDisableTiming)));
                p_->live_private_evs->fetch_add(1, std::memory_order_relaxed);
                rev       = eg.release();
                rev_qnode = qn.release();
            }
            // C01 / N09 / R36: Immediately bind rev & rev_qnode to rguard BEFORE allocating new_rec or join_ev!
            rguard.ev     = rev;
            rguard.qnode  = rev_qnode;
            rguard.gstate = gstate;
            rguard.armed  = true;
            new_rec                   = std::make_shared<impl::replay_record>();
            new_rec->live_private_evs = p_->live_private_evs;
            if (dc.join_ev == nullptr) {
                std::unique_ptr<q4g_quarantined_resource> jqn(new q4g_quarantined_resource{});
                q4g_event_guard jeg{ dc.rt, nullptr, p_->live_private_evs.get() };
                const q4g_error_t je =
                    (fail_mode == 4) ? inj_err : Q4G(EventCreateWithFlags)(&jeg.ev, Q4G(EventDisableTiming));
                Q4G_CTX(je);
                p_->live_private_evs->fetch_add(1, std::memory_order_relaxed);
                dc.join_ev       = jeg.release();
                dc.join_ev_qnode = jqn.release();
            }
            jev = dc.join_ev;
            for (int qi = 0; qi < q4_n_queues; ++qi) {
                other_q[qi] = dc.q[qi];
            }
        }
    }

    // B02: Validate child/replayed graph peer generation EVEN during nested graph capture (in_cap == true),
    // rejecting stale child insertion into a new epoch before GraphLaunch appends any child nodes!
    if (ge_peer_gen != 0u && p_->devs.size() > 1u && !p_->peer_disabled) {
        peer_lease = q4g_peer_acquire_admission_lease(ge_peer_gen);
        if (!peer_lease.ok() || (in_cap && outer_cap_peer_gen != 0u && ge_peer_gen != outer_cap_peer_gen)) {
            throw q4::error("q4g_ctx::graph_launch: peer epoch invalidated since graph capture; "
                            "stale multi-GPU graph replay or nested capture rejected");
        }
    }
    // P2.1: Invalidate host mirrors and mark pending pinned writes for EVERY destination recorded in this graph
    // BEFORE launching replay so replayed D2D/H2D/fill writes can never leave stale bytes marked current.
    // When launching a child graph inside an enclosing capture, also propagate its write spans into that capture.
    {
        std::lock_guard<std::mutex> lk(p_->mu);
        const impl::graph_entry & ge = p_->graph(graph);
        if (ge.writes_overflow) {
            p_->invalidate_all_locked(l.dev, l.queue);
            if (in_cap) {
                p_->mark_cap_overflow_locked(l.dev, l.queue);
            }
        } else {
            for (const auto & ws : ge.recorded_writes) {
                p_->invalidate_span_locked(ws.addr, ws.bytes, l.dev, l.queue);
                if (in_cap) {
                    p_->record_cap_write_locked(l.dev, l.queue, ws.addr, ws.bytes);
                }
            }
        }
    }

    // Optional deterministic test hook while holding replay_mu (proves graph_free serialization under A08).
    {
        q4g_ctx_test_hook_fn hook = nullptr;
        void *               ud   = nullptr;
        {
            std::lock_guard<std::mutex> hlk(g_ctx_launch_hook_mu);
            hook = g_ctx_launch_hook;
            ud   = g_ctx_launch_hook_ud;
        }
        if (hook != nullptr) {
            hook(l.dev, l.queue, ud);
        }
    }

#if defined(_WIN32) && defined(Q4_GPU_HIP) && !defined(Q4_GPU_EMU)
    // ROCm/clr on Windows WDDM dispatches single-stream captured graphs via flat AQL batches without
    // an entry wait Marker for preceding async H2D copies or an exit ActiveSignal / system-scope L2
    // flush for trailing >64 KiB SDMA D2H / peer copies (e.g. StepGraph::run_logits). Drain `s`
    // across top-level GraphLaunch so opt-in HIP graphs execute with strict DMA ordering.
    if (!in_cap) {
        p_->use(l.dev);
        Q4G_CTX(Q4G(StreamSynchronize)(s));
    }
#endif
    Q4G_CTX(Q4G(GraphLaunch)(x, s));
    if (!in_cap) {
        p_->use(l.dev);
#if defined(_WIN32) && defined(Q4_GPU_HIP) && !defined(Q4_GPU_EMU)
        Q4G_CTX(Q4G(StreamSynchronize)(s));
#endif
        // A08: Track exact queues actually joined onto the replay stream; never clear failure bits of skipped queues.
        uint32_t joined_queues_mask = (1u << (unsigned) l.queue);
        for (int qi = 0; qi < q4_n_queues; ++qi) {
            if (other_q[qi] != nullptr && other_q[qi] != s && !impl::capturing(other_q[qi])) {
                {
                    std::lock_guard<std::mutex> lk(p_->mu);
                    p_->devs[(size_t) l.dev].failed_queues_mask |= (1u << (unsigned) qi);
                }
                const q4g_error_t er = (fail_mode == 1) ? inj_err : Q4G(EventRecord)(jev, other_q[qi]);
                Q4G_CTX(er);
                const q4g_error_t ew = (fail_mode == 2) ? inj_err : Q4G(StreamWaitEvent)(s, jev, 0);
                Q4G_CTX(ew);
                joined_queues_mask |= (1u << (unsigned) qi);
            }
        }
        const q4g_error_t ef = (fail_mode == 3) ? inj_err : Q4G(EventRecord)(rev, s);
        Q4G_CTX(ef);
        {
            std::lock_guard<std::mutex> lk(p_->mu);
            impl::dev_ctx & dc = p_->devs[(size_t) l.dev];
            ++dc.replay_gen;
            new_rec->gen                       = dc.replay_gen;
            new_rec->graph_instance_id         = gid;
            new_rec->participating_queues_mask = joined_queues_mask;
            new_rec->launch_queue              = l.queue;
            new_rec->rt_dev                    = dc.rt;
            new_rec->complete_ok               = true;
            new_rec->failed                    = false;
            new_rec->ev                        = rev;
            new_rec->ev_qnode                  = rev_qnode;
            if (gstate != nullptr) {
                gstate->last_replay = new_rec;
                gstate->last_failed = false;
            }
            dc.active_replay       = std::move(new_rec);
            dc.replay_armed        = true;
            dc.failed_queues_mask &= ~joined_queues_mask;
            dc.replay_failed       = (dc.failed_queues_mask != 0u);
        }
        rguard.ev    = nullptr;
        rguard.qnode = nullptr;
        rguard.armed = false;
    }
}

void q4g_ops_base::graph_free(int graph) {
    int dev = -1;
    {
        std::lock_guard<std::mutex> lk(p_->mu);
        if (graph < 0 || graph >= (int) p_->graphs.size() || !p_->graphs[(size_t) graph].live) {
            return;
        }
        dev = p_->graphs[(size_t) graph].dev;
    }
    if (dev < 0 || dev >= (int) p_->devs.size()) {
        return;
    }
    // A08: Lock replay_mu BEFORE mu (same lock order as graph_launch) so graph_free can never destroy
    // a graph executable concurrently with graph_launch lookup/execution.
    std::lock_guard<std::mutex> rlk(*p_->devs[(size_t) dev].replay_mu);
    q4g_graph_exec_t            x          = nullptr;
    q4g_quarantined_resource *  qn         = nullptr;
    const bool                  dev_unsafe = p_->is_dev_unsafe(dev);
    {
        std::lock_guard<std::mutex> lk(p_->mu);
        if (graph < 0 || graph >= (int) p_->graphs.size() || !p_->graphs[(size_t) graph].live ||
            p_->graphs[(size_t) graph].dev != dev) {
            return;
        }
        impl::graph_entry & g = p_->graphs[(size_t) graph];
        x                     = g.x;
        qn                    = g.qnode;
        g                     = impl::graph_entry{};
        if (p_->graph_idle.size() < p_->graph_idle.capacity()) {
            p_->graph_idle.push_back(graph);
        }
    }
    if (dev_unsafe) {
        if (qn != nullptr) {
            p_->attach_dev_watches(qn, dev, p_->devs[(size_t) dev].q);
            qn->graph_exec = x;
            q4g_quarantine_push_resource_node(qn);
        }
        return;
    }
    delete qn;
    (void) Q4G(SetDevice)(p_->devs[(size_t) dev].rt);
    (void) Q4G(GraphExecDestroy)(x);
}

#if !defined(Q4_GPU_EMU)
uint32_t q4g_ops_base::load_kernel_blob(int dev, const void *image, size_t bytes) {
    p_->check_dev(dev);
    if (!image || bytes < 16) throw q4::error("missing or truncated blob image");
    p_->use(dev);
    auto &b = p_->blobs;
    b.images.reserve(b.images.size() + 1);
    b.images.push_back({dev, p_->devs[(size_t)dev].info.lds_max, b.load(image)});
    return static_cast<uint32_t>(b.images.size());
}

uint32_t q4g_ops_base::get_kernel_fn(uint32_t module, const char *name, size_t bytes) {
    auto &b = p_->blobs;
    const auto &m = b.lookup(module, name, bytes);
    p_->use(m.dev);
    b.entries.push_back({module, bytes, b.find(m.native, name)});
    return static_cast<uint32_t>(b.entries.size());
}

void q4g_ops_base::launch_custom(const q4_launch &l, uint32_t fn, uint32_t grid, uint32_t block,
                                 const void *args, size_t bytes, uint32_t lds) {
    auto &b = p_->blobs;
    auto f = b.check(l, fn, grid, block, args, bytes, lds);
    b.launch(f, grid, block, args, bytes, lds, p_->native(l));
}
#endif

void * q4g_ops_base::stream(const q4_launch & l) const {
    void * const s = static_cast<void *>(p_->native(l));
#if defined(Q4_GPU_HIP) && !defined(Q4_GPU_EMU)
    const impl::dev_ctx & d = p_->devs[(size_t) l.dev];
    maya::rdna_h41i::RdnaLaunchHints h{};
    h.stream       = s;
    h.fast         = l.mode.fast;
    h.prompt_fast  = l.mode.prompt_fast;
    h.rdna_wmma    = d.info.arch.rfind("gfx11", 0) == 0 || d.info.arch.rfind("gfx12", 0) == 0;
    h.rdna4        = d.info.arch.rfind("gfx12", 0) == 0;
    h.coherent_apu = d.info.integrated;
    maya::rdna_h41i::set_launch_hints(h);
#endif
    return s;
}

void * q4g_ops_base::device_ptr(void * host_mapped) const {
    if (host_mapped == nullptr) {
        return nullptr;
    }
    void * d = nullptr;
    Q4G_CTX(q4g_host_device_ptr(&d, host_mapped));
    return d;
}

int q4g_ops_base::runtime_id(int dev) const {
    p_->check_dev(dev);
    return p_->devs[(size_t) dev].rt;
}

int q4g_ops_base::live_events() const {
    std::lock_guard<std::mutex> lk(p_->mu);
    int                         n = 0;
    for (const impl::ev_entry & e : p_->evs) {
        n += e.live ? 1 : 0;
    }
    return n;
}

int q4g_ops_base::live_graphs() const {
    std::lock_guard<std::mutex> lk(p_->mu);
    int                         n = 0;
    for (const impl::graph_entry & g : p_->graphs) {
        n += g.live ? 1 : 0;
    }
    return n;
}

int q4g_ops_base::live_graphs_or_captures() const {
    std::lock_guard<std::mutex> lk(p_->mu);
    int                         n = p_->active_captures;
    for (const impl::graph_entry & g : p_->graphs) {
        n += g.live ? 1 : 0;
    }
    return n;
}

uint64_t q4g_ops_base::graph_instance_id(int graph) const {
    std::lock_guard<std::mutex> lk(p_->mu);
    if (graph < 0 || graph >= (int) p_->graphs.size() || !p_->graphs[(size_t) graph].live) {
        return 0u;
    }
    return p_->graphs[(size_t) graph].instance_id;
}

int q4g_ops_base::graph_device(int graph) const {
    std::lock_guard<std::mutex> lk(p_->mu);
    if (graph < 0 || graph >= (int) p_->graphs.size() || !p_->graphs[(size_t) graph].live) {
        return -1;
    }
    return p_->graphs[(size_t) graph].dev;
}

uint64_t q4g_ops_base::graph_capture_uid(int graph) const {
    std::lock_guard<std::mutex> lk(p_->mu);
    if (graph < 0 || graph >= (int) p_->graphs.size() || !p_->graphs[(size_t) graph].live) {
        return 0u;
    }
    return p_->graphs[(size_t) graph].capture_uid;
}

int q4g_ops_base::graph_capture_queue(int graph) const {
    std::lock_guard<std::mutex> lk(p_->mu);
    if (graph < 0 || graph >= (int) p_->graphs.size() || !p_->graphs[(size_t) graph].live) {
        return -1;
    }
    return p_->graphs[(size_t) graph].capture_queue;
}

uint64_t q4g_ops_base::active_capture_uid(int dev, int queue) const {
    if (!p_ || dev < 0 || dev >= (int) p_->devs.size() || queue < 0 || queue >= q4_n_queues) {
        return 0u;
    }
    std::lock_guard<std::mutex> lk(p_->mu);
    const impl::dev_ctx & dc = p_->devs[(size_t) dev];
    return dc.queue_capturing[queue] ? dc.active_capture_id[queue] : 0u;
}

bool q4g_ops_base::queue_is_capturing(int dev, int queue) const {
    if (!p_ || dev < 0 || dev >= (int) p_->devs.size() || queue < 0 || queue >= q4_n_queues) {
        return false;
    }
    q4g_stream_t s = nullptr;
    int          rt = -1;
    {
        std::lock_guard<std::mutex> lk(p_->mu);
        const impl::dev_ctx & dc = p_->devs[(size_t) dev];
        if (dc.queue_capturing[queue]) return true;
        s  = dc.q[queue];
        rt = dc.rt;
    }
    if (s == nullptr || rt < 0) return false;
    if (Q4G(SetDevice)(rt) != Q4G(Success)) {
        (void) Q4G(GetLastError)();
        return false;
    }
    Q4G(StreamCaptureStatus) st = Q4G(StreamCaptureStatusNone);
    if (Q4G(StreamIsCapturing)(s, &st) != Q4G(Success)) {
        (void) Q4G(GetLastError)();
        return false;
    }
    return st != Q4G(StreamCaptureStatusNone);
}

size_t q4g_ops_base::alloc_exact_base_bytes(int dev, const void * p) const {
    if (p == nullptr || dev < 0 || dev >= (int) p_->devs.size()) {
        return 0u;
    }
    std::lock_guard<std::mutex> lk(p_->mu);
    const uint64_t a  = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(p));
    const auto     it = p_->allocs.find(a);
    if (it == p_->allocs.end() || it->second.dev != dev || it->second.base != reinterpret_cast<uintptr_t>(p)) {
        return 0u;
    }
    const uint64_t end_u = static_cast<uint64_t>(it->second.end);
    return (end_u > a) ? static_cast<size_t>(end_u - a) : 0u;
}

bool q4g_ops_base::alloc_same_block(int dev, const void * a, const void * b) const {
    if (a == nullptr || b == nullptr || dev < 0 || dev >= (int) p_->devs.size()) {
        return false;
    }
    std::lock_guard<std::mutex> lk(p_->mu);
    auto find_owner = [&](const void * ptr) -> const impl::alloc_entry * {
        const uint64_t addr = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(ptr));
        auto           it   = p_->allocs.upper_bound(addr);
        if (it == p_->allocs.begin()) return nullptr;
        --it;
        if (it->second.dev != dev || addr >= static_cast<uint64_t>(it->second.end)) return nullptr;
        return &it->second;
    };
    const impl::alloc_entry * oa = find_owner(a);
    const impl::alloc_entry * ob = find_owner(b);
    return oa != nullptr && ob != nullptr && oa->alloc_id == ob->alloc_id;
}

int q4g_ops_base::live_private_replay_events() const {
    return p_->live_private_evs ? p_->live_private_evs->load(std::memory_order_acquire) : 0;
}

uint64_t q4g_ops_base::context_generation() const {
    return p_->ctx_gen;
}

bool q4g_ops_base::peer_disabled() const {
    return p_->peer_disabled;
}

bool q4g_ops_base::device_drain_unsafe(int dev) const {
    p_->check_dev(dev);
    return p_->is_dev_unsafe(dev);
}

void q4g_ops_base::mark_device_drain_unsafe(int dev) noexcept {
    // A03: External communicator drain failure involves unknown remote streams outside q4g_ctx;
    // preserve a permanent proof_missing hold instead of downgrading to a local-only DeviceSynchronize fence!
    mark_device_drain_unsafe_peer_writers(dev, nullptr, nullptr, 0u, /*unknown_remote_writers=*/true);
}

void q4g_ops_base::mark_device_drain_unsafe_peer_writers(int dev, const int * writer_rt_devs,
                                                         const void *const * writer_streams, size_t n_writers,
                                                         bool unknown_remote_writers) noexcept {
    if (!p_ || dev < 0 || dev >= (int) p_->devs.size()) return;
    constexpr uint32_t kAllQueuesMask = (1u << (unsigned) q4_n_queues) - 1u;
    try {
        std::lock_guard<std::mutex> dlk(p_->unsafe_deps_mu);
        impl::dev_ctx & d = p_->devs[(size_t) dev];
        d.unsafe_queues_mask |= kAllQueuesMask;
        for (size_t i = 0; i < n_writers; ++i) {
            const int          wrt = (writer_rt_devs != nullptr) ? writer_rt_devs[i] : -1;
            const q4g_stream_t ws  = (writer_streams != nullptr)
                                         ? static_cast<q4g_stream_t>(const_cast<void *>(writer_streams[i]))
                                         : nullptr;
            if (wrt < 0 || ws == nullptr) {
                d.unsafe_unknown_remote = true;
                continue;
            }
            bool exists = false;
            for (size_t j = 0; j < d.unsafe_peer_dep_count; ++j) {
                if (d.unsafe_peer_deps[j].rt_dev == wrt && d.unsafe_peer_deps[j].stream == ws) {
                    exists = true;
                    break;
                }
            }
            if (!exists) {
                if (d.unsafe_peer_dep_count < impl::dev_ctx::kMaxPeerDeps) {
                    d.unsafe_peer_deps[d.unsafe_peer_dep_count++] = q4g_stream_watch{ wrt, ws };
                } else {
                    d.unsafe_peer_dep_overflow = true;
                    d.unsafe_unknown_remote    = true;
                }
            }
        }
        if (unknown_remote_writers) {
            d.unsafe_unknown_remote = true;
        }
    } catch (...) {
        p_->devs[(size_t) dev].unsafe_peer_dep_overflow = true;
        p_->devs[(size_t) dev].unsafe_unknown_remote    = true;
    }
    auto & fl = p_->devs[(size_t) dev].drain_unsafe;
    if (fl != nullptr) fl->store(true, std::memory_order_release);
}

uint32_t q4g_ops_base::device_failed_queues_mask(int dev) const {
    p_->check_dev(dev);
    std::lock_guard<std::mutex> lk(p_->mu);
    return p_->devs[(size_t) dev].failed_queues_mask;
}

bool q4g_ops_base::replay_event_armed(int dev) const {
    p_->check_dev(dev);
    std::lock_guard<std::mutex> lk(p_->mu);
    return p_->devs[(size_t) dev].replay_armed;
}

uint64_t q4g_ops_base::replay_generation(int dev) const {
    p_->check_dev(dev);
    std::lock_guard<std::mutex> lk(p_->mu);
    return p_->devs[(size_t) dev].replay_gen;
}

uint64_t q4g_ops_base::q8_scratch_generation(int dev) const {
    p_->check_dev(dev);
    return 0u;
}

uint64_t q4g_ops_base::fitq_scratch_generation(int dev) const {
    p_->check_dev(dev);
    return 0u;
}

size_t q4g_ops_base::retired_scratch_count(int dev) const {
    p_->check_dev(dev);
    return 0u;
}

std::vector<q4_dev_info> q4g_probe_devices() {
    std::vector<q4_dev_info> out;
    int                      n_rt = 0;
    if (Q4G(GetDeviceCount)(&n_rt) != Q4G(Success) || n_rt <= 0) {
        (void) Q4G(GetLastError)();
        return out;
    }
    out.reserve((size_t) n_rt);
    for (int i = 0; i < n_rt; ++i) {
        q4g_device_prop_t pr{};
        if (Q4G(GetDeviceProperties)(&pr, i) != Q4G(Success)) {
            (void) Q4G(GetLastError)();
            continue;
        }
        q4_dev_info di;
        di.index      = i;
        di.backend    = Q4_GPU_BACKEND;
        di.name       = pr.name;
        di.n_cu       = pr.multiProcessorCount;
        di.mem_total  = (uint64_t) pr.totalGlobalMem;
        di.mem_free   = 0;  // left 0 to avoid creating a runtime context on devices that will not be used
        di.integrated = pr.integrated != 0;
#if defined(_WIN32) && defined(Q4_GPU_HIP) && !defined(Q4_GPU_EMU)
        if (!di.integrated) {
            uint64_t wddm_free = 0;
            if (q4g_win_dxgi_local_free_bytes(i, pr.luid, di.mem_total, di.integrated, wddm_free)) {
                di.mem_free = wddm_free;
            }
        }
#endif
        di.cc         = pr.major * 10 + pr.minor;
#if defined(Q4_GPU_CUDA)
        di.arch       = "sm_" + std::to_string(pr.major) + std::to_string(pr.minor);
#elif defined(Q4_GPU_HIP)
        di.arch       = pr.gcnArchName;
        {
            const size_t colon = di.arch.find(':');
            if (colon != std::string::npos) {
                di.arch.resize(colon);
            }
        }
#else
        di.arch       = "emu";
#endif
#if !defined(Q4_GPU_EMU)
        {
            char pbuf[32];
            std::snprintf(pbuf, sizeof pbuf, "%04x:%02x:%02x.0", (unsigned) pr.pciDomainID,
                          (unsigned) pr.pciBusID, (unsigned) pr.pciDeviceID);
            di.pci = pbuf;
        }
#endif
        out.push_back(std::move(di));
    }
    return out;
}

void q4g_nostall_set_override(int mode) {
    g_nostall_override.store(mode, std::memory_order_relaxed);
}

q4g_nostall_stats q4g_nostall_get_stats() {
    q4g_nostall_stats s{};
    s.mmap_ok            = g_nostall_mmap_ok.load(std::memory_order_relaxed);
    s.register_fallbacks = g_nostall_reg_fb.load(std::memory_order_relaxed);
    s.mmap_fallbacks     = g_nostall_mmap_fb.load(std::memory_order_relaxed);
    s.live_bytes         = g_nostall_live_bytes.load(std::memory_order_relaxed);
    return s;
}

void q4g_nostall_reset_stats() {
    g_nostall_mmap_ok.store(0, std::memory_order_relaxed);
    g_nostall_reg_fb.store(0, std::memory_order_relaxed);
    g_nostall_mmap_fb.store(0, std::memory_order_relaxed);
    g_nostall_live_bytes.store(0, std::memory_order_relaxed);
}

void q4g_record_first_fault(const char * call, int error_code, const char * error_text) noexcept {
    if (g_has_first_fault.load(std::memory_order_acquire)) {
        return;
    }
    std::lock_guard<std::mutex> lk(g_first_fault_mu);
    if (g_has_first_fault.load(std::memory_order_relaxed)) {
        return;
    }
    int cur_dev = -1;
    (void) Q4G(GetDevice)(&cur_dev);
    std::snprintf(g_first_fault_buf, sizeof(g_first_fault_buf), "first-fault[dev=%d, code=%d] %s: %s",
                  cur_dev, error_code, call ? call : "?", error_text ? error_text : "unknown");
    g_has_first_fault.store(true, std::memory_order_release);
    std::fprintf(stderr, "maya-core: %s\n", g_first_fault_buf);
}

std::string q4g_first_fault_message() {
    std::lock_guard<std::mutex> lk(g_first_fault_mu);
    return std::string(g_first_fault_buf);
}

void q4g_clear_first_fault() noexcept {
    std::lock_guard<std::mutex> lk(g_first_fault_mu);
    g_first_fault_buf[0] = '\0';
    g_has_first_fault.store(false, std::memory_order_release);
}

bool q4g_peer_disabled_by_env() {
    const char * v = std::getenv("MAYA_Q4_GPU_PEER");
#if defined(_WIN32) && defined(Q4_GPU_HIP) && !defined(Q4_GPU_EMU)
    // Windows WDDM AMD HIP lacks reliable discrete-to-discrete PCIe P2P BAR DMA; default to host-staged
    // multi-GPU transport unless MAYA_Q4_GPU_PEER=1/on/yes/true explicitly opts in.
    if (v == nullptr || *v == '\0') return true;
#else
    if (v == nullptr || *v == '\0') return false;
#endif
    return q4g_ctx_ascii_ieq(v, "0") || q4g_ctx_ascii_ieq(v, "off") || q4g_ctx_ascii_ieq(v, "no") ||
           q4g_ctx_ascii_ieq(v, "false");
}

uint64_t q4g_peer_context_generation() {
    return g_peer_ctx_gen.load(std::memory_order_acquire);
}

q4g_peer_admission_lease q4g_peer_acquire_admission_lease(uint64_t expected_gen) {
    if (expected_gen == 0u) return q4g_peer_admission_lease{};
    q4g_shared_lock lk(g_peer_admission_mu);
    const uint64_t live_gen = g_peer_ctx_gen.load(std::memory_order_acquire);
    if (live_gen != expected_gen) {
        return q4g_peer_admission_lease{};
    }
    return q4g_peer_admission_lease(std::move(lk), live_gen);
}

uint64_t q4g_peer_register_invalidation_cb(q4g_peer_inv_cb_fn fn, void * ud) {
    if (fn == nullptr) return 0u;
    std::lock_guard<std::mutex> clk(g_peer_inv_cb_mu);
    const uint64_t id = g_peer_inv_cb_next_id++;
    g_peer_inv_cbs.push_back(q4g_peer_inv_cb_entry{ id, fn, ud });
    return id;
}

void q4g_peer_unregister_invalidation_cb(uint64_t id) {
    if (id == 0u) return;
    std::lock_guard<std::mutex> clk(g_peer_inv_cb_mu);
    for (size_t i = 0; i < g_peer_inv_cbs.size(); ++i) {
        if (g_peer_inv_cbs[i].id == id) {
            g_peer_inv_cbs.erase(g_peer_inv_cbs.begin() + (ptrdiff_t) i);
            break;
        }
    }
}

uint64_t q4g_peer_invalidate_all() {
    uint64_t new_gen = 0u;
    {
        std::lock_guard<std::mutex> lk(g_peer_mu);
        g_peer_edges.clear();
        new_gen = g_peer_ctx_gen.fetch_add(1, std::memory_order_acq_rel) + 1u;
    }
    // B02: Wake preflight waiters BEFORE retiring active leases so waiting rank groups abort immediately.
    q4g_peer_notify_invalidation_cbs();
    std::unique_lock<q4g_rw_mutex> wlk(g_peer_admission_mu);
    return new_gen;
}

void q4g_peer_invalidate_device(int rt_dev) {
    const std::string pid = q4g_peer_physical_id(rt_dev);
    {
        std::lock_guard<std::mutex> lk(g_peer_mu);
        for (auto it = g_peer_edges.begin(); it != g_peer_edges.end();) {
            if (it->first.first == pid || it->first.second == pid) {
                it = g_peer_edges.erase(it);
            } else {
                ++it;
            }
        }
        g_peer_ctx_gen.fetch_add(1, std::memory_order_acq_rel);
    }
    q4g_peer_notify_invalidation_cbs();
    std::unique_lock<q4g_rw_mutex> wlk(g_peer_admission_mu);
}

void q4g_peer_invalidate_edge(int exec_rt_dev, int remote_rt_dev) {
    const std::string ke = q4g_peer_physical_id(exec_rt_dev);
    const std::string kr = q4g_peer_physical_id(remote_rt_dev);
    {
        std::lock_guard<std::mutex> lk(g_peer_mu);
        g_peer_edges.erase({ ke, kr });
        g_peer_ctx_gen.fetch_add(1, std::memory_order_acq_rel);
    }
    q4g_peer_notify_invalidation_cbs();
    std::unique_lock<q4g_rw_mutex> wlk(g_peer_admission_mu);
}

std::mutex & q4g_peer_probe_mutex() {
    return g_peer_probe_mu;
}

std::string q4g_peer_physical_id(int rt_dev) {
    q4g_device_prop_t pr{};
    if (Q4G(GetDeviceProperties)(&pr, rt_dev) != Q4G(Success)) {
        (void) Q4G(GetLastError)();
        return "rt:" + std::to_string(rt_dev);
    }
    char buf[64];
    if (pr.pciDomainID == 0 && pr.pciBusID == 0 && pr.pciDeviceID == 0) {
        std::snprintf(buf, sizeof buf, "pci:0000:00:00.0#rt%d", rt_dev);
    } else {
        std::snprintf(buf, sizeof buf, "pci:%04x:%02x:%02x.0#rt%d",
                      (unsigned) pr.pciDomainID, (unsigned) pr.pciBusID, (unsigned) pr.pciDeviceID, rt_dev);
    }
    return std::string(buf);
}

bool q4g_peer_get_edge(int exec_rt_dev, int remote_rt_dev, q4g_peer_edge_caps & out) {
    const std::string ke = q4g_peer_physical_id(exec_rt_dev);
    const std::string kr = q4g_peer_physical_id(remote_rt_dev);
    std::lock_guard<std::mutex> lk(g_peer_mu);
    const uint64_t live_gen = g_peer_ctx_gen.load(std::memory_order_acquire);
    const auto     it       = g_peer_edges.find({ ke, kr });
    if (it == g_peer_edges.end() || !it->second.probed || it->second.ctx_gen != live_gen) {
        return false;
    }
    out = it->second;
    return true;
}

bool q4g_peer_get_edge_for_gen(int exec_rt_dev, int remote_rt_dev, uint64_t expected_gen, q4g_peer_edge_caps & out) {
    const std::string ke = q4g_peer_physical_id(exec_rt_dev);
    const std::string kr = q4g_peer_physical_id(remote_rt_dev);
    std::lock_guard<std::mutex> lk(g_peer_mu);
    const uint64_t live_gen = g_peer_ctx_gen.load(std::memory_order_acquire);
    if (expected_gen == 0u || expected_gen != live_gen) {
        return false;
    }
    const auto it = g_peer_edges.find({ ke, kr });
    if (it == g_peer_edges.end() || !it->second.probed || it->second.ctx_gen != live_gen) {
        return false;
    }
    out = it->second;
    return true;
}

bool q4g_peer_set_edge(int exec_rt_dev, int remote_rt_dev, const q4g_peer_edge_caps & caps) {
    const std::string ke = q4g_peer_physical_id(exec_rt_dev);
    const std::string kr = q4g_peer_physical_id(remote_rt_dev);
    std::lock_guard<std::mutex> lk(g_peer_mu);
    const uint64_t live_gen = g_peer_ctx_gen.load(std::memory_order_acquire);
    // B02: Require a nonzero matching producer epoch (ctx_gen == 0 is NEVER accepted!).
    if (caps.ctx_gen == 0u || caps.ctx_gen != live_gen) {
        return false;
    }
    q4g_peer_edge_caps copy  = caps;
    copy.ctx_gen             = live_gen;
    copy.copy_push_ok        = copy.copy_push_ok || copy.copy_ok;
    copy.copy_ok             = copy.copy_push_ok;
    g_peer_edges[{ ke, kr }] = copy;
    return true;
}

bool q4g_peer_merge_edge(int exec_rt_dev, int remote_rt_dev, const q4g_peer_edge_caps & caps,
                         bool update_copy, bool update_kernel) {
    const std::string ke = q4g_peer_physical_id(exec_rt_dev);
    const std::string kr = q4g_peer_physical_id(remote_rt_dev);
    std::lock_guard<std::mutex> lk(g_peer_mu);
    const uint64_t live_gen = g_peer_ctx_gen.load(std::memory_order_acquire);
    // B02: Require a nonzero matching producer epoch (ctx_gen == 0 is NEVER accepted!).
    if (caps.ctx_gen == 0u || caps.ctx_gen != live_gen) {
        return false;
    }
    auto & dst = g_peer_edges[{ ke, kr }];
    if (!dst.probed || dst.ctx_gen != live_gen) {
        const bool keep_adopted = (dst.ctx_gen == live_gen) && dst.adopted;
        dst                     = q4g_peer_edge_caps{};
        dst.ctx_gen             = live_gen;
        dst.adopted             = keep_adopted;
    }
    dst.probed          = true;
    dst.can_access_peer = caps.can_access_peer;
    dst.adopted         = dst.adopted || caps.adopted;
    if (update_copy) {
        dst.copy_probed  = true;
        const bool push  = caps.copy_push_ok || caps.copy_ok;
        dst.copy_push_ok = push;
        dst.copy_ok      = push;
        if (caps.copy_pull_probed) {
            dst.copy_pull_probed = true;
            dst.copy_pull_ok     = caps.copy_pull_ok;
            dst.copy_d2d_pull_ok = caps.copy_d2d_pull_ok;
        }
        if (caps.latency_us > 0.0) dst.latency_us = caps.latency_us;
        if (caps.bw_gbps > 0.0)    dst.bw_gbps    = caps.bw_gbps;
    }
    if (update_kernel) {
        dst.kernel_probed           = true;
        dst.kernel_read_ok          = caps.kernel_read_ok;
        dst.kernel_write_ok         = caps.kernel_write_ok;
        dst.host_vis_ok             = caps.host_vis_ok;
        dst.native_atomic_supported = caps.native_atomic_supported;
        dst.ordered_store_ok        = caps.ordered_store_ok;
        dst.cas_arb_ok              = caps.cas_arb_ok;
        dst.ordered_sig_ok          = caps.ordered_sig_ok;
        if (caps.latency_us > 0.0 && dst.latency_us == 0.0) dst.latency_us = caps.latency_us;
        if (caps.bw_gbps > 0.0 && dst.bw_gbps == 0.0)       dst.bw_gbps    = caps.bw_gbps;
    }
    return true;
}

bool q4g_peer_is_edge_adopted(int exec_rt_dev, int remote_rt_dev) {
    const std::string ke = q4g_peer_physical_id(exec_rt_dev);
    const std::string kr = q4g_peer_physical_id(remote_rt_dev);
    std::lock_guard<std::mutex> lk(g_peer_mu);
    const uint64_t live_gen = g_peer_ctx_gen.load(std::memory_order_acquire);
    const auto     it       = g_peer_edges.find({ ke, kr });
    return it != g_peer_edges.end() && it->second.ctx_gen == live_gen && it->second.adopted;
}

void q4g_peer_mark_edge_adopted(int exec_rt_dev, int remote_rt_dev) {
    const std::string ke = q4g_peer_physical_id(exec_rt_dev);
    const std::string kr = q4g_peer_physical_id(remote_rt_dev);
    std::lock_guard<std::mutex> lk(g_peer_mu);
    const uint64_t live_gen = g_peer_ctx_gen.load(std::memory_order_acquire);
    auto &         dst      = g_peer_edges[{ ke, kr }];
    // B02: Wipe stale capability fields from prior epochs before stamping adoption on live_gen.
    if (dst.ctx_gen != live_gen) {
        dst         = q4g_peer_edge_caps{};
        dst.ctx_gen = live_gen;
    }
    dst.adopted = true;
}

bool q4g_peer_mark_edge_adopted_for_gen(int exec_rt_dev, int remote_rt_dev, uint64_t expected_gen) {
    if (expected_gen == 0u) return false;
    const std::string ke = q4g_peer_physical_id(exec_rt_dev);
    const std::string kr = q4g_peer_physical_id(remote_rt_dev);
    std::lock_guard<std::mutex> lk(g_peer_mu);
    const uint64_t live_gen = g_peer_ctx_gen.load(std::memory_order_acquire);
    if (expected_gen != live_gen) {
        return false;
    }
    auto & dst = g_peer_edges[{ ke, kr }];
    if (dst.ctx_gen != live_gen) {
        dst         = q4g_peer_edge_caps{};
        dst.ctx_gen = live_gen;
    }
    dst.adopted = true;
    return true;
}

void q4g_peer_note_diag(uint64_t can_access, uint64_t enable, uint64_t disable, uint64_t probe,
                        uint64_t peer_copy, uint64_t staged_copy, uint64_t pruned) {
    if (can_access)  g_peer_diag_can_access.fetch_add(can_access, std::memory_order_relaxed);
    if (enable)      g_peer_diag_enable.fetch_add(enable, std::memory_order_relaxed);
    if (disable)     g_peer_diag_disable.fetch_add(disable, std::memory_order_relaxed);
    if (probe)       g_peer_diag_probe.fetch_add(probe, std::memory_order_relaxed);
    if (peer_copy)   g_peer_diag_peer_copy.fetch_add(peer_copy, std::memory_order_relaxed);
    if (staged_copy) g_peer_diag_staged_copy.fetch_add(staged_copy, std::memory_order_relaxed);
    if (pruned)      g_peer_diag_pruned.fetch_add(pruned, std::memory_order_relaxed);
}

q4g_peer_diag_stats q4g_peer_get_diag_stats() {
    q4g_peer_diag_stats s{};
    s.can_access_calls  = g_peer_diag_can_access.load(std::memory_order_relaxed);
    s.enable_calls      = g_peer_diag_enable.load(std::memory_order_relaxed);
    s.disable_calls     = g_peer_diag_disable.load(std::memory_order_relaxed);
    s.probe_calls       = g_peer_diag_probe.load(std::memory_order_relaxed);
    s.peer_copy_calls   = g_peer_diag_peer_copy.load(std::memory_order_relaxed);
    s.staged_copy_calls = g_peer_diag_staged_copy.load(std::memory_order_relaxed);
    s.pruned_edges      = g_peer_diag_pruned.load(std::memory_order_relaxed);
    return s;
}

void q4g_peer_reset_diag_stats() {
    g_peer_diag_can_access.store(0, std::memory_order_relaxed);
    g_peer_diag_enable.store(0, std::memory_order_relaxed);
    g_peer_diag_disable.store(0, std::memory_order_relaxed);
    g_peer_diag_probe.store(0, std::memory_order_relaxed);
    g_peer_diag_peer_copy.store(0, std::memory_order_relaxed);
    g_peer_diag_staged_copy.store(0, std::memory_order_relaxed);
    g_peer_diag_pruned.store(0, std::memory_order_relaxed);
}

uint64_t q4g_peer_quarantined_probe_count() {
    return g_quarantined_probes_count.load(std::memory_order_acquire);
}

uint64_t q4g_ctx_quarantined_resource_count() {
    return g_quarantined_res_count.load(std::memory_order_acquire);
}

// B03: Checked reclamation pass for quarantined probe nodes; frees ONLY when BOTH probe streams query Success
// and checks every SetDevice/Destroy/Free result, nulling freed members and retaining failed nodes!
size_t q4g_ctx_reclaim_quarantined_probes() {
    q4g_quarantined_probe_node * list = nullptr;
    {
        std::lock_guard<std::mutex> qlk(g_quarantined_probes_mu);
        list                      = g_quarantined_probes_head;
        g_quarantined_probes_head = nullptr;
    }
    q4g_quarantined_probe_node * keep      = nullptr;
    size_t                       reclaimed = 0u;
    while (list != nullptr) {
        q4g_quarantined_probe_node * n = list;
        list                           = list->next;
        n->next                        = nullptr;
        bool ready                     = true;
        auto check_stream = [](int dev, q4g_stream_t s, q4g_event_t ev) noexcept -> bool {
            if (s == nullptr) return true;
            if (q4g_ctx_is_stream_delayed(s)) return false;
            if (dev >= 0 && Q4G(SetDevice)(dev) != Q4G(Success)) return false;
            if (ev != nullptr) {
                const q4g_error_t eq = Q4G(EventQuery)(ev);
                if (eq != Q4G(Success)) {
                    (void) Q4G(GetLastError)();
                    return false;
                }
            }
            const q4g_error_t sq = Q4G(StreamQuery)(s);
            if (sq != Q4G(Success)) {
                (void) Q4G(GetLastError)();
                return false;
            }
            return true;
        };
        if (!check_stream(n->src_rt, n->s_src, n->ev_src) || !check_stream(n->dst_rt, n->s_dst, n->ev_dst)) {
            ready = false;
        }
        if (!ready) {
            n->next = keep;
            keep    = n;
            continue;
        }
        bool all_ok = true;
        if (n->ev_src != nullptr) {
            if (Q4G(SetDevice)(n->src_rt) == Q4G(Success) && Q4G(EventDestroy)(n->ev_src) == Q4G(Success)) {
                n->ev_src = nullptr;
            } else {
                all_ok = false;
            }
        }
        if (n->ev_dst != nullptr) {
            if (Q4G(SetDevice)(n->dst_rt) == Q4G(Success) && Q4G(EventDestroy)(n->ev_dst) == Q4G(Success)) {
                n->ev_dst = nullptr;
            } else {
                all_ok = false;
            }
        }
        if (n->s_src != nullptr) {
            if (Q4G(SetDevice)(n->src_rt) == Q4G(Success) && Q4G(StreamDestroy)(n->s_src) == Q4G(Success)) {
                n->s_src = nullptr;
            } else {
                all_ok = false;
            }
        }
        if (n->s_dst != nullptr) {
            if (Q4G(SetDevice)(n->dst_rt) == Q4G(Success) && Q4G(StreamDestroy)(n->s_dst) == Q4G(Success)) {
                n->s_dst = nullptr;
            } else {
                all_ok = false;
            }
        }
        if (n->d_src != nullptr) {
            if (g_ctx_fail_reclaim_free_once.exchange(false, std::memory_order_acq_rel)) {
                all_ok = false;
            } else if (Q4G(SetDevice)(n->src_rt) == Q4G(Success) && Q4G(Free)(n->d_src) == Q4G(Success)) {
                n->d_src = nullptr;
            } else {
                all_ok = false;
            }
        }
        if (n->d_dst != nullptr) {
            if (Q4G(SetDevice)(n->dst_rt) == Q4G(Success) && Q4G(Free)(n->d_dst) == Q4G(Success)) {
                n->d_dst = nullptr;
            } else {
                all_ok = false;
            }
        }
        if (n->h_pat != nullptr) {
            if (q4g_free_host(n->h_pat) == Q4G(Success)) {
                n->h_pat = nullptr;
            } else {
                all_ok = false;
            }
        }
        if (n->h_back != nullptr) {
            if (q4g_free_host(n->h_back) == Q4G(Success)) {
                n->h_back = nullptr;
            } else {
                all_ok = false;
            }
        }
        (void) Q4G(GetLastError)();
        if (!all_ok) {
            n->next = keep;
            keep    = n;
            continue;
        }
        delete n;
        ++reclaimed;
    }
    if (keep != nullptr) {
        std::lock_guard<std::mutex> qlk(g_quarantined_probes_mu);
        q4g_quarantined_probe_node * tail = keep;
        while (tail->next != nullptr) tail = tail->next;
        tail->next                = g_quarantined_probes_head;
        g_quarantined_probes_head = keep;
    }
    if (reclaimed > 0u) {
        g_quarantined_probes_count.fetch_sub((uint64_t) reclaimed, std::memory_order_release);
    }
    return reclaimed;
}

// A03 / B03: Checked reclamation pass for quarantined resources; requires EVERY paired endpoint stream watch
// (and event, if present) to prove idle, preserves exact original deallocator, and retains nodes on free failure.
size_t q4g_ctx_reclaim_quarantined_resources() {
    q4g_quarantined_resource * list = nullptr;
    {
        std::lock_guard<std::mutex> lk(g_quarantined_res_mu);
        list                   = g_quarantined_res_head;
        g_quarantined_res_head = nullptr;
    }
    // Reclaim non-stream resources FIRST, and streams LAST, so watch stream checks stay valid.
    q4g_quarantined_resource * keep      = nullptr;
    q4g_quarantined_resource * streams   = nullptr;
    size_t                     reclaimed = 0u;
    auto can_reclaim = [](const q4g_quarantined_resource * n) noexcept -> bool {
        if (n->proof_missing) return false;
        if (n->event != nullptr) {
            if (n->rt_dev >= 0 && Q4G(SetDevice)(n->rt_dev) != Q4G(Success)) return false;
            const q4g_error_t eq = Q4G(EventQuery)(n->event);
            if (eq != Q4G(Success)) { (void) Q4G(GetLastError)(); return false; }
        }
        if (n->stream != nullptr) {
            if (q4g_ctx_is_stream_delayed(n->stream)) return false;
            if (n->rt_dev >= 0 && Q4G(SetDevice)(n->rt_dev) != Q4G(Success)) return false;
            const q4g_error_t sq = Q4G(StreamQuery)(n->stream);
            if (sq != Q4G(Success)) { (void) Q4G(GetLastError)(); return false; }
            return true;
        }
        if (n->watch_count == 0u && !n->require_device_fence) {
            // Never reclaim a non-stream resource with zero stream watches unless it is an event-only node.
            return n->event != nullptr && n->ptr == nullptr && n->graph_exec == nullptr;
        }
        for (size_t i = 0; i < n->watch_count; ++i) {
            const q4g_stream_watch & w = n->watches[i];
            if (w.rt_dev < 0 || w.stream == nullptr) return false;
            if (q4g_ctx_is_stream_delayed(w.stream)) return false;
            if (Q4G(SetDevice)(w.rt_dev) != Q4G(Success)) return false;
            const q4g_error_t sq = Q4G(StreamQuery)(w.stream);
            if (sq != Q4G(Success)) { (void) Q4G(GetLastError)(); return false; }
        }
        if (n->require_device_fence) {
            if (n->fence_dev_count == 0u) return false;
            if (q4g_ctx_any_stream_delayed()) return false;
            for (size_t i = 0; i < n->fence_dev_count; ++i) {
                const int fdev = n->fence_rt_devs[i];
                if (fdev < 0) return false;
                if (Q4G(SetDevice)(fdev) != Q4G(Success) || Q4G(DeviceSynchronize)() != Q4G(Success)) {
                    (void) Q4G(GetLastError)();
                    return false;
                }
            }
        }
        return true;
    };
    while (list != nullptr) {
        q4g_quarantined_resource * n = list;
        list                         = list->next;
        n->next                      = nullptr;
        if (n->stream != nullptr) {
            n->next = streams;
            streams = n;
            continue;
        }
        if (!can_reclaim(n)) {
            n->next = keep;
            keep    = n;
            continue;
        }
        bool all_ok = true;
        if (n->event != nullptr) {
            if ((n->rt_dev < 0 || Q4G(SetDevice)(n->rt_dev) == Q4G(Success)) &&
                Q4G(EventDestroy)(n->event) == Q4G(Success)) {
                n->event = nullptr;
            } else {
                all_ok = false;
            }
        }
        if (n->graph_exec != nullptr) {
            if ((n->rt_dev < 0 || Q4G(SetDevice)(n->rt_dev) == Q4G(Success)) &&
                Q4G(GraphExecDestroy)(n->graph_exec) == Q4G(Success)) {
                n->graph_exec = nullptr;
            } else {
                all_ok = false;
            }
        }
        if (n->ptr != nullptr) {
            if (g_ctx_fail_reclaim_free_once.exchange(false, std::memory_order_acq_rel)) {
                all_ok = false;
            } else if (n->is_registered_kv) {
#if defined(Q4_GPU_CUDA)
                if ((n->rt_dev < 0 || Q4G(SetDevice)(n->rt_dev) == Q4G(Success)) &&
                    Q4G(HostUnregister)(n->ptr) == Q4G(Success)) {
                    ::operator delete(n->ptr, k_q4g_kv_alignment);
                    n->ptr              = nullptr;
                    n->is_registered_kv = false;
                } else {
                    all_ok = false;
                }
#else
                all_ok = false;
#endif
            } else if (n->nostall_bytes > 0u) {
#if defined(__linux__) && defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU)
                if ((n->rt_dev < 0 || Q4G(SetDevice)(n->rt_dev) == Q4G(Success)) &&
                    Q4G(HostUnregister)(n->ptr) == Q4G(Success)) {
                    ::munmap(n->ptr, n->nostall_bytes);
                    if (n->nostall_counted) {
                        g_nostall_live_bytes.fetch_sub(n->nostall_bytes, std::memory_order_relaxed);
                    }
                    n->ptr             = nullptr;
                    n->nostall_bytes   = 0u;
                    n->nostall_counted = false;
                } else {
                    all_ok = false;
                }
#else
                all_ok = false;
#endif
            } else if (n->kind == q4_mem::device) {
                if ((n->rt_dev < 0 || Q4G(SetDevice)(n->rt_dev) == Q4G(Success)) &&
                    Q4G(Free)(n->ptr) == Q4G(Success)) {
                    n->ptr = nullptr;
                } else {
                    all_ok = false;
                }
            } else if (n->kind == q4_mem::host_pinned || n->kind == q4_mem::host_mapped) {
                if (q4g_free_host(n->ptr) == Q4G(Success)) {
                    n->ptr = nullptr;
                } else {
                    all_ok = false;
                }
            }
        }
        (void) Q4G(GetLastError)();
        if (!all_ok) {
            n->next = keep;
            keep    = n;
            continue;
        }
        delete n;
        ++reclaimed;
    }
    while (streams != nullptr) {
        q4g_quarantined_resource * n = streams;
        streams                      = streams->next;
        n->next                      = nullptr;
        // A03 / R52: Only destroy a quarantined stream if NO remaining kept resource watches it or requires
        // a covering device fence on its device!
        bool referenced = false;
        for (q4g_quarantined_resource * k = keep; k != nullptr && !referenced; k = k->next) {
            if (k->owning_stream == n->stream) {
                referenced = true;
                break;
            }
            for (size_t i = 0; i < k->watch_count; ++i) {
                if (k->watches[i].stream == n->stream) {
                    referenced = true;
                    break;
                }
            }
            if (!referenced && k->require_device_fence) {
                for (size_t i = 0; i < k->fence_dev_count; ++i) {
                    if (k->fence_rt_devs[i] == n->rt_dev) {
                        referenced = true;
                        break;
                    }
                }
            }
        }
        if (referenced || !can_reclaim(n)) {
            n->next = keep;
            keep    = n;
            continue;
        }
        bool stream_freed = false;
        if (n->rt_dev < 0 || Q4G(SetDevice)(n->rt_dev) == Q4G(Success)) {
            if (Q4G(StreamDestroy)(n->stream) == Q4G(Success)) {
                n->stream    = nullptr;
                stream_freed = true;
            }
        }
        (void) Q4G(GetLastError)();
        if (!stream_freed) {
            n->next = keep;
            keep    = n;
            continue;
        }
        delete n;
        ++reclaimed;
    }
    if (keep != nullptr) {
        std::lock_guard<std::mutex> lk(g_quarantined_res_mu);
        q4g_quarantined_resource * tail = keep;
        while (tail->next != nullptr) tail = tail->next;
        tail->next             = g_quarantined_res_head;
        g_quarantined_res_head = keep;
    }
    if (reclaimed > 0u) {
        g_quarantined_res_count.fetch_sub((uint64_t) reclaimed, std::memory_order_release);
    }
    return reclaimed;
}

void q4g_ctx_test_set_fail_event_op(int mode) {
    g_ctx_fail_event_op.store(mode, std::memory_order_release);
}

void q4g_ctx_test_set_fail_stage_op(int mode) {
    g_ctx_fail_stage_op.store(mode, std::memory_order_release);
}

void q4g_ctx_test_set_fail_free_once(bool fail) {
    g_ctx_fail_free_once.store(fail, std::memory_order_release);
}

void q4g_ctx_test_set_fail_probe_wait_mode(int mode) {
    g_ctx_fail_probe_wait_mode.store(mode, std::memory_order_release);
}

void q4g_ctx_test_set_probe_setup_delay_ms(uint64_t ms) {
    g_ctx_probe_setup_delay_ms.store(ms, std::memory_order_release);
}

void q4g_ctx_test_set_force_edge_fail(int exec_rt_dev, int remote_rt_dev, bool fail) {
    std::lock_guard<std::mutex> lk(g_peer_mu);
    if (fail) {
        g_peer_forced_fails.insert({ exec_rt_dev, remote_rt_dev });
    } else {
        g_peer_forced_fails.erase({ exec_rt_dev, remote_rt_dev });
    }
}

void q4g_ctx_test_clear_force_edge_fails() {
    std::lock_guard<std::mutex> lk(g_peer_mu);
    g_peer_forced_fails.clear();
}

bool q4g_peer_is_force_edge_fail(int exec_rt_dev, int remote_rt_dev) {
    std::lock_guard<std::mutex> lk(g_peer_mu);
    return g_peer_forced_fails.find({ exec_rt_dev, remote_rt_dev }) != g_peer_forced_fails.end();
}

void q4g_ctx_test_set_force_copy_fail(int exec_rt_dev, int remote_rt_dev, bool fail) {
    std::lock_guard<std::mutex> lk(g_peer_mu);
    if (fail) {
        g_peer_forced_copy_fails.insert({ exec_rt_dev, remote_rt_dev });
    } else {
        g_peer_forced_copy_fails.erase({ exec_rt_dev, remote_rt_dev });
    }
}

void q4g_ctx_test_clear_force_copy_fails() {
    std::lock_guard<std::mutex> lk(g_peer_mu);
    g_peer_forced_copy_fails.clear();
}

bool q4g_peer_is_force_copy_fail(int exec_rt_dev, int remote_rt_dev) {
    std::lock_guard<std::mutex> lk(g_peer_mu);
    return g_peer_forced_copy_fails.find({ exec_rt_dev, remote_rt_dev }) != g_peer_forced_copy_fails.end();
}

void q4g_ctx_test_set_force_pull_copy_fail(int exec_rt_dev, int remote_rt_dev, bool fail) {
    std::lock_guard<std::mutex> lk(g_peer_mu);
    if (fail) {
        g_peer_forced_pull_copy_fails.insert({ exec_rt_dev, remote_rt_dev });
    } else {
        g_peer_forced_pull_copy_fails.erase({ exec_rt_dev, remote_rt_dev });
    }
}

void q4g_ctx_test_clear_force_pull_copy_fails() {
    std::lock_guard<std::mutex> lk(g_peer_mu);
    g_peer_forced_pull_copy_fails.clear();
}

bool q4g_peer_is_force_pull_copy_fail(int exec_rt_dev, int remote_rt_dev) {
    std::lock_guard<std::mutex> lk(g_peer_mu);
    return g_peer_forced_pull_copy_fails.find({ exec_rt_dev, remote_rt_dev }) != g_peer_forced_pull_copy_fails.end();
}

void q4g_ctx_test_set_force_d2d_pull_fail(int exec_rt_dev, int remote_rt_dev, bool fail) {
    std::lock_guard<std::mutex> lk(g_peer_mu);
    if (fail) {
        g_peer_forced_d2d_pull_fails.insert({ exec_rt_dev, remote_rt_dev });
    } else {
        g_peer_forced_d2d_pull_fails.erase({ exec_rt_dev, remote_rt_dev });
    }
}

void q4g_ctx_test_clear_force_d2d_pull_fails() {
    std::lock_guard<std::mutex> lk(g_peer_mu);
    g_peer_forced_d2d_pull_fails.clear();
}

bool q4g_peer_is_force_d2d_pull_fail(int exec_rt_dev, int remote_rt_dev) {
    std::lock_guard<std::mutex> lk(g_peer_mu);
    return g_peer_forced_d2d_pull_fails.find({ exec_rt_dev, remote_rt_dev }) != g_peer_forced_d2d_pull_fails.end();
}

void q4g_ctx_test_set_launch_hook(q4g_ctx_test_hook_fn fn, void * ud) {
    std::lock_guard<std::mutex> lk(g_ctx_launch_hook_mu);
    g_ctx_launch_hook    = fn;
    g_ctx_launch_hook_ud = ud;
}

void q4g_ctx_test_set_graph_end_hook(q4g_ctx_test_hook_fn fn, void * ud) {
    std::lock_guard<std::mutex> lk(g_ctx_launch_hook_mu);
    g_ctx_graph_end_hook    = fn;
    g_ctx_graph_end_hook_ud = ud;
}

void q4g_ctx_test_set_post_lookup_hook(q4g_ctx_test_hook_fn fn, void * ud) {
    std::lock_guard<std::mutex> lk(g_ctx_launch_hook_mu);
    g_ctx_post_lookup_hook    = fn;
    g_ctx_post_lookup_hook_ud = ud;
}

void q4g_ctx_test_set_post_free_hook(q4g_ctx_test_hook_fn fn, void * ud) {
    std::lock_guard<std::mutex> lk(g_ctx_launch_hook_mu);
    g_ctx_post_free_hook    = fn;
    g_ctx_post_free_hook_ud = ud;
}

void q4g_ctx_test_set_delay_stream_query(void * stream, bool hold) {
    if (stream == nullptr) return;
    std::lock_guard<std::mutex> lk(g_ctx_delayed_streams_mu);
    const uintptr_t key = reinterpret_cast<uintptr_t>(stream);
    if (hold) {
        g_ctx_delayed_streams.insert(key);
    } else {
        g_ctx_delayed_streams.erase(key);
    }
}

void q4g_ctx_test_clear_delay_stream_queries() {
    std::lock_guard<std::mutex> lk(g_ctx_delayed_streams_mu);
    g_ctx_delayed_streams.clear();
}

void q4g_ctx_test_set_fail_reclaim_free_once(bool fail) {
    g_ctx_fail_reclaim_free_once.store(fail, std::memory_order_release);
}
