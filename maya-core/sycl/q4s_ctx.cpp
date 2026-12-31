// Project Maya - Maya-Core
//
// sycl/q4s_ctx.cpp - the SYCL device contexts (q4s_ctx.h; docs/maya-core/GPU_DESIGN.md 3.2 and 3.8): one context over
// the chosen devices, two in-order queues per device, USM memory, copies and events. An event marks everything
// queued before it: the oneAPI barrier extension where the compiler has it, else an empty kernel on the in-order
// queue (standard SYCL 2020). Memory outside USM (sycl::get_pointer_type: unknown) is pageable host memory, which
// q4_dev.h's copy contract treats as synchronous.

#include "q4s_ctx.h"
#include <condition_variable>
#include <map>
#include <mutex>
#include "src/backend/blobs.h"

#include "q4_sycl.h"
#include "q4s_probe.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdlib>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <string>
#if defined(__linux__)
#    include <dlfcn.h>
#endif

namespace {

#if defined(__linux__)
bool is_wsl2_linux() {
    static const bool v = [] {
        auto has_wsl2 = [](const char * path) {
            std::ifstream f(path);
            std::string   s;
            if (!f || !std::getline(f, s)) {
                return false;
            }
            for (char & c : s) {
                if (c >= 'A' && c <= 'Z') {
                    c = (char) (c - 'A' + 'a');
                }
            }
            return s.find("microsoft-standard") != std::string::npos || s.find("wsl2") != std::string::npos;
        };
        return has_wsl2("/proc/sys/kernel/osrelease") || has_wsl2("/proc/version");
    }();
    return v;
}

void wsl2_sycl_env_init() {
    // On WSL2 Level Zero V2, immediate command lists stall SYCL command graphs and add per-launch overhead;
    // batched command lists (UR_L0_USE_IMMEDIATE_COMMANDLISTS=0) match Windows graph and launch behaviour.
    // Keeping copies on the compute engine (UR_L0_USE_COPY_ENGINE=0) avoids cross-engine /dev/dxg handoffs
    // between CCS and the blitter engine on every per-layer D2D/D2H copy and expert swap.
    if (is_wsl2_linux()) {
        if (std::getenv("UR_L0_USE_IMMEDIATE_COMMANDLISTS") == nullptr) {
            ::setenv("UR_L0_USE_IMMEDIATE_COMMANDLISTS", "0", 0);
        }
        if (std::getenv("UR_L0_USE_COPY_ENGINE") == nullptr) {
            ::setenv("UR_L0_USE_COPY_ENGINE", "0", 0);
        }
    }
}

// Query live WDDM dedicated VRAM budget on WSL2 via Microsoft's libdxcore.so (zero link dependency).
// Matches Windows's ext_intel_free_memory so WSL2 adapts dynamically to Windows host VRAM usage without
// overcommitting GDDR6 into shared system RAM or wasting VRAM on a quiet desktop.
uint64_t wsl2_dxcore_free_vram(uint64_t total) {
    struct dx_guid {
        uint32_t d1;
        uint16_t d2, d3;
        uint8_t  d4[8];
    };
    struct dx_unk_vtbl {
        int32_t (*query_interface)(void *, const dx_guid *, void **);
        uint32_t (*add_ref)(void *);
        uint32_t (*release)(void *);
    };
    struct dx_fac_vtbl {
        dx_unk_vtbl base;
        int32_t (*create_list)(void *, uint32_t, const dx_guid *, const dx_guid *, void **);
    };
    struct dx_list_vtbl {
        dx_unk_vtbl base;
        int32_t (*get_adapter)(void *, uint32_t, const dx_guid *, void **);
        uint32_t (*get_count)(void *);
    };
    struct dx_ad_vtbl {
        dx_unk_vtbl base;
        uint8_t (*is_valid)(void *);
        uint8_t (*is_attr_supported)(void *, const dx_guid *);
        uint8_t (*is_prop_supported)(void *, uint32_t);
        int32_t (*get_prop)(void *, uint32_t, size_t, void *);
        int32_t (*get_prop_size)(void *, uint32_t, size_t *);
        uint8_t (*is_state_supported)(void *, uint32_t);
        int32_t (*query_state)(void *, uint32_t, size_t, const void *, size_t, void *);
    };
    struct dx_obj {
        void * vtbl;
    };
    struct dx_budget_in {
        uint32_t node;
        uint32_t seg;
    };
    struct dx_budget_out {
        uint64_t budget, usage, avail_res, cur_res;
    };

    void * h = ::dlopen("/usr/lib/wsl/lib/libdxcore.so", RTLD_LAZY);
    if (h == nullptr) {
        return 0;
    }
    using create_fn_t = int32_t (*)(const dx_guid *, void **);
    auto create_fn    = reinterpret_cast<create_fn_t>(::dlsym(h, "DXCoreCreateAdapterFactory"));
    if (create_fn == nullptr) {
        ::dlclose(h);
        return 0;
    }
    const dx_guid iid_factory  = {0x78ee5945u, 0xc36eu, 0x4b13u, {0xa6, 0x69, 0x00, 0x5d, 0xd1, 0x1c, 0x0f, 0x06}};
    const dx_guid iid_list     = {0x526c7776u, 0x40e9u, 0x459bu, {0xb7, 0x11, 0xf3, 0x2a, 0xd7, 0x6d, 0xfc, 0x28}};
    const dx_guid iid_adapter  = {0xf0db4c7fu, 0xfe5au, 0x42a2u, {0xbd, 0x62, 0xf2, 0xa6, 0xcf, 0x6f, 0xc8, 0x3e}};
    const dx_guid attr_compute = {0x248e2800u, 0xa793u, 0x4724u, {0xab, 0xaa, 0x23, 0xa6, 0xde, 0x1b, 0xe0, 0x90}};

    uint64_t best_free = 0;
    uint64_t best_diff = UINT64_MAX;
    void *   fac_p     = nullptr;
    if (create_fn(&iid_factory, &fac_p) >= 0 && fac_p != nullptr) {
        auto * fac = static_cast<dx_obj *>(fac_p);
        auto * fvt = static_cast<dx_fac_vtbl *>(fac->vtbl);
        void * lst_p = nullptr;
        if (fvt->create_list(fac, 1u, &attr_compute, &iid_list, &lst_p) >= 0 && lst_p != nullptr) {
            auto *         lst = static_cast<dx_obj *>(lst_p);
            auto *         lvt = static_cast<dx_list_vtbl *>(lst->vtbl);
            const uint32_t n   = lvt->get_count(lst);
            for (uint32_t i = 0; i < n; ++i) {
                void * ad_p = nullptr;
                if (lvt->get_adapter(lst, i, &iid_adapter, &ad_p) < 0 || ad_p == nullptr) {
                    continue;
                }
                auto *   ad    = static_cast<dx_obj *>(ad_p);
                auto *   avt   = static_cast<dx_ad_vtbl *>(ad->vtbl);
                uint8_t  is_hw = 0, is_igpu = 0;
                uint64_t ded = 0;
                avt->get_prop(ad, 7u, sizeof(ded), &ded);       // DedicatedAdapterMemory
                avt->get_prop(ad, 11u, sizeof(is_hw), &is_hw);  // IsHardware
                avt->get_prop(ad, 12u, sizeof(is_igpu), &is_igpu);
                if (is_hw != 0 && is_igpu == 0 && ded > (4ull << 30)) {
                    const dx_budget_in bi{0u, 0u};
                    dx_budget_out      bo{};
                    if (avt->query_state(ad, 1u, sizeof(bi), &bi, sizeof(bo), &bo) >= 0 && bo.budget > bo.usage) {
                        const uint64_t diff = ded > total ? (ded - total) : (total - ded);
                        if (diff < best_diff) {
                            best_diff = diff;
                            best_free = bo.budget - bo.usage;
                        }
                    }
                }
                avt->base.release(ad);
            }
            lvt->base.release(lst);
        }
        fvt->base.release(fac);
    }
    ::dlclose(h);
    return best_free;
}
#endif

[[noreturn]] void ctx_fail(const std::string & what) {
    throw q4::error("q4s_ctx: " + what);
}

// the first error an asynchronous handler saw, reported by the next call that checks
struct async_errors {
    std::mutex        mtx;
    std::string       first;
    std::atomic<bool> has_err{false};
};

// The device's architecture in the spelling of -fsycl-targets without the vendor prefix ("bmg_g21", "acm_g10"), from
// the oneAPI device-architecture query; another one as its enum value, and "unknown" when the query is refused. Only
// names every compiler that knows intel_gpu_bmg_g21 (a default AOT target) also knows.
std::string arch_name(const sycl::device & d) {
#if defined(SYCL_EXT_ONEAPI_DEVICE_ARCHITECTURE)
    namespace ex = sycl::ext::oneapi::experimental;
    try {
        const ex::architecture a = d.get_info<ex::info::device::architecture>();
        switch (a) {
            case ex::architecture::intel_gpu_bmg_g21: return "bmg_g21";
            case ex::architecture::intel_gpu_lnl_m: return "lnl_m";
            case ex::architecture::intel_gpu_acm_g10: return "acm_g10";
            case ex::architecture::intel_gpu_acm_g11: return "acm_g11";
            case ex::architecture::intel_gpu_acm_g12: return "acm_g12";
            case ex::architecture::intel_gpu_mtl_u: return "mtl_u";
            case ex::architecture::intel_gpu_mtl_h: return "mtl_h";
            case ex::architecture::intel_gpu_pvc: return "pvc";
            case ex::architecture::intel_gpu_dg1: return "dg1";
            case ex::architecture::intel_gpu_tgllp: return "tgllp";
            case ex::architecture::intel_gpu_rkl: return "rkl";
            case ex::architecture::intel_gpu_adl_s: return "adl_s";
            case ex::architecture::intel_gpu_adl_p: return "adl_p";
            case ex::architecture::intel_gpu_adl_n: return "adl_n";
            case ex::architecture::x86_64: return "x86_64";
            case ex::architecture::intel_cpu_spr: return "cpu_spr";
            case ex::architecture::intel_cpu_gnr: return "cpu_gnr";
            case ex::architecture::unknown: return "unknown";
            default: break;
        }
        // the enum's value in hex (no `long` in GPU files: rule R10's lint)
        uint64_t    v = (uint64_t) a;
        std::string hex;
        do {
            hex.insert(hex.begin(), "0123456789abcdef"[v & 15u]);
            v >>= 4;
        } while (v != 0);
        return "arch_" + hex;
    } catch (const sycl::exception &) {
        return "unknown";
    }
#else
    (void) d;
    return "unknown";
#endif
}

// free device memory where the runtime reports it (Level Zero: aspect ext_intel_free_memory, which may need
// ZES_ENABLE_SYSMAN=1); else the total, as the CUDA/HIP contexts cannot do better on an integrated GPU either.
// On WSL2 discrete GPUs, /dev/dxg does not report Windows host VRAM usage through ext_intel_free_memory; reserve a
// modest WDDM desktop headroom so WSL2 does not overcommit GDDR6 into shared system memory when Windows apps are open.
uint64_t free_memory(const sycl::device & d, uint64_t total, bool is_integrated) {
    uint64_t best = total;
#if defined(SYCL_EXT_INTEL_DEVICE_INFO) && SYCL_EXT_INTEL_DEVICE_INFO >= 5
    if (d.has(sycl::aspect::ext_intel_free_memory)) {
        try {
            const uint64_t f = (uint64_t) d.get_info<sycl::ext::intel::info::device::free_memory>();
            if (f > 0 && f < best) {
                best = f;
            }
        } catch (const sycl::exception &) {
        }
    }
#else
    (void) d;
#endif
#if defined(__linux__)
    if (is_wsl2_linux() && !is_integrated && total > (4ull << 30)) {
        // On WSL2 Level Zero V2, ext_intel_free_memory returns a static total even when Windows host apps
        // or this process hold VRAM; clamp against live WDDM DXCore budget when available.
        const uint64_t dx_free = wsl2_dxcore_free_vram(total);
        if (dx_free > (1ull << 30)) {
            const uint64_t rt_pad   = 192ull << 20;
            const uint64_t capped   = std::min(dx_free, total);
            const uint64_t wsl_free = capped > rt_pad ? capped - rt_pad : capped;
            best                    = std::min(best, wsl_free);
        } else {
            const uint64_t wddm_pad = std::min<uint64_t>(1024ull << 20, total / 12);
            const uint64_t wsl_free = total > wddm_pad ? total - wddm_pad : total;
            best                    = std::min(best, wsl_free);
        }
    }
#else
    (void) is_integrated;
#endif
    return best;
}

// Compute units in the same granularity as NVIDIA SMs / AMD CUs: on Intel GPUs, max_compute_units reports
// individual EUs/XVEs (e.g. 160 XVEs on Arc B580 = 20 Xe-cores x 8, 512 EUs on Arc A770 = 32 Xe-cores x 16).
// Normalizing to Xe-cores (subslices) makes the >80-unit scaling threshold uniform across CUDA, HIP, and SYCL
// so Arc B580 (20 Xe-cores) and Arc A770 (32 Xe-cores) stay untouched under MAYA_Q4_GPU_SCALE=auto.
int compute_units(const sycl::device & d, const std::string & arch, int & out_raw) {
    const int raw = (int) d.get_info<sycl::info::device::max_compute_units>();
    out_raw       = raw;
    if (!d.is_gpu()) {
        return raw;
    }
#if defined(SYCL_EXT_INTEL_DEVICE_INFO) && SYCL_EXT_INTEL_DEVICE_INFO >= 2
    if (d.has(sycl::aspect::ext_intel_gpu_eu_count_per_subslice)) {
        try {
            const uint32_t per = d.get_info<sycl::ext::intel::info::device::gpu_eu_count_per_subslice>();
            if (per > 0 && raw >= (int) per) {
                return raw / (int) per;
            }
        } catch (const sycl::exception &) {
        }
    }
    if (d.has(sycl::aspect::ext_intel_gpu_slices) && d.has(sycl::aspect::ext_intel_gpu_subslices_per_slice)) {
        try {
            const uint32_t slices = d.get_info<sycl::ext::intel::info::device::gpu_slices>();
            const uint32_t subs   = d.get_info<sycl::ext::intel::info::device::gpu_subslices_per_slice>();
            if (slices > 0 && subs > 0) {
                return (int) (slices * subs);
            }
        } catch (const sycl::exception &) {
        }
    }
#endif
    // Fallback when Intel subslice queries are absent: Xe1/Alchemist/MTL have 16 EUs/Xe-core; Xe2+/Xe3/PVC have 8.
    try {
        if (d.get_info<sycl::info::device::vendor_id>() == 0x8086u) {
            const int per =
                (arch.rfind("acm_", 0) == 0 || arch.rfind("dg2_", 0) == 0 || arch.rfind("mtl_", 0) == 0) ? 16 : 8;
            if (raw >= per) {
                return raw / per;
            }
        }
    } catch (const sycl::exception &) {
    }
    return raw;
}

// host memory is device memory: a CPU device, or an integrated GPU (Level Zero reports its "integrated" flag through
// host_unified_memory, which SYCL 2020 keeps as a deprecated query with no replacement)
bool integrated(const sycl::device & d) {
    if (d.is_cpu()) {
        return true;
    }
#if defined(__clang__)
#    pragma clang diagnostic push
#    pragma clang diagnostic ignored "-Wdeprecated-declarations"
#endif
    try {
        return d.get_info<sycl::info::device::host_unified_memory>();
    } catch (const sycl::exception &) {
        return false;
    }
#if defined(__clang__)
#    pragma clang diagnostic pop
#endif
}

struct global_usm_range {
    uintptr_t          start        = 0;
    uintptr_t          end          = 0;
    void *             owner_impl   = nullptr;
    int                dev          = 0;
    int                ctx_idx      = 0;
    bool               is_device    = false;
    uint32_t           active_ops   = 0;
    uint8_t            retire_state = 0;  // 0 = live, 1 = retiring in progress, 2 = retire failed (retained)
    uint64_t           gen          = 0;
    maya_reclaim_cb_v1 on_reclaimed = nullptr;
    void *             reclaim_user = nullptr;
};

struct global_usm_registry {
    std::mutex                            alloc_free_mtx;  // serializes physical malloc/free with map insert/erase
    std::mutex                            mtx;
    std::condition_variable               cv;
    std::map<uintptr_t, global_usm_range> ranges;
    uint64_t                              next_gen = 1;
};

global_usm_registry & global_usm() {
    static global_usm_registry * reg = new global_usm_registry();
    return *reg;
}

std::atomic<uint64_t> g_h2d_retained_halves_total{0};
std::atomic<uint64_t> g_bounce_uses_total{0};
std::atomic<uint64_t> g_d2h_uses_total{0};
std::atomic<uint64_t> g_bounce_retained_total{0};
std::atomic<uint64_t> g_d2h_retained_total{0};
std::atomic<bool>     g_bounce_fail_next_wait{false};
std::atomic<bool>     g_d2h_fail_next_wait{false};

}  // namespace

struct q4s_ops_base::impl {
    struct h2d_ring {
        std::mutex  mtx;
        uint8_t *   half[2]        = {nullptr, nullptr};
        sycl::event last_ev[2];
        bool        ev_live[2]     = {false, false};
        bool        used[2]        = {false, false};
        bool        uncertain[2]   = {false, false};
        bool        quarantined[2] = {false, false};
        uint64_t    submit_seq[2]  = {0, 0};
        bool        ring_disabled  = false;
        int         cur            = 0;
        size_t      pos            = 0;
        bool        init_tried     = false;
    };
    struct ctx_slot {
        std::unique_ptr<sycl::context> ctx;
        std::unique_ptr<std::mutex>    bounce_mtx       = std::make_unique<std::mutex>();
        void *                         bounce           = nullptr;  // host USM, k_bounce bytes, made at first staged copy
        bool                           bounce_disabled  = false;
        bool                           bounce_uncertain = false;
        std::unique_ptr<std::mutex>    d2h_mtx          = std::make_unique<std::mutex>();
        uint8_t *                      d2h_buf          = nullptr;  // host USM buffer for pageable D2H
        bool                           d2h_disabled     = false;
        bool                           d2h_uncertain    = false;
    };
    struct dev_ctx {
        sycl::device                 d;
        q4_dev_info                  info;
        std::unique_ptr<sycl::queue> q[q4_n_queues];
        std::unique_ptr<h2d_ring>    h2d[q4_n_queues];
        uint64_t                     live_device_bytes = 0;
        uint64_t                     hw_lds_max        = 0;
        int                          ctx_idx           = 0;
    };
    struct ev_entry {
        sycl::event e;
        int         ctx_idx = 0;
        bool        live    = false;
    };
#if defined(SYCL_EXT_ONEAPI_GRAPH)
    using mod_graph  = sycl::ext::oneapi::experimental::command_graph<sycl::ext::oneapi::experimental::graph_state::modifiable>;
    using exec_graph = sycl::ext::oneapi::experimental::command_graph<sycl::ext::oneapi::experimental::graph_state::executable>;
    struct graph_entry {
        std::unique_ptr<exec_graph> exec;
        int                         dev         = 0;
        bool                        live        = false;
        uint64_t                    fitq_gen    = 0u;
        uint64_t                    scratch_gen = 0u;
    };
#endif

    static constexpr size_t k_bounce   = (size_t) 8 << 20;  // staging buffer of copy_peer without peer access
    static constexpr size_t k_h2d_half = (size_t) 8 << 20;  // per-half async pinned ring for pageable H2D copies (2 x 8 MiB per queue)
    static constexpr size_t k_d2h_buf  = (size_t) 8 << 20;  // pinned staging buffer for pageable D2H copies

    std::vector<ctx_slot>          ctxs;
    std::vector<dev_ctx>           devs;
    q4::blob_store<sycl::kernel_bundle<sycl::bundle_state::executable>, sycl::kernel> blobs;
    mutable std::mutex             ev_mtx;
    std::vector<ev_entry>          evs;
    std::vector<int>               ev_idle;
#if defined(SYCL_EXT_ONEAPI_GRAPH)
    mutable std::mutex             graph_mtx;
    std::vector<graph_entry>       graphs;
    std::vector<int>               graph_idle;
    std::unique_ptr<mod_graph>     rec_graph;
    int                            rec_dev         = -1;
    int                            rec_queue       = -1;
    uint64_t                       rec_capture_id  = 0;
    uint64_t                       next_capture_id = 1;
    uint64_t                       rec_fitq_gen    = 0u;
    uint64_t                       rec_scratch_gen = 0u;
#endif
    std::vector<uint8_t>           peer;  // [src * n + dst]: src's queue may write dst's memory (peer access on)
    bool                           stage_all             = false;
    bool                           h2d_force_single_half = false;
    std::atomic<bool>              h2d_fail_next_wait{false};
    std::atomic<bool>              h2d_fail_next_submit{false};
    std::atomic<bool>              h2d_fail_destroy_waits{false};
    std::atomic<bool>              release_fail_next_wait{false};
    std::atomic<bool>              release_fail_next_free{false};
    std::shared_ptr<async_errors>  async     = std::make_shared<async_errors>();

    struct usm_pin {
        uintptr_t key  = 0;
        uint64_t  gen  = 0;
        bool      held = false;

        usm_pin() = default;
        usm_pin(uintptr_t k, uint64_t g) : key(k), gen(g), held(true) {}
        usm_pin(const usm_pin &) = delete;
        usm_pin & operator=(const usm_pin &) = delete;
        usm_pin(usm_pin && other) noexcept : key(other.key), gen(other.gen), held(other.held) {
            other.held = false;
        }
        usm_pin & operator=(usm_pin && other) noexcept {
            if (this != &other) {
                reset();
                key        = other.key;
                gen        = other.gen;
                held       = other.held;
                other.held = false;
            }
            return *this;
        }
        ~usm_pin() { reset(); }
        void reset() noexcept {
            if (!held) return;
            held = false;
            auto &                      reg = global_usm();
            std::lock_guard<std::mutex> lk(reg.mtx);
            auto                        it = reg.ranges.find(key);
            if (it != reg.ranges.end() && it->second.gen == gen && it->second.active_ops > 0u) {
                --it->second.active_ops;
                if (it->second.retire_state != 0u && it->second.active_ops == 0u) {
                    reg.cv.notify_all();
                }
            }
        }
    };

    struct usm_lookup {
        int    status    = -1;  // 1 = found, -1 = untracked/disjoint, -2 = invalid/retiring/overflow/gap-crossing
        impl * owner     = nullptr;
        int    dev       = -1;
        int    ctx_idx   = -1;
        bool   is_device = false;
    };

    ~impl() {
        // F0.4: Block new foreign lookups on any allocations owned by this impl and wait for any
        // in-flight foreign pins to drop BEFORE draining or tearing down our queues/contexts.
        {
            auto &                       reg = global_usm();
            std::unique_lock<std::mutex> lk(reg.mtx);
            for (auto & kv : reg.ranges) {
                if (kv.second.owner_impl == static_cast<void *>(this) && kv.second.retire_state == 0u) {
                    kv.second.retire_state = 1u;
                }
            }
            reg.cv.wait(lk, [&] {
                for (const auto & kv : reg.ranges) {
                    if (kv.second.owner_impl == static_cast<void *>(this) && kv.second.active_ops > 0u) {
                        return false;
                    }
                }
                return true;
            });
        }

        // P0.2: Track per-queue drain proof so uncertain H2D ring halves are NEVER passed to sycl::free()
        // when neither queue wait nor last-event wait proves completion!
        const bool inject_destroy_fail = h2d_fail_destroy_waits.load();
        std::vector<std::array<bool, q4_n_queues>> q_drained(devs.size());
        std::vector<bool>                          ctx_all_drained(ctxs.size(), true);
        for (size_t di = 0; di < devs.size(); ++di) {
            dev_ctx & d = devs[di];
            for (int k = 0; k < q4_n_queues; ++k) {
                bool ok = true;
                if (d.q[k]) {
                    if (inject_destroy_fail) {
                        ok = false;
                    } else {
                        try {
                            d.q[k]->wait_and_throw();
                            ok = !has_async_error();
                        } catch (...) {
                            ok = false;
                        }
                    }
                }
                q_drained[di][(size_t) k] = ok;
                if (!ok && d.ctx_idx >= 0 && (size_t) d.ctx_idx < ctx_all_drained.size()) {
                    ctx_all_drained[(size_t) d.ctx_idx] = false;
                }
            }
        }
#if defined(SYCL_EXT_ONEAPI_GRAPH)
        {
            std::lock_guard<std::mutex> glk(graph_mtx);
            rec_graph.reset();
            rec_dev        = -1;
            rec_queue      = -1;
            rec_capture_id = 0;
            graphs.clear();
            graph_idle.clear();
        }
#endif
        for (size_t di = 0; di < devs.size(); ++di) {
            dev_ctx & d    = devs[di];
            const int cidx = d.ctx_idx;
            if (cidx < 0 || (size_t) cidx >= ctxs.size() || !ctxs[(size_t) cidx].ctx) continue;
            sycl::context & c = *ctxs[(size_t) cidx].ctx;
            for (int k = 0; k < q4_n_queues; ++k) {
                if (!d.h2d[k]) continue;
                h2d_ring & r    = *d.h2d[k];
                const bool q_ok = q_drained[di][(size_t) k];
                for (int h = 0; h < 2; ++h) {
                    if (r.half[h] == nullptr) {
                        continue;
                    }
                    bool proven_done = false;
                    if (!r.used[h] || q_ok) {
                        r.ev_live[h]   = false;
                        r.uncertain[h] = false;
                        proven_done    = true;
                    } else if (!r.uncertain[h] && !r.ev_live[h]) {
                        proven_done = true;
                    } else if (!r.uncertain[h] && r.ev_live[h]) {
                        if (!inject_destroy_fail) {
                            try {
                                r.last_ev[h].wait_and_throw();
                                if (!has_async_error()) {
                                    r.ev_live[h] = false;
                                    proven_done  = true;
                                }
                            } catch (...) {
                                proven_done = false;
                            }
                        }
                    }
                    if (proven_done) {
                        try {
                            sycl::free(r.half[h], c);
                            r.half[h] = nullptr;
                        } catch (...) {
                            g_h2d_retained_halves_total.fetch_add(1u, std::memory_order_relaxed);
                        }
                    } else {
                        // P0.2: Neither queue wait nor event wait proved completion; do NOT call sycl::free.
                        g_h2d_retained_halves_total.fetch_add(1u, std::memory_order_relaxed);
                    }
                }
            }
        }
        for (size_t ci = 0; ci < ctxs.size(); ++ci) {
            ctx_slot & cs = ctxs[ci];
            if (!cs.ctx) continue;
            if (cs.bounce != nullptr) {
                if (!cs.bounce_uncertain || ctx_all_drained[ci]) {
                    try {
                        sycl::free(cs.bounce, *cs.ctx);
                        cs.bounce = nullptr;
                    } catch (...) {
                        g_bounce_retained_total.fetch_add(1u, std::memory_order_relaxed);
                    }
                } else {
                    g_bounce_retained_total.fetch_add(1u, std::memory_order_relaxed);
                }
            }
            if (cs.d2h_buf != nullptr) {
                if (!cs.d2h_uncertain || ctx_all_drained[ci]) {
                    try {
                        sycl::free(cs.d2h_buf, *cs.ctx);
                        cs.d2h_buf = nullptr;
                    } catch (...) {
                        g_d2h_retained_total.fetch_add(1u, std::memory_order_relaxed);
                    }
                } else {
                    g_d2h_retained_total.fetch_add(1u, std::memory_order_relaxed);
                }
            }
        }
        // Clean up registry entries owned by this impl; retry physical free on retire_failed / adopted entries only if
        // their context's queues drained cleanly (under alloc_free_mtx so no concurrent alloc reuses an address
        // before its registry entry is removed).
        {
            struct retry_free_item {
                void *             ptr;
                int                ctx_idx;
                int                dev;
                uint64_t           size;
                bool               is_device;
                maya_reclaim_cb_v1 cb;
                void *             user;
            };
            auto &                       reg = global_usm();
            std::lock_guard<std::mutex>  aflk(reg.alloc_free_mtx);
            std::vector<retry_free_item> retry_frees;
            {
                std::lock_guard<std::mutex> lk(reg.mtx);
                for (auto it = reg.ranges.begin(); it != reg.ranges.end();) {
                    if (it->second.owner_impl == static_cast<void *>(this)) {
                        if (it->second.retire_state == 2u && it->second.ctx_idx >= 0 &&
                            (size_t) it->second.ctx_idx < ctx_all_drained.size() &&
                            ctx_all_drained[(size_t) it->second.ctx_idx]) {
                            retry_frees.push_back(retry_free_item{
                                reinterpret_cast<void *>(it->second.start),
                                it->second.ctx_idx,
                                it->second.dev,
                                (uint64_t) (it->second.end - it->second.start),
                                it->second.is_device,
                                it->second.on_reclaimed,
                                it->second.reclaim_user,
                            });
                        }
                        it = reg.ranges.erase(it);
                    } else {
                        ++it;
                    }
                }
            }
            for (const auto & rf : retry_frees) {
                if (rf.ctx_idx >= 0 && (size_t) rf.ctx_idx < ctxs.size() && ctxs[(size_t) rf.ctx_idx].ctx) {
                    bool freed = false;
                    try {
                        sycl::free(rf.ptr, *ctxs[(size_t) rf.ctx_idx].ctx);
                        freed = true;
                    } catch (...) {
                    }
                    if (freed) {
                        if (rf.is_device && rf.dev >= 0 && (size_t) rf.dev < devs.size()) {
                            uint64_t & lb = devs[(size_t) rf.dev].live_device_bytes;
                            lb            = lb > rf.size ? (lb - rf.size) : 0ull;
                        }
                        if (rf.cb != nullptr) {
                            rf.cb(rf.user);
                        }
                    }
                }
            }
        }
    }

    void init(const std::vector<sycl::device> & chosen, bool isolate_contexts = false);

    void check_dev(int dev) const {
        if (dev < 0 || dev >= (int) devs.size()) {
            ctx_fail("no device " + std::to_string(dev));
        }
    }

    sycl::context & dev_ctx_obj(int dev) const {
        check_dev(dev);
        return *ctxs[(size_t) devs[(size_t) dev].ctx_idx].ctx;
    }

    sycl::queue & q(const q4_launch & l) const {
        check_dev(l.dev);
        if (l.queue < 0 || l.queue >= q4_n_queues) {
            ctx_fail("no queue " + std::to_string(l.queue));
        }
        return *devs[(size_t) l.dev].q[l.queue];
    }

    bool has_async_error() const noexcept {
        return async->has_err.load(std::memory_order_acquire);
    }

    void check_async() const {
        if (!async->has_err.load(std::memory_order_acquire)) {
            return;
        }
        std::string e;
        {
            std::lock_guard<std::mutex> lk(async->mtx);
            if (!async->first.empty()) {
                e = std::move(async->first);
                async->first.clear();
            }
            async->has_err.store(false, std::memory_order_release);
        }
        if (!e.empty()) {
            ctx_fail("asynchronous error: " + e);
        }
    }

    ev_entry get_event_copy(int ev) {
        std::lock_guard<std::mutex> lk(ev_mtx);
        if (ev < 0 || ev >= (int) evs.size() || !evs[(size_t) ev].live) {
            ctx_fail("no event " + std::to_string(ev));
        }
        return evs[(size_t) ev];
    }

    void wait_ctx_queues(int target_cidx) {
        for (dev_ctx & d : devs) {
            if (d.ctx_idx != target_cidx) {
                continue;
            }
            for (int k = 0; k < q4_n_queues; ++k) {
                if (d.q[k]) {
                    d.q[k]->wait_and_throw();
                }
            }
        }
    }

    std::array<uint64_t, 2> snapshot_h2d_ring_seq(int dev, int queue_idx) noexcept {
        std::array<uint64_t, 2> out = {0, 0};
        if (dev < 0 || (size_t) dev >= devs.size() || queue_idx < 0 || queue_idx >= q4_n_queues) {
            return out;
        }
        if (!devs[(size_t) dev].h2d[(size_t) queue_idx]) {
            return out;
        }
        h2d_ring &                  ring = *devs[(size_t) dev].h2d[(size_t) queue_idx];
        std::lock_guard<std::mutex> rlk(ring.mtx);
        out[0] = ring.submit_seq[0];
        out[1] = ring.submit_seq[1];
        return out;
    }

    void mark_h2d_ring_drained(int dev, int queue_idx, const std::array<uint64_t, 2> & seq_before) noexcept {
        if (dev < 0 || (size_t) dev >= devs.size() || queue_idx < 0 || queue_idx >= q4_n_queues) {
            return;
        }
        if (!devs[(size_t) dev].h2d[(size_t) queue_idx]) {
            return;
        }
        h2d_ring &                  ring = *devs[(size_t) dev].h2d[(size_t) queue_idx];
        std::lock_guard<std::mutex> rlk(ring.mtx);
        for (int h = 0; h < 2; ++h) {
            if (ring.submit_seq[h] == seq_before[(size_t) h]) {
                ring.ev_live[h]   = false;
                ring.uncertain[h] = false;
            }
        }
    }

    void track_usm(void * p, size_t n, int dev, int ctx_idx, bool is_device) {
        if (p == nullptr || n == 0u) {
            ctx_fail("track_usm: null pointer or zero length");
        }
        const uintptr_t a = reinterpret_cast<uintptr_t>(p);
        if (n > (UINTPTR_MAX - a)) {
            ctx_fail("track_usm: address range overflow");
        }
        const uintptr_t end = a + n;
        auto &          reg = global_usm();
        std::lock_guard<std::mutex> lk(reg.mtx);
        auto next = reg.ranges.lower_bound(a);
        if (next != reg.ranges.end()) {
            if (next->first == a || end > next->first) {
                ctx_fail("track_usm: duplicate or overlapping USM range");
            }
        }
        if (next != reg.ranges.begin()) {
            auto prev = std::prev(next);
            if (prev->second.end > a) {
                ctx_fail("track_usm: overlapping predecessor USM range");
            }
        }
        const uint64_t g = reg.next_gen++;
        reg.ranges.emplace(
            a, global_usm_range{a, end, static_cast<void *>(this), dev, ctx_idx, is_device, 0u, 0u, g, nullptr, nullptr});
        if (is_device && dev >= 0 && (size_t) dev < devs.size()) {
            devs[(size_t) dev].live_device_bytes += (uint64_t) n;
        }
    }

    // Lookup a tracked USM span [p, p+len) across ALL live q4s_ops_base instances under global_usm().mtx,
    // optionally acquiring a submission pin that keeps owner_impl and its allocation alive through completion.
    usm_lookup find_usm(const void * p, size_t len, usm_pin * out_pin = nullptr) const {
        const uintptr_t a = reinterpret_cast<uintptr_t>(p);
        if (len > (UINTPTR_MAX - a)) {
            return usm_lookup{-2, nullptr, -1, -1, false};
        }
        const uintptr_t end = a + len;
        auto &          reg = global_usm();
        std::lock_guard<std::mutex> lk(reg.mtx);
        if (reg.ranges.empty()) {
            return usm_lookup{-1, nullptr, -1, -1, false};
        }
        auto next = reg.ranges.upper_bound(a);
        if (next != reg.ranges.begin()) {
            auto               it = std::prev(next);
            global_usm_range & r  = it->second;
            if (a >= r.start && a < r.end) {
                if (r.retire_state != 0u || (r.end - a) < len) {
                    return usm_lookup{-2, nullptr, -1, -1, false};
                }
                if (out_pin != nullptr) {
                    ++r.active_ops;
                    *out_pin = usm_pin(r.start, r.gen);
                }
                return usm_lookup{1, static_cast<impl *>(r.owner_impl), r.dev, r.ctx_idx, r.is_device};
            }
        }
        if (next != reg.ranges.end() && end > next->first) {
            return usm_lookup{-2, nullptr, -1, -1, false};
        }
        return usm_lookup{-1, nullptr, -1, -1, false};
    }

    int find_usm_ctx_ro(const void * p, size_t len = 1u, bool * out_is_device = nullptr) const {
        const usm_lookup lk = find_usm(p, len, nullptr);
        if (lk.status != 1) {
            return lk.status;
        }
        if (out_is_device != nullptr) {
            *out_is_device = lk.is_device;
        }
        return (lk.owner == this) ? lk.ctx_idx : -3;
    }

    struct retire_result {
        int      ctx_idx     = -1;
        bool     tracked     = false;
        bool     wrong_owner = false;
        bool     concurrent  = false;
        uint64_t gen         = 0;
    };

    retire_result begin_retire_usm_noexcept(void * p) noexcept {
        const uintptr_t              a   = reinterpret_cast<uintptr_t>(p);
        auto &                       reg = global_usm();
        std::unique_lock<std::mutex> lk(reg.mtx);
        auto                         it = reg.ranges.find(a);
        if (it == reg.ranges.end()) {
            return retire_result{-1, false, false, false, 0u};
        }
        if (it->second.owner_impl != static_cast<void *>(this)) {
            return retire_result{-1, true, true, false, 0u};
        }
        if (it->second.retire_state == 1u) {
            return retire_result{-1, true, false, true, 0u};
        }
        it->second.retire_state = 1u;
        const uint64_t my_gen   = it->second.gen;
        const int      my_cidx  = it->second.ctx_idx;
        reg.cv.wait(lk, [&] {
            auto cur = reg.ranges.find(a);
            return cur == reg.ranges.end() || cur->second.gen != my_gen || cur->second.active_ops == 0u;
        });
        it = reg.ranges.find(a);
        if (it == reg.ranges.end() || it->second.gen != my_gen) {
            return retire_result{-1, false, false, false, 0u};
        }
        return retire_result{my_cidx, true, false, false, my_gen};
    }

    retire_result begin_retire_usm(void * p) {
        const retire_result rr = begin_retire_usm_noexcept(p);
        if (rr.wrong_owner) {
            ctx_fail("release: pointer belongs to a different SYCL context instance");
        }
        if (rr.concurrent) {
            ctx_fail("release: concurrent or double free of retiring USM allocation");
        }
        return rr;
    }

    void mark_retire_failed_usm(void * p, uint64_t expected_gen) noexcept {
        const uintptr_t a   = reinterpret_cast<uintptr_t>(p);
        auto &          reg = global_usm();
        std::lock_guard<std::mutex> lk(reg.mtx);
        auto it = reg.ranges.find(a);
        if (it != reg.ranges.end() && it->second.owner_impl == static_cast<void *>(this) &&
            (expected_gen == 0u || it->second.gen == expected_gen)) {
            it->second.retire_state = 2u;
        }
    }

    void finish_retire_usm(void * p, uint64_t expected_gen,
                           maya_reclaim_cb_v1 * out_cb = nullptr, void ** out_user = nullptr) noexcept {
        if (out_cb != nullptr) *out_cb = nullptr;
        if (out_user != nullptr) *out_user = nullptr;
        const uintptr_t a   = reinterpret_cast<uintptr_t>(p);
        auto &          reg = global_usm();
        std::lock_guard<std::mutex> lk(reg.mtx);
        auto it = reg.ranges.find(a);
        if (it != reg.ranges.end() && it->second.owner_impl == static_cast<void *>(this) &&
            (expected_gen == 0u || it->second.gen == expected_gen)) {
            const global_usm_range r = it->second;
            if (r.is_device && r.dev >= 0 && (size_t) r.dev < devs.size()) {
                const uint64_t sz = (uint64_t) (r.end - r.start);
                uint64_t &     lb = devs[(size_t) r.dev].live_device_bytes;
                lb                = lb > sz ? (lb - sz) : 0ull;
            }
            if (out_cb != nullptr) *out_cb = r.on_reclaimed;
            if (out_user != nullptr) *out_user = r.reclaim_user;
            reg.ranges.erase(it);
        }
    }

    // Check untracked pointer against this instance's contexts without swallowing query failures (F0.4).
    sycl::usm::alloc query_untracked_ptr_type(const void * p, int primary_cidx) const {
        const sycl::usm::alloc primary = sycl::get_pointer_type(p, *ctxs[(size_t) primary_cidx].ctx);
        if (primary != sycl::usm::alloc::unknown) {
            return primary;
        }
        for (size_t ci = 0; ci < ctxs.size(); ++ci) {
            if ((int) ci == primary_cidx || !ctxs[ci].ctx) {
                continue;
            }
            const sycl::usm::alloc ty = sycl::get_pointer_type(p, *ctxs[ci].ctx);
            if (ty == sycl::usm::alloc::device) {
                return sycl::usm::alloc::device;
            }
        }
        return sycl::usm::alloc::unknown;
    }

    // memory that is not USM of ctx_idx: pageable host memory (or foreign-context host USM)
    bool pageable(const void * p, size_t len, int ctx_idx) const {
        const usm_lookup lk = find_usm(p, len, nullptr);
        if (lk.status == -2) {
            ctx_fail("copy/fill: span exceeds tracked USM allocation or targets retiring allocation");
        }
        if (lk.status == 1) {
            if (lk.owner == this && lk.ctx_idx == ctx_idx) {
                return false;
            }
            if (lk.is_device) {
                ctx_fail("copy/fill: foreign device USM cannot be treated as pageable host memory");
            }
            return true;
        }
        return sycl::get_pointer_type(p, *ctxs[(size_t) ctx_idx].ctx) == sycl::usm::alloc::unknown;
    }

    void * ensure_bounce_locked(int ctx_idx) {
        ctx_slot & cs = ctxs[(size_t) ctx_idx];
        if (cs.bounce_disabled || cs.bounce_uncertain) {
            ctx_fail("copy_peer: bounce staging buffer quarantined after prior wait or submit failure");
        }
        if (cs.bounce == nullptr) {
            cs.bounce = sycl::malloc_host(k_bounce, *cs.ctx);
            if (cs.bounce == nullptr) {
                ctx_fail("out of pinned memory for the staging buffer of copy_peer");
            }
        }
        return cs.bounce;
    }

    // copy_peer copies from src into dst's memory on src's queue: same SYCL context and peer access is on, or both
    // are CPU devices in the same context (their device memory is host memory)
    bool direct(int src, int dst) const {
        if (stage_all || devs[(size_t) src].ctx_idx != devs[(size_t) dst].ctx_idx) {
            return false;
        }
        return peer[(size_t) src * devs.size() + (size_t) dst] != 0 ||
               (devs[(size_t) src].d.is_cpu() && devs[(size_t) dst].d.is_cpu());
    }

    // through the pinned bounce buffer, chunk by chunk, waiting for each: after the work queued on qs, and before
    // anything queued on qd afterwards. qs MUST belong to src_cidx and qd MUST belong to dst_cidx.
    void staged(int dst_cidx, sycl::queue & qd, void * dst, int src_cidx, sycl::queue & qs, const void * src,
                size_t n) {
        std::unique_lock<std::mutex> lk1;
        std::unique_lock<std::mutex> lk2;
        if (src_cidx == dst_cidx) {
            lk1 = std::unique_lock<std::mutex>(*ctxs[(size_t) src_cidx].bounce_mtx);
        } else {
            const int lo = std::min(src_cidx, dst_cidx);
            const int hi = std::max(src_cidx, dst_cidx);
            lk1          = std::unique_lock<std::mutex>(*ctxs[(size_t) lo].bounce_mtx);
            lk2          = std::unique_lock<std::mutex>(*ctxs[(size_t) hi].bounce_mtx);
        }
        ctx_slot & cs_src = ctxs[(size_t) src_cidx];
        ctx_slot & cs_dst = ctxs[(size_t) dst_cidx];
        if (cs_src.bounce_disabled || cs_src.bounce_uncertain ||
            cs_dst.bounce_disabled || cs_dst.bounce_uncertain) {
            ctx_fail("copy_peer: bounce staging buffer quarantined after prior wait or submit failure");
        }
        void * sb = ensure_bounce_locked(src_cidx);
        void * db = (dst_cidx == src_cidx) ? sb : ensure_bounce_locked(dst_cidx);
        for (size_t off = 0; off < n; off += k_bounce) {
            const size_t m = std::min(k_bounce, n - off);
            g_bounce_uses_total.fetch_add(1u, std::memory_order_relaxed);
            try {
                sycl::event ce = qs.memcpy(sb, static_cast<const uint8_t *>(src) + off, m);
                if (g_bounce_fail_next_wait.exchange(false, std::memory_order_acq_rel)) {
                    throw sycl::exception(sycl::make_error_code(sycl::errc::runtime),
                                          "injected bounce staging wait failure");
                }
                ce.wait_and_throw();
                if (has_async_error()) {
                    check_async();
                }
            } catch (...) {
                cs_src.bounce_disabled  = true;
                cs_src.bounce_uncertain = true;
                throw;
            }
            if (db != sb) {
                std::memcpy(db, sb, m);
            }
            g_bounce_uses_total.fetch_add(1u, std::memory_order_relaxed);
            try {
                sycl::event ce = qd.memcpy(static_cast<uint8_t *>(dst) + off, db, m);
                if (g_bounce_fail_next_wait.exchange(false, std::memory_order_acq_rel)) {
                    throw sycl::exception(sycl::make_error_code(sycl::errc::runtime),
                                          "injected bounce staging wait failure");
                }
                ce.wait_and_throw();
                if (has_async_error()) {
                    check_async();
                }
            } catch (...) {
                cs_dst.bounce_disabled  = true;
                cs_dst.bounce_uncertain = true;
                throw;
            }
        }
    }

    // P1.3 + F0.4: Synchronized endpoint copy that ALWAYS uses a queue matching the bounce buffer's context
    // or a synchronized host leg for pageable / foreign host USM endpoints (keeping owner pins alive).
    void staged_endpoints(void * dst, const usm_lookup & dst_lk, sycl::queue & dst_q, int dst_cidx, const void * src,
                          const usm_lookup & src_lk, sycl::queue & src_q, int src_cidx, size_t n,
                          bool allow_same_ops_other_ctx_dev, const char * op_name) {
        bool          src_host_leg   = false;
        int           src_eff_cidx   = src_cidx;
        sycl::queue * src_eff_q      = &src_q;
        impl *        src_host_owner = nullptr;
        int           src_host_cidx  = -1;

        if (src_lk.status == 1) {
            if (src_lk.owner == this && src_lk.ctx_idx == src_cidx) {
                src_host_leg = false;
            } else if (src_lk.is_device) {
                if (!allow_same_ops_other_ctx_dev || src_lk.owner != this || src_lk.dev < 0 ||
                    (size_t) src_lk.dev >= devs.size()) {
                    ctx_fail(std::string(op_name) + ": source device USM belongs to a different SYCL context");
                }
                src_eff_cidx = src_lk.ctx_idx;
                src_eff_q    = devs[(size_t) src_lk.dev].q[q4_queue_compute].get();
            } else {
                src_host_leg   = true;
                src_host_owner = src_lk.owner;
                src_host_cidx  = src_lk.ctx_idx;
            }
        } else {
            const sycl::usm::alloc ty = sycl::get_pointer_type(src, *ctxs[(size_t) src_cidx].ctx);
            if (ty == sycl::usm::alloc::unknown) {
                if (query_untracked_ptr_type(src, src_cidx) == sycl::usm::alloc::device) {
                    ctx_fail(std::string(op_name) + ": source is untracked foreign device USM");
                }
                src_host_leg = true;
            }
        }

        bool          dst_host_leg   = false;
        int           dst_eff_cidx   = dst_cidx;
        sycl::queue * dst_eff_q      = &dst_q;
        impl *        dst_host_owner = nullptr;
        int           dst_host_cidx  = -1;

        if (dst_lk.status == 1) {
            if (dst_lk.owner == this && dst_lk.ctx_idx == dst_cidx) {
                dst_host_leg = false;
            } else if (dst_lk.is_device) {
                if (!allow_same_ops_other_ctx_dev || dst_lk.owner != this || dst_lk.dev < 0 ||
                    (size_t) dst_lk.dev >= devs.size()) {
                    ctx_fail(std::string(op_name) + ": destination device USM belongs to a different SYCL context");
                }
                dst_eff_cidx = dst_lk.ctx_idx;
                dst_eff_q    = devs[(size_t) dst_lk.dev].q[q4_queue_compute].get();
            } else {
                dst_host_leg   = true;
                dst_host_owner = dst_lk.owner;
                dst_host_cidx  = dst_lk.ctx_idx;
            }
        } else {
            const sycl::usm::alloc ty = sycl::get_pointer_type(dst, *ctxs[(size_t) dst_cidx].ctx);
            if (ty == sycl::usm::alloc::unknown) {
                if (query_untracked_ptr_type(dst, dst_cidx) == sycl::usm::alloc::device) {
                    ctx_fail(std::string(op_name) + ": destination is untracked foreign device USM");
                }
                dst_host_leg = true;
            }
        }

        if (src_host_leg && dst_host_leg) {
            src_q.wait_and_throw();
            if (&dst_q != &src_q) {
                dst_q.wait_and_throw();
            }
            if (src_host_owner != nullptr) {
                src_host_owner->wait_ctx_queues(src_host_cidx);
            }
            if (dst_host_owner != nullptr &&
                (dst_host_owner != src_host_owner || dst_host_cidx != src_host_cidx)) {
                dst_host_owner->wait_ctx_queues(dst_host_cidx);
            }
            std::memcpy(dst, src, n);
            return;
        }
        if (src_host_leg) {
            if (&src_q != dst_eff_q) {
                src_q.wait_and_throw();
            }
            if (src_host_owner != nullptr) {
                src_host_owner->wait_ctx_queues(src_host_cidx);
            }
            ctx_slot &                  cs_dst = ctxs[(size_t) dst_eff_cidx];
            std::lock_guard<std::mutex> lk(*cs_dst.bounce_mtx);
            if (cs_dst.bounce_disabled || cs_dst.bounce_uncertain) {
                if (src_lk.status == 1) {
                    ctx_fail(std::string(op_name) +
                             ": bounce staging buffer quarantined after prior wait or submit failure");
                }
                dst_eff_q->memcpy(dst, src, n).wait_and_throw();
                return;
            }
            void * db = ensure_bounce_locked(dst_eff_cidx);
            for (size_t off = 0; off < n; off += k_bounce) {
                const size_t m = std::min(k_bounce, n - off);
                std::memcpy(db, static_cast<const uint8_t *>(src) + off, m);
                g_bounce_uses_total.fetch_add(1u, std::memory_order_relaxed);
                try {
                    sycl::event ce = dst_eff_q->memcpy(static_cast<uint8_t *>(dst) + off, db, m);
                    if (g_bounce_fail_next_wait.exchange(false, std::memory_order_acq_rel)) {
                        throw sycl::exception(sycl::make_error_code(sycl::errc::runtime),
                                              "injected bounce staging wait failure");
                    }
                    ce.wait_and_throw();
                    if (has_async_error()) {
                        check_async();
                    }
                } catch (...) {
                    cs_dst.bounce_disabled  = true;
                    cs_dst.bounce_uncertain = true;
                    throw;
                }
            }
            return;
        }
        if (dst_host_leg) {
            if (&dst_q != src_eff_q) {
                dst_q.wait_and_throw();
            }
            if (dst_host_owner != nullptr) {
                dst_host_owner->wait_ctx_queues(dst_host_cidx);
            }
            ctx_slot &                  cs_src = ctxs[(size_t) src_eff_cidx];
            std::lock_guard<std::mutex> lk(*cs_src.bounce_mtx);
            if (cs_src.bounce_disabled || cs_src.bounce_uncertain) {
                if (dst_lk.status == 1) {
                    ctx_fail(std::string(op_name) +
                             ": bounce staging buffer quarantined after prior wait or submit failure");
                }
                src_eff_q->memcpy(dst, src, n).wait_and_throw();
                return;
            }
            void * sb = ensure_bounce_locked(src_eff_cidx);
            for (size_t off = 0; off < n; off += k_bounce) {
                const size_t m = std::min(k_bounce, n - off);
                g_bounce_uses_total.fetch_add(1u, std::memory_order_relaxed);
                try {
                    sycl::event ce = src_eff_q->memcpy(sb, static_cast<const uint8_t *>(src) + off, m);
                    if (g_bounce_fail_next_wait.exchange(false, std::memory_order_acq_rel)) {
                        throw sycl::exception(sycl::make_error_code(sycl::errc::runtime),
                                              "injected bounce staging wait failure");
                    }
                    ce.wait_and_throw();
                    if (has_async_error()) {
                        check_async();
                    }
                } catch (...) {
                    cs_src.bounce_disabled  = true;
                    cs_src.bounce_uncertain = true;
                    throw;
                }
                std::memcpy(static_cast<uint8_t *>(dst) + off, sb, m);
            }
            return;
        }
        if (&src_q != src_eff_q) {
            src_q.wait_and_throw();
        }
        if (&dst_q != dst_eff_q && &dst_q != &src_q) {
            dst_q.wait_and_throw();
        }
        staged(dst_eff_cidx, *dst_eff_q, dst, src_eff_cidx, *src_eff_q, src, n);
    }

    // an event that completes when everything queued on q before it has completed
    static sycl::event marker(sycl::queue & q) {
#if defined(SYCL_EXT_ONEAPI_ENQUEUE_BARRIER)
        return q.ext_oneapi_submit_barrier();
#else
        return q.submit([&](sycl::handler & h) { h.single_task([] {}); });
#endif
    }

    // q waits for e before what is queued after
    static void depend(sycl::queue & q, const sycl::event & e) {
#if defined(SYCL_EXT_ONEAPI_ENQUEUE_BARRIER)
        q.ext_oneapi_submit_barrier({ e });
#else
        q.submit([&](sycl::handler & h) {
            h.depends_on(e);
            h.single_task([] {});
        });
#endif
    }
};

void q4s_ops_base::impl::init(const std::vector<sycl::device> & chosen, bool isolate_contexts) {
    if (chosen.empty()) {
        ctx_fail("no SYCL device");
    }
    std::shared_ptr<async_errors> sink    = async;
    const auto                    handler = [sink](sycl::exception_list el) {
        for (const std::exception_ptr & e : el) {
            try {
                std::rethrow_exception(e);
            } catch (const std::exception & ex) {
                std::lock_guard<std::mutex> lk(sink->mtx);
                if (sink->first.empty()) {
                    sink->first = ex.what();
                }
                sink->has_err.store(true, std::memory_order_release);
            }
        }
    };
    const char * multi_ctx_env = std::getenv("MAYA_SYCL_MULTI_CTX");
    bool         per_dev_ctx   = isolate_contexts || (multi_ctx_env != nullptr && std::atoi(multi_ctx_env) != 0);
    if (!per_dev_ctx && chosen.size() > 1u) {
        const sycl::platform p0 = chosen[0].get_platform();
        for (size_t i = 1; i < chosen.size(); ++i) {
            if (chosen[i].get_platform() != p0) {
                per_dev_ctx = true;
                break;
            }
        }
    }
    devs.resize(chosen.size());
    ctxs.clear();
    if (!per_dev_ctx) {
        try {
            ctx_slot shared{};
            shared.ctx = std::make_unique<sycl::context>(chosen, handler);
            ctxs.push_back(std::move(shared));
            for (size_t i = 0; i < chosen.size(); ++i) {
                devs[i].ctx_idx = 0;
            }
        } catch (const sycl::exception &) {
            ctxs.clear();
            per_dev_ctx = true;
        }
    }
    if (per_dev_ctx) {
        ctxs.reserve(chosen.size());
        for (size_t i = 0; i < chosen.size(); ++i) {
            ctx_slot cs{};
            cs.ctx = std::make_unique<sycl::context>(chosen[i], handler);
            ctxs.push_back(std::move(cs));
            devs[i].ctx_idx = (int) i;
        }
    }
    const char * prof_env_q = std::getenv("Q4_PROF");
    const bool   prof_on_q  = prof_env_q != nullptr && std::atoi(prof_env_q) != 0;
    const sycl::property_list q_props =
        prof_on_q ? sycl::property_list{sycl::property::queue::in_order{}, sycl::property::queue::enable_profiling{}}
                  : sycl::property_list{sycl::property::queue::in_order{}};
    for (size_t i = 0; i < chosen.size(); ++i) {
        dev_ctx &       d    = devs[i];
        d.d                  = chosen[i];
        sycl::context & dctx = *ctxs[(size_t) d.ctx_idx].ctx;
        for (int k = 0; k < q4_n_queues; ++k) {
            d.q[k]   = std::make_unique<sycl::queue>(dctx, d.d, handler, q_props);
            d.h2d[k] = std::make_unique<h2d_ring>();
        }
        q4_dev_info & di = d.info;
        di.index         = (int) i;
        di.backend       = "sycl";
        di.name          = d.d.get_info<sycl::info::device::name>();
        di.arch          = arch_name(d.d);
        di.warp          = Q4_SYCL_SG;
        int raw_units    = 0;
        di.n_cu          = compute_units(d.d, di.arch, raw_units);
        di.mem_total     = d.d.get_info<sycl::info::device::global_mem_size>();
        di.integrated    = integrated(d.d);
        di.mem_free      = free_memory(d.d, di.mem_total, di.integrated);
        di.max_alloc     = d.d.get_info<sycl::info::device::max_mem_alloc_size>();
#if defined(SYCL_EXT_ONEAPI_GRAPH)
        const char * prof_env = std::getenv("Q4_PROF");
        const bool   prof_on  = prof_env != nullptr && std::atoi(prof_env) != 0;
        di.graphs             = !prof_on && d.d.get_backend() == sycl::backend::ext_oneapi_level_zero &&
                    d.d.has(sycl::aspect::ext_oneapi_limited_graph);
#else
        di.graphs = false;
#endif
        d.hw_lds_max     = d.d.get_info<sycl::info::device::local_mem_size>();
        di.lds_max       = q4s_slm_cap_bytes(d.d);
        di.smem_per_sm   = di.lds_max;
        di.smem_optin    = di.lds_max;
        di.l2_bytes      = d.d.get_info<sycl::info::device::global_mem_cache_size>();
        {
            q4_gpu_caps c{};
            c.hw_n_cu        = di.n_cu;
            c.n_cu           = di.n_cu;
            c.hw_n_sub_units = (raw_units > di.n_cu) ? raw_units : 0;
            c.warp           = di.warp;
            c.smem_per_block = (size_t) di.lds_max;
            c.smem_per_sm    = (size_t) di.smem_per_sm;
            c.smem_optin     = (size_t) di.smem_optin;
            c.l2_bytes       = (size_t) di.l2_bytes;
            c.llc_bytes      = (size_t) di.l2_bytes;
            di.caps          = q4_gpu_caps_finalize(c);
        }

        // the probe: the device must run sub-groups of Q4_SYCL_SG of consecutive work-items
        const std::vector<size_t> sgs = d.d.get_info<sycl::info::device::sub_group_sizes>();
        if (std::find(sgs.begin(), sgs.end(), (size_t) Q4_SYCL_SG) == sgs.end()) {
            ctx_fail("device " + di.name + " has no sub-group size " + std::to_string(Q4_SYCL_SG) +
                     ": use the build for its width");
        }
        int * out = sycl::malloc_device<int>(2, d.d, dctx);
        if (out == nullptr) {
            ctx_fail("out of memory for the probe on " + di.name);
        }
        int h[2] = { 0, 0 };
        try {
            q4s_probe(*d.q[q4_queue_compute], out);
            d.q[q4_queue_compute]->memcpy(h, out, sizeof h).wait_and_throw();
        } catch (...) {
            sycl::free(out, dctx);
            throw;
        }
        sycl::free(out, dctx);
        if (h[0] != Q4_SYCL_SG || h[1] != 1) {
            ctx_fail("device " + di.name + " runs sub-groups of " + std::to_string(h[0]) + (h[1] ? "" : ", not") +
                     " of consecutive work-items; the kernels need " + std::to_string(Q4_SYCL_SG) +
                     " consecutive ones");
        }
    }

    // peer access between the GPUs that offer it in the same context (Level Zero only: other backends refuse the
    // query, and the OpenCL one aborts the process on it); copy_peer stages through host memory between the others
    const size_t n = devs.size();
    peer.assign(n * n, 0);
#if defined(SYCL_EXT_ONEAPI_PEER_ACCESS)
    for (size_t i = 0; i < n; ++i) {
        for (size_t j = 0; j < n; ++j) {
            if (i == j || devs[i].ctx_idx != devs[j].ctx_idx) {
                continue;
            }
            sycl::device         a = devs[i].d;  // ext_oneapi_can_access_peer is not a const member
            const sycl::device & b = devs[j].d;
            if (a.get_backend() != sycl::backend::ext_oneapi_level_zero ||
                b.get_backend() != sycl::backend::ext_oneapi_level_zero) {
                continue;
            }
            try {
                if (a.ext_oneapi_can_access_peer(b, sycl::ext::oneapi::peer_access::access_supported)) {
                    devs[i].d.ext_oneapi_enable_peer_access(b);
                    peer[i * n + j] = 1;
                }
            } catch (const sycl::exception &) {
                // refused (or already on through another context): the staged path is always correct
            }
        }
    }
#endif
    check_async();
}

q4s_ops_base::q4s_ops_base(const std::vector<int> & devices) : p_(new impl) {
    if (!q4s_loader_supported()) ctx_fail("the Level Zero loader lacks zeInitDrivers");
#if defined(__linux__)
    wsl2_sycl_env_init();
#endif
    try {
        // Prefer Level Zero platforms when GPUs are available (supports SYCL command graphs, peer access,
        // free_memory queries, and lower submission overhead than OpenCL); collect across all Level Zero
        // GPU platforms for multi-Arc setups (#1855) while preserving single-platform order.
        std::vector<sycl::device> cand;
        const std::vector<sycl::platform> plats = sycl::platform::get_platforms();
        for (const sycl::platform & pl : plats) {
            if (pl.get_backend() != sycl::backend::ext_oneapi_level_zero) {
                continue;
            }
            std::vector<sycl::device> g = pl.get_devices(sycl::info::device_type::gpu);
            cand.insert(cand.end(), g.begin(), g.end());
        }
        if (cand.empty()) {
            for (const sycl::platform & pl : plats) {
                std::vector<sycl::device> g = pl.get_devices(sycl::info::device_type::gpu);
                if (!g.empty()) {
                    cand = g;
                    break;
                }
            }
        }
        if (cand.empty()) {
            for (const sycl::platform & pl : plats) {
                std::vector<sycl::device> a = pl.get_devices();
                if (!a.empty()) {
                    cand = a;
                    break;
                }
            }
        }
        if (cand.empty()) {
            ctx_fail("no SYCL device");
        }
        std::vector<int> ids = devices;
        if (ids.empty()) {
            for (int i = 0; i < (int) cand.size(); ++i) {
                ids.push_back(i);
            }
        }
        const char * mctx          = std::getenv("MAYA_SYCL_MULTI_CTX");
        const bool   allow_dup_ctx = mctx != nullptr && std::atoi(mctx) != 0;
        std::vector<sycl::device> chosen;
        for (int id : ids) {
            if (id < 0 || id >= (int) cand.size() ||
                (!allow_dup_ctx && std::count(ids.begin(), ids.end(), id) != 1)) {
                ctx_fail("device " + std::to_string(id) + " is not available (the platform has " +
                         std::to_string(cand.size()) + ")");
            }
            chosen.push_back(cand[(size_t) id]);
        }
        p_->init(chosen, allow_dup_ctx);
    } catch (const sycl::exception & ex) {
        ctx_fail(std::string("SYCL error at start: ") + ex.what());
    }
}

q4s_ops_base::q4s_ops_base(const q4s_devices & devices) : p_(new impl) {
    try {
        p_->init(devices.list, devices.isolate_contexts);
    } catch (const sycl::exception & ex) {
        ctx_fail(std::string("SYCL error at start: ") + ex.what());
    }
}

q4s_ops_base::~q4s_ops_base() {
    (void) retry_retained_releases();
}

int q4s_ops_base::n_devices() const {
    return (int) p_->devs.size();
}

q4_dev_info q4s_ops_base::info(int dev) const {
    p_->check_dev(dev);
    const impl::dev_ctx & dc   = p_->devs[(size_t) dev];
    q4_dev_info           di   = dc.info;
    const uint64_t        free = free_memory(dc.d, di.mem_total, di.integrated);
    uint64_t              live = 0ull;
    {
        auto &                      reg = global_usm();
        std::lock_guard<std::mutex> lk(reg.mtx);
        live = dc.live_device_bytes;
    }
    const uint64_t rem = di.mem_total > live ? (di.mem_total - live) : 0ull;
    di.mem_free        = std::min(free, rem);
    const uint64_t slm = q4s_slm_cap_bytes(dc.d);
    di.lds_max         = slm;
    di.smem_per_sm     = slm;
    di.smem_optin      = slm;
    di.caps.smem_per_block = (size_t) slm;
    di.caps.smem_per_sm    = (size_t) slm;
    di.caps.smem_optin     = (size_t) slm;
    return di;
}

void * q4s_ops_base::alloc(int dev, size_t bytes, q4_mem kind) {
    p_->check_dev(dev);
    const size_t    n    = bytes ? bytes : 1;
    const int       cidx = p_->devs[(size_t) dev].ctx_idx;
    sycl::context & dctx = *p_->ctxs[(size_t) cidx].ctx;
    void *          p    = nullptr;
    std::lock_guard<std::mutex> aflk(global_usm().alloc_free_mtx);
    try {
        if (kind == q4_mem::device) {
            p = sycl::aligned_alloc_device(256, n, p_->devs[(size_t) dev].d, dctx);
        } else {
            p = sycl::aligned_alloc_host(256, n, dctx);  // host USM: pinned, and readable by devices in dctx
        }
    } catch (const sycl::exception & ex) {
        ctx_fail(std::string("allocation: ") + ex.what());
    }
    if (p == nullptr) {
        ctx_fail("out of memory: " + std::to_string(bytes) + " bytes of " +
                 (kind == q4_mem::device ? "device" : kind == q4_mem::host_pinned ? "pinned" : "mapped") +
                 " memory on device " + std::to_string(dev) + " (" + p_->devs[(size_t) dev].info.name + ")");
    }
    try {
        p_->track_usm(p, n, dev, cidx, kind == q4_mem::device);
    } catch (...) {
        try {
            sycl::free(p, dctx);
        } catch (...) {
        }
        throw;
    }
    return p;
}

void * q4s_ops_base::device_ptr(void * host_mapped) const {
    if (host_mapped == nullptr) {
        return nullptr;
    }
    const impl::usm_lookup lk = p_->find_usm(host_mapped, 1u, nullptr);
    if (lk.status == 1) {
        return (lk.owner == p_.get()) ? host_mapped : nullptr;
    }
    if (lk.status == -2) {
        return nullptr;
    }
    for (const impl::ctx_slot & cs : p_->ctxs) {
        if (!cs.ctx) continue;
        try {
            const auto ty = sycl::get_pointer_type(host_mapped, *cs.ctx);
            if (ty == sycl::usm::alloc::host || ty == sycl::usm::alloc::shared || ty == sycl::usm::alloc::device) {
                return host_mapped;
            }
        } catch (...) {
        }
    }
    return nullptr;
}

q4_release_outcome q4s_ops_base::try_release_usm(int dev, void * p, q4_mem kind,
                                                 std::string * err_out) noexcept {
    (void) kind;
    if (err_out != nullptr) {
        err_out->clear();
    }
    if (p == nullptr) {
        return {true, false, false, false};
    }
    if (!p_ || dev < 0 || dev >= (int) p_->devs.size()) {
        if (err_out != nullptr) {
            try { *err_out = "no device " + std::to_string(dev); } catch (...) {}
        }
        return {false, true, false, false};
    }
    const impl::retire_result rr = p_->begin_retire_usm_noexcept(p);
    if (!rr.tracked) {
        return {true, false, false, false};
    }
    if (rr.wrong_owner || rr.concurrent) {
        if (err_out != nullptr) {
            try {
                *err_out = rr.wrong_owner ? "pointer belongs to a different SYCL context instance"
                                          : "concurrent or double free of retiring USM allocation";
            } catch (...) {
            }
        }
        return {false, true, false, false};
    }
    bool drain_ok = true;
    for (size_t di = 0; di < p_->devs.size(); ++di) {
        impl::dev_ctx & d = p_->devs[di];
        for (int k = 0; k < q4_n_queues; ++k) {
            if (!d.q[k]) {
                continue;
            }
            try {
                if (p_->release_fail_next_wait.exchange(false)) {
                    throw sycl::exception(sycl::make_error_code(sycl::errc::runtime),
                                          "injected release queue wait failure");
                }
                const auto seq_before = p_->snapshot_h2d_ring_seq((int) di, k);
                d.q[k]->wait_and_throw();
                if (!p_->has_async_error()) {
                    p_->mark_h2d_ring_drained((int) di, k, seq_before);
                } else {
                    drain_ok = false;
                }
            } catch (const sycl::exception & ex) {
                drain_ok = false;
                if (err_out != nullptr && err_out->empty()) {
                    try { *err_out = ex.what(); } catch (...) {}
                }
            } catch (...) {
                drain_ok = false;
            }
        }
    }
    if (!drain_ok) {
        p_->mark_retire_failed_usm(p, rr.gen);
        return {false, true, false, false};
    }
    bool               free_ok = false;
    maya_reclaim_cb_v1 cb      = nullptr;
    void *             cb_user = nullptr;
    {
        std::lock_guard<std::mutex> aflk(global_usm().alloc_free_mtx);
        try {
            if (p_->release_fail_next_free.exchange(false)) {
                throw sycl::exception(sycl::make_error_code(sycl::errc::runtime), "injected sycl::free failure");
            }
            sycl::free(p, *p_->ctxs[(size_t) rr.ctx_idx].ctx);
            free_ok = true;
        } catch (const sycl::exception & ex) {
            if (err_out != nullptr && err_out->empty()) {
                try { *err_out = ex.what(); } catch (...) {}
            }
        } catch (...) {
        }
        if (free_ok) {
            p_->finish_retire_usm(p, rr.gen, &cb, &cb_user);
        } else {
            p_->mark_retire_failed_usm(p, rr.gen);
        }
    }
    if (!free_ok) {
        return {false, true, false, false};
    }
    bool cb_invoked = false;
    if (cb != nullptr) {
        cb(cb_user);
        cb_invoked = true;
    }
    bool had_async = false;
    if (p_->has_async_error()) {
        std::lock_guard<std::mutex> lk(p_->async->mtx);
        if (!p_->async->first.empty()) {
            had_async = true;
            if (err_out != nullptr && err_out->empty()) {
                try { *err_out = "asynchronous error: " + p_->async->first; } catch (...) {}
            }
            p_->async->first.clear();
        }
        p_->async->has_err.store(false, std::memory_order_release);
    }
    return {true, had_async, cb_invoked, false};
}

q4_release_outcome q4s_ops_base::release_checked(int dev, void * p, q4_mem kind,
                                                 std::string * err_out) noexcept {
    return try_release_usm(dev, p, kind, err_out);
}

void q4s_ops_base::release(int dev, void * p, q4_mem kind) {
    (void) kind;
    if (p == nullptr) {
        return;
    }
    p_->check_dev(dev);
    const impl::retire_result rr = p_->begin_retire_usm(p);
    if (!rr.tracked) {
        ctx_fail("release: pointer is not a live tracked USM allocation");
    }
    // P1.3: sycl::free does not wait for queued work that still uses p. Drain every queue FIRST; if ANY
    // queue drain fails, do NOT call sycl::free and KEEP the usm_ranges record + live_device_bytes intact
    // (retire_state=2) until a later drain/free proves completion! Likewise if sycl::free throws, retain
    // the record and accounting.
    std::string err;
    bool        drain_ok = true;
    for (size_t di = 0; di < p_->devs.size(); ++di) {
        impl::dev_ctx & d = p_->devs[di];
        for (int k = 0; k < q4_n_queues; ++k) {
            if (!d.q[k]) {
                continue;
            }
            try {
                if (p_->release_fail_next_wait.exchange(false)) {
                    throw sycl::exception(sycl::make_error_code(sycl::errc::runtime),
                                          "injected release queue wait failure");
                }
                const auto seq_before = p_->snapshot_h2d_ring_seq((int) di, k);
                d.q[k]->wait_and_throw();
                if (!p_->has_async_error()) {
                    p_->mark_h2d_ring_drained((int) di, k, seq_before);
                } else {
                    drain_ok = false;
                }
            } catch (const sycl::exception & ex) {
                drain_ok = false;
                if (err.empty()) {
                    err = ex.what();
                }
            }
        }
    }
    if (!drain_ok) {
        p_->mark_retire_failed_usm(p, rr.gen);
        ctx_fail("free: drain failed, allocation retained: " + err);
    }
    bool               free_ok = false;
    maya_reclaim_cb_v1 cb      = nullptr;
    void *             cb_user = nullptr;
    {
        std::lock_guard<std::mutex> aflk(global_usm().alloc_free_mtx);
        try {
            if (p_->release_fail_next_free.exchange(false)) {
                throw sycl::exception(sycl::make_error_code(sycl::errc::runtime), "injected sycl::free failure");
            }
            sycl::free(p, *p_->ctxs[(size_t) rr.ctx_idx].ctx);
            free_ok = true;
        } catch (const sycl::exception & ex) {
            if (err.empty()) {
                err = ex.what();
            }
        }
        if (free_ok) {
            p_->finish_retire_usm(p, rr.gen, &cb, &cb_user);
        } else {
            p_->mark_retire_failed_usm(p, rr.gen);
        }
    }
    if (!free_ok) {
        ctx_fail("free: " + err);
    }
    if (cb != nullptr) {
        cb(cb_user);
    }
    p_->check_async();
}

bool q4s_ops_base::adopt_deferred_release(int dev, void * p, q4_mem kind,
                                          maya_reclaim_cb_v1 on_reclaimed, void * user) noexcept {
    (void) kind;
    if (p == nullptr || !p_ || dev < 0 || dev >= (int) p_->devs.size()) {
        return false;
    }
    const uintptr_t             a   = reinterpret_cast<uintptr_t>(p);
    auto &                      reg = global_usm();
    std::lock_guard<std::mutex> lk(reg.mtx);
    auto                        it = reg.ranges.find(a);
    if (it == reg.ranges.end() || it->second.owner_impl != static_cast<void *>(p_.get()) || it->second.dev != dev) {
        return false;
    }
    if (it->second.retire_state == 0u) {
        it->second.retire_state = 2u;
    }
    if (on_reclaimed != nullptr && it->second.on_reclaimed == nullptr) {
        it->second.on_reclaimed = on_reclaimed;
        it->second.reclaim_user = user;
    }
    return true;
}

void q4s_ops_base::copy(const q4_launch & l, void * dst, const void * src, size_t n) {
    if (n == 0) {
        return;
    }
    sycl::queue &    q    = p_->q(l);
    impl::dev_ctx &  dc   = p_->devs[(size_t) l.dev];
    const int        cidx = dc.ctx_idx;
    impl::ctx_slot & cs   = p_->ctxs[(size_t) cidx];
    try {
        impl::usm_pin          src_pin;
        impl::usm_pin          dst_pin;
        const impl::usm_lookup src_lk = p_->find_usm(src, n, &src_pin);
        const impl::usm_lookup dst_lk = p_->find_usm(dst, n, &dst_pin);
        if (src_lk.status == -2 || dst_lk.status == -2) {
            ctx_fail("copy: span exceeds tracked USM allocation or targets retiring allocation");
        }
        const bool src_foreign = (src_lk.status == 1 && (src_lk.owner != p_.get() || src_lk.ctx_idx != cidx));
        const bool dst_foreign = (dst_lk.status == 1 && (dst_lk.owner != p_.get() || dst_lk.ctx_idx != cidx));
        if (src_foreign || dst_foreign) {
            p_->staged_endpoints(dst, dst_lk, q, cidx, src, src_lk, q, cidx, n, true, "copy");
            src_pin.reset();
            dst_pin.reset();
            p_->check_async();
            return;
        }
        const bool dst_pg = (dst_lk.status == 1) ? false : p_->pageable(dst, n, cidx);
        const bool src_pg = (src_lk.status == 1) ? false : p_->pageable(src, n, cidx);
        if ((dst_lk.status == -1 && dst_pg &&
             p_->query_untracked_ptr_type(dst, cidx) == sycl::usm::alloc::device) ||
            (src_lk.status == -1 && src_pg &&
             p_->query_untracked_ptr_type(src, cidx) == sycl::usm::alloc::device)) {
            ctx_fail("copy: untracked foreign device USM");
        }
        const bool recording = is_recording_any();
        if (!recording && src_pg && !dst_pg && n <= impl::k_h2d_half) {
            // Per-queue double-buffered pinned host USM ring (2 x 8 MiB per queue), locked from reservation
            // through submission and synchronized on the actual last copy event of each half so no other
            // queue or concurrent producer can overwrite in-flight bytes.
            impl::h2d_ring &            ring = *dc.h2d[(size_t) l.queue];
            std::lock_guard<std::mutex> rlk(ring.mtx);
            if (!ring.init_tried) {
                ring.init_tried = true;
                try {
                    ring.half[0] = static_cast<uint8_t *>(sycl::malloc_host(impl::k_h2d_half, *cs.ctx));
                } catch (...) {
                    ring.half[0] = nullptr;
                }
                if (ring.half[0] != nullptr && !p_->h2d_force_single_half) {
                    try {
                        ring.half[1] = static_cast<uint8_t *>(sycl::malloc_host(impl::k_h2d_half, *cs.ctx));
                    } catch (...) {
                        ring.half[1] = nullptr;
                    }
                }
            }
            if (!ring.ring_disabled && ring.half[0] != nullptr) {
                const size_t na = (n + 255u) & ~(size_t) 255u;
                bool use_ring   = !ring.quarantined[ring.cur];
                if (use_ring && (ring.pos + na > impl::k_h2d_half || (ring.pos == 0u && ring.ev_live[ring.cur]))) {
                    const int next_cur = (ring.half[1] != nullptr) ? (ring.cur ^ 1) : 0;
                    if (ring.quarantined[next_cur]) {
                        use_ring = false;
                    } else {
                        // P0.2: Keep ownership (ev_live / cur / pos) intact until wait_and_throw() SUCCEEDS!
                        // On wait failure, quarantine and mark uncertain unless a full queue drain proves completion.
                        try {
                            if (p_->h2d_fail_next_wait.exchange(false)) {
                                throw sycl::exception(sycl::make_error_code(sycl::errc::runtime),
                                                      "injected H2D ring wait failure");
                            }
                            if (ring.ev_live[next_cur]) {
                                ring.last_ev[next_cur].wait_and_throw();
                            } else if (ring.half[1] == nullptr) {
                                q.wait_and_throw();
                            }
                        } catch (...) {
                            ring.quarantined[next_cur] = true;
                            ring.uncertain[next_cur]   = true;
                            ring.ring_disabled         = true;
                            try {
                                if (!p_->h2d_fail_destroy_waits.load()) {
                                    q.wait_and_throw();
                                    if (!p_->has_async_error()) {
                                        for (int h = 0; h < 2; ++h) {
                                            ring.ev_live[h]   = false;
                                            ring.uncertain[h] = false;
                                        }
                                    }
                                }
                            } catch (...) {
                            }
                            throw;
                        }
                        ring.ev_live[next_cur]   = false;
                        ring.uncertain[next_cur] = false;
                        ring.cur                 = next_cur;
                        ring.pos                 = 0;
                    }
                }
                if (use_ring) {
                    uint8_t * slot = ring.half[ring.cur] + ring.pos;
                    std::memcpy(slot, src, n);
                    ring.used[ring.cur]      = true;
                    ring.uncertain[ring.cur] = true;
                    ++ring.submit_seq[ring.cur];
                    sycl::event ce;
                    try {
                        if (p_->h2d_fail_next_submit.exchange(false)) {
                            throw sycl::exception(sycl::make_error_code(sycl::errc::runtime),
                                                  "injected H2D ring submit failure");
                        }
                        ce = q.memcpy(dst, slot, n);
                    } catch (...) {
                        ring.quarantined[ring.cur] = true;
                        ring.uncertain[ring.cur]   = true;
                        ring.ring_disabled         = true;
                        try {
                            if (!p_->h2d_fail_destroy_waits.load()) {
                                q.wait_and_throw();
                                if (!p_->has_async_error()) {
                                    for (int h = 0; h < 2; ++h) {
                                        ring.ev_live[h]   = false;
                                        ring.uncertain[h] = false;
                                    }
                                }
                            }
                        } catch (...) {
                        }
                        throw;
                    }
                    ring.pos += na;
                    ring.last_ev[ring.cur]   = ce;
                    ring.ev_live[ring.cur]   = true;
                    ring.uncertain[ring.cur] = false;
                    src_pin.reset();
                    dst_pin.reset();
                    p_->check_async();
                    return;
                }
            }
        }
        if (!recording && !src_pg && dst_pg && n <= impl::k_d2h_buf) {
            // Stage pageable D2H through a mutex-protected persistent pinned host USM buffer.
            // P0.2: Permanently quarantine cs.d2h_buf once any submit or wait fails; NEVER reuse it or
            // clear d2h_uncertain on a later call (fall back to direct synchronous copy into dst).
            std::lock_guard<std::mutex> dlk(*cs.d2h_mtx);
            if (!cs.d2h_disabled && !cs.d2h_uncertain && cs.d2h_buf == nullptr) {
                try {
                    cs.d2h_buf = static_cast<uint8_t *>(sycl::malloc_host(impl::k_d2h_buf, *cs.ctx));
                } catch (...) {
                    cs.d2h_buf = nullptr;
                }
            }
            if (!cs.d2h_disabled && !cs.d2h_uncertain && cs.d2h_buf != nullptr) {
                g_d2h_uses_total.fetch_add(1u, std::memory_order_relaxed);
                try {
                    sycl::event ce = q.memcpy(cs.d2h_buf, src, n);
                    if (g_d2h_fail_next_wait.exchange(false, std::memory_order_acq_rel)) {
                        throw sycl::exception(sycl::make_error_code(sycl::errc::runtime),
                                              "injected D2H staging wait failure");
                    }
                    ce.wait_and_throw();
                    if (p_->has_async_error()) {
                        p_->check_async();
                    }
                } catch (...) {
                    cs.d2h_disabled  = true;
                    cs.d2h_uncertain = true;
                    throw;
                }
                std::memcpy(dst, cs.d2h_buf, n);
                src_pin.reset();
                dst_pin.reset();
                p_->check_async();
                return;
            }
        }
        sycl::event e = q.memcpy(dst, src, n);  // wait_and_throw is not a const member
        if (dst_pg || src_pg) {
            // q4_dev.h: the source may be reused, and the destination read, as soon as the call returns (the SYCL
            // runtime copies pageable memory asynchronously in both directions)
            e.wait_and_throw();
        }
        src_pin.reset();
        dst_pin.reset();
    } catch (const sycl::exception & ex) {
        ctx_fail(std::string("copy: ") + ex.what());
    }
    p_->check_async();
}

void q4s_ops_base::handoff_peer(int dst_dev, void * dst, int src_dev, const void * src, size_t n, int dst_queue,
                                int src_queue) {
    p_->check_dev(dst_dev);
    p_->check_dev(src_dev);
    if (dst_queue < 0 || dst_queue >= q4_n_queues || src_queue < 0 || src_queue >= q4_n_queues) {
        ctx_fail("copy_peer: invalid queue index");
    }
#if defined(SYCL_EXT_ONEAPI_GRAPH)
    {
        std::lock_guard<std::mutex> glk(p_->graph_mtx);
        if (p_->rec_graph && ((p_->rec_dev == src_dev && p_->rec_queue == src_queue) ||
                              (p_->rec_dev == dst_dev && p_->rec_queue == dst_queue))) {
            ctx_fail("copy_peer: cannot run while a participating queue is recording a graph");
        }
    }
#endif
    if (n == 0) {
        return;
    }
    sycl::queue & qs       = *p_->devs[(size_t) src_dev].q[src_queue];
    sycl::queue & qd       = *p_->devs[(size_t) dst_dev].q[dst_queue];
    const int     src_cidx = p_->devs[(size_t) src_dev].ctx_idx;
    const int     dst_cidx = p_->devs[(size_t) dst_dev].ctx_idx;
    try {
        // P1.3: Validate and pin BOTH endpoints before enqueueing peer handoff!
        impl::usm_pin          src_pin;
        impl::usm_pin          dst_pin;
        const impl::usm_lookup src_lk = p_->find_usm(src, n, &src_pin);
        const impl::usm_lookup dst_lk = p_->find_usm(dst, n, &dst_pin);
        if (src_lk.status == -2 || dst_lk.status == -2) {
            ctx_fail("copy_peer: span exceeds tracked USM allocation or targets retiring allocation");
        }
        const bool src_local = (src_lk.status == 1 && src_lk.owner == p_.get() && src_lk.ctx_idx == src_cidx);
        const bool dst_local = (dst_lk.status == 1 && dst_lk.owner == p_.get() && dst_lk.ctx_idx == dst_cidx);
        if (src_lk.status == 1 && !src_local && src_lk.is_device) {
            ctx_fail("copy_peer: source device USM belongs to a different SYCL context");
        }
        if (dst_lk.status == 1 && !dst_local && dst_lk.is_device) {
            ctx_fail("copy_peer: destination device USM belongs to a different SYCL context");
        }
        const bool src_pg = src_local ? false : ((src_lk.status == 1) ? true : p_->pageable(src, n, src_cidx));
        const bool dst_pg = dst_local ? false : ((dst_lk.status == 1) ? true : p_->pageable(dst, n, dst_cidx));
        if (src_pg || dst_pg) {
            p_->staged_endpoints(dst, dst_lk, qd, dst_cidx, src, src_lk, qs, src_cidx, n, false, "copy_peer");
        } else if (src_dev == dst_dev && src_queue == dst_queue) {
            qs.memcpy(dst, src, n);
        } else if (src_dev == dst_dev) {
            const sycl::event e = qs.memcpy(dst, src, n);
            impl::depend(qd, e);
        } else if (p_->direct(src_dev, dst_dev)) {
            const sycl::event e = qs.memcpy(dst, src, n);
            impl::depend(qd, e);  // the destination's queue waits for the copy
        } else {
            p_->staged(dst_cidx, qd, dst, src_cidx, qs, src, n);
        }
        src_pin.reset();
        dst_pin.reset();
    } catch (const sycl::exception & ex) {
        ctx_fail(std::string("copy_peer: ") + ex.what());
    }
    p_->check_async();
}

void q4s_ops_base::copy_peer(int dst_dev, void * dst, int src_dev, const void * src, size_t n) {
    handoff_peer(dst_dev, dst, src_dev, src, n, q4_queue_compute, q4_queue_compute);
}

void q4s_ops_base::fill(const q4_launch & l, void * dst, int byte, size_t n) {
    if (n == 0) {
        return;
    }
    sycl::queue & q    = p_->q(l);
    const int     cidx = p_->devs[(size_t) l.dev].ctx_idx;
    try {
        impl::usm_pin          dst_pin;
        const impl::usm_lookup dst_lk = p_->find_usm(dst, n, &dst_pin);
        if (dst_lk.status == -2) {
            ctx_fail("fill: span exceeds tracked USM allocation or targets retiring allocation");
        }
        // F0.4: Shared process-wide USM ownership registry detects foreign device USM across ALL q4s_ops_base
        // instances and keeps foreign host USM pinned + owner-queue-drained through the actual host memset!
        if (dst_lk.status == 1 && (dst_lk.owner != p_.get() || dst_lk.ctx_idx != cidx)) {
            if (dst_lk.is_device) {
                ctx_fail("fill: destination is device USM owned by a different SYCL context");
            }
            q.wait_and_throw();
            dst_lk.owner->wait_ctx_queues(dst_lk.ctx_idx);
            std::memset(dst, byte, n);
            dst_pin.reset();
        } else if (dst_lk.status == 1) {
            q.memset(dst, byte, n);
            dst_pin.reset();
        } else {
            // Untracked pointer: fail closed if any context identifies it as device-only USM or if the
            // runtime query itself throws (never swallow an exception and fall through to host memset).
            const sycl::usm::alloc ty = p_->query_untracked_ptr_type(dst, cidx);
            if (ty == sycl::usm::alloc::device) {
                ctx_fail("fill: destination is untracked foreign device USM");
            }
            q.wait_and_throw();
            std::memset(dst, byte, n);
            dst_pin.reset();
        }
    } catch (const sycl::exception & ex) {
        ctx_fail(std::string("fill: ") + ex.what());
    }
    p_->check_async();
}

int q4s_ops_base::event_record(const q4_launch & l) {
    sycl::queue & q    = p_->q(l);
    const int     cidx = p_->devs[(size_t) l.dev].ctx_idx;
    sycl::event   e;
    try {
        e = impl::marker(q);
    } catch (const sycl::exception & ex) {
        ctx_fail(std::string("event: ") + ex.what());
    }
    std::lock_guard<std::mutex> lk(p_->ev_mtx);
    int h;
    if (!p_->ev_idle.empty()) {
        h = p_->ev_idle.back();
        p_->ev_idle.pop_back();
    } else {
        h = (int) p_->evs.size();
        p_->evs.emplace_back();
    }
    p_->evs[(size_t) h] = impl::ev_entry{ e, cidx, true };
    return h;
}

void q4s_ops_base::event_wait(const q4_launch & l, int ev) {
    sycl::queue &         q     = p_->q(l);
    const int             cidx  = p_->devs[(size_t) l.dev].ctx_idx;
    impl::ev_entry        entry = p_->get_event_copy(ev);
    try {
        if (entry.ctx_idx == cidx) {
            impl::depend(q, entry.e);
        } else {
            // Cross-context event synchronization (#1855): Level Zero rejects cross-context barriers, so synchronize
            // on the source event explicitly before subsequent work is queued on the destination context.
            entry.e.wait_and_throw();
        }
    } catch (const sycl::exception & ex) {
        ctx_fail(std::string("event wait: ") + ex.what());
    }
}

bool q4s_ops_base::event_done(int ev) {
    const impl::ev_entry entry = p_->get_event_copy(ev);
    p_->check_async();
    return entry.e.get_info<sycl::info::event::command_execution_status>() == sycl::info::event_command_status::complete;
}

void q4s_ops_base::event_free(int ev) {
    std::lock_guard<std::mutex> lk(p_->ev_mtx);
    if (ev < 0 || ev >= (int) p_->evs.size() || !p_->evs[(size_t) ev].live) {
        return;
    }
    p_->evs[(size_t) ev] = impl::ev_entry{};
    p_->ev_idle.push_back(ev);
}

void q4s_ops_base::sync(const q4_launch & l) {
    try {
        const auto seq_before = p_->snapshot_h2d_ring_seq(l.dev, l.queue);
        p_->q(l).wait_and_throw();
        if (!p_->has_async_error()) {
            p_->mark_h2d_ring_drained(l.dev, l.queue, seq_before);
        }
    } catch (const sycl::exception & ex) {
        ctx_fail(std::string("sync: ") + ex.what());
    }
    p_->check_async();
}

void q4s_ops_base::graph_begin(const q4_launch & l) {
#if defined(SYCL_EXT_ONEAPI_GRAPH)
    sycl::queue & q = p_->q(l);
    if (!p_->devs[(size_t) l.dev].info.graphs) {
        ctx_fail("graphs are not supported on this SYCL device");
    }
    std::lock_guard<std::mutex> glk(p_->graph_mtx);
    if (p_->rec_graph) {
        ctx_fail("graph_begin: a graph is already being recorded");
    }
    try {
        p_->rec_graph = std::make_unique<impl::mod_graph>(p_->dev_ctx_obj(l.dev), p_->devs[(size_t) l.dev].d);
        p_->rec_graph->begin_recording(q);
        p_->rec_dev         = l.dev;
        p_->rec_queue       = l.queue;
        p_->rec_capture_id  = p_->next_capture_id++;
        p_->rec_fitq_gen    = fitq_scratch_generation(l.dev);
        p_->rec_scratch_gen = graph_scratch_generation(l.dev);
    } catch (const sycl::exception & ex) {
        p_->rec_graph.reset();
        p_->rec_dev         = -1;
        p_->rec_queue       = -1;
        p_->rec_capture_id  = 0;
        p_->rec_fitq_gen    = 0u;
        p_->rec_scratch_gen = 0u;
        ctx_fail(std::string("graph_begin: ") + ex.what());
    }
#else
    (void) l;
    ctx_fail("graphs are not offered on this SYCL toolchain");
#endif
}

int q4s_ops_base::graph_end_with_capture(const q4_launch & l, uint64_t & ended_capture_id) {
    ended_capture_id = 0;
#if defined(SYCL_EXT_ONEAPI_GRAPH)
    sycl::queue & q = p_->q(l);
    std::unique_ptr<impl::mod_graph> mg;
    uint64_t                         cap_fitq_gen    = 0u;
    uint64_t                         cap_scratch_gen = 0u;
    {
        // P1.4: End queue recording BEFORE clearing rec_graph/rec_dev/rec_queue/rec_capture_id.
        // On wrong-queue call, leave ended_capture_id == 0 so the active outer capture's pins stay intact.
        std::lock_guard<std::mutex> glk(p_->graph_mtx);
        if (!p_->rec_graph || p_->rec_dev != l.dev || p_->rec_queue != l.queue) {
            ctx_fail("graph_end: no graph is being recorded on this queue");
        }
        ended_capture_id = p_->rec_capture_id;
        cap_fitq_gen     = p_->rec_fitq_gen;
        cap_scratch_gen  = p_->rec_scratch_gen;
        std::string end_err;
        try {
            p_->rec_graph->end_recording(q);
        } catch (const sycl::exception & e) {
            end_err = e.what();
        }
        mg                  = std::move(p_->rec_graph);
        p_->rec_dev         = -1;
        p_->rec_queue       = -1;
        p_->rec_capture_id  = 0;
        p_->rec_fitq_gen    = 0u;
        p_->rec_scratch_gen = 0u;
        if (!end_err.empty()) {
            ctx_fail("graph_end: " + end_err);
        }
    }
    std::unique_ptr<impl::exec_graph> ex;
    try {
        ex = std::make_unique<impl::exec_graph>(mg->finalize());
    } catch (const sycl::exception & e) {
        ctx_fail(std::string("graph_end: ") + e.what());
    }
    if (fitq_scratch_generation(l.dev) != cap_fitq_gen || graph_scratch_generation(l.dev) != cap_scratch_gen) {
        ctx_fail("graph_end: scratch storage generation changed during capture");
    }
    std::lock_guard<std::mutex> glk(p_->graph_mtx);
    int h;
    if (!p_->graph_idle.empty()) {
        h = p_->graph_idle.back();
        p_->graph_idle.pop_back();
    } else {
        h = (int) p_->graphs.size();
        p_->graphs.emplace_back();
    }
    p_->graphs[(size_t) h] = impl::graph_entry{ std::move(ex), l.dev, true, cap_fitq_gen, cap_scratch_gen };
    return h;
#else
    (void) l;
    ctx_fail("graphs are not offered on this SYCL toolchain");
#endif
}

int q4s_ops_base::graph_end(const q4_launch & l) {
    uint64_t ended_id = 0;
    return graph_end_with_capture(l, ended_id);
}

void q4s_ops_base::graph_launch(const q4_launch & l, int graph) {
#if defined(SYCL_EXT_ONEAPI_GRAPH)
    sycl::queue & q = p_->q(l);
    std::lock_guard<std::mutex> glk(p_->graph_mtx);
    if (graph < 0 || graph >= (int) p_->graphs.size() || !p_->graphs[(size_t) graph].live) {
        ctx_fail("graph_launch: no graph " + std::to_string(graph));
    }
    const impl::graph_entry & ge = p_->graphs[(size_t) graph];
    if (ge.dev != l.dev) {
        ctx_fail("graph_launch: graph captured on device " + std::to_string(ge.dev) +
                 " cannot launch on device " + std::to_string(l.dev));
    }
    if (ge.fitq_gen != fitq_scratch_generation(l.dev) || ge.scratch_gen != graph_scratch_generation(l.dev)) {
        ctx_fail("graph_launch: captured graph invalidated by scratch storage generation change on device " +
                 std::to_string(l.dev));
    }
    try {
        q.ext_oneapi_graph(*ge.exec);
    } catch (const sycl::exception & ex) {
        ctx_fail(std::string("graph_launch: ") + ex.what());
    }
#else
    (void) l;
    (void) graph;
    ctx_fail("graphs are not offered on this SYCL toolchain");
#endif
}

void q4s_ops_base::on_graph_retire_pins(int graph) {
    (void) graph;
}

void q4s_ops_base::graph_free(int graph) {
#if defined(SYCL_EXT_ONEAPI_GRAPH)
    std::unique_ptr<impl::exec_graph> doomed;
    {
        std::lock_guard<std::mutex> glk(p_->graph_mtx);
        if (graph < 0 || graph >= (int) p_->graphs.size() || !p_->graphs[(size_t) graph].live) {
            return;
        }
        doomed                        = std::move(p_->graphs[(size_t) graph].exec);
        p_->graphs[(size_t) graph]    = impl::graph_entry{};
    }
    // Destroy the executable graph BEFORE releasing any scratch buffers it referenced, and recycle
    // the graph handle ONLY AFTER backend pin retirement completes (P1.4).
    doomed.reset();
    struct RecycleGuard {
        impl * impl_p;
        int    handle;
        ~RecycleGuard() noexcept {
            std::lock_guard<std::mutex> glk(impl_p->graph_mtx);
            impl_p->graph_idle.push_back(handle);
        }
    } recycle{p_.get(), graph};
    on_graph_retire_pins(graph);
#else
    (void) graph;
#endif
}

uint32_t q4s_ops_base::load_kernel_blob(int dev, const void *image, size_t bytes) {
    namespace ex = sycl::ext::oneapi::experimental;
    p_->check_dev(dev);
    if (!image || bytes < 20 || bytes % 4) ctx_fail("invalid SPIR-V image");
    const auto *data = static_cast<const std::byte *>(image);
    auto source = ex::create_kernel_bundle_from_source(p_->dev_ctx_obj(dev), ex::source_language::spirv,
                                                        std::vector<std::byte>(data, data + bytes));
    const auto &d = p_->devs[(size_t)dev];
    auto &images = p_->blobs.images;
    images.push_back({dev, q4s_slm_cap_bytes(d.d), ex::build(source, std::vector<sycl::device>{d.d})});
    return static_cast<uint32_t>(images.size());
}

uint32_t q4s_ops_base::get_kernel_fn(uint32_t module, const char *name, size_t bytes) {
    auto &b = p_->blobs;
    auto &m = b.lookup(module, name, bytes);
    b.entries.push_back({module, bytes, m.native.ext_oneapi_get_kernel(name)});
    return static_cast<uint32_t>(b.entries.size());
}

void q4s_ops_base::launch_custom(const q4_launch &l, uint32_t fn, uint32_t grid, uint32_t block,
                                 const void *args, size_t bytes, uint32_t lds) {
    namespace ex = sycl::ext::oneapi::experimental;
    const uint64_t cap = slm_cap_bytes(l.dev);
    if ((uint64_t) lds > cap) {
        ctx_fail("launch_custom: requested " + std::to_string(lds) + " B local memory exceeds SLM cap " +
                 std::to_string(cap) + " B");
    }
    const auto &kernel = p_->blobs.check(l, fn, grid, block, args, bytes, lds);
    p_->q(l).submit([&](sycl::handler &h) {
        sycl::local_accessor<uint64_t, 1> scratch(sycl::range<1>(lds ? (size_t(lds) + 7) / 8 : 1), h);
        h.set_arg(0, ex::raw_kernel_arg(args, bytes));
        h.set_arg(1, scratch);
        h.parallel_for(sycl::nd_range<1>(sycl::range<1>(size_t(grid) * block), sycl::range<1>(block)), kernel);
    });
}

sycl::queue & q4s_ops_base::queue(const q4_launch & l) const {
    return p_->q(l);
}

sycl::context & q4s_ops_base::context() const {
    return p_->dev_ctx_obj(0);
}

sycl::context & q4s_ops_base::context(int dev) const {
    return p_->dev_ctx_obj(dev);
}

bool q4s_ops_base::same_context(int dev_a, int dev_b) const {
    p_->check_dev(dev_a);
    p_->check_dev(dev_b);
    return p_->devs[(size_t) dev_a].ctx_idx == p_->devs[(size_t) dev_b].ctx_idx;
}

uint64_t q4s_ops_base::slm_cap_bytes(int dev) const {
    p_->check_dev(dev);
    return q4s_slm_cap_bytes(p_->devs[(size_t) dev].d);
}

int q4s_ops_base::live_events() const {
    std::lock_guard<std::mutex> lk(p_->ev_mtx);
    int n = 0;
    for (const impl::ev_entry & e : p_->evs) {
        n += e.live ? 1 : 0;
    }
    return n;
}

bool q4s_ops_base::is_recording(const q4_launch & l) const {
#if defined(SYCL_EXT_ONEAPI_GRAPH)
    std::lock_guard<std::mutex> glk(p_->graph_mtx);
    return (bool) p_->rec_graph && p_->rec_dev == l.dev && p_->rec_queue == l.queue;
#else
    (void) l;
    return false;
#endif
}

bool q4s_ops_base::is_recording_any() const {
#if defined(SYCL_EXT_ONEAPI_GRAPH)
    std::lock_guard<std::mutex> glk(p_->graph_mtx);
    return (bool) p_->rec_graph;
#else
    return false;
#endif
}

uint64_t q4s_ops_base::active_capture_id() const {
#if defined(SYCL_EXT_ONEAPI_GRAPH)
    std::lock_guard<std::mutex> glk(p_->graph_mtx);
    return p_->rec_graph ? p_->rec_capture_id : 0u;
#else
    return 0u;
#endif
}

bool q4s_ops_base::peer_access(int src_dev, int dst_dev) const {
    p_->check_dev(src_dev);
    p_->check_dev(dst_dev);
    return src_dev == dst_dev || p_->direct(src_dev, dst_dev);
}

void q4s_ops_base::stage_peer_copies(bool on) {
    p_->stage_all = on;
}

void q4s_ops_base::force_h2d_single_half(bool on) {
    p_->h2d_force_single_half = on;
}

void q4s_ops_base::fail_next_h2d_wait(bool on) {
    p_->h2d_fail_next_wait.store(on);
}

void q4s_ops_base::fail_next_h2d_submit(bool on) {
    p_->h2d_fail_next_submit.store(on);
}

void q4s_ops_base::fail_h2d_destroy_waits(bool on) {
    p_->h2d_fail_destroy_waits.store(on);
}

void q4s_ops_base::fail_next_release_wait(bool on) {
    p_->release_fail_next_wait.store(on);
}

void q4s_ops_base::fail_next_release_free(bool on) {
    p_->release_fail_next_free.store(on);
}

int q4s_ops_base::h2d_allocated_halves(int dev, int queue) const {
    p_->check_dev(dev);
    if (queue < 0 || queue >= q4_n_queues) {
        ctx_fail("h2d_allocated_halves: invalid queue");
    }
    impl::h2d_ring &            ring = *p_->devs[(size_t) dev].h2d[(size_t) queue];
    std::lock_guard<std::mutex> rlk(ring.mtx);
    return (ring.half[0] != nullptr ? 1 : 0) + (ring.half[1] != nullptr ? 1 : 0);
}

bool q4s_ops_base::h2d_ring_quarantined(int dev, int queue) const {
    p_->check_dev(dev);
    if (queue < 0 || queue >= q4_n_queues) {
        ctx_fail("h2d_ring_quarantined: invalid queue");
    }
    impl::h2d_ring &            ring = *p_->devs[(size_t) dev].h2d[(size_t) queue];
    std::lock_guard<std::mutex> rlk(ring.mtx);
    return ring.ring_disabled || ring.quarantined[0] || ring.quarantined[1];
}

bool q4s_ops_base::usm_is_tracked(const void * p) const {
    if (p == nullptr) {
        return false;
    }
    const uintptr_t             a   = reinterpret_cast<uintptr_t>(p);
    auto &                      reg = global_usm();
    std::lock_guard<std::mutex> lk(reg.mtx);
    auto                        it = reg.ranges.find(a);
    return it != reg.ranges.end() && it->second.owner_impl == static_cast<void *>(p_.get());
}

uint64_t q4s_ops_base::live_device_bytes(int dev) const {
    p_->check_dev(dev);
    auto &                      reg = global_usm();
    std::lock_guard<std::mutex> lk(reg.mtx);
    return p_->devs[(size_t) dev].live_device_bytes;
}

uint64_t q4s_ops_base::h2d_retained_halves_count() {
    return g_h2d_retained_halves_total.load(std::memory_order_relaxed);
}

void q4s_ops_base::clear_all_graphs() noexcept {
    for (impl::dev_ctx & d : p_->devs) {
        for (auto & q : d.q) {
            if (q) {
                try {
                    q->wait_and_throw();
                } catch (...) {
                }
            }
        }
    }
#if defined(SYCL_EXT_ONEAPI_GRAPH)
    std::lock_guard<std::mutex> glk(p_->graph_mtx);
    p_->rec_graph.reset();
    p_->rec_dev        = -1;
    p_->rec_queue      = -1;
    p_->rec_capture_id = 0;
    p_->graphs.clear();
    p_->graph_idle.clear();
#endif
}

void q4s_ops_base::test_usm_range_invariants() {
    // Direct deterministic check of USM interval map invariants (P1.3):
    // adjacent ranges, duplicate base, predecessor/successor overlap, gap-crossing span,
    // address overflow, exclusive retirement (blocks double retire & lookup), and generation reuse.
    const uintptr_t base_a = static_cast<uintptr_t>(0x0000100000000000ULL);
    void * const    pa     = reinterpret_cast<void *>(base_a);
    void * const    pb     = reinterpret_cast<void *>(base_a + 4096u);  // exact adjacent [A, A+4096), [A+4096, A+8192)
    void * const    pc     = reinterpret_cast<void *>(base_a + 12288u); // gap [A+8192, A+12288)
    auto expect_throw = [&](auto && fn, const char * msg) {
        bool threw = false;
        try {
            fn();
        } catch (const q4::error &) {
            threw = true;
        }
        if (!threw) {
            ctx_fail(std::string("test_usm_range_invariants failed: ") + msg);
        }
    };
    const int cidx = p_->devs[0].ctx_idx;
    p_->track_usm(pa, 4096u, 0, cidx, false);
    p_->track_usm(pb, 4096u, 0, cidx, false);  // exact adjacent must succeed
    p_->track_usm(pc, 4096u, 0, cidx, false);

    // Duplicate base, interior overlap, predecessor overlap, successor overlap, overflow must fail.
    expect_throw([&] { p_->track_usm(pa, 4096u, 0, cidx, false); }, "duplicate base");
    expect_throw([&] { p_->track_usm(reinterpret_cast<void *>(base_a + 512u), 512u, 0, cidx, false); }, "interior overlap");
    expect_throw([&] { p_->track_usm(reinterpret_cast<void *>(base_a + 3584u), 1024u, 0, cidx, false); }, "predecessor overlap");
    expect_throw([&] { p_->track_usm(reinterpret_cast<void *>(base_a + 11000u), 2048u, 0, cidx, false); }, "successor overlap");
    expect_throw([&] { p_->track_usm(reinterpret_cast<void *>(UINTPTR_MAX - 16u), 64u, 0, cidx, false); }, "address overflow");

    // Exact endpoint lookup succeeds; crossing past end or crossing from gap into C fails (-2).
    if (p_->find_usm_ctx_ro(reinterpret_cast<void *>(base_a + 3584u), 512u) != cidx) {
        ctx_fail("test_usm_range_invariants: exact endpoint slice failed");
    }
    if (p_->find_usm_ctx_ro(reinterpret_cast<void *>(base_a + 3584u), 513u) != -2) {
        ctx_fail("test_usm_range_invariants: boundary-crossing span was not rejected");
    }
    if (p_->find_usm_ctx_ro(reinterpret_cast<void *>(base_a + 10000u), 4096u) != -2) {
        ctx_fail("test_usm_range_invariants: gap-crossing span into C was not rejected");
    }
    if (p_->find_usm_ctx_ro(reinterpret_cast<void *>(base_a + 9000u), 1024u) != -1) {
        ctx_fail("test_usm_range_invariants: purely in-gap span should return -1");
    }
    if (p_->find_usm_ctx_ro(reinterpret_cast<void *>(UINTPTR_MAX - 8u), 32u) != -2) {
        ctx_fail("test_usm_range_invariants: lookup overflow was not rejected");
    }

    // Exclusive retiring state: keeps entry in map, rejects duplicate retire and concurrent lookup.
    const auto r_a = p_->begin_retire_usm(pa);
    if (!r_a.tracked || r_a.ctx_idx != cidx) {
        ctx_fail("test_usm_range_invariants: begin_retire_usm(pa) failed");
    }
    if (p_->find_usm_ctx_ro(pa, 64u) != -2) {
        ctx_fail("test_usm_range_invariants: retiring range must return -2 on lookup");
    }
    expect_throw([&] { (void) p_->begin_retire_usm(pa); }, "duplicate retire on same range");
    p_->finish_retire_usm(pa, r_a.gen);
    if (p_->find_usm_ctx_ro(pa, 64u) != -1) {
        ctx_fail("test_usm_range_invariants: finished retire should be untracked");
    }

    const auto r_b = p_->begin_retire_usm(pb);
    p_->finish_retire_usm(pb, r_b.gen);
    const auto r_c = p_->begin_retire_usm(pc);
    p_->finish_retire_usm(pc, r_c.gen);
}

void     q4s_test_fail_next_bounce_wait(bool on);
void     q4s_test_fail_next_d2h_wait(bool on);
uint64_t q4s_test_bounce_uses_count();
uint64_t q4s_test_d2h_uses_count();
uint64_t q4s_test_bounce_retained_count();
uint64_t q4s_test_d2h_retained_count();

void q4s_test_fail_next_bounce_wait(bool on) {
    g_bounce_fail_next_wait.store(on, std::memory_order_release);
}

void q4s_test_fail_next_d2h_wait(bool on) {
    g_d2h_fail_next_wait.store(on, std::memory_order_release);
}

uint64_t q4s_test_bounce_uses_count() {
    return g_bounce_uses_total.load(std::memory_order_relaxed);
}

uint64_t q4s_test_d2h_uses_count() {
    return g_d2h_uses_total.load(std::memory_order_relaxed);
}

uint64_t q4s_test_bounce_retained_count() {
    return g_bounce_retained_total.load(std::memory_order_relaxed);
}

uint64_t q4s_test_d2h_retained_count() {
    return g_d2h_retained_total.load(std::memory_order_relaxed);
}
