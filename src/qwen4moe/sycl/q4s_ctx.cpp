// Project Maya - qwen4moe
//
// sycl/q4s_ctx.cpp - the SYCL device contexts (q4s_ctx.h; docs/qwen4moe/GPU_DESIGN.md 3.2 and 3.8): one context over
// the chosen devices, two in-order queues per device, USM memory, copies and events. An event marks everything
// queued before it: the oneAPI barrier extension where the compiler has it, else an empty kernel on the in-order
// queue (standard SYCL 2020). Memory outside USM (sycl::get_pointer_type: unknown) is pageable host memory, which
// q4_dev.h's copy contract treats as synchronous.

#include "q4s_ctx.h"

#include "q4_sycl.h"

#include <algorithm>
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
    std::string first;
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
#if defined(SYCL_EXT_INTEL_DEVICE_INFO) && SYCL_EXT_INTEL_DEVICE_INFO >= 5
    if (d.has(sycl::aspect::ext_intel_free_memory)) {
        try {
            const uint64_t f = (uint64_t) d.get_info<sycl::ext::intel::info::device::free_memory>();
            if (f > 0) {
                return f;
            }
        } catch (const sycl::exception &) {
        }
    }
#else
    (void) d;
#endif
#if defined(__linux__)
    if (is_wsl2_linux() && !is_integrated && total > (4ull << 30)) {
        const uint64_t dx_free = wsl2_dxcore_free_vram(total);
        if (dx_free > (1ull << 30)) {
            // Reserve a small WSL2 Level Zero runtime margin inside the live WDDM budget so GDDR6 is never
            // evicted to shared system RAM when Windows apps (DWM/browser) share the adapter.
            const uint64_t rt_pad = 192ull << 20;
            const uint64_t capped = std::min(dx_free, total);
            return capped > rt_pad ? capped - rt_pad : capped;
        }
        const uint64_t wddm_pad = std::min<uint64_t>(1024ull << 20, total / 12);
        return total > wddm_pad ? total - wddm_pad : total;
    }
#else
    (void) is_integrated;
#endif
    return total;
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

}  // namespace

struct q4s_ops_base::impl {
    struct dev_ctx {
        sycl::device                 d;
        q4_dev_info                  info;
        std::unique_ptr<sycl::queue> q[q4_n_queues];
    };
    struct ev_entry {
        sycl::event e;
        bool        live = false;
    };
#if defined(SYCL_EXT_ONEAPI_GRAPH)
    using mod_graph  = sycl::ext::oneapi::experimental::command_graph<sycl::ext::oneapi::experimental::graph_state::modifiable>;
    using exec_graph = sycl::ext::oneapi::experimental::command_graph<sycl::ext::oneapi::experimental::graph_state::executable>;
    struct graph_entry {
        std::unique_ptr<exec_graph> exec;
        int                         dev  = 0;
        bool                        live = false;
    };
#endif

    static constexpr size_t k_bounce   = (size_t) 8 << 20;  // staging buffer of copy_peer without peer access
    static constexpr size_t k_h2d_ring = (size_t) 8 << 20;  // async pinned ring for pageable H2D copies
    static constexpr size_t k_d2h_buf  = (size_t) 8 << 20;  // pinned staging buffer for pageable D2H copies

    std::unique_ptr<sycl::context> ctx;
    std::vector<dev_ctx>           devs;
    std::vector<ev_entry>          evs;
    std::vector<int>               ev_idle;
#if defined(SYCL_EXT_ONEAPI_GRAPH)
    std::vector<graph_entry>       graphs;
    std::vector<int>               graph_idle;
    std::unique_ptr<mod_graph>     rec_graph;
    int                            rec_dev   = -1;
    int                            rec_queue = -1;
#endif
    std::vector<uint8_t>           peer;  // [src * n + dst]: src's queue may write dst's memory (peer access on)
    bool                           stage_all = false;
    void *                         bounce    = nullptr;  // host USM, k_bounce bytes, made at the first staged copy
    uint8_t *                      h2d_ring  = nullptr;  // host USM ring for async pageable H2D
    size_t                         h2d_pos   = 0;
    uint8_t *                      d2h_buf   = nullptr;  // host USM buffer for pageable D2H
    std::vector<std::pair<uintptr_t, uintptr_t>> usm_ranges;  // sorted/tracked USM allocations to avoid driver queries
    std::shared_ptr<async_errors>  async     = std::make_shared<async_errors>();

    ~impl() {
#if defined(SYCL_EXT_ONEAPI_GRAPH)
        rec_graph.reset();
        graphs.clear();
#endif
        for (void * p : {bounce, (void *) h2d_ring, (void *) d2h_buf}) {
            if (p != nullptr && ctx) {
                try {
                    sycl::free(p, *ctx);
                } catch (...) {
                }
            }
        }
    }

    void init(const std::vector<sycl::device> & chosen);

    void check_dev(int dev) const {
        if (dev < 0 || dev >= (int) devs.size()) {
            ctx_fail("no device " + std::to_string(dev));
        }
    }

    sycl::queue & q(const q4_launch & l) const {
        check_dev(l.dev);
        if (l.queue < 0 || l.queue >= q4_n_queues) {
            ctx_fail("no queue " + std::to_string(l.queue));
        }
        return *devs[(size_t) l.dev].q[l.queue];
    }

    void check_async() const {
        if (!async->first.empty()) {
            const std::string e = async->first;
            async->first.clear();
            ctx_fail("asynchronous error: " + e);
        }
    }

    ev_entry & event(int ev) {
        if (ev < 0 || ev >= (int) evs.size() || !evs[(size_t) ev].live) {
            ctx_fail("no event " + std::to_string(ev));
        }
        return evs[(size_t) ev];
    }

    void track_usm(void * p, size_t n) {
        const uintptr_t a = reinterpret_cast<uintptr_t>(p);
        usm_ranges.emplace_back(a, a + n);
    }

    void untrack_usm(void * p) {
        const uintptr_t a = reinterpret_cast<uintptr_t>(p);
        for (size_t i = 0; i < usm_ranges.size(); ++i) {
            if (usm_ranges[i].first == a) {
                usm_ranges[i] = usm_ranges.back();
                usm_ranges.pop_back();
                return;
            }
        }
    }

    // memory that is not USM of this context: pageable host memory (a copy into or out of it is synchronous)
    bool pageable(const void * p) const {
        const uintptr_t a = reinterpret_cast<uintptr_t>(p);
        for (const auto & r : usm_ranges) {
            if (a >= r.first && a < r.second) {
                return false;
            }
        }
        return sycl::get_pointer_type(p, *ctx) == sycl::usm::alloc::unknown;
    }

    // copy_peer copies from src into dst's memory on src's queue: peer access is on, or both are CPU devices (their
    // device memory is host memory)
    bool direct(int src, int dst) const {
        if (stage_all) {
            return false;
        }
        return peer[(size_t) src * devs.size() + (size_t) dst] != 0 ||
               (devs[(size_t) src].d.is_cpu() && devs[(size_t) dst].d.is_cpu());
    }

    // through the pinned bounce buffer, chunk by chunk, waiting for each: after the work queued on qs, and before
    // anything queued on qd afterwards
    void staged(sycl::queue & qd, void * dst, sycl::queue & qs, const void * src, size_t n) {
        if (bounce == nullptr) {
            bounce = sycl::malloc_host(k_bounce, *ctx);
            if (bounce == nullptr) {
                ctx_fail("out of pinned memory for the staging buffer of copy_peer");
            }
        }
        for (size_t off = 0; off < n; off += k_bounce) {
            const size_t m = std::min(k_bounce, n - off);
            qs.memcpy(bounce, static_cast<const uint8_t *>(src) + off, m).wait_and_throw();
            qd.memcpy(static_cast<uint8_t *>(dst) + off, bounce, m).wait_and_throw();
        }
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

void q4s_ops_base::impl::init(const std::vector<sycl::device> & chosen) {
    if (chosen.empty()) {
        ctx_fail("no SYCL device");
    }
    std::shared_ptr<async_errors> sink    = async;
    const auto                    handler = [sink](sycl::exception_list el) {
        for (const std::exception_ptr & e : el) {
            try {
                std::rethrow_exception(e);
            } catch (const std::exception & ex) {
                if (sink->first.empty()) {
                    sink->first = ex.what();
                }
            }
        }
    };
    ctx = std::make_unique<sycl::context>(chosen, handler);
    devs.resize(chosen.size());
    const char * prof_env_q = std::getenv("Q4_PROF");
    const bool   prof_on_q  = prof_env_q != nullptr && std::atoi(prof_env_q) != 0;
    const sycl::property_list q_props =
        prof_on_q ? sycl::property_list{sycl::property::queue::in_order{}, sycl::property::queue::enable_profiling{}}
                  : sycl::property_list{sycl::property::queue::in_order{}};
    for (size_t i = 0; i < chosen.size(); ++i) {
        dev_ctx & d = devs[i];
        d.d         = chosen[i];
        for (int k = 0; k < q4_n_queues; ++k) {
            d.q[k] = std::make_unique<sycl::queue>(*ctx, d.d, handler, q_props);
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
        di.lds_max       = d.d.get_info<sycl::info::device::local_mem_size>();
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
        int * out = sycl::malloc_device<int>(2, d.d, *ctx);
        if (out == nullptr) {
            ctx_fail("out of memory for the probe on " + di.name);
        }
        int h[2] = { 0, 0 };
        try {
            q4s_probe(*d.q[q4_queue_compute], out);
            d.q[q4_queue_compute]->memcpy(h, out, sizeof h).wait_and_throw();
        } catch (...) {
            sycl::free(out, *ctx);
            throw;
        }
        sycl::free(out, *ctx);
        if (h[0] != Q4_SYCL_SG || h[1] != 1) {
            ctx_fail("device " + di.name + " runs sub-groups of " + std::to_string(h[0]) + (h[1] ? "" : ", not") +
                     " of consecutive work-items; the kernels need " + std::to_string(Q4_SYCL_SG) +
                     " consecutive ones");
        }
    }

    // peer access between the GPUs that offer it (Level Zero only: other backends refuse the query, and the OpenCL
    // one aborts the process on it); copy_peer stages through host memory between the others
    const size_t n = devs.size();
    peer.assign(n * n, 0);
#if defined(SYCL_EXT_ONEAPI_PEER_ACCESS)
    for (size_t i = 0; i < n; ++i) {
        for (size_t j = 0; j < n; ++j) {
            sycl::device         a = devs[i].d;  // ext_oneapi_can_access_peer is not a const member
            const sycl::device & b = devs[j].d;
            if (i == j || a.get_backend() != sycl::backend::ext_oneapi_level_zero ||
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
#if defined(__linux__)
    wsl2_sycl_env_init();
#endif
    try {
        // Prefer the Level Zero platform when a GPU is available on it (supports SYCL command graphs, peer access,
        // free_memory queries, and lower submission overhead than OpenCL); else the first platform with a GPU, else
        // the first platform with any device.
        std::vector<sycl::device> cand;
        const std::vector<sycl::platform> plats = sycl::platform::get_platforms();
        for (const sycl::platform & pl : plats) {
            if (pl.get_backend() != sycl::backend::ext_oneapi_level_zero) {
                continue;
            }
            std::vector<sycl::device> g = pl.get_devices(sycl::info::device_type::gpu);
            if (!g.empty()) {
                cand = g;
                break;
            }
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
        std::vector<sycl::device> chosen;
        for (int id : ids) {
            if (id < 0 || id >= (int) cand.size() || std::count(ids.begin(), ids.end(), id) != 1) {
                ctx_fail("device " + std::to_string(id) + " is not available (the platform has " +
                         std::to_string(cand.size()) + ")");
            }
            chosen.push_back(cand[(size_t) id]);
        }
        p_->init(chosen);
    } catch (const sycl::exception & ex) {
        ctx_fail(std::string("SYCL error at start: ") + ex.what());
    }
}

q4s_ops_base::q4s_ops_base(const q4s_devices & devices) : p_(new impl) {
    try {
        p_->init(devices.list);
    } catch (const sycl::exception & ex) {
        ctx_fail(std::string("SYCL error at start: ") + ex.what());
    }
}

q4s_ops_base::~q4s_ops_base() {
    for (impl::dev_ctx & d : p_->devs) {
        for (auto & q : d.q) {
            if (q) {
                try {
                    q->wait();
                } catch (...) {
                }
            }
        }
    }
}

int q4s_ops_base::n_devices() const {
    return (int) p_->devs.size();
}

q4_dev_info q4s_ops_base::info(int dev) const {
    p_->check_dev(dev);
    q4_dev_info di = p_->devs[(size_t) dev].info;
    di.mem_free    = free_memory(p_->devs[(size_t) dev].d, di.mem_total, di.integrated);
    return di;
}

void * q4s_ops_base::alloc(int dev, size_t bytes, q4_mem kind) {
    p_->check_dev(dev);
    const size_t n = bytes ? bytes : 1;
    void *       p = nullptr;
    try {
        if (kind == q4_mem::device) {
            p = sycl::aligned_alloc_device(256, n, p_->devs[(size_t) dev].d, *p_->ctx);
        } else {
            p = sycl::aligned_alloc_host(256, n, *p_->ctx);  // host USM: pinned, and readable by the devices
        }
    } catch (const sycl::exception & ex) {
        ctx_fail(std::string("allocation: ") + ex.what());
    }
    if (p == nullptr) {
        ctx_fail("out of memory: " + std::to_string(bytes) + " bytes of " +
                 (kind == q4_mem::device ? "device" : kind == q4_mem::host_pinned ? "pinned" : "mapped") +
                 " memory on device " + std::to_string(dev) + " (" + p_->devs[(size_t) dev].info.name + ")");
    }
    p_->track_usm(p, n);
    return p;
}

void q4s_ops_base::release(int dev, void * p, q4_mem kind) {
    (void) kind;
    if (p == nullptr) {
        return;
    }
    p_->check_dev(dev);
    p_->untrack_usm(p);
    // sycl::free does not wait for queued work that still uses p (cudaFree and hipFree do): every queue first, since
    // host memory serves every device and a peer copy on another device's queue writes into this one's memory. The
    // memory is freed even when a wait reports an error.
    std::string err;
    for (impl::dev_ctx & d : p_->devs) {
        for (auto & q : d.q) {
            try {
                q->wait_and_throw();
            } catch (const sycl::exception & ex) {
                if (err.empty()) {
                    err = ex.what();
                }
            }
        }
    }
    try {
        sycl::free(p, *p_->ctx);
    } catch (const sycl::exception & ex) {
        if (err.empty()) {
            err = ex.what();
        }
    }
    if (!err.empty()) {
        ctx_fail("free: " + err);
    }
    p_->check_async();
}

void q4s_ops_base::copy(const q4_launch & l, void * dst, const void * src, size_t n) {
    if (n == 0) {
        return;
    }
    sycl::queue & q = p_->q(l);
    try {
        const bool dst_pg = p_->pageable(dst);
        const bool src_pg = p_->pageable(src);
#if defined(SYCL_EXT_ONEAPI_GRAPH)
        const bool recording = (bool) p_->rec_graph;
#else
        const bool recording = false;
#endif
        if (!recording && src_pg && !dst_pg && n <= (size_t) (2u << 20)) {
            // Stage pageable H2D through a persistent pinned host USM ring so the caller may reuse `src` immediately
            // without a full GPU queue flush on every small upload (table updates, CPU-lane row uploads, step records).
            if (p_->h2d_ring == nullptr) {
                p_->h2d_ring = static_cast<uint8_t *>(sycl::malloc_host(impl::k_h2d_ring, *p_->ctx));
            }
            if (p_->h2d_ring != nullptr) {
                const size_t na = (n + 255u) & ~(size_t) 255u;
                if (p_->h2d_pos + na > impl::k_h2d_ring) {
                    for (impl::dev_ctx & dc : p_->devs) {
                        for (auto & qx : dc.q) {
                            if (qx) {
                                qx->wait_and_throw();
                            }
                        }
                    }
                    p_->h2d_pos = 0;
                }
                uint8_t * slot = p_->h2d_ring + p_->h2d_pos;
                p_->h2d_pos += na;
                std::memcpy(slot, src, n);
                q.memcpy(dst, slot, n);
                p_->check_async();
                return;
            }
        }
        if (!recording && !src_pg && dst_pg && n <= impl::k_d2h_buf) {
            // Stage pageable D2H through a persistent pinned host USM buffer to avoid per-copy driver page pinning.
            if (p_->d2h_buf == nullptr) {
                p_->d2h_buf = static_cast<uint8_t *>(sycl::malloc_host(impl::k_d2h_buf, *p_->ctx));
            }
            if (p_->d2h_buf != nullptr) {
                q.memcpy(p_->d2h_buf, src, n).wait_and_throw();
                std::memcpy(dst, p_->d2h_buf, n);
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
    } catch (const sycl::exception & ex) {
        ctx_fail(std::string("copy: ") + ex.what());
    }
    p_->check_async();
}

void q4s_ops_base::copy_peer(int dst_dev, void * dst, int src_dev, const void * src, size_t n) {
    p_->check_dev(dst_dev);
    p_->check_dev(src_dev);
    if (n == 0) {
        return;
    }
    sycl::queue & qs = *p_->devs[(size_t) src_dev].q[q4_queue_compute];
    sycl::queue & qd = *p_->devs[(size_t) dst_dev].q[q4_queue_compute];
    try {
        if (src_dev == dst_dev) {
            qs.memcpy(dst, src, n);
        } else if (p_->direct(src_dev, dst_dev)) {
            const sycl::event e = qs.memcpy(dst, src, n);
            impl::depend(qd, e);  // the destination's compute queue waits for the copy
        } else {
            p_->staged(qd, dst, qs, src, n);
        }
    } catch (const sycl::exception & ex) {
        ctx_fail(std::string("copy_peer: ") + ex.what());
    }
    p_->check_async();
}

void q4s_ops_base::fill(const q4_launch & l, void * dst, int byte, size_t n) {
    if (n == 0) {
        return;
    }
    sycl::queue & q = p_->q(l);
    try {
        if (p_->pageable(dst)) {
            // synchronous, as copy, and on the host after the queue's earlier work: Level Zero refuses a memset of
            // memory outside USM (UR_RESULT_ERROR_INVALID_ARGUMENT on the B580; the OpenCL CPU device takes it)
            q.wait_and_throw();
            std::memset(dst, byte, n);
        } else {
            q.memset(dst, byte, n);
        }
    } catch (const sycl::exception & ex) {
        ctx_fail(std::string("fill: ") + ex.what());
    }
    p_->check_async();
}

int q4s_ops_base::event_record(const q4_launch & l) {
    sycl::queue & q = p_->q(l);
    sycl::event   e;
    try {
        e = impl::marker(q);
    } catch (const sycl::exception & ex) {
        ctx_fail(std::string("event: ") + ex.what());
    }
    int h;
    if (!p_->ev_idle.empty()) {
        h = p_->ev_idle.back();
        p_->ev_idle.pop_back();
    } else {
        h = (int) p_->evs.size();
        p_->evs.emplace_back();
    }
    p_->evs[(size_t) h] = impl::ev_entry{ e, true };
    return h;
}

void q4s_ops_base::event_wait(const q4_launch & l, int ev) {
    sycl::queue & q = p_->q(l);
    try {
        impl::depend(q, p_->event(ev).e);
    } catch (const sycl::exception & ex) {
        ctx_fail(std::string("event wait: ") + ex.what());
    }
}

bool q4s_ops_base::event_done(int ev) {
    const sycl::event & e = p_->event(ev).e;
    p_->check_async();
    return e.get_info<sycl::info::event::command_execution_status>() == sycl::info::event_command_status::complete;
}

void q4s_ops_base::event_free(int ev) {
    if (ev < 0 || ev >= (int) p_->evs.size() || !p_->evs[(size_t) ev].live) {
        return;
    }
    p_->evs[(size_t) ev] = impl::ev_entry{};
    p_->ev_idle.push_back(ev);
}

void q4s_ops_base::sync(const q4_launch & l) {
    try {
        p_->q(l).wait_and_throw();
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
    if (p_->rec_graph) {
        ctx_fail("graph_begin: a graph is already being recorded");
    }
    try {
        p_->rec_graph = std::make_unique<impl::mod_graph>(*p_->ctx, p_->devs[(size_t) l.dev].d);
        p_->rec_graph->begin_recording(q);
        p_->rec_dev   = l.dev;
        p_->rec_queue = l.queue;
    } catch (const sycl::exception & ex) {
        p_->rec_graph.reset();
        p_->rec_dev   = -1;
        p_->rec_queue = -1;
        ctx_fail(std::string("graph_begin: ") + ex.what());
    }
#else
    (void) l;
    ctx_fail("graphs are not offered on this SYCL toolchain");
#endif
}

int q4s_ops_base::graph_end(const q4_launch & l) {
#if defined(SYCL_EXT_ONEAPI_GRAPH)
    sycl::queue & q = p_->q(l);
    if (!p_->rec_graph || p_->rec_dev != l.dev || p_->rec_queue != l.queue) {
        ctx_fail("graph_end: no graph is being recorded on this queue");
    }
    std::unique_ptr<impl::mod_graph>  mg = std::move(p_->rec_graph);
    std::unique_ptr<impl::exec_graph> ex;
    p_->rec_dev   = -1;
    p_->rec_queue = -1;
    try {
        mg->end_recording(q);
        ex = std::make_unique<impl::exec_graph>(mg->finalize());
    } catch (const sycl::exception & e) {
        ctx_fail(std::string("graph_end: ") + e.what());
    }
    int h;
    if (!p_->graph_idle.empty()) {
        h = p_->graph_idle.back();
        p_->graph_idle.pop_back();
    } else {
        h = (int) p_->graphs.size();
        p_->graphs.emplace_back();
    }
    p_->graphs[(size_t) h] = impl::graph_entry{ std::move(ex), l.dev, true };
    return h;
#else
    (void) l;
    ctx_fail("graphs are not offered on this SYCL toolchain");
#endif
}

void q4s_ops_base::graph_launch(const q4_launch & l, int graph) {
#if defined(SYCL_EXT_ONEAPI_GRAPH)
    sycl::queue & q = p_->q(l);
    if (graph < 0 || graph >= (int) p_->graphs.size() || !p_->graphs[(size_t) graph].live) {
        ctx_fail("graph_launch: no graph " + std::to_string(graph));
    }
    try {
        q.ext_oneapi_graph(*p_->graphs[(size_t) graph].exec);
    } catch (const sycl::exception & ex) {
        ctx_fail(std::string("graph_launch: ") + ex.what());
    }
#else
    (void) l;
    (void) graph;
    ctx_fail("graphs are not offered on this SYCL toolchain");
#endif
}

void q4s_ops_base::graph_free(int graph) {
#if defined(SYCL_EXT_ONEAPI_GRAPH)
    if (graph < 0 || graph >= (int) p_->graphs.size() || !p_->graphs[(size_t) graph].live) {
        return;
    }
    p_->graphs[(size_t) graph] = impl::graph_entry{};
    p_->graph_idle.push_back(graph);
#else
    (void) graph;
#endif
}

sycl::queue & q4s_ops_base::queue(const q4_launch & l) const {
    return p_->q(l);
}

sycl::context & q4s_ops_base::context() const {
    return *p_->ctx;
}

int q4s_ops_base::live_events() const {
    int n = 0;
    for (const impl::ev_entry & e : p_->evs) {
        n += e.live ? 1 : 0;
    }
    return n;
}

bool q4s_ops_base::peer_access(int src_dev, int dst_dev) const {
    p_->check_dev(src_dev);
    p_->check_dev(dst_dev);
    return src_dev == dst_dev || p_->direct(src_dev, dst_dev);
}

void q4s_ops_base::stage_peer_copies(bool on) {
    p_->stage_all = on;
}
