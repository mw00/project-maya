// sycl/include/maya/sycl_queue.hpp - the SYCL port's device layer, the port's one addition to the engine's API
// surface (ported from Strata's sycl/include/strata/sycl_queue.hpp, where the driver findings below were measured).
//
// Every launcher takes `void* stream`, a cudaStream_t where null means the default stream. dpct migrates the cast to
// `(dpct::queue_ptr) stream` and dereferences it, so a null stream is a null sycl::queue* and a crash. q_of() is that
// cast with CUDA's null-stream meaning restored: the default in-order queue.
#pragma once
#include <sycl/sycl.hpp>
#include <dpct/dpct.hpp>
#include <cstdlib>
#include <string>
#include "maya/sycl_event_record.hpp"
#include "maya/sycl_copy_lane.hpp"

namespace maya::gpuport {
inline sycl::queue* q_of(const void* stream) {
    return stream ? (sycl::queue*) stream : &dpct::get_in_order_queue();
}
// cudaStreamDestroy of a stream maya holds as void* (glm_model's stream_hop_). The tool library's destroy_queue()
// takes the pointer by reference, to clear it, so it cannot take q_of()'s result. A null stream is CUDA's default
// stream, which is nobody's to destroy.
inline void destroy_queue(const void* stream) {
    if (stream) {
        sycl::queue* q = q_of(stream);
        dpct::get_current_device().destroy_queue(q);
    }
}
// cudaStreamWaitEvent(stream, event), with CUDA's meaning: whatever goes into the stream after the call runs after what
// the event recorded.  CUDA's events belong to the process, and maya relies on that: the hop between the parts of a
// layer split copies the residual down on the first part's stream, records an event, and the second part's stream
// waits for it before the copy up (glm_fast_path, glm_multi, the window's and the speculative rows' hops).  A Level
// Zero event belongs to the context that recorded it, and this port has a context per device (the tool library's
// device manager), so the tool's form of the wait, the second queue's barrier over the first queue's event, has the
// second card's engine poll a signal in the first card's memory: on an Arc Pro B60 that is a read fault at an
// address no allocation owns, and the engine is reset (2026-11-30: the first hop of every two-card prompt; the
// runtime's trace shows the second queue waiting, four lines after the copy down, for the event the first queue
// recorded).  The
// record remembers its device (maya/sycl_event_record.hpp).  One device: the queue waits there, as the tool wrote
// it.  Two: the calling thread waits for the event, and what it enqueues on the stream after the call is behind it by
// construction.  maya issues what depends on the event right after the wait on the same thread (the hop's copy up
// and the second part's layers), so the order is CUDA's; what is not, is that the thread stands still for the copy
// where CUDA let it go on issuing the first part's next route.  An event nothing noted is waited for as the tool
// wrote it: on the device, in the stream.
inline sycl::event stream_wait_event(sycl::queue& q, dpct::event_ptr event) {
    if (event_recorded_elsewhere(event, q)) {
        event->wait();
        return sycl::event();
    }
    return q.ext_oneapi_submit_barrier({*event});
}
inline sycl::event stream_wait_event(sycl::queue* q, dpct::event_ptr event) {
    return stream_wait_event(*q, event);
}
// A stream waits for the copy lane (maya/sycl_copy_lane.hpp): what the stream queues after runs when all the lane
// queued before has run.  The lane's mark is an event of the lane's own; the stream's wait holds it as long as it is
// pending, and the lane keeps the event itself for a mark to come.  The stream that waits is the one whose next
// command needs what the lane copied: while a stream waits, nothing submitted after the wait runs on the card, on any
// stream (the lane's header says what was measured).
inline void stream_wait_lane(sycl::queue& q, maya::gpuport::CopyLane& lane) {
    q.ext_oneapi_submit_barrier({lane.mark()});
}
// cudaEventElapsedTime(&ms, start, end) == cudaSuccess, as the tool read it: the end event's end less the start event's
// start, when both have completed; false, and no wait, otherwise.  The tool's own form reads both through
// get_profiling_info, which returns when the event has: on an event in flight after its whole span, on a queue without
// profiling after that, with an exception.  A prompt layer's reader of the prestaging's time runs right behind the call
// that issues the next layer's prestaging and records those events again, so it stood there for every copy (an 8K
// prompt on an Arc Pro B60: its layer ended 128 ms after the last staged copy, the card idle) and then failed: the
// port's streams have no profiling.
inline bool elapsed_ms(const sycl::event& start, const sycl::event& end, float& ms) {
    try {
        const auto complete = [](const sycl::event& e) {
            return e.get_info<sycl::info::event::command_execution_status>() ==
                   sycl::info::event_command_status::complete;
        };
        if (!complete(start) || !complete(end)) return false;
        ms = (end.get_profiling_info<sycl::info::event_profiling::command_end>() -
              start.get_profiling_info<sycl::info::event_profiling::command_start>()) /
             1000000.0f;
        return true;
    } catch (const sycl::exception&) {
        return false;
    }
}
// What cudaGetErrorString(e) said, for a status of this port: the success by its name, as CUDA's text had it, and an
// error by where its message is (the runtime prints it). A status that maya prints on the success path says so.
inline const char* error_name(int e) {
    return e == 0 ? "no error" : "SYCL error (its message is on stderr above)";
}
// A command's state as a word, for a stall report: "complete", "running" (on the card) or "submitted" (enqueued, not
// started). A state the runtime will not name is its exception's text, which lives only as long as its object: the
// text comes back by value.
inline std::string event_state(const sycl::event& e) {
    try {
        switch (e.get_info<sycl::info::event::command_execution_status>()) {
            case sycl::info::event_command_status::complete: return "complete";
            case sycl::info::event_command_status::running: return "running";
            case sycl::info::event_command_status::submitted: return "submitted";
            default: return "unknown";
        }
    } catch (const sycl::exception& x) {
        return x.what();
    }
}
}  // namespace maya::gpuport

// ---- a program that finds no GPU -----------------------------------------------------------------------------
// dpct's first migrated CUDA call asks for the default device. With none visible (ONEAPI_DEVICE_SELECTOR names a device
// that is not there, or the user is not in the render group) the SYCL runtime aborts with a core dump and "No device of
// requested type available", which names neither the selector nor the GPUs of the PC. This answers first; a parity
// test's exit 77 is a skip to ctest, never a pass.
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <string>
#include <system_error>
namespace maya::gpuport {
[[noreturn]] inline void no_gpu_exit(const char* who) {
    const char* sel = std::getenv("ONEAPI_DEVICE_SELECTOR");
    std::fprintf(stderr, "%s: no SYCL GPU is visible to this process (ONEAPI_DEVICE_SELECTOR='%s'). Intel GPUs on this PC:",
                 who, sel ? sel : "");
    std::error_code ec;
    int n = 0;
    for (const auto& e : std::filesystem::directory_iterator("/sys/class/drm", ec)) {
        const std::string name = e.path().filename().string();
        if (name.rfind("card", 0) != 0 || name.find('-') != std::string::npos) continue;
        std::ifstream vf(e.path() / "device" / "vendor");
        std::string vendor;
        if (!(vf >> vendor) || vendor != "0x8086") continue;
        ec.clear();
        const auto pci = std::filesystem::read_symlink(e.path() / "device", ec);
        ec.clear();
        const auto drv = std::filesystem::read_symlink(e.path() / "device" / "driver", ec);
        std::fprintf(stderr, " %s (%s, driver %s)", name.c_str(), pci.empty() ? "?" : pci.filename().c_str(),
                     drv.empty() ? "?" : drv.filename().c_str());
        ++n;
    }
    if (n == 0) std::fprintf(stderr, " none");
    std::fprintf(stderr, ". %s\n", (sel && *sel) ? "Run without the variable, or name a device that exists."
                                                     : "Is this user in the render group?");
    std::exit(77);
}
inline void require_gpu(const char* who) {
    if (sycl::device::get_devices(sycl::info::device_type::gpu).empty()) no_gpu_exit(who);
}
}  // namespace maya::gpuport

namespace maya::gpuport {
// A large device fill as compute kernels of at most `chunk` bytes, each waited for.  On the Arc Pro B70 (xe driver) one
// queue.memset of many GiB runs on the blitter engine and times out ("Engine memory CAT error", GT reset); kernels do not.
// Small fills (<= chunk) and non-multiple-of-8 tails fall back to memset.
inline void big_fill_zero(sycl::queue& q, void* p, size_t bytes, size_t chunk = (size_t)256 << 20) {
    static const bool plain = [] { const char* v = std::getenv("MAYA_CHUNKED_FILL"); return v && v[0] == '0'; }();
    if (plain) { q.memset(p, 0, bytes); q.wait(); return; }
    uint8_t* b = (uint8_t*)p;
    size_t off = 0;
    while (off < bytes) {
        size_t n = bytes - off < chunk ? bytes - off : chunk;
        if (n >= (1u << 20) && ((uintptr_t)(b + off) & 7) == 0) {
            size_t w = n / 8;
            uint64_t* d = (uint64_t*)(b + off);
            q.parallel_for(sycl::range<1>(w), [=](sycl::id<1> i) { d[i] = 0; });
            if (n & 7) q.memset(b + off + w * 8, 0, n & 7);
        } else {
            q.memset(b + off, 0, n);
        }
        q.wait();
        off += n;
    }
}
}  // namespace maya::gpuport

// ---- CUDA calls the tool could not migrate (its DPCT1007), each answered the way this backend has them ----------
#include <chrono>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <string>
namespace maya::gpuport {
// cudaDeviceGetPCIBusId: the card's PCI address ("0000:03:00.0"), which is what sysfs names a device by (maya reads
// the NUMA node a GPU hangs off from /sys/bus/pci/devices/<address>/). `dev` is maya's GPU number, the tool library's
// device id. 0 as CUDA's success was, 1 when there is no address or it does not fit.
inline int pci_bus_id(char* buf, int len, int dev) {
    try {
        const std::string a = dpct::get_device(dev).get_info<sycl::ext::intel::info::device::pci_address>();
        if (len <= 0 || (int) a.size() >= len) return 1;
        std::memcpy(buf, a.c_str(), a.size() + 1);
        return 0;
    } catch (const std::exception&) {
        return 1;
    }
}
// cudaDevAttrCanUseHostPointerForRegisteredMem: whether memory a program mapped itself can be made device-accessible by
// registering it, as cudaHostRegister does. Level Zero has no such registration: what the device may read is what the
// runtime allocated (sycl::malloc_host), and an Arc Pro B60 on the xe driver page-faults on other host memory and
// times the job out. The answer is no on every Intel device, and maya's NUMA-bound arenas give way to the runtime's
// host memory.
inline bool can_register_host_memory() {
    return false;
}
// The expert arena (maya::core::PinnedArena, the RAM tier): host memory the device copies the experts from and may
// read through the mapping the engine takes of it. maya maps it, places it on its NUMA nodes and registers it for the
// device (cudaHostRegister); Level Zero has no registration, and memory the program mapped is pageable to the device:
// the runtime stages copies from it (6.0 GB/s on an Arc Pro B60 over this machine's PCIe, against 6.9 from the
// runtime's own memory), and a kernel handed it page-faults. So the arena is the runtime's host memory, one block
// (40 GiB in 3.9 s, 2 MiB aligned, on that card). Where its pages lie is the driver's choice, not the program's.
inline void* host_arena(size_t bytes, std::string& note) {
    try {
        void* p = sycl::malloc_host(bytes, dpct::get_in_order_queue());
        note = p ? "the SYCL runtime's host memory: page-locked for the device; "
                 : "the SYCL runtime refused the host memory for the arena; ";
        return p;
    } catch (const std::exception& e) {
        note = std::string("the SYCL runtime refused the host memory for the arena (") + e.what() + "); ";
        return nullptr;
    }
}
inline void host_arena_release(void* p, size_t bytes) {
    if (p) sycl::free(p, dpct::get_in_order_queue());
}
// Keeps the device busy with compute for about ns, for a measurement that must not find the card in an idle state.
// maya times its PCIe link with the GPU awake, after a one-thread kernel spun 1.5 s on the GPU's clock (its
// glm_link_wake: a consumer card at idle drops its link's speed, copies alone do not wake it, and a link timed at
// idle reads 3-8x slower than it runs). There is no device clock to spin on here (dev_clock64 reads zeros), and a
// kernel that spins that long is what makes the xe driver reset the GT, so the work is kernels of a few milliseconds
// on `q`, each waited for before the next goes in. A caller that measures meanwhile calls this from a thread of its
// own. It returns when what it submitted is done; a failure is said on stderr and ends the wake.
inline void busy_for(sycl::queue& q, std::chrono::nanoseconds ns) {
    const auto t0 = std::chrono::steady_clock::now();
    try {
        float* sink = sycl::malloc_device<float>(1, q);
        if (sink == nullptr) throw std::runtime_error("no device memory for the wake-up");
        while (std::chrono::steady_clock::now() - t0 < ns) {
            q.submit([&](sycl::handler& cgh) {
                cgh.parallel_for(sycl::nd_range<1>(sycl::range<1>(1u << 21), sycl::range<1>(256)),
                                 [=](sycl::nd_item<1> it) {
                    float x = (float) it.get_global_linear_id() * 1e-9f;
                    for (int r = 0; r < 2048; ++r) x = fmaf(x, 0.999f, 1e-7f);   // the global one: SYCL declares it there
                    if (x == 12345.678f) sink[0] = x;
                 });
            });
            q.wait();
        }
        sycl::free(sink, q);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "maya: the GPU wake-up before a timing stopped: %s\n", e.what());
    }
}
}  // namespace maya::gpuport

// ---- host memory a running kernel polls for the host's stores (the doorbell flags, the CPU experts' result rows).
// On an Arc A750 (Alchemist, i915) a kernel never sees a host store to ordinary host USM, with or without
// system-scope atomics: every ring wait runs to its bound and the window reads stale rows (NaN logits). Host memory
// from zeMemAllocHost with ZE_HOST_MEM_ALLOC_FLAG_BIAS_UNCACHED does work there (sycl/probe/doorbell.cpp mode 2,
// "HANDSHAKE OK"), so those buffers come from it when the Level Zero headers are present (libze-dev), else from
// sycl::malloc_host. MAYA_HOST_UNCACHED=0 turns it off.
#if defined(__has_include)
#if __has_include(<level_zero/ze_api.h>) && __has_include(<sycl/ext/oneapi/backend/level_zero.hpp>)
#include <level_zero/ze_api.h>
#include <sycl/ext/oneapi/backend/level_zero.hpp>
#define MAYA_HAVE_ZE 1
#endif
#endif
#include <cstdlib>
#include <mutex>
#include <unordered_set>
namespace maya::gpuport {
namespace detail {
inline std::unordered_set<void*>& uncached_set() { static std::unordered_set<void*> s; return s; }
inline std::mutex& uncached_mu() { static std::mutex m; return m; }
}  // namespace detail
inline void* host_malloc_polled(size_t bytes, sycl::queue& q) {
#ifdef MAYA_HAVE_ZE
    static const bool on = [] { const char* v = std::getenv("MAYA_HOST_UNCACHED"); return !(v && v[0] == '0'); }();
    if (on && q.get_backend() == sycl::backend::ext_oneapi_level_zero) {
        auto ctx = sycl::get_native<sycl::backend::ext_oneapi_level_zero>(q.get_context());
        ze_host_mem_alloc_desc_t d{ZE_STRUCTURE_TYPE_HOST_MEM_ALLOC_DESC, nullptr, ZE_HOST_MEM_ALLOC_FLAG_BIAS_UNCACHED};
        void* p = nullptr;
        if (zeMemAllocHost(ctx, &d, bytes, 64, &p) == ZE_RESULT_SUCCESS && p != nullptr) {
            std::lock_guard<std::mutex> lk(detail::uncached_mu());
            detail::uncached_set().insert(p);
            return p;
        }
    }
#endif
    return sycl::malloc_host(bytes, q);
}
inline void host_free_polled(void* p, sycl::queue& q) {
    if (p == nullptr) return;
#ifdef MAYA_HAVE_ZE
    {
        std::lock_guard<std::mutex> lk(detail::uncached_mu());
        if (detail::uncached_set().erase(p)) {
            zeMemFree(sycl::get_native<sycl::backend::ext_oneapi_level_zero>(q.get_context()), p);
            return;
        }
    }
#endif
    sycl::free(p, q);
}
}  // namespace maya::gpuport

// ---- host memory that holds still: the RAM tier's (a memory file's pages, held by the kernel's exporter and imported
// by the runtime at the processor's address)
#include "maya/sycl_held_memory.hpp"

// The kernel driver of the Intel GPU ("xe", "i915", or "" when unknown), from sysfs.  The driver decides what the GPU
// may read: an Arc A750 (i915) reads ordinary host memory a kernel is handed; an Arc Pro B70 (xe) page-faults on it
// (ccs0, FaultType 0, address in the CPU's mmap range) and the card times the job out.
#include <filesystem>
#include <fstream>
#include <string>
namespace maya::gpuport {
inline const std::string& intel_gpu_driver() {
    static const std::string drv = [] {
        std::error_code ec;
        for (const auto& e : std::filesystem::directory_iterator("/sys/class/drm", ec)) {
            const std::string n = e.path().filename().string();
            if (n.rfind("card", 0) != 0 || n.find('-') != std::string::npos) continue;
            std::ifstream vf(e.path() / "device" / "vendor");
            std::string vendor;
            if (!(vf >> vendor) || vendor != "0x8086") continue;
            const auto d = std::filesystem::read_symlink(e.path() / "device" / "driver", ec);
            if (!ec) return d.filename().string();
        }
        return std::string();
    }();
    return drv;
}
}  // namespace maya::gpuport

namespace maya::gpuport {
// Which Intel GPU generation a SYCL device is, from the device itself (so it also works on Windows / OpenCL, where
// intel_gpu_driver() has no sysfs to read): the architecture enum when the runtime knows it, else the marketing name
// ("Intel(R) Arc(TM) Pro B70", "... A750 ..."). Battlemage = Arc B-series / Pro B-series (B570 B580 B50 B60 B65 B70).
enum class IntelGpuGen { Unknown, Alchemist, Battlemage };
inline IntelGpuGen intel_gpu_gen(const sycl::device& d) {
    if (!d.is_gpu()) return IntelGpuGen::Unknown;
    try {
        {
            namespace exp = sycl::ext::oneapi::experimental;
            const auto a = d.get_info<exp::info::device::architecture>();
            if (a == exp::architecture::intel_gpu_bmg_g21 || a == exp::architecture::intel_gpu_bmg_g31)
                return IntelGpuGen::Battlemage;
            if (a == exp::architecture::intel_gpu_acm_g10 || a == exp::architecture::intel_gpu_acm_g11 ||
                a == exp::architecture::intel_gpu_acm_g12)
                return IntelGpuGen::Alchemist;
        }
    } catch (...) {
    }
    std::string n;
    try { n = d.get_info<sycl::info::device::name>(); } catch (...) { return IntelGpuGen::Unknown; }
    if (n.find("Intel") == std::string::npos) return IntelGpuGen::Unknown;
    // "Intel(R) Graphics [0xe223]": drivers that print the PCI id instead of a marketing name (the B70 on Linux)
    if (const size_t b = n.find("[0x"); b != std::string::npos) {
        const unsigned long id = std::strtoul(n.c_str() + b + 1, nullptr, 16);
        if (id >= 0xE200 && id <= 0xE2FF) return IntelGpuGen::Battlemage;                 // BMG-G21 / G31
        if ((id >= 0x5690 && id <= 0x56BF) || id == 0x56C0 || id == 0x56C1) return IntelGpuGen::Alchemist;   // DG2
    }
    if (n.find("Battlemage") != std::string::npos) return IntelGpuGen::Battlemage;
    if (n.find("Alchemist") != std::string::npos) return IntelGpuGen::Alchemist;
    // "Arc(TM) Pro B70", "Arc(TM) B580", "Arc(TM) A750": a letter and 2-3 digits, as a whole word
    for (size_t i = 0; i + 2 < n.size(); ++i) {
        if ((i > 0 && n[i - 1] != ' ') || (n[i] != 'A' && n[i] != 'B')) continue;
        size_t j = i + 1;
        while (j < n.size() && n[j] >= '0' && n[j] <= '9') ++j;
        if (j - i - 1 < 2 || j - i - 1 > 3 || (j < n.size() && n[j] != ' ' && n[j] != '(')) continue;
        return n[i] == 'B' ? IntelGpuGen::Battlemage : IntelGpuGen::Alchemist;
    }
    return IntelGpuGen::Unknown;
}
// The Battlemage decode controls of PR #4185 (glorysdj): unset = `bm_default` for a Battlemage device and off for every other
// device (Arc A-series included); a set value turns the control on ("1") or off ("0") whatever the device, as before. The
// controls with bm_default=false measured neutral or slower on 2x Arc Pro B65 (IQ3_S): they stay opt-in.
inline bool bm_default_on(const char* name, const sycl::device& d, bool bm_default = true) {
    const char* v = std::getenv(name);
    if (v != nullptr && v[0] != '\0') return v[0] != '0';
    return bm_default && intel_gpu_gen(d) == IntelGpuGen::Battlemage;
}
}  // namespace maya::gpuport

#include <cstdint>
namespace maya::gpuport {
// Does every page of a big device allocation keep its own bytes?  On an Arc Pro B70 (xe) a 22 GiB expert-cache arena came
// back with two of its 2 MiB pages mapped onto the same memory (a write to the page at +2 MiB showed up at +1022 MiB; the
// cache slots there then held other experts' bytes and the prompt came out NaN).  The check writes a tag per 64 KiB of
// the range, then reads them back in a second kernel: it returns the number of 64 KiB blocks that do not hold their own tag
// (0 = clean) and the first such block's offset.  The range's contents are destroyed.
inline uint64_t arena_alias_check(sycl::queue& q, void* base, size_t bytes, size_t* first_bad = nullptr) {
    constexpr size_t kBlock = 64 << 10;
    const size_t n = bytes / kBlock;
    if (n == 0) return 0;
    uint8_t* b = (uint8_t*) base;
    uint64_t* res = sycl::malloc_device<uint64_t>(2, q);
    uint64_t init[2] = {0, ~0ull};
    q.memcpy(res, init, sizeof init).wait();
    // chunked so that no single launch is huge (an xe job past a few seconds is timed out)
    const size_t chunk = (size_t) 1 << 20;
    for (size_t c0 = 0; c0 < n; c0 += chunk) {
        const size_t cn = n - c0 < chunk ? n - c0 : chunk;
        q.parallel_for(sycl::range<1>(cn), [=](sycl::id<1> i) {
            const size_t blk = c0 + i[0];
            *(volatile uint64_t*) (b + blk * kBlock) = (blk + 1) * 0x9E3779B97F4A7C15ull;
        });
        q.wait();
    }
    for (size_t c0 = 0; c0 < n; c0 += chunk) {
        const size_t cn = n - c0 < chunk ? n - c0 : chunk;
        q.parallel_for(sycl::range<1>(cn), [=](sycl::id<1> i) {
            const size_t blk = c0 + i[0];
            if (*(volatile uint64_t*) (b + blk * kBlock) != (blk + 1) * 0x9E3779B97F4A7C15ull) {
                sycl::atomic_ref<uint64_t, sycl::memory_order::relaxed, sycl::memory_scope::device> bad(res[0]);
                sycl::atomic_ref<uint64_t, sycl::memory_order::relaxed, sycl::memory_scope::device> lo(res[1]);
                bad.fetch_add(1);
                lo.fetch_min((uint64_t) blk * kBlock);
            }
        });
        q.wait();
    }
    uint64_t out[2] = {0, 0};
    q.memcpy(out, res, sizeof out).wait();
    sycl::free(res, q);
    if (first_bad) *first_bad = (size_t) out[1];
    return out[0];
}
}  // namespace maya::gpuport

namespace maya::gpuport {
inline bool arena_alias_guard_enabled() {
    static const bool on = [] { const char* v = std::getenv("MAYA_ARENA_ALIAS_CHECK"); return v == nullptr || v[0] != '0'; }();
    return on;
}
}  // namespace maya::gpuport

#include <vector>
#include <map>
#include <mutex>
namespace maya::gpuport {
// Every big device allocation (base -> size), so device_offset_end can find the allocation that holds an address.  The
// CPU expert pool's handshake and oneMKL's GEMM both care where, within its allocation, an operand lies.
inline std::map<const void*, size_t>& device_alloc_map() {
    static std::map<const void*, size_t> m;
    return m;
}
inline std::mutex& device_alloc_mutex() {
    static std::mutex m;
    return m;
}
inline void device_alloc_register(const void* p, size_t bytes) {
    if (p == nullptr || bytes == 0) return;
    std::lock_guard<std::mutex> lk(device_alloc_mutex());
    device_alloc_map()[p] = bytes;
}
// Drop a base when its allocation is freed, so a later allocation that reuses the address is not mis-attributed by
// device_offset_end.
inline void device_alloc_unregister(const void* p) {
    if (p == nullptr) return;
    std::lock_guard<std::mutex> lk(device_alloc_mutex());
    device_alloc_map().erase(p);
}
// How far into its device allocation the byte range [p, p + bytes) ends; 0 when p is not in one we know.  oneMKL's GEMM
// reads the last, partial tile of an operand from the wrong place when it lies more than 4 GiB in (Arc A770, oneMKL
// 2026.1), so the GEMM stages any operand this reports > 4 GiB for.  An operand in an allocation we did not register
// (small cudaMalloc'd buffers) is reported 0: those can never reach 4 GiB.
inline size_t device_offset_end(const void* p, size_t bytes) {
    if (p == nullptr) return 0;
    std::lock_guard<std::mutex> lk(device_alloc_mutex());
    auto& m = device_alloc_map();
    auto it = m.upper_bound(p);
    if (it == m.begin()) return 0;
    --it;
    const uint8_t* base = (const uint8_t*) it->first;
    const uint8_t* end = (const uint8_t*) p + bytes;
    if (end > base + it->second) return 0;
    return (size_t) (end - base);
}
// sycl::malloc_device for a big allocation, checked for aliased pages (arena_alias_check) and, when it has some, allocated
// again behind a growing spacer that moves it.  Small allocations and MAYA_ARENA_ALIAS_CHECK=0 go straight to
// sycl::malloc_device.  The memory comes back uninitialised, as from sycl::malloc_device.
inline void* malloc_device_guarded(size_t bytes, sycl::queue& q, const char* what = "device buffer") {
    void* p = sycl::malloc_device(bytes, q);
    if (p == nullptr || bytes < ((size_t) 32 << 20) || !arena_alias_guard_enabled()) {
        device_alloc_register(p, bytes);
        return p;
    }
    std::vector<void*> spacers;
    bool clean = false;
    for (int attempt = 0; attempt < 8 && p != nullptr; ++attempt) {
        size_t first = 0;
        const uint64_t bad = arena_alias_check(q, p, bytes, &first);
        if (bad == 0) {
            clean = true;
            if (attempt > 0)
                std::fprintf(stderr, "maya: %s (%.2f GiB) is clean after %d move(s)\n", what, (double) bytes / 1073741824.0, attempt);
            break;
        }
        std::fprintf(stderr,
                     "maya: WARNING: %llu 64-KiB blocks of the %s (%.2f GiB) do not keep their own bytes (first at +%zu MiB): the GPU's "
                     "page table maps them onto other pages; allocating it again behind a %d MiB spacer\n",
                     (unsigned long long) bad, what, (double) bytes / 1073741824.0, first >> 20, 2 * (attempt + 1));
        sycl::free(p, q);
        spacers.push_back(sycl::malloc_device((size_t) (2 * (attempt + 1)) << 20, q));
        p = sycl::malloc_device(bytes, q);
    }
    for (void* sp : spacers) if (sp != nullptr) sycl::free(sp, q);
    if (p != nullptr && !clean)
        std::fprintf(stderr, "maya: WARNING: the %s still has aliased pages after 8 tries (MAYA_ARENA_ALIAS_CHECK=0 skips the check)\n", what);
    device_alloc_register(p, bytes);
    return p;
}
}  // namespace maya::gpuport
