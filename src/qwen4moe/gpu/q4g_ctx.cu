// Project Maya - qwen4moe
//
// gpu/q4g_ctx.cu - the CUDA/HIP device contexts (q4g_ctx.h; docs/qwen4moe/GPU_DESIGN.md 3.2 and 3.8): per device the
// probe, a compute and a copy queue, memory, copies, events and graphs, written against q4_gpu.h's runtime names
// (Q4G), so the same source builds as CUDA, as HIP and under the CPU emulation. Event and graph handles are small
// integers into tables kept here; idle events are reused per device. Every allocation is kept in a table (address
// range, kind, device): a host address outside it is pageable memory, which the copy contract of q4_dev.h treats as
// synchronous.

#define Q4_GPU_PROBE_IMPL 1  // q4g_probe_kernel is defined in this file (q4_gpu.h)
#include "q4_gpu.h"
#include "q4_os.h"
#include "q4g_ctx.h"

#include <algorithm>
#include <cinttypes>
#include <cstdint>
#include <cstdio>
#include <exception>
#include <map>
#include <string>
#include <utility>

#if defined(__linux__) && defined(Q4_GPU_CUDA)
#    include <sys/mman.h>
#    include <sys/syscall.h>
#    include <unistd.h>
#endif

namespace {

[[noreturn]] void ctx_fail(const char * call, q4g_error_t e) {
    throw q4::error(std::string("q4g_ctx: ") + call + ": " + Q4G(GetErrorString)(e));
}

#define Q4G_CTX(call)                                  \
    do {                                               \
        const q4g_error_t q4g_ctx_e_ = (call);         \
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

#if defined(__linux__) && defined(Q4_GPU_CUDA) && defined(SYS_mbind)
// NUMA-interleaved host-pinned/mapped allocation for large pools (>= 16 MiB) on multi-socket systems so CPU AVX-512
// lanes read RAM-tier weights across all memory channels instead of saturating a single socket.
void * q4g_numa_alloc_host(size_t n, bool mapped) {
    if (n < (16ull << 20)) {
        return nullptr;
    }
    const auto nodes = q4::os::numa_nodes();
    if (nodes.size() < 2) {
        return nullptr;
    }
    uint64_t nodemask = 0u;
    int      n_bits   = 0;
    for (const q4::os::numa_node & nd : nodes) {
        if (nd.id >= 0 && nd.id < (int) (sizeof(nodemask) * 8)) {
            nodemask |= ((uint64_t) 1u << nd.id);
            ++n_bits;
        }
    }
    if (n_bits < 2) {
        return nullptr;
    }
    void * p = mmap(nullptr, n, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (p == MAP_FAILED) {
        return nullptr;
    }
    (void) madvise(p, n, MADV_NOHUGEPAGE);
    constexpr int k_mpol_interleave = 3;
    if (syscall(SYS_mbind, p, n, k_mpol_interleave, &nodemask, (size_t) (sizeof(nodemask) * 8), (size_t) 0u) != 0) {
        munmap(p, n);
        return nullptr;
    }
    volatile char * vp = static_cast<volatile char *>(p);
    for (size_t off = 0; off < n; off += 4096u) {
        vp[off] = 0;
    }
    const unsigned int flags = Q4G(HostRegisterPortable) | (mapped ? Q4G(HostRegisterMapped) : 0u);
    if (Q4G(HostRegister)(p, n, flags) != Q4G(Success)) {
        (void) Q4G(GetLastError)();
        munmap(p, n);
        return nullptr;
    }
    return p;
}
#endif

}  // namespace

struct q4g_ops_base::impl {
    struct dev_ctx {
        int          rt = 0;  // the runtime's id
        q4_dev_info  info;
        std::string  sysfs;  // Linux: the device's PCI directory in sysfs (an integrated GPU's carve-out figures)
        q4g_stream_t q[q4_n_queues] = {};
    };
    struct ev_entry {
        q4g_event_t e        = nullptr;
        int         dev      = -1;
        bool        live     = false;
        bool        from_cap = false;
    };
    struct graph_entry {
        q4g_graph_exec_t x    = nullptr;
        int              dev  = -1;
        bool             live = false;
    };
    struct alloc_entry {
        uintptr_t end       = 0;  // one past the last byte
        q4_mem    kind      = q4_mem::device;
        int       dev       = 0;
        bool      numa_mmap = false;
    };

    std::vector<dev_ctx>             devs;
    std::vector<ev_entry>            evs;
    std::vector<std::vector<int>>    ev_idle;      // per device: recorded-and-freed events, reused
    std::vector<std::vector<int>>    ev_cap_held;  // per device: events recorded during graph capture, recycled at graph_end
    std::vector<graph_entry>         graphs;
    std::vector<int>                 graph_idle;

    // decode graphs (seg_begin): the run's queue and key, the segment's index, the open record, and per place (key,
    // index) the graph made there with the record it was made from, and the record seen there last
    struct seg_state {
        bool         on  = false;
        q4g_stream_t s   = nullptr;
        int          dev = 0, key = 0, idx = 0;
    } seg;
    struct seg_place {
        q4g_graph_exec_t           x = nullptr;
        std::vector<unsigned char> sig_x;     // the record x was made from
        std::vector<unsigned char> sig_last;  // the record seen here last
    };
    std::map<std::pair<int, int>, seg_place> seg_places;
    q4g_seg_rec                              rec;
    uint64_t                                 seg_launched = 0;
    uint64_t seg_n_replay = 0, seg_n_capture = 0, seg_n_eager = 0, seg_n_work = 0;  // (MAYA_Q4_GPU_GRAPHS_STATS)

    // the recorded segment is issued: its graph replayed when the record is the one it was made from; captured into
    // it when the same record came twice in a row here; else the recorded work runs as it was queued
    void seg_cut() {
        if (rec.run.empty()) {
            return;
        }
        q4g_seg_cur()   = nullptr;  // (the work issued below is not recorded again)
        seg_place & P   = seg_places[{ seg.key, seg.idx }];
        const auto  run = [&]() {
            for (const auto & f : rec.run) {
                f();
            }
            Q4G_CTX(Q4G(GetLastError)());
        };
        try {
            use(seg.dev);
            seg_n_work += rec.run.size();
            if (P.x != nullptr && P.sig_x == rec.sig) {
                Q4G_CTX(Q4G(GraphLaunch)(P.x, seg.s));
                ++seg_launched;
                ++seg_n_replay;
            } else if (P.sig_last == rec.sig) {
                Q4G_CTX(Q4G(StreamBeginCapture)(seg.s, Q4G(StreamCaptureModeThreadLocal)));
                for (const auto & f : rec.run) {
                    f();
                }
                q4g_graph_t       g = nullptr;
                const q4g_error_t e = Q4G(StreamEndCapture)(seg.s, &g);
                Q4G_CTX(e);
                if (P.x == nullptr || !q4g_graph_update(P.x, g)) {
                    if (P.x != nullptr) {
                        (void) Q4G(GraphExecDestroy)(P.x);
                        P.x = nullptr;
                    }
                    const q4g_error_t ei = q4g_graph_instantiate(&P.x, g);
                    if (ei != Q4G(Success)) {
                        (void) Q4G(GraphDestroy)(g);
                        P.x = nullptr;
                        Q4G_CTX(ei);
                    }
                }
                (void) Q4G(GraphDestroy)(g);
                P.sig_x = rec.sig;
                Q4G_CTX(Q4G(GraphLaunch)(P.x, seg.s));
                ++seg_launched;
                ++seg_n_capture;
            } else {
                run();
                ++seg_n_eager;
            }
        } catch (...) {
            rec.run.clear();
            rec.sig.clear();
            throw;
        }
        P.sig_last.swap(rec.sig);
        rec.run.clear();
        rec.sig.clear();
        ++seg.idx;
        if (seg.on) {
            q4g_seg_cur() = &rec;
        }
    }
    // around a call that cannot be recorded: the recorded segment is issued first (the call then sees its work queued)
    struct seg_guard {
        seg_guard(impl & p, bool joins) {
            if (p.seg.on && !joins) {
                p.seg_cut();
            }
        }
    };

    std::map<uintptr_t, alloc_entry> allocs;  // start address -> what alloc returned there, until release

    // copies between devices without peer access (copy_peer): the runtime stages them through the host and the
    // calling thread waits for both halves; these go as two async copies through pinned slots instead, the
    // destination's queue waiting on an event of the source's, so the host goes on queueing work
    static constexpr size_t k_bounce_bytes = 8u << 20;  // a slot (bigger copies: the runtime's own)
    static constexpr int    k_bounce_slots = 8;         // per (source, destination) pair
    struct bounce_slot {
        void *      p      = nullptr;
        q4g_event_t d2h    = nullptr;  // on the source device: the first half done
        q4g_event_t done   = nullptr;  // on the destination device: the slot free again
        bool        in_use = false;
    };
    std::vector<std::vector<char>>                  peer;  // [src][dst]: peer access enabled
    std::map<std::pair<int, int>, std::vector<bounce_slot>> bounce;
    std::map<std::pair<int, int>, int>              bounce_next;

    // the allocation that holds p; nullptr for any other address (pageable host memory)
    const alloc_entry * owner(const void * p) const {
        const uintptr_t a  = reinterpret_cast<uintptr_t>(p);
        auto            it = allocs.upper_bound(a);
        if (it == allocs.begin()) {
            return nullptr;
        }
        --it;
        return a < it->second.end ? &it->second : nullptr;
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

    q4g_stream_t native(const q4_launch & l) const {
        check_dev(l.dev);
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

    void release_all() {
        if (const char * st = std::getenv("MAYA_Q4_GPU_GRAPHS_STATS"); st != nullptr && *st == '1') {
            std::fprintf(stderr,
                         "q4g_ctx: decode graphs: %" PRIu64 " segments replayed, %" PRIu64 " captured, %" PRIu64
                         " run eagerly; %" PRIu64 " launches and copies recorded, %zu places\n",
                         seg_n_replay, seg_n_capture, seg_n_eager, seg_n_work, seg_places.size());
        }
        seg.on        = false;
        q4g_seg_cur() = nullptr;
        rec.run.clear();
        for (auto & kv : seg_places) {
            if (kv.second.x != nullptr) {
                (void) Q4G(GraphExecDestroy)(kv.second.x);
            }
        }
        seg_places.clear();
        for (auto & kv : bounce) {
            for (bounce_slot & b : kv.second) {
                if (b.d2h != nullptr) {
                    (void) Q4G(EventDestroy)(b.d2h);
                }
                if (b.done != nullptr) {
                    (void) Q4G(EventSynchronize)(b.done);
                    (void) Q4G(EventDestroy)(b.done);
                }
                if (b.p != nullptr) {
                    (void) q4g_free_host(b.p);
                }
            }
        }
        bounce.clear();
        for (dev_ctx & d : devs) {
            (void) Q4G(SetDevice)(d.rt);
            for (q4g_stream_t & s : d.q) {
                if (s != nullptr) {
                    (void) Q4G(StreamSynchronize)(s);
                }
            }
        }
        for (graph_entry & g : graphs) {
            if (g.x != nullptr) {
                (void) Q4G(GraphExecDestroy)(g.x);
            }
        }
        for (ev_entry & e : evs) {
            if (e.e != nullptr) {
                (void) Q4G(EventDestroy)(e.e);
            }
        }
        for (dev_ctx & d : devs) {
            (void) Q4G(SetDevice)(d.rt);
            for (q4g_stream_t & s : d.q) {
                if (s != nullptr) {
                    (void) Q4G(StreamDestroy)(s);
                    s = nullptr;
                }
            }
        }
        graphs.clear();
        evs.clear();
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
        p_->devs.resize(ids.size());
        p_->ev_idle.resize(ids.size());
        p_->ev_cap_held.resize(ids.size());
        for (size_t i = 0; i < ids.size(); ++i) {
            impl::dev_ctx & d = p_->devs[i];
            d.rt              = ids[i];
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

            // the probe: the warp the kernels were compiled for must be the device's
            int * dout = nullptr;
            Q4G_CTX(Q4G(Malloc)(reinterpret_cast<void **>(&dout), 2 * sizeof(int)));
            int  hout[2] = { 0, 0 };
            auto probe   = [&] {
                Q4G_CTX(Q4G(MemsetAsync)(dout, 0, 2 * sizeof(int), d.q[q4_queue_compute]));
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
        }
        // peer access between the devices that offer it (copies work without it, through the host)
        p_->peer.assign(ids.size(), std::vector<char>(ids.size(), 0));
        const char * np = std::getenv("MAYA_Q4_GPU_NO_PEER");  // (tests: the bounce slots as without peer access)
        const bool   no_peer = np != nullptr && std::string(np) == "1";
        for (size_t i = 0; i < ids.size(); ++i) {
            for (size_t j = 0; j < ids.size(); ++j) {
                if (i == j) {
                    continue;
                }
                int can = 0;
                Q4G_CTX(Q4G(DeviceCanAccessPeer)(&can, ids[i], ids[j]));
                if (!can || no_peer) {
                    continue;
                }
                p_->peer[i][j] = 1;
                p_->use((int) i);
                const q4g_error_t e = Q4G(DeviceEnablePeerAccess)(ids[j], 0);
                if (e == Q4G(ErrorPeerAccessAlreadyEnabled)) {
                    (void) Q4G(GetLastError)();
                } else {
                    Q4G_CTX(e);
                }
            }
        }
    } catch (...) {
        p_->release_all();
        throw;
    }
}

q4g_ops_base::~q4g_ops_base() {
    p_->release_all();
}

int q4g_ops_base::n_devices() const {
    return (int) p_->devs.size();
}

q4_dev_info q4g_ops_base::info(int dev) const {
    impl::seg_guard sg(*p_, false);
    p_->check_dev(dev);
    q4_dev_info di = p_->devs[(size_t) dev].info;
    p_->use(dev);
    size_t fr = 0, tot = 0;
    Q4G_CTX(Q4G(MemGetInfo)(&fr, &tot));
    di.mem_free = fr;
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
        di.mem_free = q4g_integrated_free(fr, tot, mi.ram_total, q4::os::usable_ram(mi), carve_free);
    }
#endif
    return di;
}

uint64_t q4g_integrated_free(uint64_t rt_free, uint64_t rt_total, uint64_t ram_total, uint64_t ram_usable,
                             uint64_t carve_free) {
    const uint64_t keep = std::max<uint64_t>(8ull << 30, ram_total / 100 * 8);
    const uint64_t host = ram_usable > keep ? ram_usable - keep : 0;
    if (carve_free == UINT64_MAX) {
        return rt_total > ram_total ? rt_free : std::min(rt_free, host);
    }
    return std::min(rt_free, carve_free > UINT64_MAX - host ? UINT64_MAX : carve_free + host);
}

void * q4g_ops_base::alloc(int dev, size_t bytes, q4_mem kind) {
    impl::seg_guard sg(*p_, false);
    p_->check_dev(dev);
    p_->use(dev);
    const size_t n         = bytes ? bytes : 1;
    void *       p         = nullptr;
    q4g_error_t  e         = Q4G(Success);
    bool         numa_mmap = false;
    switch (kind) {
        case q4_mem::device:
            e = Q4G(Malloc)(&p, n);
            break;
        case q4_mem::host_pinned:
#if defined(__linux__) && defined(Q4_GPU_CUDA) && defined(SYS_mbind)
            p = q4g_numa_alloc_host(n, false);
            if (p != nullptr) {
                numa_mmap = true;
                break;
            }
#endif
            e = q4g_malloc_host(&p, n);
            break;
        case q4_mem::host_mapped:
#if defined(__linux__) && defined(Q4_GPU_CUDA) && defined(SYS_mbind)
            p = q4g_numa_alloc_host(n, true);
            if (p != nullptr) {
                numa_mmap = true;
                break;
            }
#endif
            e = q4g_malloc_host_mapped(&p, n);
            break;
    }
    if (e != Q4G(Success) || p == nullptr) {
        (void) Q4G(GetLastError)();
        uint64_t held = 0, n_held = 0;  // what this context holds of that kind there, and what is free
        for (const auto & kv : p_->allocs) {
            if (kv.second.dev == dev && kv.second.kind == kind) {
                held += (uint64_t) (kv.second.end - kv.first);
                ++n_held;
            }
        }
        size_t fr = 0, tot = 0;
        (void) Q4G(MemGetInfo)(&fr, &tot);
        (void) Q4G(GetLastError)();
        throw q4::error("q4g_ctx: out of memory: " + std::to_string(bytes) + " bytes of " +
                        (kind == q4_mem::device ? "device" : kind == q4_mem::host_pinned ? "pinned" : "mapped") +
                        " memory on device " + std::to_string(dev) + " (" + p_->devs[(size_t) dev].info.name +
                        "): " + Q4G(GetErrorString)(e) + " (this backend holds " + std::to_string(held >> 20) +
                        " MiB of it in " + std::to_string(n_held) + " allocations; the device has " +
                        std::to_string((uint64_t) fr >> 20) + " of " + std::to_string((uint64_t) tot >> 20) +
                        " MiB free)");
    }
    impl::alloc_entry a;
    a.end       = reinterpret_cast<uintptr_t>(p) + n;
    a.kind      = kind;
    a.dev       = dev;
    a.numa_mmap = numa_mmap;
    p_->allocs[reinterpret_cast<uintptr_t>(p)] = a;
    return p;
}

void q4g_ops_base::release(int dev, void * p, q4_mem kind) {
    if (p == nullptr) {
        return;
    }
    impl::seg_guard sg(*p_, false);
    p_->check_dev(dev);
    p_->use(dev);
    bool   numa_mmap = false;
    size_t mmap_len  = 0;
    auto   it        = p_->allocs.find(reinterpret_cast<uintptr_t>(p));
    if (it != p_->allocs.end()) {
        numa_mmap = it->second.numa_mmap;
        mmap_len  = (size_t) (it->second.end - it->first);
        p_->allocs.erase(it);
    }
    if (kind == q4_mem::device) {
        Q4G_CTX(Q4G(Free)(p));
    } else if (numa_mmap) {
#if defined(__linux__) && defined(Q4_GPU_CUDA) && defined(SYS_mbind)
        const q4g_error_t e = Q4G(HostUnregister)(p);
        munmap(p, mmap_len);
        Q4G_CTX(e);
#else
        (void) mmap_len;
#endif
    } else {
        Q4G_CTX(q4g_free_host(p));
    }
}

void q4g_ops_base::copy(const q4_launch & l, void * dst, const void * src, size_t n) {
    if (n == 0) {
        return;
    }
    if (p_->seg.on && p_->native(l) == p_->seg.s && p_->owner(dst) != nullptr && p_->owner(src) != nullptr) {
        q4g_seg_rec &      r = p_->rec;  // (recorded with the segment's launches, issued in their order)
        const q4g_stream_t s = p_->seg.s;
        r.put('C');
        r.put(dst);
        r.put(src);
        r.put(n);
        r.run.emplace_back([=]() { Q4G_CTX(Q4G(MemcpyAsync)(dst, src, n, Q4G(MemcpyDefault), s)); });
        return;
    }
    impl::seg_guard sg(*p_, false);
    const q4g_stream_t s = p_->native(l);
    Q4G_CTX(Q4G(MemcpyAsync)(dst, src, n, Q4G(MemcpyDefault), s));
#if !defined(Q4_GPU_CUDA)
    // pageable host memory on either side (q4_dev.h: synchronous). CUDA returns only once a pageable source is staged
    // or a pageable destination is written; HIP documents such a copy as synchronous, which the stream wait makes
    // certain whatever the release does (not yet seen on hardware). The emulation takes this path too.
    if ((p_->owner(dst) == nullptr || p_->owner(src) == nullptr) && !impl::capturing(s)) {
        Q4G_CTX(Q4G(StreamSynchronize)(s));
    }
#endif
}

void q4g_ops_base::copy_peer(int dst_dev, void * dst, int src_dev, const void * src, size_t n) {
    impl::seg_guard sg(*p_, false);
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
    // without peer access between the pair: two async copies through a pinned slot (the host does not wait)
    if (dst_dev != src_dev && n <= impl::k_bounce_bytes && !p_->peer[(size_t) src_dev][(size_t) dst_dev]) {
        std::vector<impl::bounce_slot> & ring = p_->bounce[{ src_dev, dst_dev }];
        if (ring.empty()) {
            ring.resize(impl::k_bounce_slots);
        }
        int &               at = p_->bounce_next[{ src_dev, dst_dev }];
        impl::bounce_slot & b  = ring[(size_t) at];
        at                     = (at + 1) % impl::k_bounce_slots;
        if (b.p == nullptr) {
            p_->use(src_dev);
            Q4G_CTX(q4g_malloc_host(&b.p, impl::k_bounce_bytes));
            Q4G_CTX(Q4G(EventCreateWithFlags)(&b.d2h, Q4G(EventDisableTiming)));
            p_->use(dst_dev);
            Q4G_CTX(Q4G(EventCreateWithFlags)(&b.done, Q4G(EventDisableTiming)));
        } else if (b.in_use) {
            Q4G_CTX(Q4G(EventSynchronize)(b.done));  // (its last copy out is done: the slot may be written)
        }
        p_->use(src_dev);
        Q4G_CTX(Q4G(MemcpyAsync)(b.p, src, n, Q4G(MemcpyDeviceToHost), ss));
        Q4G_CTX(Q4G(EventRecord)(b.d2h, ss));
        p_->use(dst_dev);
        Q4G_CTX(Q4G(StreamWaitEvent)(sd, b.d2h, 0));
        Q4G_CTX(Q4G(MemcpyAsync)(dst, b.p, n, Q4G(MemcpyHostToDevice), sd));
        Q4G_CTX(Q4G(EventRecord)(b.done, sd));
        b.in_use = true;
        return;
    }
    // else the runtime's peer copy (by peer access, or staged through host memory for a large copy)
    Q4G_CTX(Q4G(MemcpyPeerAsync)(dst, p_->devs[(size_t) dst_dev].rt, src, p_->devs[(size_t) src_dev].rt, n, ss));
    if (dst_dev != src_dev) {
        // the destination's compute queue waits for the copy (the wait holds the event's state at this call, so the
        // event goes straight back to the pool)
        const int ev = event_record(ls);
        try {
            event_wait(ld, ev);
        } catch (...) {
            event_free(ev);
            throw;
        }
        event_free(ev);
    }
}

void q4g_ops_base::fill(const q4_launch & l, void * dst, int byte, size_t n) {
    if (n == 0) {
        return;
    }
    if (p_->seg.on && p_->native(l) == p_->seg.s && p_->owner(dst) != nullptr) {
        q4g_memset_async(dst, byte, n, p_->seg.s);  // (recorded)
        return;
    }
    impl::seg_guard sg(*p_, false);
    const q4g_stream_t s = p_->native(l);
    Q4G_CTX(Q4G(MemsetAsync)(dst, byte, n, s));
    // pageable host memory (a runtime with heterogeneous memory management takes it): synchronous, as copy
    if (p_->owner(dst) == nullptr && !impl::capturing(s)) {
        Q4G_CTX(Q4G(StreamSynchronize)(s));
    }
}

int q4g_ops_base::event_record(const q4_launch & l) {
    impl::seg_guard    sg(*p_, false);
    const q4g_stream_t s      = p_->native(l);
    const bool         in_cap = impl::capturing(s);
    std::vector<int> & idle   = p_->ev_idle[(size_t) l.dev];
    int                h;
    if (!idle.empty()) {
        h = idle.back();
        idle.pop_back();
    } else {
        q4g_event_t e = nullptr;
        Q4G_CTX(Q4G(EventCreateWithFlags)(&e, Q4G(EventDisableTiming)));
        h = (int) p_->evs.size();
        p_->evs.push_back(impl::ev_entry{ e, l.dev, false, false });
    }
    const q4g_error_t e = Q4G(EventRecord)(p_->evs[(size_t) h].e, s);
    if (e != Q4G(Success)) {
        idle.push_back(h);
        Q4G_CTX(e);
    }
    p_->evs[(size_t) h].live     = true;
    p_->evs[(size_t) h].from_cap = in_cap;
    return h;
}

void q4g_ops_base::event_wait(const q4_launch & l, int ev) {
    impl::seg_guard    sg(*p_, false);
    const q4g_stream_t s = p_->native(l);
    Q4G_CTX(Q4G(StreamWaitEvent)(s, p_->event(ev).e, 0));
}

bool q4g_ops_base::event_done(int ev) {
    impl::seg_guard   sg(*p_, false);
    const q4g_error_t e = Q4G(EventQuery)(p_->event(ev).e);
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
    if (ev < 0 || ev >= (int) p_->evs.size() || !p_->evs[(size_t) ev].live) {
        return;
    }
    impl::ev_entry & e = p_->evs[(size_t) ev];
    e.live             = false;
    if (e.from_cap) {
        p_->ev_cap_held[(size_t) e.dev].push_back(ev);
    } else {
        p_->ev_idle[(size_t) e.dev].push_back(ev);
    }
}

void q4g_ops_base::sync(const q4_launch & l) {
    impl::seg_guard sg(*p_, false);
    Q4G_CTX(Q4G(StreamSynchronize)(p_->native(l)));
}

void q4g_ops_base::seg_begin(const q4_launch & l, int key) {
    if (p_->seg.on) {
        throw q4::error("q4g_ctx: seg_begin inside a run of segments");
    }
    p_->seg     = impl::seg_state{};
    p_->seg.on  = true;
    p_->seg.s   = p_->native(l);
    p_->seg.dev = l.dev;
    p_->seg.key = key;
    p_->rec.s   = p_->seg.s;
    p_->rec.run.clear();
    p_->rec.sig.clear();
    q4g_seg_cur() = &p_->rec;
}

void q4g_ops_base::seg_end(const q4_launch & l) {
    (void) l;
    if (!p_->seg.on) {
        return;
    }
    p_->seg.on    = false;
    q4g_seg_cur() = nullptr;
    p_->seg_cut();
}

void q4g_ops_base::seg_abort(const q4_launch & l) {
    (void) l;
    p_->seg.on    = false;
    q4g_seg_cur() = nullptr;
    p_->rec.run.clear();
    p_->rec.sig.clear();
}

uint64_t q4g_ops_base::seg_graphs() const {
    return p_->seg_launched;
}

void q4g_ops_base::graph_begin(const q4_launch & l) {
    if (p_->seg.on) {
        throw q4::error("q4g_ctx: graph_begin inside a run of segments (seg_begin)");
    }
    Q4G_CTX(Q4G(StreamBeginCapture)(p_->native(l), Q4G(StreamCaptureModeRelaxed)));
}

int q4g_ops_base::graph_end(const q4_launch & l) {
    const q4g_stream_t s = p_->native(l);
    q4g_graph_t        g = nullptr;
    const q4g_error_t  ce = Q4G(StreamEndCapture)(s, &g);
    auto & held = p_->ev_cap_held[(size_t) l.dev];
    for (int h : held) {
        impl::ev_entry & ev = p_->evs[(size_t) h];
        if (ev.e != nullptr) {
            (void) Q4G(EventDestroy)(ev.e);
            ev.e = nullptr;
        }
        ev.from_cap = false;
        if (Q4G(EventCreateWithFlags)(&ev.e, Q4G(EventDisableTiming)) == Q4G(Success)) {
            p_->ev_idle[(size_t) l.dev].push_back(h);
        }
    }
    held.clear();
    Q4G_CTX(ce);
    q4g_graph_exec_t  x = nullptr;
    const q4g_error_t e = q4g_graph_instantiate(&x, g);
    (void) Q4G(GraphDestroy)(g);
    Q4G_CTX(e);
    int h;
    if (!p_->graph_idle.empty()) {
        h = p_->graph_idle.back();
        p_->graph_idle.pop_back();
    } else {
        h = (int) p_->graphs.size();
        p_->graphs.emplace_back();
    }
    p_->graphs[(size_t) h] = impl::graph_entry{ x, l.dev, true };
    return h;
}

void q4g_ops_base::graph_launch(const q4_launch & l, int graph) {
    const q4g_stream_t s = p_->native(l);
    Q4G_CTX(Q4G(GraphLaunch)(p_->graph(graph).x, s));
}

void q4g_ops_base::graph_free(int graph) {
    if (graph < 0 || graph >= (int) p_->graphs.size() || !p_->graphs[(size_t) graph].live) {
        return;
    }
    impl::graph_entry & g = p_->graphs[(size_t) graph];
    (void) Q4G(GraphExecDestroy)(g.x);
    g = impl::graph_entry{};
    p_->graph_idle.push_back(graph);
}

void * q4g_ops_base::stream(const q4_launch & l) const {
    return static_cast<void *>(p_->native(l));
}

void * q4g_ops_base::device_ptr(void * host_mapped) const {
    void * d = nullptr;
    Q4G_CTX(q4g_host_device_ptr(&d, host_mapped));
    return d;
}

int q4g_ops_base::runtime_id(int dev) const {
    p_->check_dev(dev);
    return p_->devs[(size_t) dev].rt;
}

int q4g_ops_base::live_events() const {
    int n = 0;
    for (const impl::ev_entry & e : p_->evs) {
        n += e.live ? 1 : 0;
    }
    return n;
}

int q4g_ops_base::live_graphs() const {
    int n = 0;
    for (const impl::graph_entry & g : p_->graphs) {
        n += g.live ? 1 : 0;
    }
    return n;
}
