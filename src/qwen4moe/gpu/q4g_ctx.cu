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
#include <utility>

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
        void * registered_base = nullptr;  // unregister the original address, never its device alias
        uintptr_t end  = 0;  // one past the last byte
        q4_mem    kind = q4_mem::device;
        int       dev  = 0;
    };

    std::vector<dev_ctx>             devs;
    mutable std::mutex               mu;       // guards evs, ev_idle, graphs, graph_idle, allocs across per-device threads
    std::vector<ev_entry>            evs;
    std::vector<std::vector<int>>    ev_idle;      // per device: recorded-and-freed events, reused
    std::vector<std::vector<int>>    ev_cap_held;  // per device: events recorded during graph capture, recycled at graph_end
    std::vector<graph_entry>         graphs;
    std::vector<int>                 graph_idle;
    std::map<uintptr_t, alloc_entry> allocs;  // start address -> what alloc returned there, until release

    // the allocation that holds p; nullptr for any other address (pageable host memory)
    const alloc_entry * owner(const void * p) const {
        std::lock_guard<std::mutex> lk(mu);
        const uintptr_t             a  = reinterpret_cast<uintptr_t>(p);
        auto                        it = allocs.upper_bound(a);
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

#if defined(Q4_GPU_CUDA)
    static constexpr std::align_val_t kv_alignment{4096};

    // The context owns failed unregistrations until shutdown, including partially constructed mappings.
    void release_registered(void * alias, int dev) {
        std::lock_guard<std::mutex> lk(mu);
        auto it = allocs.find(reinterpret_cast<uintptr_t>(alias));
        if (it == allocs.end() || !it->second.registered_base || it->second.dev != dev)
            throw q4::error("q4g_ctx: invalid registered KV mapping");
        void * host = it->second.registered_base;
        Q4G_CTX(Q4G(HostUnregister)(host));
        allocs.erase(it);
        ::operator delete(host, kv_alignment);
    }
#endif

    void release_all() {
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
#if defined(Q4_GPU_CUDA)
        for (auto it = allocs.begin(); it != allocs.end();) {
            const auto entry = *it++;
            if (!entry.second.registered_base) continue;
            try {
                use(entry.second.dev);
                release_registered(reinterpret_cast<void *>(entry.first), entry.second.dev);
            } catch (const std::exception & e) {
                std::fprintf(stderr, "maya-qwen4moe: retaining registered KV allocation until process exit: %s\n",
                             e.what());
            }
        }
#endif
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
#if defined(Q4_GPU_CUDA)
            {
                int integ = 0;
                if (cudaDeviceGetAttribute(&integ, cudaDevAttrIntegrated, d.rt) == cudaSuccess) {
                    di.integrated = integ != 0;
                } else {
                    di.integrated = gi.integrated;
                }
            }
#else
            di.integrated    = gi.integrated;
#endif
            di.graphs        = true;
            di.lds_max       = gi.smem_per_block;
            di.cc            = gi.cc;
            di.smem_per_sm   = gi.smem_per_sm;
            di.smem_optin    = gi.smem_optin;
            di.l2_bytes      = gi.l2_bytes;
#if defined(Q4_GPU_HIP) && !defined(Q4_GPU_EMU)
            di.clock_khz     = pr.clockRate > 0 ? (uint32_t) pr.clockRate : 0u;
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
        // peer access between the devices that offer it (copies work without it, through the host).
        // A PCIe fabric with ACS/IOMMU enabled can accept the enable and answer every peer copy
        // with zeros (seen on a 2-socket server board: the split's residual hops then hand zeros
        // to the next stage and every answer collapses to one token).  Probe each pair with a
        // small round trip after the enable; when the read does not come back, take the pair's
        // copies off peer access - copy_peer stages them through the host without it.
        if (ids.size() > 1) {
            const char * peer_env = std::getenv("MAYA_Q4_GPU_PEER");
            const bool   force_fail =
                peer_env != nullptr && (std::strcmp(peer_env, "0") == 0 || std::strcmp(peer_env, "off") == 0);
            constexpr size_t k_probe_bytes = (size_t) 1u << 20;
            constexpr size_t k_probe_n     = k_probe_bytes / sizeof(float);
            std::vector<float> h(k_probe_n);
            for (size_t t = 0; t < k_probe_n; ++t) {
                h[t] = (float) (t % 4096) * 0.5f + 1.0f;
            }
            std::vector<float>   back(k_probe_n, 0.0f);
            std::vector<float *> probe_buf(ids.size(), nullptr);
            struct probe_guard {
                const impl *           p;
                std::vector<float *> & bufs;
                ~probe_guard() {
                    for (size_t d = 0; d < bufs.size(); ++d) {
                        if (bufs[d] != nullptr) {
                            (void) Q4G(SetDevice)(p->devs[d].rt);
                            (void) Q4G(StreamSynchronize)(p->devs[d].q[q4_queue_compute]);
                            (void) Q4G(Free)(bufs[d]);
                            bufs[d] = nullptr;
                        }
                    }
                    (void) Q4G(GetLastError)();
                }
            } pguard{ p_.get(), probe_buf };

            auto disable_peer_dir = [&](size_t a, size_t b) {
                p_->use((int) a);
                const q4g_error_t de = Q4G(DeviceDisablePeerAccess)(p_->devs[b].rt);
                if (de == Q4G(ErrorPeerAccessNotEnabled)) {
                    (void) Q4G(GetLastError)();
                } else if (de != Q4G(Success)) {
                    Q4G_CTX(de);
                }
            };

            std::set<std::pair<int, int>> staged_pairs;
            auto staged_pair = [&staged_pairs](int x, int y) {
                return staged_pairs.count({x, y}) != 0 || staged_pairs.count({y, x}) != 0;
            };
            for (size_t i = 0; i < ids.size(); ++i) {
                for (size_t j = 0; j < ids.size(); ++j) {
                    if (i == j || staged_pair((int) i, (int) j)) {
                        continue;
                    }
                    int can = 0;
                    Q4G_CTX(Q4G(DeviceCanAccessPeer)(&can, ids[i], ids[j]));
                    if (!can) {
                        continue;
                    }
                    p_->use((int) i);
                    const q4g_error_t e = Q4G(DeviceEnablePeerAccess)(ids[j], 0);
                    if (e == Q4G(ErrorPeerAccessAlreadyEnabled)) {
                        (void) Q4G(GetLastError)();
                    } else {
                        Q4G_CTX(e);
                    }
                    if (probe_buf[i] == nullptr) {
                        p_->use((int) i);
                        Q4G_CTX(Q4G(Malloc)(reinterpret_cast<void **>(&probe_buf[i]), k_probe_bytes));
                    }
                    if (probe_buf[j] == nullptr) {
                        p_->use((int) j);
                        Q4G_CTX(Q4G(Malloc)(reinterpret_cast<void **>(&probe_buf[j]), k_probe_bytes));
                    }
                    bool ok       = true;
                    bool all_zero = true;
                    try {
                        const q4g_stream_t si = p_->devs[i].q[q4_queue_compute];
                        const q4g_stream_t sj = p_->devs[j].q[q4_queue_compute];
                        p_->use((int) i);
                        Q4G_CTX(Q4G(MemcpyAsync)(probe_buf[i], h.data(), k_probe_bytes, Q4G(MemcpyHostToDevice), si));
                        p_->use((int) j);
                        Q4G_CTX(Q4G(MemsetAsync)(probe_buf[j], 0, k_probe_bytes, sj));
                        Q4G_CTX(Q4G(StreamSynchronize)(sj));
                        copy_peer((int) j, probe_buf[j], (int) i, probe_buf[i], k_probe_bytes);
                        p_->use((int) j);
                        Q4G_CTX(Q4G(MemcpyAsync)(back.data(), probe_buf[j], k_probe_bytes, Q4G(MemcpyDeviceToHost), sj));
                        Q4G_CTX(Q4G(StreamSynchronize)(sj));
                        p_->use((int) i);
                        Q4G_CTX(Q4G(StreamSynchronize)(si));
                        for (size_t t = 0; t < k_probe_n; ++t) {
                            if (back[t] != 0.0f) {
                                all_zero = false;
                            }
                            if (back[t] != h[t]) {
                                ok = false;
                            }
                        }
                    } catch (const std::exception &) {
                        (void) Q4G(GetLastError)();
                        ok       = false;
                        all_zero = false;
                    }
                    if (force_fail) {
                        ok = false;
                    }
                    if (!ok) {
                        disable_peer_dir(i, j);
                        disable_peer_dir(j, i);
                        staged_pairs.insert({(int) i, (int) j});
                        std::fprintf(stderr,
                                     "maya-qwen4moe: peer copies between GPU %d and GPU %d fail the round-trip probe "
                                     "(%s); the split's copies go through the host\n",
                                     ids[i], ids[j],
                                     force_fail ? "forced by MAYA_Q4_GPU_PEER"
                                     : all_zero ? "every read is zero - the PCIe fabric does not carry peer traffic"
                                                : "read-back mismatch or peer copy error");
                    }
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
    p_->check_dev(dev);
    p_->use(dev);
    const size_t n = bytes ? bytes : 1;
    void *       p = nullptr;
    q4g_error_t  e = Q4G(Success);
    impl::alloc_entry a;
    switch (kind) {
        case q4_mem::device:
            e = Q4G(Malloc)(&p, n);
            break;
        case q4_mem::host_pinned:
            e = q4g_malloc_host(&p, n);
            break;
        case q4_mem::host_mapped:
            e = q4g_malloc_host_mapped(&p, n);
            break;
        case q4_mem::host_registered:
#if defined(Q4_GPU_CUDA)
            // Reserve the tracking node before registration. Use the host key until the alias is known.
            a.dev = dev;
            a.kind = kind;
            a.registered_base = ::operator new(n, impl::kv_alignment);
            try {
                std::lock_guard<std::mutex> lk(p_->mu);
                p_->allocs.emplace(reinterpret_cast<uintptr_t>(a.registered_base), a);
            } catch (...) {
                ::operator delete(a.registered_base, impl::kv_alignment);
                throw;
            }
            e = Q4G(HostRegister)(a.registered_base, n, Q4G(HostRegisterMapped) | Q4G(HostRegisterPortable));
            if (e != Q4G(Success)) {
                std::lock_guard<std::mutex> lk(p_->mu);
                p_->allocs.erase(reinterpret_cast<uintptr_t>(a.registered_base));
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
                auto node = p_->allocs.extract(reinterpret_cast<uintptr_t>(a.registered_base));
                node.key() = reinterpret_cast<uintptr_t>(p);
                node.mapped().end = node.key() + n;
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
    a.end  = reinterpret_cast<uintptr_t>(p) + n;
    a.kind = kind;
    a.dev  = dev;
    {
        std::lock_guard<std::mutex> lk(p_->mu);
        p_->allocs[reinterpret_cast<uintptr_t>(p)] = a;
    }
    return p;
}

void q4g_ops_base::release(int dev, void * p, q4_mem kind) {
    if (p == nullptr) {
        return;
    }
    p_->check_dev(dev);
    p_->use(dev);
#if defined(Q4_GPU_CUDA)
    if (kind == q4_mem::host_registered) {
        p_->release_registered(p, dev);
        return;
    }
#endif
    {
        std::lock_guard<std::mutex> lk(p_->mu);
        p_->allocs.erase(reinterpret_cast<uintptr_t>(p));
    }
    if (kind == q4_mem::device) {
        Q4G_CTX(Q4G(Free)(p));
    } else {
        Q4G_CTX(q4g_free_host(p));
    }
}

void * q4g_ops_base::mapped_host_base(void * mapping) const {
    std::lock_guard<std::mutex> lk(p_->mu);
    const auto it = p_->allocs.find(reinterpret_cast<uintptr_t>(mapping));
    if (it == p_->allocs.end()) throw q4::error("KV DMA: unknown host mapping");
    return it->second.registered_base ? it->second.registered_base : mapping;
}

void q4g_ops_base::copy(const q4_launch & l, void * dst, const void * src, size_t n) {
    if (n == 0) {
        return;
    }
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
    // without peer access between the pair the runtime stages the copy through host memory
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
    const q4g_stream_t s = p_->native(l);
    Q4G_CTX(Q4G(MemsetAsync)(dst, byte, n, s));
    // pageable host memory (a runtime with heterogeneous memory management takes it): synchronous, as copy
    if (p_->owner(dst) == nullptr && !impl::capturing(s)) {
        Q4G_CTX(Q4G(StreamSynchronize)(s));
    }
}

int q4g_ops_base::event_record(const q4_launch & l) {
    const q4g_stream_t s      = p_->native(l);
    const bool         in_cap = impl::capturing(s);
    int                h      = -1;
    q4g_event_t        ev_obj = nullptr;
    {
        std::lock_guard<std::mutex> lk(p_->mu);
        std::vector<int> &          idle = p_->ev_idle[(size_t) l.dev];
        if (!idle.empty()) {
            h = idle.back();
            idle.pop_back();
            ev_obj = p_->evs[(size_t) h].e;
        }
    }
    if (h < 0) {
        Q4G_CTX(Q4G(EventCreateWithFlags)(&ev_obj, Q4G(EventDisableTiming)));
        std::lock_guard<std::mutex> lk(p_->mu);
        h = (int) p_->evs.size();
        p_->evs.push_back(impl::ev_entry{ ev_obj, l.dev, false, false });
    }
    const q4g_error_t e = Q4G(EventRecord)(ev_obj, s);
    if (e != Q4G(Success)) {
        std::lock_guard<std::mutex> lk(p_->mu);
        p_->ev_idle[(size_t) l.dev].push_back(h);
        Q4G_CTX(e);
    }
    {
        std::lock_guard<std::mutex> lk(p_->mu);
        p_->evs[(size_t) h].live     = true;
        p_->evs[(size_t) h].from_cap = in_cap;
    }
    return h;
}

void q4g_ops_base::event_wait(const q4_launch & l, int ev) {
    const q4g_stream_t s = p_->native(l);
    q4g_event_t        ev_obj = nullptr;
    {
        std::lock_guard<std::mutex> lk(p_->mu);
        ev_obj = p_->event(ev).e;
    }
    Q4G_CTX(Q4G(StreamWaitEvent)(s, ev_obj, 0));
}

bool q4g_ops_base::event_done(int ev) {
    q4g_event_t ev_obj = nullptr;
    {
        std::lock_guard<std::mutex> lk(p_->mu);
        ev_obj = p_->event(ev).e;
    }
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
    std::lock_guard<std::mutex> lk(p_->mu);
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
    Q4G_CTX(Q4G(StreamSynchronize)(p_->native(l)));
}

void q4g_ops_base::graph_begin(const q4_launch & l) {
    Q4G_CTX(Q4G(StreamBeginCapture)(p_->native(l), Q4G(StreamCaptureModeThreadLocal)));
}

int q4g_ops_base::graph_end(const q4_launch & l) {
    const q4g_stream_t s  = p_->native(l);
    q4g_graph_t        g  = nullptr;
    const q4g_error_t  ce = Q4G(StreamEndCapture)(s, &g);
    {
        std::lock_guard<std::mutex> lk(p_->mu);
        auto &                      held = p_->ev_cap_held[(size_t) l.dev];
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
    }
    Q4G_CTX(ce);
    q4g_graph_exec_t  x = nullptr;
    const q4g_error_t e = q4g_graph_instantiate(&x, g);
    (void) Q4G(GraphDestroy)(g);
    Q4G_CTX(e);
    std::lock_guard<std::mutex> lk(p_->mu);
    int                         h;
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
    q4g_graph_exec_t   x = nullptr;
    {
        std::lock_guard<std::mutex> lk(p_->mu);
        x = p_->graph(graph).x;
    }
    Q4G_CTX(Q4G(GraphLaunch)(x, s));
}

void q4g_ops_base::graph_free(int graph) {
    q4g_graph_exec_t x = nullptr;
    {
        std::lock_guard<std::mutex> lk(p_->mu);
        if (graph < 0 || graph >= (int) p_->graphs.size() || !p_->graphs[(size_t) graph].live) {
            return;
        }
        impl::graph_entry & g = p_->graphs[(size_t) graph];
        x                     = g.x;
        g                     = impl::graph_entry{};
        p_->graph_idle.push_back(graph);
    }
    (void) Q4G(GraphExecDestroy)(x);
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
        di.cc         = pr.major * 10 + pr.minor;
        out.push_back(std::move(di));
    }
    return out;
}
