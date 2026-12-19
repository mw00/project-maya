// Project Maya - qwen4moe
//
// metal/q4m_ctx.h - the Metal half of q4_dev_ops that is not a kernel family (docs/qwen4moe/GPU_DESIGN.md 3.2, 3.8,
// 5.7): the device (one Apple GPU of family Apple7 or newer, macOS 27), its two queues, memory, copies, events, the
// kernel library and the launch of one kernel. The twin of gpu/q4g_ctx.h and sycl/q4s_ctx.h; q4m_backend.mm derives
// from q4m_ops_base and adds the kernel families. Host code: no Objective-C type appears here, so plain C++ (the
// tests, q4_dev_backend.cpp) can include it.
//
// Addresses. Kernels reach memory through the GPU addresses of buffers (MTLBuffer gpuAddress), held in the q4a_*
// argument structs as plain pointers; on Apple silicon a buffer's CPU address (contents) is another number. So:
//   - alloc(device) returns the buffer's GPU address: what the structs hold and what host code offsets; the host
//     never reads it directly (as on a discrete GPU);
//   - alloc(host_pinned) returns the CPU address: host code writes step records and staging there and copies them;
//   - alloc(host_mapped) is not offered (q4::error): the RAM tier needs one address for host and device, and on
//     unified memory the device's memory is the host's already;
//   - map_host wraps the pages of a read-only file mapping (the GGUF's weights) in a buffer of their own
//     (newBufferWithBytesNoCopy), resident like the others, and returns the GPU address of the first byte asked for:
//     the weights are read where the file is mapped, with no second copy. MAYA_Q4M_NOCOPY=0 turns it off (the
//     weights are then copied into device memory).
// The context keeps every allocation by both addresses and translates them in copy and fill.
//
// Order. Every buffer is resident through one MTLResidencySet and untracked (no hazard tracking): the context orders
// the work itself. Each queue encodes into one concurrent compute encoder, and each command buffer starts by waiting on
// its queue's shared event for the one before it, so a queue runs its calls in order. Within a command buffer a launch
// that names the memory it touches (q4m_access: byte ranges read and written) runs after a memory barrier only when it
// reads what a launch since the last barrier writes, or writes what one of them reads or writes; a launch that names
// nothing (the default) has a barrier before and after it. Copies and fills are kernels too (q4m_ctx.metal) and name
// their ranges. MAYA_Q4M_BARRIERS=0 puts a barrier between every two launches and runs the backend's fused launches as
// their separate ones (for finding a launcher whose ranges miss a byte, and for measuring the change). An event is a
// value of the queue's shared event; a command buffer is committed at event_record and sync, and in pieces between them
// (MAYA_Q4M_COMMIT), each ending where a launch needs a barrier, which the fence after it stands in for. A command
// buffer that waits for the other queue is committed once the host has seen the values it waits for (macOS's GPU
// watchdog fails a long wait for the other queue on the GPU).
//
// Copies (q4_dev.h's contract): device, pinned memory in any direction: a kernel on the queue. From pageable host
// memory: through a staging ring of pinned memory (asynchronous; the caller may reuse the source at once). To
// pageable host memory: the queue is drained, then the bytes are copied by the host (synchronous).
//
// Errors (a failed command buffer, a missing kernel, a launch outside the limits) throw q4::error. A failed command
// buffer (a fault, or the GPU watchdog's timeout) is reported by the next call that checks, event_done included, and
// the work queued after it still runs, so no wait for it lasts for ever.

#pragma once

#include "q4_dev.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

// One kernel launch: work-groups of nt threads (1-D) in a grid of up to three dimensions, lds bytes of group-local
// memory, and the argument struct's bytes (set at buffer index 0).
struct q4m_grid {
    unsigned x = 1, y = 1, z = 1;
};

// The memory one launch reads and writes, as byte ranges of GPU addresses (what the argument structs hold), for the
// barriers of "Order" above. Each range must hold every byte the kernel may touch through that pointer: a range too
// short lets two launches race. A launcher that cannot bound a pointer (rows chosen on the device by an index it
// reads) sets unnamed, and the launch is ordered as one that names nothing.
struct q4m_access {
    struct span {
        uint64_t lo = 0, hi = 0;  // [lo, hi)
        bool     write = false;
    };
    static constexpr int cap = 12;
    span s[cap];
    int  n = 0;
    bool unnamed = false;  // touches memory it does not name: a barrier before and after the launch
    // reads the rows of a weight it does not name, through an expert table: after a barrier when a launch since the
    // last one writes. Weights are written by copies and fills only (the upload, the tiers' expert copies), and the
    // context's copies and fills set writes_weights: they wait for every launch with reads_weights since the barrier.
    bool reads_weights  = false;
    bool writes_weights = false;

    q4m_access & rd(const void * p, uint64_t bytes) { return add(p, bytes, false); }
    q4m_access & wr(const void * p, uint64_t bytes) { return add(p, bytes, true); }

  private:
    q4m_access & add(const void * p, uint64_t bytes, bool w) {
        if (p == nullptr || bytes == 0) {
            return *this;
        }
        if (n == cap) {
            unnamed = true;
            return *this;
        }
        const uint64_t a = (uint64_t) (uintptr_t) p;
        s[n++]           = span{ a, a + bytes, w };
        return *this;
    }
};

class q4m_ops_base : public q4_dev_ops {
  public:
    // devices: empty or {0} (a Mac has one GPU). Throws q4::error without a Metal device of family Apple7, before
    // macOS 27, or when the kernel library does not compile.
    explicit q4m_ops_base(const std::vector<int> & devices);
    ~q4m_ops_base() override;

    q4m_ops_base(const q4m_ops_base &)             = delete;
    q4m_ops_base & operator=(const q4m_ops_base &) = delete;

    int         n_devices() const override;
    q4_dev_info info(int dev) const override;

    void * alloc(int dev, size_t bytes, q4_mem kind) override;
    void   release(int dev, void * p, q4_mem kind) override;
    void * map_host(int dev, const void * p, size_t n) override;  // nullptr with MAYA_Q4M_NOCOPY=0

    void copy(const q4_launch & l, void * dst, const void * src, size_t n) override;
    void copy_peer(int dst_dev, void * dst, int src_dev, const void * src, size_t n) override;  // throws: one GPU
    void fill(const q4_launch & l, void * dst, int byte, size_t n) override;

    int  event_record(const q4_launch & l) override;
    void event_wait(const q4_launch & l, int ev) override;
    bool event_done(int ev) override;
    void event_free(int ev) override;
    void sync(const q4_launch & l) override;

    void graph_begin(const q4_launch & l) override;  // throws: not offered on Metal (info().graphs is false)
    int  graph_end(const q4_launch & l) override;
    void graph_launch(const q4_launch & l, int graph) override;
    void graph_free(int graph) override;

    // ---- for the launchers (q4m_backend.mm) and the tests
    // Queue kernel `name` of the library on l. Throws q4::error when the library has no such kernel, when its
    // pipeline does not run nt threads per work-group at SIMD width 32, or when lds passes the device's limit. acc:
    // the memory the launch touches (q4m_access), or nullptr for a launch ordered after and before every other.
    void launch(const q4_launch & l, const char * name, q4m_grid grid, int nt, size_t lds, const void * args,
                size_t args_bytes, const q4m_access * acc = nullptr);
    template <class A> void launch(const q4_launch & l, const char * name, q4m_grid grid, int nt, size_t lds,
                                   const A & args, const q4m_access * acc = nullptr) {
        launch(l, name, grid, nt, lds, &args, sizeof(A), acc);
    }
    // Whether the library has kernel `name` (the launchers' type switches ask before they launch).
    bool has_kernel(const char * name) const;
    // The CPU address of device or pinned memory at GPU or CPU address p (the tests read results in place after a
    // sync; nullptr when p is in no allocation).
    void * host_view(const void * p) const;
    // Kernels launched since the context was made (tests, benchmarks), and the memory barriers queued between them.
    uint64_t launches() const;
    uint64_t barriers() const;
    // MAYA_Q4M_BARRIERS=0: a barrier after every launch, and the backend's fused launches as their separate ones
    bool barrier_each() const;
    int      live_events() const;

  private:
    struct impl;
    std::unique_ptr<impl> p_;
};

// The Metal device the backend would run on, without making a context (no kernel library is compiled): one entry for
// an Apple GPU of family Apple7 or newer under macOS 27 or newer, else none.
std::vector<q4_dev_info> q4m_probe_devices();

// The library's source: the flattened metal/q4m_kernels.metal, embedded at build time (q4m_kernels_src.cpp, made by
// tools/qwen4/metal_flatten.py). MAYA_Q4_METAL_SRC=<file> reads another flattened source instead (development).
extern const char * const q4m_kernels_src;
