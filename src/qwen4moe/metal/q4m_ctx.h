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
//     unified memory the device's memory is the host's already.
// The context keeps every allocation by both addresses and translates them in copy and fill.
//
// Order. Every buffer is resident through one MTLResidencySet and untracked (no hazard tracking): the context orders
// the work itself. Each queue encodes into one compute encoder with a memory barrier after every dispatch (copies and
// fills are kernels too, q4m_ctx.metal), and each command buffer starts by waiting on its queue's shared event for
// the one before it, so a queue runs its calls in order. An event is a value of the queue's shared event; a command
// buffer is committed at event_record and sync. A command buffer that waits for the other queue is committed once the
// host has seen the values it waits for (macOS's GPU watchdog fails a long wait for the other queue on the GPU).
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
    // pipeline does not run nt threads per work-group at SIMD width 32, or when lds passes the device's limit.
    void launch(const q4_launch & l, const char * name, q4m_grid grid, int nt, size_t lds, const void * args,
                size_t args_bytes);
    template <class A> void launch(const q4_launch & l, const char * name, q4m_grid grid, int nt, size_t lds,
                                   const A & args) {
        launch(l, name, grid, nt, lds, &args, sizeof(A));
    }
    // Whether the library has kernel `name` (the launchers' type switches ask before they launch).
    bool has_kernel(const char * name) const;
    // The CPU address of device or pinned memory at GPU or CPU address p (the tests read results in place after a
    // sync; nullptr when p is in no allocation).
    void * host_view(const void * p) const;
    // Kernels launched since the context was made (tests, benchmarks).
    uint64_t launches() const;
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
