// Project Maya - qwen4moe
//
// gpu/q4g_ctx.h - the CUDA/HIP half of q4_dev_ops that is not a kernel family (docs/qwen4moe/GPU_DESIGN.md, 3.2 and
// 3.8): devices, memory, copies, events and graphs. One object serves the chosen devices (q4_dev_ops addresses a
// device by q4_launch::dev) and keeps per device the design's context: its facts, its two queues (compute and copy)
// and its pool of events. q4g_ctx.cu implements it over q4_gpu.h's runtime names, so the same source builds as CUDA,
// as HIP and under the CPU emulation (the tests). G12's q4g_backend.cu derives from q4g_ops_base and adds the kernel
// families; their launchers get the native stream of a launch from stream() (a cudaStream_t or hipStream_t, as an
// opaque pointer, so that this header stays free of vendor types and also compiles in a SYCL translation unit).
//
// Copies keep q4_dev.h's contract: a host address that alloc did not return is pageable memory, and a copy or fill
// that touches it returns only when it is done (CUDA's own rule for copies; a stream wait on HIP and for fills);
// copy_peer makes the destination's compute queue wait for the copy through an event, and refuses to run while
// either compute queue is being captured. The CPU emulation runs every copy at once and its stream waits do nothing,
// so the tests under it cannot see a missing wait between queues (the SYCL test on the CPU device can).
//
// Errors throw q4::error naming the runtime call and its message.

#pragma once

#include "q4_dev.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

class q4g_ops_base : public q4_dev_ops {
  public:
    // devices: the runtime's device ids to use, in q4_dev order (empty: every device the runtime reports). Each device
    // is probed (the warp width the kernels were compiled for must be the device's, design 3.2), gets a compute and a
    // copy queue, and peer access to the others where the runtime offers it. Throws q4::error.
    explicit q4g_ops_base(const std::vector<int> & devices);
    ~q4g_ops_base() override;

    q4g_ops_base(const q4g_ops_base &)             = delete;
    q4g_ops_base & operator=(const q4g_ops_base &) = delete;

    int         n_devices() const override;
    q4_dev_info info(int dev) const override;

    void * alloc(int dev, size_t bytes, q4_mem kind) override;
    void   release(int dev, void * p, q4_mem kind) override;

    void * mapped_host_base(void * mapping) const override;
    void copy(const q4_launch & l, void * dst, const void * src, size_t n) override;
    void copy_peer(int dst_dev, void * dst, int src_dev, const void * src, size_t n) override;
    void fill(const q4_launch & l, void * dst, int byte, size_t n) override;

    int  event_record(const q4_launch & l) override;
    void event_wait(const q4_launch & l, int ev) override;
    bool event_done(int ev) override;
    void event_free(int ev) override;
    void sync(const q4_launch & l) override;

    void graph_begin(const q4_launch & l) override;
    int  graph_end(const q4_launch & l) override;
    void graph_launch(const q4_launch & l, int graph) override;
    void graph_free(int graph) override;

    // ---- for the launchers (G12) and the tests
    void * stream(const q4_launch & l) const;  // the native stream; also makes l.dev the current device
    void * device_ptr(void * host_mapped) const;  // the device address of host_mapped memory
    int    runtime_id(int dev) const;          // the runtime's id of q4_dev device dev
    int    live_events() const;                // events recorded and not freed (tests: no leak)
    int    live_graphs() const;

  private:
    struct impl;
    std::unique_ptr<impl> p_;
};

// The free memory info() reports for an integrated GPU. Its memory is a carve-out of RAM that the host does not see
// (the BIOS's UMA frame buffer, Windows' Variable Graphics Memory) plus host RAM the GPU maps (GTT); the runtime
// reports what the GPU may map, not what the host can spare. So the host part is bounded by usable RAM less
// max(8 GiB, 8% of RAM): free = min(rt_free, carve_free + that). carve_free UINT64_MAX (unknown: no sysfs figure,
// Windows): the bound applies only when rt_total fits in RAM; a larger total holds a carve-out, and rt_free stands.
uint64_t q4g_integrated_free(uint64_t rt_free, uint64_t rt_total, uint64_t ram_total, uint64_t ram_usable,
                             uint64_t carve_free);

// Lightweight device list probe (GetDeviceCount + GetDeviceProperties only; creates no device contexts).
std::vector<q4_dev_info> q4g_probe_devices();
