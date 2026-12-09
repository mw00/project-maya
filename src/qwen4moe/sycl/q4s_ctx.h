// Project Maya - qwen4moe
//
// sycl/q4s_ctx.h - the SYCL half of q4_dev_ops that is not a kernel family (docs/qwen4moe/GPU_DESIGN.md 3.2, 3.8):
// devices (one SYCL context over the GPUs of one platform), per device a compute and a copy queue (in-order), USM
// memory, copies, events. Graphs are not offered yet (q4_dev_info::graphs is false; 6.3 plans the oneAPI graph
// extension later): graph_begin throws. G12's q4s_backend.cpp derives from q4s_ops_base and adds the kernel families;
// their launchers take the queue of a launch from queue().
//
// q4_dev.h's copy contract on SYCL: a copy or fill that touches memory outside USM (pageable host memory) waits for
// itself; copy_peer copies on the source's compute queue by peer access where Level Zero offers it (else through a
// pinned bounce buffer, synchronously) and puts a barrier on the destination's compute queue; release waits for every
// queue before freeing (sycl::free does not).
//
// Errors (synchronous and asynchronous SYCL exceptions) throw q4::error.

#pragma once

#include "q4_dev.h"

#include <sycl/sycl.hpp>

#include <cstddef>
#include <memory>
#include <vector>

// Devices given directly instead of by index (the tests run on sub-devices of the CPU device, which no platform
// lists), in q4_dev order. One context is made over them.
struct q4s_devices {
    std::vector<sycl::device> list;
};

class q4s_ops_base : public q4_dev_ops {
  public:
    // devices: indices into the GPUs of the first platform that has one (empty: all of them); without a GPU, the
    // devices of the first platform (the OpenCL CPU device of the tests). Each device is probed: it must run
    // sub-groups of Q4_SYCL_SG made of consecutive work-items (q4s_probe). Throws q4::error.
    explicit q4s_ops_base(const std::vector<int> & devices);
    explicit q4s_ops_base(const q4s_devices & devices);
    ~q4s_ops_base() override;

    q4s_ops_base(const q4s_ops_base &)             = delete;
    q4s_ops_base & operator=(const q4s_ops_base &) = delete;

    int         n_devices() const override;
    q4_dev_info info(int dev) const override;

    void * alloc(int dev, size_t bytes, q4_mem kind) override;
    void   release(int dev, void * p, q4_mem kind) override;

    void copy(const q4_launch & l, void * dst, const void * src, size_t n) override;
    void copy_peer(int dst_dev, void * dst, int src_dev, const void * src, size_t n) override;
    void fill(const q4_launch & l, void * dst, int byte, size_t n) override;

    int  event_record(const q4_launch & l) override;
    void event_wait(const q4_launch & l, int ev) override;
    bool event_done(int ev) override;
    void event_free(int ev) override;
    void sync(const q4_launch & l) override;

    void graph_begin(const q4_launch & l) override;  // throws: not offered on SYCL yet
    int  graph_end(const q4_launch & l) override;
    void graph_launch(const q4_launch & l, int graph) override;
    void graph_free(int graph) override;

    // ---- for the launchers (G12) and the tests
    sycl::queue &   queue(const q4_launch & l) const;
    sycl::context & context() const;
    int             live_events() const;
    bool            peer_access(int src_dev, int dst_dev) const;  // copy_peer from src to dst copies directly
    void            stage_peer_copies(bool on);                   // tests: every copy_peer through the bounce buffer

  private:
    struct impl;
    std::unique_ptr<impl> p_;
};
