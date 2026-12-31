// Project Maya - Maya-Core
//
// sycl/q4s_ctx.h - the SYCL half of q4_dev_ops that is not a kernel family (docs/maya-core/GPU_DESIGN.md 3.2, 3.8):
// devices (one SYCL context over the GPUs of one platform), per device a compute and a copy queue (in-order), USM
// memory, copies, events. Graph support depends on the device and compiler. G12's q4s_backend.cpp derives from q4s_ops_base and adds the kernel families;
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
// lists), in q4_dev order. One context is made over them unless isolate_contexts is true (or shared context fails).
struct q4s_devices {
    std::vector<sycl::device> list;
    bool                      isolate_contexts = false;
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
    q4_release_outcome release_checked(int dev, void * p, q4_mem kind,
                                       std::string * err_out = nullptr) noexcept override;
    bool   adopt_deferred_release(int dev, void * p, q4_mem kind,
                                  maya_reclaim_cb_v1 on_reclaimed, void * user) noexcept override;
    void * device_ptr(void * host_mapped) const override;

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

    uint32_t load_kernel_blob(int dev, const void *image, size_t bytes) override;
    uint32_t get_kernel_fn(uint32_t module, const char *name, size_t arg_bytes) override;
    void launch_custom(const q4_launch &, uint32_t fn, uint32_t grid, uint32_t block,
                       const void *args, size_t bytes, uint32_t lds) override;

    // ---- for the launchers (G12) and the tests
    sycl::queue &   queue(const q4_launch & l) const;
    sycl::context & context() const;
    sycl::context & context(int dev) const;
    bool            same_context(int dev_a, int dev_b) const;
    uint64_t        slm_cap_bytes(int dev) const;
    void            handoff_peer(int dst_dev, void * dst, int src_dev, const void * src, size_t n,
                                 int dst_queue = q4_queue_compute, int src_queue = q4_queue_compute);
    int             live_events() const;
    bool            is_recording(const q4_launch & l) const;
    bool            is_recording_any() const;
    bool            peer_access(int src_dev, int dst_dev) const;  // copy_peer from src to dst copies directly
    void            stage_peer_copies(bool on);                   // tests: every copy_peer through the bounce buffer
    void            force_h2d_single_half(bool on);               // tests: force 1-half surviving H2D ring mode
    void            fail_next_h2d_wait(bool on);                  // tests: inject wait failure on next H2D ring wrap
    void            fail_next_h2d_submit(bool on);                // tests: inject memcpy failure before event install
    void            fail_h2d_destroy_waits(bool on);              // tests: inject queue+event wait failure at destroy
    void            fail_next_release_wait(bool on);              // tests: inject queue wait failure in release()
    void            fail_next_release_free(bool on);              // tests: inject sycl::free failure in release()
    int             h2d_allocated_halves(int dev, int queue) const;
    bool            h2d_ring_quarantined(int dev, int queue) const;
    bool            usm_is_tracked(const void * p) const;         // tests: verify failed retirement retains entry
    uint64_t        live_device_bytes(int dev) const;             // tests: verify failed retirement retains accounting
    static uint64_t h2d_retained_halves_count();                  // tests: count uncertain halves not freed on destroy
    void            test_usm_range_invariants();                  // tests: direct USM interval map & retirement checks

  protected:
    uint64_t        active_capture_id() const;
    int             graph_end_with_capture(const q4_launch & l, uint64_t & ended_capture_id);
    virtual void    on_graph_retire_pins(int graph);
    void            clear_all_graphs() noexcept;

    uint64_t graph_scratch_generation(int dev) const override { return fitq_scratch_generation(dev); }

  protected:
    // Separate storage-free result from queue wait / asynchronous errors without ever throwing after free,
    // avoiding diagnostic string allocations unless requested so freed pointers are never misclassified as live.
    q4_release_outcome try_release_usm(int dev, void * p, q4_mem kind,
                                       std::string * err_out = nullptr) noexcept;

  private:
    struct impl;
    std::unique_ptr<impl> p_;
};

// Shared externally linked SYCL FITQ validator (defined in sycl/q4s_fitq.cpp).
void q4s_fitq_validate_expert_w(const ::q4_wdesc & w, const char * who);
