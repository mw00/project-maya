// SPDX-License-Identifier: Apache-2.0
// Spec: docs/maya-core/spec/backend-table.md
//
// Project Maya - Maya-Core
//
// gpu/q4g_ctx.h - the CUDA/HIP half of q4_dev_ops that is not a kernel family (docs/maya-core/GPU_DESIGN.md, 3.2 and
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

#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <vector>

// Portable reader-writer mutex built solely on <mutex> + <condition_variable>
// (safe inside namespace-scoped CPU-EMU test harnesses that pre-include headers via kernel_scope.h).
// B02 / B05: Readers wait only on an active writer (never on waiting_writers_) so a peer invalidation
// or sync writer queued while rank 0 waits inside preflight can never deadlock rank 1 behind the writer.
class q4g_rw_mutex {
  public:
    void lock_shared() {
        std::unique_lock<std::mutex> lk(mu_);
        cv_.wait(lk, [this]() { return !writer_active_; });
        ++readers_;
    }
    void unlock_shared() noexcept {
        std::unique_lock<std::mutex> lk(mu_);
        if (readers_ > 0u) --readers_;
        if (readers_ == 0u) cv_.notify_all();
    }
    void lock() {
        std::unique_lock<std::mutex> lk(mu_);
        cv_.wait(lk, [this]() { return !writer_active_ && readers_ == 0u; });
        writer_active_ = true;
    }
    void unlock() noexcept {
        std::unique_lock<std::mutex> lk(mu_);
        writer_active_ = false;
        cv_.notify_all();
    }

  private:
    std::mutex              mu_;
    std::condition_variable cv_;
    uint32_t                readers_       = 0u;
    bool                    writer_active_ = false;
};

class q4g_shared_lock {
  public:
    q4g_shared_lock() noexcept = default;
    explicit q4g_shared_lock(q4g_rw_mutex & m) : m_(&m) { m_->lock_shared(); }
    q4g_shared_lock(q4g_shared_lock && o) noexcept : m_(o.m_) { o.m_ = nullptr; }
    q4g_shared_lock & operator=(q4g_shared_lock && o) noexcept {
        if (this != &o) {
            unlock();
            m_   = o.m_;
            o.m_ = nullptr;
        }
        return *this;
    }
    q4g_shared_lock(const q4g_shared_lock &)             = delete;
    q4g_shared_lock & operator=(const q4g_shared_lock &) = delete;
    ~q4g_shared_lock() noexcept { unlock(); }
    bool owns_lock() const noexcept { return m_ != nullptr; }
    void unlock() noexcept {
        if (m_ != nullptr) {
            m_->unlock_shared();
            m_ = nullptr;
        }
    }

  private:
    q4g_rw_mutex * m_ = nullptr;
};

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
    q4_release_outcome release_checked(int dev, void * p, q4_mem kind,
                                       std::string * err_out = nullptr) noexcept override;
    bool   adopt_deferred_release(int dev, void * p, q4_mem kind,
                                  maya_reclaim_cb_v1 on_reclaimed, void * user) noexcept override;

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

#if !defined(Q4_GPU_EMU)
    uint32_t load_kernel_blob(int dev, const void *image, size_t bytes) override;
    uint32_t get_kernel_fn(uint32_t module, const char *name, size_t arg_bytes) override;
    void launch_custom(const q4_launch &, uint32_t fn, uint32_t grid, uint32_t block,
                       const void *args, size_t bytes, uint32_t lds) override;
#endif

    // ---- for the launchers (G12) and the tests
    void * stream(const q4_launch & l) const;           // the native stream; also makes l.dev the current device
    void * device_ptr(void * host_mapped) const override;  // the device address of host_mapped memory
    int    runtime_id(int dev) const;          // the runtime's id of q4_dev device dev
    int    live_events() const;                // events recorded and not freed (tests: no leak)
    int    live_graphs() const;
    int    live_graphs_or_captures() const;    // A09: live graphs plus in-progress captures pre-publication
    uint64_t graph_instance_id(int graph) const;  // B11: process-global monotonic live graph exec_uid (0 if invalid)
    int      graph_device(int graph) const;       // B11: owning device ordinal of live graph (-1 if invalid)
    uint64_t graph_capture_uid(int graph) const;  // A06: exact process-global capture_uid that produced live graph
    int      graph_capture_queue(int graph) const;  // A06: exact queue that captured live graph (-1 if invalid)
    uint64_t active_capture_uid(int dev, int queue) const;  // A06: active process-global capture_uid on (dev, queue)
    bool     queue_is_capturing(int dev, int queue) const;  // R54/A06: true if (dev, queue) is actively capturing
    size_t   alloc_exact_base_bytes(int dev, const void * p) const;  // B09: verified size iff p is exact alloc base
    bool     alloc_same_block(int dev, const void * a, const void * b) const;  // B09: true if a & b share one alloc
    int    live_private_replay_events() const; // A08 / N10: native replay/join events currently allocated
    uint64_t context_generation() const;       // live context generation (W2 / W3 / W5)
    bool     peer_disabled() const;            // true when MAYA_Q4_GPU_PEER=0/off isolated this instance
    bool     device_drain_unsafe(int dev) const;  // A03: true when endpoint failed stream drain and is quarantined
    void     mark_device_drain_unsafe(int dev) noexcept;  // A03/A05: latch unsafe endpoint with unknown remote writers
    void     mark_device_drain_unsafe_peer_writers(int dev, const int * writer_rt_devs,
                                                   const void *const * writer_streams, size_t n_writers,
                                                   bool unknown_remote_writers) noexcept;  // A03: attach TP peer watches
    uint32_t device_failed_queues_mask(int dev) const;    // A08 / N10: per-device failed queue bitmask
    bool     replay_event_armed(int dev) const;
    uint64_t replay_generation(int dev) const;
    virtual uint64_t q8_scratch_generation(int dev) const;    // A09 / J06: monotonic Q8 scratch generation per device
    uint64_t fitq_scratch_generation(int dev) const override;  // A09: monotonic FitQ scratch generation per device
    virtual size_t   retired_scratch_count(int dev) const;    // A09: parked-graph retained scratch count per device
    // Query remaining tracked bytes starting at `ptr` within a live context allocation.
    // Returns false if `ptr` is outside all tracked context allocations (e.g. external or pageable memory).
    bool   tracked_backing_bytes(const void * ptr, uint64_t & avail_bytes) const noexcept;
    // Validate that a device expert pointer table has sufficient tracked backing and validate every non-null entry
    // against output overlap and minimum slice backing length. Uses the host shadow when all entries are verified
    // known, and safely reads back from device on `l` whenever any entry is unknown (D2D update, >16 KiB slab, etc.).
    void   check_expert_table_backing(const q4_launch & l, const uint8_t * const * d_tbl, int32_t n_expert,
                                      uint64_t min_slice_bytes, const void * out_ptr, uint64_t out_bytes,
                                      const char * who) const;

    // Monotonic generation bumped when device scratch storage captured by graphs is reallocated or invalidated.
    uint64_t graph_scratch_generation(int dev) const override { return fitq_scratch_generation(dev); }

  private:
    // copy between heap memory and the device (or pinned memory) through the device's pinned buffer; done on return
    void copy_heap_staged(const q4_launch & l, void * dst, const void * src, size_t n, bool to_heap);

    struct impl;
    std::unique_ptr<impl> p_;
};

// The free memory info() reports for an integrated GPU. Its memory is a carve-out of RAM that the host does not see
// (the BIOS's UMA frame buffer, Windows' Variable Graphics Memory) plus host RAM the GPU maps (GTT); the runtime
// reports what the GPU may map, not what the host can spare. So the host part is bounded by usable RAM less
// max(8 GiB, 8% of RAM): free = min(rt_free, carve_free + that). carve_free UINT64_MAX (unknown: no sysfs figure,
// Windows): the bound applies only when rt_total fits in RAM; a larger total holds a carve-out, and rt_free stands.
uint64_t q4g_integrated_free(uint64_t rt_free, uint64_t rt_total, uint64_t ram_total, uint64_t ram_usable,
                             uint64_t carve_free, bool helper_attached = false);

// Lightweight device list probe (GetDeviceCount + GetDeviceProperties only; creates no device contexts).
std::vector<q4_dev_info> q4g_probe_devices();

// Diagnostics and testability controls for Linux CUDA MAYA_HOST_ALLOC=nostall
// (anonymous page-aligned mmap + MADV_NOHUGEPAGE + HostRegister with clean fallback).
struct q4g_nostall_stats {
    uint64_t mmap_ok            = 0;
    uint64_t register_fallbacks = 0;
    uint64_t mmap_fallbacks     = 0;
    uint64_t live_bytes         = 0;
};

// mode: -1 = follow MAYA_HOST_ALLOC / MAYA_NC_HOST_ALLOC env (default),
//        0 = force disabled,
//        1 = force enabled,
//        2 = force enabled + inject HostRegister failure (tests munmap + malloc_host fallback).
void              q4g_nostall_set_override(int mode);
q4g_nostall_stats q4g_nostall_get_stats();
void              q4g_nostall_reset_stats();

// Shared host declarations for FITQ validators (defined in gpu/q4g_fitq.cu, shared with gpu/q4g_backend.cu).
void q4g_fitq_validate_mm(const ::q4a_mm & a, const char * who);
void q4g_fitq_validate_expert_w(const ::q4_wdesc & w, const char * who);
void q4g_fitq_validate_gdn_out_mm(const ::q4a_mm & a, const char * who);

// #2167 / R36: First-fault CUDA/HIP runtime error latch using fixed noexcept storage (zero alloc on teardown).
void        q4g_record_first_fault(const char * call, int error_code, const char * error_text) noexcept;
std::string q4g_first_fault_message();
void        q4g_clear_first_fault() noexcept;

// Unified directed peer-capability registry and context-generation tracking (W2 / #1772 / B02 / N03 / J01 / W3).
// Directed edge key orientation is UNIFORMLY (exec_rt_dev, remote_rt_dev): exec_rt_dev executes accesses
// (push copy exec->remote, pull copy remote->exec, D2D pull remote->exec, kernel read/write, release signal)
// targeting memory on remote_rt_dev.
struct q4g_peer_edge_caps {
    uint64_t ctx_gen          = 0;
    bool     probed           = false;
    bool     copy_probed      = false;
    bool     copy_pull_probed = false;
    bool     kernel_probed    = false;
    bool     can_access_peer  = false;
    bool     copy_ok          = false;  // MemcpyPeerAsync push: exec -> remote on exec stream
    bool     copy_push_ok     = false;  // explicit alias of copy_ok
    bool     copy_pull_ok     = false;  // MemcpyPeerAsync pull: remote -> exec on exec stream
    bool     copy_d2d_pull_ok = false;  // MemcpyAsync(D2D) pull: remote -> exec on exec stream
    bool     kernel_read_ok          = false;
    bool     kernel_write_ok         = false;
    bool     host_vis_ok             = false;  // B04: live pre-completion mapped-host visibility handshake passed
    bool     native_atomic_supported = false;  // P6-HF1: NativeAtomic P2P attribute reported true on this link
    bool     ordered_store_ok        = false;  // P6-HF1: non-atomic system-scoped release/acquire signal + host-vis passed
    bool     cas_arb_ok              = false;  // B04: competing two-device 64-round atomic CAS arbitration passed
    bool     ordered_sig_ok          = false;
    bool     adopted          = false;
    double   latency_us       = 0.0;
    double   bw_gbps          = 0.0;
};

// B02: Shared admission lease held across peer submissions; invalidation revokes new leases immediately
// and waits for active leases to exit before retiring old epoch state.
class q4g_peer_admission_lease {
  public:
    q4g_peer_admission_lease() = default;
    q4g_peer_admission_lease(q4g_shared_lock lk, uint64_t gen) noexcept
        : lock_(std::move(lk)), gen_(gen), ok_(gen != 0u) {}
    q4g_peer_admission_lease(q4g_peer_admission_lease &&) noexcept            = default;
    q4g_peer_admission_lease & operator=(q4g_peer_admission_lease &&) noexcept = default;
    q4g_peer_admission_lease(const q4g_peer_admission_lease &)                = delete;
    q4g_peer_admission_lease & operator=(const q4g_peer_admission_lease &)    = delete;

    bool     ok() const noexcept { return ok_; }
    uint64_t generation() const noexcept { return gen_; }
    void     release() noexcept {
        ok_  = false;
        gen_ = 0u;
        if (lock_.owns_lock()) lock_.unlock();
    }

  private:
    q4g_shared_lock lock_;
    uint64_t        gen_ = 0u;
    bool            ok_  = false;
};

struct q4g_peer_diag_stats {
    uint64_t can_access_calls  = 0;
    uint64_t enable_calls      = 0;
    uint64_t disable_calls     = 0;
    uint64_t probe_calls       = 0;
    uint64_t peer_copy_calls   = 0;
    uint64_t staged_copy_calls = 0;
    uint64_t pruned_edges      = 0;
};

bool                     q4g_peer_disabled_by_env();
uint64_t                 q4g_peer_context_generation();
q4g_peer_admission_lease q4g_peer_acquire_admission_lease(uint64_t expected_gen);
using q4g_peer_inv_cb_fn = void (*)(void *);
uint64_t                 q4g_peer_register_invalidation_cb(q4g_peer_inv_cb_fn fn, void * ud);
void                     q4g_peer_unregister_invalidation_cb(uint64_t id);
uint64_t                 q4g_peer_invalidate_all();
void                     q4g_peer_invalidate_device(int rt_dev);
void                     q4g_peer_invalidate_edge(int exec_rt_dev, int remote_rt_dev);
std::string              q4g_peer_physical_id(int rt_dev);
std::mutex &             q4g_peer_probe_mutex();
bool                     q4g_peer_get_edge(int exec_rt_dev, int remote_rt_dev, q4g_peer_edge_caps & out);
bool                     q4g_peer_get_edge_for_gen(int exec_rt_dev, int remote_rt_dev, uint64_t expected_gen,
                                                   q4g_peer_edge_caps & out);
bool                     q4g_peer_set_edge(int exec_rt_dev, int remote_rt_dev, const q4g_peer_edge_caps & caps);
bool                     q4g_peer_merge_edge(int exec_rt_dev, int remote_rt_dev, const q4g_peer_edge_caps & caps,
                                             bool update_copy, bool update_kernel);
bool                     q4g_peer_is_edge_adopted(int exec_rt_dev, int remote_rt_dev);
void                     q4g_peer_mark_edge_adopted(int exec_rt_dev, int remote_rt_dev);
bool                     q4g_peer_mark_edge_adopted_for_gen(int exec_rt_dev, int remote_rt_dev, uint64_t expected_gen);
void                     q4g_peer_note_diag(uint64_t can_access, uint64_t enable, uint64_t disable, uint64_t probe,
                                            uint64_t peer_copy, uint64_t staged_copy, uint64_t pruned);
q4g_peer_diag_stats      q4g_peer_get_diag_stats();
void                     q4g_peer_reset_diag_stats();
uint64_t                 q4g_peer_quarantined_probe_count();
uint64_t                 q4g_ctx_quarantined_resource_count();
size_t                   q4g_ctx_reclaim_quarantined_probes();
size_t                   q4g_ctx_reclaim_quarantined_resources();

// Testability hooks for W5 / A03 / A08 / A09 / B02 / B03 / C01 / N03 / R36 / R38:
//   fail_event_op: 0 = normal, 1 = fail join EventRecord, 2 = fail join StreamWaitEvent,
//                  3 = fail final EventRecord, 4 = fail join EventCreate, 5 = fail EventQuery.
//   fail_stage_op: 0 = normal, 1 = fail staging D2H EventRecord, 2 = fail staging dst StreamWaitEvent,
//                  3 = fail staging H2D EventRecord, 4 = fail direct post-copy EventRecord,
//                  5 = fail direct post-copy StreamWaitEvent, 6 = fail staging drain (quarantine slab + endpoints),
//                  7 = fail direct post-copy fence and direct drain (quarantine endpoints,
//                  8 = fail a staged heap copy, 9 = and its drain (the buffer is not used again).
using q4g_ctx_test_hook_fn = void (*)(int dev, int queue, void * ud);
void q4g_ctx_test_set_fail_event_op(int mode);
void q4g_ctx_test_set_fail_stage_op(int mode);
void q4g_ctx_test_set_fail_free_once(bool fail);
void q4g_ctx_test_set_fail_probe_wait_mode(int mode);  // 0=normal, 1=fatal query error, 2=timeout, 3=alloc throw before push
void q4g_ctx_test_set_probe_setup_delay_ms(uint64_t ms);  // artificial delay during probe alloc/setup before transfer submit
void q4g_ctx_test_set_force_edge_fail(int exec_rt_dev, int remote_rt_dev, bool fail);
void q4g_ctx_test_clear_force_edge_fails();
bool q4g_peer_is_force_edge_fail(int exec_rt_dev, int remote_rt_dev);
void q4g_ctx_test_set_force_copy_fail(int exec_rt_dev, int remote_rt_dev, bool fail);
void q4g_ctx_test_clear_force_copy_fails();
bool q4g_peer_is_force_copy_fail(int exec_rt_dev, int remote_rt_dev);
void q4g_ctx_test_set_force_pull_copy_fail(int exec_rt_dev, int remote_rt_dev, bool fail);
void q4g_ctx_test_clear_force_pull_copy_fails();
bool q4g_peer_is_force_pull_copy_fail(int exec_rt_dev, int remote_rt_dev);
void q4g_ctx_test_set_force_d2d_pull_fail(int exec_rt_dev, int remote_rt_dev, bool fail);
void q4g_ctx_test_clear_force_d2d_pull_fails();
bool q4g_peer_is_force_d2d_pull_fail(int exec_rt_dev, int remote_rt_dev);
void q4g_ctx_test_set_launch_hook(q4g_ctx_test_hook_fn fn, void * ud);
void q4g_ctx_test_set_graph_end_hook(q4g_ctx_test_hook_fn fn, void * ud);
void q4g_ctx_test_set_post_lookup_hook(q4g_ctx_test_hook_fn fn, void * ud);
void q4g_ctx_test_set_post_free_hook(q4g_ctx_test_hook_fn fn, void * ud);
void q4g_ctx_test_set_delay_stream_query(void * stream, bool hold);
void q4g_ctx_test_clear_delay_stream_queries();
void q4g_ctx_test_set_fail_reclaim_free_once(bool fail);
