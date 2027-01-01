// Spec: docs/maya-core/spec/backend-table.md
// SPDX-License-Identifier: Apache-2.0
// Project Maya - Maya-Core
//
// q4g_tp_allreduce.h - Fast 1-hop P2P All-to-All BF16 AllReduce + Pinned Host Summer
// fallback + multi-GPU TP Graph capture/replay helpers (CUDA, HIP, and Q4_GPU_EMU).
//
// This header stays free of vendor runtime types so plain C++ callers and tests can
// include it directly.
#pragma once

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <memory>
#include <vector>

namespace maya::tp {

enum class AllReduceMode : uint8_t {
    Auto           = 0,  // P2pA2aDirect when full P2P mesh is available, else HostSummerBf16
    P2pA2aDirect   = 1,  // 1-hop direct P2P read in symmetric BF16 reduce kernel (zero peer copy)
    P2pA2aCopy     = 2,  // Async P2P peer-copy staging + local symmetric BF16 reduce
    HostSummerBf16 = 3,  // Pinned host BF16 gather -> CPU FP32 fixed-order sum -> H2D broadcast
};

enum class ExecutedAlgo : uint8_t {
    None              = 0,
    P2pDirect         = 1,
    P2pCopy           = 2,
    P2pRsAg           = 3,
    P2pFast1k         = 4,
    HostSummerBf16    = 5,
    HostSummerQ8S512  = 6,
    P2pDeviceSync     = 7,
    P2pDeviceSyncHier = 8,
    P2pGraphBarrier   = 9,
};

enum class WireFormat : uint8_t {
    None   = 0,
    Bf16   = 1,
    Q8S512 = 2,
    Fp32   = 3,
};

struct LastCallInfo {
    ExecutedAlgo algo                = ExecutedAlgo::None;
    WireFormat   wire_fmt            = WireFormat::None;
    uint64_t     wire_bytes          = 0;
    bool         host_bf16_rounded   = false;
    uint64_t     host_wire_bytes     = 0;
    uint64_t     peer_wire_bytes     = 0;
    uint64_t     n_floats            = 0;
    uint64_t     generation          = 0;
    uint32_t     n_ranks             = 0;
    bool         used_host_path      = false;
    bool         has_residual        = false;
    bool         hier_island_rounded = false;
    bool         striped_dma         = false;
};

struct BarrierFaultInfo {
    bool     faulted = false;
    uint32_t seq     = 0;
    uint32_t rank    = 0;
    uint32_t peer    = 0;
    uint32_t block   = 0;
    uint32_t seq_hi  = 0;
    uint32_t algo_id = 0;
    uint32_t status  = 0;
};

struct A2aStats {
    uint64_t calls                  = 0;
    uint64_t logical_collectives    = 0;
    uint64_t rank_submissions       = 0;
    uint64_t wire_bytes             = 0;
    uint64_t graph_captures         = 0;
    uint64_t graph_replays          = 0;
    uint64_t p2p_direct_calls       = 0;
    uint64_t p2p_copy_calls         = 0;
    uint64_t host_summer_calls      = 0;
    uint64_t host_wire_bytes        = 0;
    uint64_t peer_wire_bytes        = 0;
    uint64_t graph_launches         = 0;
    uint64_t fast_1k_calls          = 0;
    uint64_t rs_ag_calls            = 0;
    uint64_t device_sync_calls      = 0;
    uint64_t device_sync_hier_calls = 0;
    uint64_t sync_calls             = 0;
    uint64_t aborted_calls          = 0;
    // C02: Overall slowest rank observed by sync_all() across managed queues and tracked external streams,
    // plus separate managed-queue vs external caller-stream completion timings and overflow accounting.
    int32_t  slowest_rank                      = -1;
    double   slowest_rank_wait_us              = 0.0;
    int32_t  managed_slowest_rank              = -1;
    double   managed_slowest_wait_us           = 0.0;
    int32_t  external_slowest_rank             = -1;
    double   external_slowest_wait_us          = 0.0;
    bool     external_overflow_device_sync     = false;
    double   external_device_wide_wait_us      = 0.0;
    int32_t  external_overflow_slowest_rank    = -1;
    double   external_overflow_slowest_wait_us = 0.0;
};

// A05 / R45: Single-use communicator-owned deferred credit token (bound to owner_id, op_id, and reset_epoch).
struct DeferredCreditToken {
    bool         valid       = false;
    bool         is_replay   = false;
    uint64_t     owner_id    = 0;
    uint64_t     op_id       = 0;
    uint64_t     reset_epoch = 0;
    uint64_t     generation  = 0;
    LastCallInfo last_call{};
};

// A04: Optional emulation-only 2PC hook callback signature for deterministic concurrency testing.
using Tp2pcHookFn = void (*)(int32_t rank, uint64_t gen, void * ud);

// B04: Deterministic live visibility + competing CAS arbitration + platform capability probe report.
struct TpB04ProbeReport {
    bool     passed_live_visibility = false;
    bool     passed_cas_arbitration = false;
    bool     passed_platform_cap    = false;
    uint64_t cas_rounds             = 0;
};

// A06 / B11: Result of binding a device graph executable to an active communicator capture attempt.
enum class CaptureExecBindStatus : uint8_t {
    NotParticipating = 0,
    BoundProvisional = 1,
    BoundComplete    = 2,
    Revoked          = 3,
};

// B03: Checked reclamation pass for quarantined communicator probe/canary/teardown resources.
size_t   q4g_tp_reclaim_quarantined_resources();
uint64_t q4g_tp_quarantined_resource_count();
void     q4g_tp_test_set_fail_host_map_probe(bool fail);
void     q4g_tp_test_set_fail_probe_setup_alloc(bool fail);
void     q4g_tp_test_set_fail_probe_wait_mode(int mode);  // 0=normal, 1=fatal query error, 2=timeout
void     q4g_tp_test_set_fail_reclaim_free_once(bool fail);
void     q4g_tp_test_set_fail_reclaim_stream_once(bool fail);
void     q4g_tp_test_set_fail_probe_cas_arbitration(bool fail);
void     q4g_tp_test_set_fail_probe_cas_start_timeout(bool fail);
void     q4g_tp_test_set_fail_probe_live_visibility(bool fail);
void     q4g_tp_test_set_force_unsupported_atomic_link(bool fail);
uint64_t q4g_tp_test_atomic_probe_launch_count();
#if defined(Q4_GPU_EMU)
TpB04ProbeReport q4g_tp_test_run_b04_probes_emu();
#endif

// Verify launch attributes (rule R4) for the BF16 TP AllReduce kernels on the current device.
void q4g_tp_allreduce_check();

// Shared bounded TP collective watchdog resolver (delegates to maya::exec::tp_pool_resolve_watchdog_ms).
uint64_t q4g_tp_resolve_worker_watchdog_ms(const char *ms_env, const char *s_env, uint64_t default_ms = 30000ull);
uint64_t q4g_tp_effective_worker_watchdog_ms();

// Host CPU BF16 and Q8s512 TP AllReduce chunk summers (implemented in q4g_tp_host_sum.cpp).
void q4g_tp_sum_bf16_chunk(const uint16_t *const *srcs, uint16_t *dst0, uint16_t *dst1, int nr, size_t lo, size_t hi);
void q4g_tp_sum_q8s512_chunk(const uint8_t *const *srcs, uint8_t *dst0, uint8_t *dst1, int nr, size_t sb_lo,
                             size_t sb_hi);
void q4g_tp_sum_q8s512_chunk_scalar(const uint8_t *const *srcs, uint8_t *dst0, uint8_t *dst1, int nr, size_t sb_lo,
                                    size_t sb_hi);
bool q4g_tp_host_has_avx512();
bool q4g_tp_sum_q8s512_chunk_avx512_if_supported(const uint8_t *const *srcs, uint8_t *dst0, uint8_t *dst1, int nr,
                                                 size_t sb_lo, size_t sb_hi);

// Reusable multi-GPU BF16 AllReduce communicator with reusable staging buffers and
// multi-GPU TP Graph capture/replay helpers.
// R40: Allocation timing:
//   - Allocated during construction: core send/recv staging banks (up to max_floats), host-mapped
//     fault records, enabled device-sync banks, enabled fast-1k double-buffered banks, enabled
//     graph-barrier banks, and host-summer staging buffers (when HostSummerBf16 or multi-NUMA large
//     DMA is active at construction).
//   - Allocated lazily on first live use (outside GPU graph capture): device reduce-scatter banks
//     (d_rs_recv) and rank/host worker pool threads.
//   - Host-side capture metadata vectors (active capture plan descriptors, bound executable entries,
//     captured plan records, and pre-reserved replay admission/token tables) may grow on the host
//     during capture submission or executable binding; no GPU device memory is allocated during
//     stream capture.
class TpA2aCommunicator {
public:
    // device_ids: runtime GPU ordinals (1..8 ranks).
    // max_floats: maximum elements per AllReduce call; core staging buffers are pre-allocated up to this cap.
    // mode: Auto picks P2pA2aDirect if full P2P mesh is available, else HostSummerBf16.
    // high_priority_streams: request highest non-blocking stream priority where supported.
    // peer_disabled_override: immutable owner peer isolation policy (B01); true forces HostSummerBf16
    // with zero driver peer queries/copies even for explicit P2pA2aCopy.
    TpA2aCommunicator(std::vector<int> device_ids,
                      size_t max_floats,
                      AllReduceMode mode = AllReduceMode::Auto,
                      bool high_priority_streams = false,
                      bool peer_disabled_override = false);
    ~TpA2aCommunicator();

    TpA2aCommunicator(const TpA2aCommunicator &) = delete;
    TpA2aCommunicator &operator=(const TpA2aCommunicator &) = delete;

    // Execute symmetric AllReduce across all ranks (0 .. n_ranks-1) in fixed rank order so
    // every rank receives bit-identical FP32 output.
    //   rank_in[r]       : [n_floats] FP32 partial input on device_ids[r]
    //   rank_out[r]      : [n_floats] FP32 output on device_ids[r] (may alias or partially overlap
    //                      rank_in[r]; full byte-range overlap [in, in+bytes) or [residual, residual+bytes)
    //                      against [out, out+bytes) latches needs_input_refill() BEFORE final publication
    //                      on all host-summer paths, striped and unstriped, until deferred credit commits
    //                      or clear_fault_and_reset() succeeds)
    //   rank_residual[r] : optional [n_floats] FP32 residual on device_ids[r] (empty => none)
    // Enqueues asynchronously on internal rank streams (synchronizes host for HostSummerBf16).
    void all_reduce(const std::vector<const float *> &rank_in,
                    const std::vector<float *> &rank_out,
                    size_t n_floats,
                    const std::vector<const float *> &rank_residual = {});

    // A05 / R45: Single-use two-phase deferred credit variants used by q4g_backend.cu so stats/last_call
    // are credited ONLY after all external compute-stream handoff events and any requested sync succeed.
    DeferredCreditToken all_reduce_deferred_credit(const std::vector<const float *> &rank_in,
                                                   const std::vector<float *> &rank_out,
                                                   size_t n_floats,
                                                   const std::vector<const float *> &rank_residual = {});
    DeferredCreditToken all_reduce_on_streams_deferred_credit(const std::vector<void *> &rank_streams,
                                                              const std::vector<const float *> &rank_in,
                                                              const std::vector<float *> &rank_out,
                                                              size_t n_floats,
                                                              const std::vector<const float *> &rank_residual = {});
    DeferredCreditToken replay_captured_deferred_credit(int graph_id);
    void                commit_deferred_credit(const DeferredCreditToken &tok);
    void                abort_deferred_credit(const DeferredCreditToken &tok, bool *out_drained = nullptr);

    // Low-latency device-side P2P push-barrier BF16 AllReduce directly on caller compute streams
    // for small decode tensors (n_floats <= 16384) when full pairwise P2P is active.
    // R40: Executes as a staged reduction kernel followed by a separate single-CTA 2PC atomic
    // decision-and-publication kernel on each rank's stream (using double-buffered input, output
    // stage, flag, vote, decision, and per-slot ack banks with pre-reuse completion fences). Rejects
    // capturing streams (returns false). Caller streams must remain valid until sync_all() or
    // flush_rank_accounting() completes, which verifies device faults and commits credit.
    // Returns true if enqueued on rank_streams, or false if caller should fall back to all_reduce().
    bool try_all_reduce_fast_1k(void *const *rank_streams,
                                const float *const *rank_in,
                                float *const *rank_out,
                                size_t n_floats,
                                const float *const *rank_residual = nullptr);

    // Exact IEEE FP32 wire variant of fast-1k push-barrier AllReduce directly on caller compute
    // streams for small decode tensors (n_floats <= 8192) with zero BF16 rounding, fixed ascending
    // rank accumulation order 0..N-1, and identical 2PC commit safety (reuses existing fast-1k buffers).
    bool try_all_reduce_fast_1k_fp32(void *const *rank_streams,
                                     const float *const *rank_in,
                                     float *const *rank_out,
                                     size_t n_floats,
                                     const float *const *rank_residual = nullptr);

    // Returns true when all_reduce() will select communicator-stream paths (HostSummerBf16,
    // multi-NUMA large Q8S512/BF16 pipelined host summer, or P2P reduce-scatter/all-gather)
    // that outperform direct N*(N-1) all_reduce_on_streams(). Uses the exact same selection helper
    // as all_reduce_deferred_credit().
    bool prefers_comm_streams(size_t n_floats, bool has_residual) const;

    // Execute symmetric AllReduce directly on caller-supplied per-rank native streams
    // (eliminates compute-stream -> comm-stream -> compute-stream event hops on P2P paths).
    // R40: Caller streams must stay alive until sync_all() or flush_rank_accounting() retires them.
    void all_reduce_on_streams(const std::vector<void *> &rank_streams,
                               const std::vector<const float *> &rank_in,
                               const std::vector<float *> &rank_out,
                               size_t n_floats,
                               const std::vector<const float *> &rank_residual = {});

    // Device-side P2P-push barrier BF16 AllReduce for whole-step per-rank CUDA/HIP Graph capture.
    // R33 / R40 / N05 / B11 / A06 / R53 / R54 / R55 / R56:
    //   - Supports cold capture ahead of graph_barrier_begin_step() via explicit begin_capture_plan()
    //     or automatic provisional capture collection on capturing streams.
    //   - Live non-capture submissions require an open step from graph_barrier_begin_step() (closed on
    //     flush, sync, or abort).
    //   - Capture nodes emitted under a backend context are tied to (dev_id, capture_queue, capture_uid)
    //     (or native stream identity for direct callers) so an unrelated queue's graph_end cannot steal
    //     a pending binding, and a second capture on an already-bound incomplete rank is rejected.
    //   - Captured executables are bound by (owner, rank, dev_id, global exec_uid) and promoted from
    //     Provisional to Complete ONLY when ALL N ranks match descriptors AND bind their executables
    //     (full bound_ranks_mask). Backend graph_launch refuses unregistered/incomplete TP graphs,
    //     nested TP child-graph insertion into an outer active capture, and non-compute replay queues.
    //   - Pre-launch admission reserves a single (plan_id, descriptor_sequence) per shared barrier
    //     offset (and per active device-sync plan) across ranks, rejects conflicting plans before
    //     native launch (cancelling the incomplete group), orders and registers the actual launch
    //     stream BEFORE native launch, and pre-reserves admission and completed-credit storage BEFORE
    //     mutating state.
    //   - Direct callers invoking admit_captured_plan_launch_for_rank() / commit_admitted_plan_launch()
    //     outside q4g_backend.cu are responsible for pairing each cookie with the real native GraphLaunch
    //     of that exec_uid; q4g_backend.cu enforces this automatically around q4g_ops_base::graph_launch.
    //   - Completed replay tokens carry a non-zero operation scope epoch (bar_step_epoch for barrier
    //     plans; dev_sync_replay_epoch for stride-0 device-sync plans) and expire when that scope
    //     closes (flush_rank_accounting, sync_all, graph_barrier_begin_step, abort, reset_stats, or
    //     clear_fault_and_reset).
    //   - Completion semantics: sync_all() synchronizes managed and tracked external streams, polls
    //     faults, commits pending live/fast-1k accounting, expires unclaimed replay tokens, and closes
    //     any open barrier step WITHOUT committing captured-graph replay credit. ONLY
    //     flush_rank_accounting(true, ...) or flush_rank_accounting_for_launch(...) consumes a matching
    //     in-scope replay launch token and commits captured-graph replay credit.
    //   - Stream ownership: callers must keep submitted non-capturing streams alive until sync_all()
    //     or flush_rank_accounting() retires them; capturing streams remain tracked until capture ends.
    bool supports_graph_barrier() const;
    size_t graph_barrier_max_floats() const;
    void graph_barrier_begin_step(const std::vector<void *> &rank_streams, uint32_t seq_stride);
    void graph_barrier_all_reduce_rank(int rank, void *rank_stream, const float *in_ptr, float *out_ptr,
                                       size_t n_floats, uint32_t seq_off, const float *residual_ptr = nullptr,
                                       uint64_t group_gen = 0u, uint64_t capture_uid = 0u, int capture_queue = -1);
    void begin_capture_plan(uint32_t seq_stride);
    void abort_capture_plan();
    void abort_incomplete_capture_plan();
    CaptureExecBindStatus bind_captured_plan_exec(int rank, int dev_id, uint64_t exec_uid,
                                                  uint64_t * out_plan_id = nullptr,
                                                  void * capture_stream = nullptr,
                                                  uint64_t capture_uid = 0u,
                                                  int capture_queue = -1);
    void notify_captured_plan_destroyed(int dev_id, uint64_t exec_uid);
    uint64_t admit_captured_plan_launch_for_rank(int rank, int dev_id, uint64_t exec_uid,
                                                 void * launch_stream = nullptr,
                                                 bool has_launch_stream = false);
    uint64_t commit_admitted_plan_launch(uint64_t admit_cookie);
    void cancel_admitted_plan_launch_before_exec(uint64_t admit_cookie);
    void abort_admitted_plan_launch(uint64_t admit_cookie);
    uint64_t begin_rank_group(bool is_capture = false);
    void end_rank_group(uint64_t group_gen);
    void abort_rank_group(uint64_t group_gen);
    void abort_and_quarantine(bool *out_drained = nullptr);
    bool teardown_drain_noalloc() noexcept;
    // Polls device fault records; on detected fault latches quarantine + unresolved drain, discards
    // pending rank accounting, and returns true (q4g_backend.cu wrapper also drains or latches all
    // endpoint owners unsafe before returning).
    bool check_barrier_fault(BarrierFaultInfo *out = nullptr);
    bool check_fault(BarrierFaultInfo *out = nullptr);
    bool needs_input_refill() const;
    void clear_fault_and_reset();
    void set_barrier_timeout_ticks(uint64_t ticks);
    void set_sync_timeout_ticks(uint64_t ticks);
    void set_fast_1k_timeout_ticks(uint64_t ticks);
    void flush_rank_accounting(bool from_graph_replay = false, uint32_t replayed_collectives = 0u,
                               uint64_t replayed_wire_bytes = 0u);
    void flush_rank_accounting_for_launch(uint64_t launch_token, uint32_t replayed_collectives = 0u,
                                          uint64_t replayed_wire_bytes = 0u);
    void discard_rank_accounting();

    // Synchronize all rank streams managed by this communicator and any tracked external caller
    // streams, poll device fault records, commit verified pending live/fast-1k accounting, expire
    // unclaimed replay launch tokens, and close any open barrier step (does NOT commit captured-graph
    // replay credit; use replay flush).
    void sync_all();

    // True when graph-capturable device-side P2P push-barrier AllReduce is ready for up to
    // n_floats elements (full P2P mesh, n_ranks >= 2, n_floats <= 65536).
    bool supports_rank_device_sync(size_t n_floats) const;

    // Enqueue a device-side P2P push-barrier BF16 AllReduce for `rank` directly on `native_stream`
    // (CUDA/HIP Graph capturable per rank).
    // R40 / A06 / B05: Emits a sequence bump, a staged reduction kernel, and a separate single-CTA
    // 2PC atomic decision-and-publication kernel on `native_stream`.
    //   - Live concurrent rendezvous and staged capture (`begin_rank_group(true)`) preflight all
    //     N ranks' descriptors BEFORE emitting any kernel or capture node.
    //   - Unstaged serial capture (one capturing rank at a time without `begin_rank_group(true)`)
    //     emits per-rank nodes into a provisional capture attempt whose executables are withheld
    //     from launch admission until all N ranks match and bind; any mismatch or failure revokes
    //     every provisional executable of that attempt before native launch.
    //   - Staged group generation and owning driver thread are validated BEFORE any device/stream
    //     query or group state mutation.
    //   - Caller streams must remain valid until sync_all() or flush_rank_accounting() retires them.
    void all_reduce_rank_on_stream(int rank,
                                   void *native_stream,
                                   const float *in_ptr,
                                   float *out_ptr,
                                   size_t n_floats,
                                   const float *residual_ptr = nullptr,
                                   uint64_t group_gen = 0u,
                                   uint64_t capture_uid = 0u,
                                   int capture_queue = -1);

    // Same as all_reduce_rank_on_stream with staged iHC post-norm scatter (T = n_floats / hc_E <= 16,
    // hc_E <= 4096, (hc_E & 7) == 0).
    // R40: Phase 1 reduces into per-rank staging without mutating `out_ptr` or `hc_streams`; Phase 2
    // resolves the shared 2PC atomic decision and iterates all tokens inside one commit block to
    // apply RMSNorm (when hc_norm_w != nullptr) and scatter into `hc_streams` ONLY on COMMIT.
    // Follows the same live/staged preflight and provisional serial-capture revocation protocol above.
    void all_reduce_rank_hc_on_stream(int rank,
                                      void *native_stream,
                                      const float *in_ptr,
                                      float *out_ptr,
                                      size_t n_floats,
                                      float *hc_streams,
                                      const float *hc_post,
                                      const float *hc_norm_w,
                                      uint32_t hc_E,
                                      int32_t hc_count,
                                      float hc_eps,
                                      uint64_t group_gen = 0u,
                                      uint64_t capture_uid = 0u,
                                      int capture_queue = -1);

    // Capture a full multi-GPU P2P BF16 AllReduce step (for fixed device pointers and n_floats)
    // into a reusable CUDA/HIP Graph using stream fork/join from rank 0.
    // Returns a non-negative graph handle on success, or -1 if the active mode is HostSummerBf16
    // (or graph capture is unsupported on the active topology).
    int capture_all_reduce(const std::vector<const float *> &rank_in,
                           const std::vector<float *> &rank_out,
                           size_t n_floats,
                           const std::vector<const float *> &rank_residual = {});

    // Replay a previously captured TP AllReduce graph on rank 0's stream (forks to all ranks).
    void replay_captured(int graph_id);

    // Destroy a previously captured graph handle.
    void free_captured(int graph_id);

    // Accessors for topology inspection and stream integration.
    int n_ranks() const;
    const std::vector<int> &devices() const;
    bool full_p2p_mesh() const;
    bool full_p2p_copy_mesh() const;
    bool uses_non_atomic_2pc() const;
    bool p2p_pair(int dst_rank, int src_rank) const;
    bool p2p_copy_pair(int exec_rank, int remote_rank) const;
    bool p2p_copy_pull_pair(int exec_rank, int remote_rank) const;
    bool p2p_d2d_pull_pair(int exec_rank, int remote_rank) const;
    bool full_p2p_d2d_pull_mesh() const;
    bool fast_1k_host_mapped() const;
    bool nvgw_4gpu_detected() const;
    AllReduceMode effective_mode() const;
    size_t max_floats() const;
    void *stream_handle(int rank) const;  // opaque native cudaStream_t / hipStream_t
    A2aStats stats() const;
    A2aStats stats_snapshot() const;
    LastCallInfo last_call() const;
    // R40 / R45 / B11: Refuses (throws std::runtime_error) while any deferred credit handoff is
    // pending or a staged rank group lease is active. On success advances reset_epoch (invalidating
    // prior deferred tokens), expires unclaimed replay launch tokens and partial launch masks,
    // discards pending rank accounting, and resets stats and last_call.
    void reset_stats();

    // Lifetime/generation/quarantine & deterministic fault-injection hooks (W2 / W5 / J04 / J06 / A02-C02 / N01-N10).
    uint64_t instance_id() const;
    uint64_t alloc_generation() const;
    uint64_t direct_graph_generation() const;
    uint64_t rs_graph_generation() const;
    uint64_t send_bank_wait_count() const;
    uint64_t caller_stream_bridge_count() const;
    uint64_t rank_stream_switch_count() const;
    uint64_t fast_1k_bank_wait_count() const;
    uint64_t gpu_launch_count() const;
    size_t   tracked_stream_count(int rank) const;
    size_t   pending_rank_op_count(int rank) const;
    size_t   pending_replay_launch_count() const;
    bool     peer_disabled() const;
    bool     is_quarantined() const;
    // R40 / A05: Returns true throughout the entire unresolved drain interval (published BEFORE
    // shared submission ownership is dropped or quarantine is observed on any fault, fatal
    // checkpoint query, or emitter failure, until exclusive stream retirement succeeds with zero
    // pending drains), and stays true whenever any rank fails stream retirement until reset.
    bool     drain_unsafe_any() const;
    bool     drain_unsafe_rank(int rank) const;
    void     set_test_fail_stripe(int stripe_idx, int stage);
    void     set_test_fail_retire(bool fail);
    void     set_test_fail_sync_all(bool fail);
    void     set_test_fail_replay_bank_record(bool fail);
    void     set_test_force_multi_numa(bool enable);
    void     set_test_inject_fault(uint32_t rank, uint32_t peer, uint32_t block, uint32_t algo_id);
    void     set_test_fail_rank_spawn_at(int rank);
    void     set_test_fail_rank_bind_at(int rank);
    void     set_test_fail_launch_rank(int rank);
    void     set_test_delay_rank_sync_ms(int rank, int ms);
    void     set_test_delay_ext_sync_ms(int rank, int ms);
    void     set_test_force_hier_islands(const std::vector<int> & numa_nodes);
    void     set_test_striped_min_floats(size_t min_floats);
    void     set_test_hold_retire_not_ready(bool hold);
    void     set_test_emu_single_rank_launch(bool enable);
    void     set_test_2pc_hooks_emu(Tp2pcHookFn pre_decide, Tp2pcHookFn pre_copy, void * ud);
    void     set_test_2pc_post_vote_hook_emu(Tp2pcHookFn post_vote, void * ud);
    void     set_test_fail_graph_reserve(bool fail);
    void     set_test_fail_retire_query_fatal(bool fail);
    void     set_test_fail_rank_ev_record(bool fail);
    void     set_test_pause_before_rank_ev_record(bool enable);
    bool     test_rank_ev_pause_arrived() const;
    void     test_poll_retire_completed_groups();
    void     set_test_delay_exclusive_abort_ms(int ms);
    void     set_test_fail_deferred_credit_reserve(bool fail);
    void     set_test_fail_replay_admit_reserve(bool fail);
    void     set_test_fail_replay_commit(bool fail);
    void     set_test_fail_bind_alloc(bool fail);
    void     set_test_pause_before_retire_query(bool enable);
    bool     test_retire_query_pause_arrived() const;
    void     set_test_pause_rank0_after_preflight(bool enable);
    bool     test_rank0_after_preflight_arrived() const;
    void     set_test_fail_capture_query(bool fail);
    void     set_test_delay_ext_stream_reclaim(void * stream, bool hold);
    void     set_test_force_host_sum_threads(int threads);
    int      last_host_sum_workers_used() const;
    void     set_test_fail_stream_switch(bool fail);
    void     set_test_fail_canary_record_exc(bool fail);
    void     set_test_fault_poll_barrier(int expected_waiters);
    size_t   live_captured_graph_count() const;
    size_t   live_capture_plan_count() const;
    void     test_enable_device_sync_emu();
    void     test_enable_graph_barrier_emu();
    void     test_enable_fast_1k_emu();
    bool     test_run_canary_emu(int kind, int fail_side, int fail_op, int delay_ms,
                                 bool fail_alloc_before_transfer = false);
    void     test_preseed_sync_flags_emu(uint64_t val, int skip_block = -1);
    void     test_preseed_bar_flags_emu(uint32_t seq, int skip_block = -1);
    void     test_preseed_sync_commit_emu(uint64_t gen, bool ok_votes, bool ok_decisions);
    void     test_preseed_bar_commit_emu(uint64_t gen, bool ok_votes, bool ok_decisions);
    void     test_preseed_sync_fault_winner_emu(int rank, uint32_t val);
    uint64_t test_read_sync_seq_emu(int rank) const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

// Direct TSan/unit harness exercising the real internal TpHostSummerPool and RankWorkerPool (W1 / B3 / A01 / A02 / N07 / R37).
struct TpInternalPoolTestReport {
    bool passed_bf16_widths               = false;
    bool passed_q8s512_widths             = false;
    bool passed_pre_sleep_race            = false;
    bool passed_spawn_rollback            = false;
    bool passed_watchdog_quar             = false;
    bool passed_rank_pool_race            = false;
    bool passed_rank_pool_throw           = false;
    bool passed_malformed_watchdog        = false;
    bool passed_poison_inline             = false;
    bool passed_owned_ptr_tables          = false;
    bool passed_rank_bind_rollback        = false;
    bool passed_rank_running_join         = false;
    bool passed_host_running_join         = false;
    bool passed_supervisor_escalate       = false;
    bool passed_r37_infra_pre_run         = false;
    bool passed_r37_infra_post_run        = false;
    bool passed_a01_supervisor_pre_pub    = false;
    bool passed_a01_hook_lockfree         = false;
};
TpInternalPoolTestReport tp_run_internal_pool_selftests();

// Convenience utility: allocate/copy/free device FP32 buffers for standalone callers/tests
// without requiring vendor headers in plain .cpp files.
void *tp_dev_alloc(int device_id, size_t bytes);
void  tp_dev_free(int device_id, void *ptr);
void  tp_copy_h2d(int device_id, void *dst, const void *src, size_t bytes);
void  tp_copy_d2h(int device_id, void *dst, const void *src, size_t bytes);

// Asymmetric 4-GPU 0-PCIe NVLink Gateway topology (e.g. 2x NVLink V100 + 2x PCIe TITAN RTX).
// When full_p2p is false on a 4-GPU system that still has a bidirectional P2P/NVLink pair,
// the wider-PCIe GPU in the pair acts as the Gateway (nv_gw) and its NVLink peer acts as a
// zero-PCIe Client (nv_cl), reducing PCIe host-mapped AllReduce participants from 4 to 3.
struct NvlinkGatewayTopology {
    bool valid = false;
    int  nv_gw = -1;  // NVLink Gateway rank (handles PCIe 3-way host-mapped 1-barrier sum)
    int  nv_cl = -1;  // NVLink Client rank (0-PCIe traffic: exchanges only over NVLink P2P with nv_gw)
    int  nv_p0 = -1;  // First PCIe-only rank
    int  nv_p1 = -1;  // Second PCIe-only rank
};

// Detects an asymmetric 4-GPU NVLink Gateway topology from an n_ranks x n_ranks P2P adjacency
// matrix (row-major, non-zero means bidirectional/directed peer access). Optional pcie_widths[4]
// selects the wider PCIe link as nv_gw when both ranks have different link widths.
inline NvlinkGatewayTopology tp_detect_nvgw_4gpu(int n_ranks, const uint8_t *p2p_matrix,
                                                 const int *pcie_widths = nullptr) {
    NvlinkGatewayTopology topo{};
    if (n_ranks != 4 || p2p_matrix == nullptr) return topo;

    int bi_pairs = 0;
    int pair_a = -1, pair_b = -1;
    for (int i = 0; i < 4; ++i) {
        for (int j = i + 1; j < 4; ++j) {
            const bool ij = p2p_matrix[static_cast<size_t>(i) * 4u + static_cast<size_t>(j)] != 0u;
            const bool ji = p2p_matrix[static_cast<size_t>(j) * 4u + static_cast<size_t>(i)] != 0u;
            if (ij && ji) {
                ++bi_pairs;
                if (pair_a < 0) {
                    pair_a = i;
                    pair_b = j;
                }
            }
        }
    }
    if (bi_pairs == 0 || bi_pairs >= 6 || pair_a < 0 || pair_b < 0) return topo;

    int gw = pair_a;
    int cl = pair_b;
    if (pcie_widths != nullptr && pcie_widths[pair_b] > pcie_widths[pair_a]) {
        gw = pair_b;
        cl = pair_a;
    }

    int p_idx = 0;
    int p_ranks[2] = {-1, -1};
    for (int r = 0; r < 4; ++r) {
        if (r != gw && r != cl && p_idx < 2) {
            p_ranks[p_idx++] = r;
        }
    }
    if (p_idx != 2) return topo;

    topo.valid = true;
    topo.nv_gw = gw;
    topo.nv_cl = cl;
    topo.nv_p0 = p_ranks[0];
    topo.nv_p1 = p_ranks[1];
    return topo;
}

// Returns true when MAYA_TP_AR_NVGW is enabled (1 / true / on / auto).
inline bool tp_nvgw_env_enabled() {
    const char *e = std::getenv("MAYA_TP_AR_NVGW");
    if (!e || !*e) return true;  // auto-detect asymmetric 4-GPU NVLink pairs by default
    return (e[0] == '1' || e[0] == 't' || e[0] == 'T' || e[0] == 'a' || e[0] == 'A');
}

// Parameters for the 128-bit uint4 1-barrier 0-PCIe NVLink Gateway 4-GPU BF16 AllReduce kernel.
struct Nvgw1Bar4GpuArgs {
    float    *x          = nullptr;  // [n_floats] rank-local FP32 buffer (in-place)
    uint32_t  n_floats   = 0;        // must be a multiple of 8 for 128-bit uint4 BF16 packing
    uint16_t *h_rows     = nullptr;  // [3][slots][h_stride_bf16] host-mapped BF16 rows for {p0,p1,gw}
    uint32_t *h_flags    = nullptr;  // [3][slots][blocks][8] 64B-strided host-mapped release flags
    uint32_t  h_stride   = 0;        // stride in uint16_t (BF16) elements per row
    uint16_t *nv_in      = nullptr;  // NVLink P2P BF16 staging buffer on nv_gw (written by nv_cl)
    uint16_t *nv_out     = nullptr;  // NVLink P2P BF16 result buffer on nv_cl (written by nv_gw)
    uint32_t *nv_flag_in = nullptr;  // [blocks] NVLink P2P flag on nv_gw (signaled by nv_cl)
    uint32_t *nv_flag_out= nullptr;  // [blocks] NVLink P2P flag on nv_cl (signaled by nv_gw)
    NvlinkGatewayTopology topo{};
    int       rank       = 0;
    int       slot       = 0;
    int       slots      = 2;
    uint32_t  seq        = 1;
    int       blocks     = 16;
};

// Launches the 128-bit uint4 1-barrier 0-PCIe NVLink Gateway 4-GPU AllReduce kernel on `stream`
// (CUDA builds only; returns false if unsupported or invalid arguments).
bool tp_launch_nvgw_1bar_4gpu_bf16(const Nvgw1Bar4GpuArgs &args, void *stream);

}  // namespace maya::tp
