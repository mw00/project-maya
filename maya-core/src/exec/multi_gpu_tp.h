// Spec: docs/maya-core/spec/modules.md
// SPDX-License-Identifier: Apache-2.0
// Spec: docs/maya-core/spec/backend-table.md
// Project Maya - Maya-Core
//
// multi_gpu_tp.h - Reusable intra-layer Tensor Parallel (TP=2/3/4/8) and asymmetric
// Lead+Helper multi-GPU execution primitives wired directly to TpA2aCommunicator
// (1-hop P2P BF16 AllReduce with automatic cross-device read-probe fallback to
// P2pA2aCopy / HostSummerBf16), TP graph coordination, replicated shared experts,
// and homogeneous head_tp with the mandatory DFly2.1 guard (012242b5).
#pragma once

#include "gpu/q4a_mm.h"
#include "include/maya/multi_gpu.h"
#include "multi_gpu_plan.h"
#include "q4_dev.h"
#include "step_graph.h"
#include "tp_allreduce_policy.h"

#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

namespace maya::exec {

class ExpertWorkerPool;
class TpWorkerPool;

const char *tp_allreduce_transport_name(TpAllReduceTransport t);
TpAllReduceTransport parse_tp_allreduce_transport(const std::string &name);

// Heterogeneous multi-GPU TP device-kind grouping (Blueprint Wave 2 / v1.2.48 ds4_tp_kind):
// Treats two GPUs whose total VRAM differs by <= 0.5% as the same kind (handles console/framebuffer
// reserve differences like 3 MiB on boot RTX 3090 without mixing 32 GB RTX 5090 + 48 GB RTX 8000).
constexpr double kTpKindShare = 0.005;

inline bool tp_same_kind(size_t total_a, size_t total_b) noexcept {
    const size_t hi = (total_a > total_b) ? total_a : total_b;
    const size_t lo = (total_a > total_b) ? total_b : total_a;
    if (hi == 0u) return true;
    return static_cast<double>(hi - lo) <= kTpKindShare * static_cast<double>(hi);
}

// Partition ordered device indices into homogeneous VRAM-tier TP groups within kTpKindShare (0.5%).
std::vector<std::vector<int>> partition_tp_device_groups(const std::vector<int> &devices,
                                                         const std::vector<uint64_t> &total_vram_bytes);

// Chunk AllReduce transport tiers (Blueprint Wave 2 / v1.2.48 ds4_ar_plan), including
// kDmaF16Zc (zero-copy FP16 DMA AllReduce up to DS4_AR_ZC = 4 ranks).
enum class ChunkArTransport : uint8_t {
    kNone        = 0,
    kPeer        = 1,
    kHost        = 2,
    kDmaF32      = 3,
    kDmaF16Zc    = 4,
    kDmaF16Stage = 5,
    kGeneric     = 6,
};

struct ChunkArConfig {
    int  nm          = 1;
    bool dma         = true;
    bool peer_arb_on = false;
    bool has_hred    = false;
    bool has_sums    = false;
    bool has_bflags  = false;
    bool ar_f16      = true;
    int  zc_max      = 4;
};

int              ds4_ar_zc_max_env() noexcept;
ChunkArTransport chunk_ar_transport(const ChunkArConfig &cfg) noexcept;
const char      *chunk_ar_transport_name(ChunkArTransport t) noexcept;
size_t           chunk_ar_scratch_raw_bytes(const ChunkArConfig &cfg, size_t n_floats) noexcept;
size_t           chunk_ar_slot_bytes(const ChunkArConfig &cfg, size_t n_floats) noexcept;
size_t           chunk_ar_reserve_bytes(const ChunkArConfig &cfg, size_t n_floats, int fd_slots) noexcept;

struct MultiGpuTpStats {
    uint64_t all_reduce_calls     = 0;
    uint64_t logical_collectives  = 0;
    uint64_t rank_submissions     = 0;
    uint64_t tp_a2a_calls         = 0;
    uint64_t peer_copies          = 0;
    uint64_t peer_bytes           = 0;
    uint64_t wire_bytes           = 0;
    uint64_t moe_steps            = 0;
    uint64_t lead_only_fast_hits  = 0;
    uint64_t parallel_moe_steps   = 0;
    uint64_t shared_expert_calls  = 0;
    uint64_t head_tp_calls        = 0;
    uint64_t graph_captures       = 0;
    uint64_t graph_replays        = 0;
    uint64_t graph_invalidations  = 0;
    uint64_t comm_destroy_failures = 0;
};

class TpGraphCoordinator;

// Reusable multi-GPU AllReduce communicator over q4_dev_ops (CUDA, HIP, SYCL, and CPU mock).
// Uses live TpA2aCommunicator 1-hop P2P BF16 AllReduce when supported by the backend
// (auto-probing cross-device P2P kernel reads and falling back to p2p-bf16-copy / host-bf16
// when P2P fails or MAYA_Q4_GPU_PEER=0), preserving fixed rank-order bit-identical summation.
// In repeatable mode, uses deterministic FP64 maya::multigpu::host_all_reduce.
class MultiGpuAllReduce {
public:
    MultiGpuAllReduce(q4_dev_ops &ops, std::vector<int> devices, int root_rank = 0, bool repeatable = false,
                      size_t max_floats = 0, TpAllReduceTransport preferred = TpAllReduceTransport::Auto);
    ~MultiGpuAllReduce();

    MultiGpuAllReduce(const MultiGpuAllReduce &) = delete;
    MultiGpuAllReduce &operator=(const MultiGpuAllReduce &) = delete;

    // Sum rank_bufs[r][0..n_floats) across all ranks in active_mask (empty => all ranks),
    // storing the sum into rank_bufs[root_rank] and optionally broadcasting to all ranks.
    void all_reduce_sum(const std::vector<float *> &rank_bufs, uint64_t n_floats, bool broadcast,
                        const std::vector<uint8_t> *active_mask = nullptr);

    // Fast preallocated double-buffered pinned host staging + deterministic AVX-512/AVX2/scalar
    // FP64 reduction (fixed ascending rank order 0..W-1, bit-identical to scalar double sum) with
    // async H2D broadcast and event-tracked bank reuse (zero blocking post-H2D ops_.sync()).
    void all_reduce_fp64_pinned(const std::vector<float *> &rank_bufs, uint64_t n_floats,
                                bool broadcast = true, ExpertWorkerPool *pool = nullptr);

    // Fast exact IEEE FP32 wire AllReduce (zero BF16 rounding, fixed ascending rank order 0..N-1,
    // zero host sync for n_floats <= 8192 when live fast-1k transport is available), seamlessly
    // falling back to all_reduce_fp64_pinned() for repeatable, non-broadcast, larger, or host-only runs.
    void all_reduce_fp32_fast(const std::vector<float *> &rank_bufs, uint64_t n_floats,
                              bool broadcast = true, ExpertWorkerPool *pool = nullptr);

    // Symmetric BF16 AllReduce with optional fused per-rank residual addition:
    //   rank_out[r] = sum_{p=0..N-1}(bf16(rank_in[p])) + (rank_residual ? rank_residual[r] : 0)
    // Produces bit-identical FP32 outputs across every rank.
    void all_reduce_bf16(const std::vector<const float *> &rank_in,
                         const std::vector<float *> &rank_out,
                         uint64_t n_floats,
                         const std::vector<const float *> &rank_residual = {},
                         bool sync_after = false);

    // Graph-cached BF16 AllReduce: captures and replays a multi-GPU P2P graph keyed by
    // (rank_in, rank_out, rank_residual, n_floats), falling back cleanly to eager all_reduce_bf16
    // whenever graph capture is unsupported or disabled.
    void all_reduce_bf16_graphed(const std::vector<const float *> &rank_in,
                                 const std::vector<float *> &rank_out,
                                 uint64_t n_floats,
                                 const std::vector<const float *> &rank_residual = {});

    // Capture a graph-safe multi-GPU P2P BF16 AllReduce via TpA2aCommunicator.
    // Returns >= 0 graph handle on success, or -1 if HostBf16 / non-P2P / unsupported.
    int capture_all_reduce(const std::vector<const float *> &rank_in,
                           const std::vector<float *> &rank_out,
                           uint64_t n_floats,
                           const std::vector<const float *> &rank_residual = {});

    void replay_captured(int graph_id);
    void free_captured(int graph_id);
    void sync_all();

    // True when single-kernel graph-capturable device-side P2P push-barrier AllReduce can run
    // inline on each rank's compute stream for `n_floats` elements (zero host sync / stream switch).
    // P1-11: declined whenever bounded completion / collective failure exit is required (default).
    bool supports_device_sync_rank(uint64_t n_floats) const;
    void set_require_bounded_completion(bool require) noexcept { require_bounded_completion_ = require; }
    bool requires_bounded_completion() const noexcept { return require_bounded_completion_; }

    // Extract the communicator generation encoded into a public graph handle returned by capture_all_reduce.
    static uint32_t graph_handle_generation(int graph_id) noexcept {
        return graph_id > 0 ? static_cast<uint32_t>((static_cast<uint32_t>(graph_id) >> 16) & 0x7fffu) : 0u;
    }

    // Enqueue single-kernel device-side P2P push-barrier BF16 AllReduce for `rank` directly on `l`'s
    // compute stream. All ranks 0..N-1 must execute matching calls concurrently.
    bool all_reduce_bf16_rank(size_t rank, const q4_launch &l, const float *in_ptr, float *out_ptr,
                              uint64_t n_floats, const float *residual_ptr = nullptr);

    // Same as all_reduce_bf16_rank with fused iHC post-norm scatter into `hc_streams`.
    bool all_reduce_bf16_rank_hc(size_t rank, const q4_launch &l, const float *in_ptr, float *out_ptr,
                                 uint64_t n_floats, float *hc_streams, const float *hc_post,
                                 const float *hc_norm_w, uint32_t hc_E, int32_t hc_count, float hc_eps);
    bool supports_graph_barrier(size_t *max_floats_out = nullptr) const;
    void graph_barrier_begin_step(uint32_t seq_stride);
    void graph_barrier_all_reduce_rank(int rank, const float *in_ptr, float *out_ptr, uint64_t n_floats,
                                       uint32_t seq_off, const float *residual_ptr = nullptr,
                                       bool capturing = false);
    void graph_barrier_commit_step_stats(bool from_graph_replay = false, uint32_t replayed_collectives = 0u,
                                         uint64_t replayed_floats_per_collective = 0u,
                                         uint64_t exact_total_floats = 0u);
    bool check_barrier_fault(uint32_t *seq_out = nullptr, uint32_t *rank_out = nullptr,
                             uint32_t *peer_out = nullptr, uint32_t *block_out = nullptr);

    // Zero-copy FP16 DMA AllReduce tier (kDmaF16Zc, up to DS4_AR_ZC = 4 ranks):
    // Transfers packed IEEE FP16 partials through persistent host_mapped zero-copy slabs
    // (2x less wire traffic than FP32, deterministic ascending rank sum), falling back cleanly
    // to exact FP32/BF16 host reduction when > zc_max ranks or host_mapped is unavailable.
    void all_reduce_f16_zc(const std::vector<const float *> &rank_in,
                           const std::vector<float *> &rank_out,
                           uint64_t n_floats,
                           const std::vector<const float *> &rank_residual = {});

    ChunkArTransport chunk_ar_transport_tier() const noexcept;

    TpAllReduceTransport effective_transport() const { return effective_transport_; }
    bool full_p2p_mesh() const { return full_p2p_; }
    bool using_tp_a2a() const { return comm_id_ >= 0; }
    size_t max_floats() const { return comm_max_floats_; }
    uint64_t comm_generation() const { return comm_generation_; }
    uint64_t lifetime_token() const noexcept { return lifetime_token_; }
    const MultiGpuTpStats &stats() const { return stats_; }
    int root_rank() const { return root_rank_; }
    const std::vector<int> &devices() const { return devices_; }

    // Process-wide immutable lifetime destroy observers (Finding 16: retire communicator-bound graphs on dtor).
    using DestroyObserverFn = void (*)(const MultiGpuAllReduce *) noexcept;
    static void register_destroy_observer(DestroyObserverFn fn) noexcept;

    // Global communicator lifetime counters (R1: prove zero orphan communicators on fallback).
    static uint64_t live_comm_count() noexcept;
    static uint64_t total_comms_created() noexcept;
    static uint64_t total_destroy_failures() noexcept;

    // Ensure communicator capacity covers `n_floats` before graph capture (P1-11).
    void ensure_capacity(size_t n_floats);

    // Non-owning invalidation observer hooks used by TpGraphCoordinator (P1-11, P1-20).
    // attach_graph_coordinator is fallible (propagates allocation failure so constructors never
    // leave an unregistered dangling comm_ pointer).
    void attach_graph_coordinator(TpGraphCoordinator *coord);
    void detach_graph_coordinator(TpGraphCoordinator *coord) noexcept;

private:
    void ensure_tp_comm(size_t n_floats);
    void destroy_tp_comm(bool rethrow_errors);
    void notify_coordinators_invalidating() noexcept;
    void run_cpu_bf16_host_summer(const std::vector<const float *> &rank_in,
                                  const std::vector<float *> &rank_out,
                                  uint64_t n_floats,
                                  const std::vector<const float *> &rank_residual,
                                  const std::vector<uint8_t> *active_mask,
                                  bool broadcast);
    void all_reduce_fp64_impl(const std::vector<float *> &rank_bufs, uint64_t n_floats,
                              bool broadcast, const std::vector<uint8_t> *active_mask,
                              ExpertWorkerPool *pool);
    bool ensure_fp64_pinned_pool(size_t n_floats);
    void wait_fp64_bank(size_t bank, bool rethrow_errors);
    void release_fp64_pinned_pool() noexcept;
    bool ensure_f16_zc_pool(size_t n_floats);
    void release_f16_zc_pool() noexcept;
    void reduce_fp64_parallel(const float *const *in_ptrs, size_t n_active, float *out,
                              size_t n_floats, ExpertWorkerPool *pool);

    q4_dev_ops            &ops_;
    std::vector<int>       devices_;
    int                    root_rank_           = 0;
    bool                   repeatable_          = false;
    TpAllReduceTransport   preferred_transport_ = TpAllReduceTransport::Auto;
    TpAllReduceTransport   effective_transport_ = TpAllReduceTransport::HostBf16;
    bool                   full_p2p_            = false;
    bool                   comm_probed_                = false;
    bool                   require_bounded_completion_ = true;
    int32_t                comm_id_                    = -1;
    size_t                 comm_max_floats_            = 0;
    uint64_t               comm_generation_            = 0;
    const uint64_t         lifetime_token_             = 0;
    uint32_t               next_graph_seq_             = 1;
    struct PublicGraphHandle {
        uint64_t comm_gen = 0;
        int32_t  raw_gid  = -1;
        uint64_t n_floats = 0;
        bool     live     = false;
    };
    std::unordered_map<int, PublicGraphHandle> graph_handles_;
    struct CachedArGraph {
        std::vector<const float *> rank_in;
        std::vector<float *>       rank_out;
        std::vector<const float *> rank_residual;
        uint64_t                   n_floats         = 0;
        uint64_t                   comm_gen         = 0;
        uint64_t                   instance_id      = 0;
        uint64_t                   direct_graph_gen = 0;
        uint64_t                   rs_graph_gen     = 0;
        uint64_t                   scratch_gen      = 0;
        int                        graph_id         = -1;
    };
    std::vector<CachedArGraph> cached_ar_graphs_;
    bool                       cached_ar_graph_disarmed_ = false;
    std::vector<std::vector<float>>    h_partials_;
    std::vector<std::vector<uint16_t>> h_bf16_partials_;
    std::vector<uint16_t>              h_bf16_reduced_;
    std::vector<float>                 h_reduced_;
    std::vector<float>                 h_res_tmp_;
    struct Fp64PinnedBank {
        std::vector<float *> h_in;
        float               *h_out = nullptr;
        std::vector<int>     ev_h2d;
        std::vector<uint8_t> has_ev;
    };
    Fp64PinnedBank                     fp64_banks_[2]{};
    size_t                             fp64_cap_floats_      = 0u;
    uint32_t                           fp64_bank_            = 0u;
    bool                               fp64_pinned_disabled_ = false;
    std::vector<uint16_t *>            f16_zc_in_;
    uint16_t                          *f16_zc_out_           = nullptr;
    size_t                             f16_zc_cap_floats_    = 0u;
    bool                               f16_zc_disabled_      = false;
    std::unique_ptr<TpWorkerPool>      fp64_reduce_pool_;
    struct alignas(64) RankAcctDelta {
        uint64_t eager_submissions   = 0;
        uint64_t capture_submissions = 0;
        uint64_t eager_wire_bytes    = 0;
        uint8_t  pad_[40]{};
    };
    std::vector<RankAcctDelta>         rank_acct_;
    std::vector<TpGraphCoordinator *>  coordinators_;
    MultiGpuTpStats        stats_{};
};

// Column-parallel sharded quantized linear across TP=2/3/4/8 GPUs
// (e.g. Attention Q/K/V, FFN Gate/Up, and homogeneous sharded LM head).
// Each rank r owns output rows [shard.begin, shard.end) -> 1/N weight VRAM.
class TpColumnParallelLinear {
public:
    TpColumnParallelLinear(q4_dev_ops &ops, std::vector<int> devices, uint32_t wtype, int32_t n_in, int32_t n_out,
                           bool repeatable = false);
    // Custom/asymmetric shard plan overload (e.g. capability-derived 2:1 BW-weighted TP).
    TpColumnParallelLinear(q4_dev_ops &ops, std::vector<int> devices, uint32_t wtype, int32_t n_in, int32_t n_out,
                           const maya::multigpu::tp_plan &custom_plan, bool repeatable = false);
    ~TpColumnParallelLinear();

    TpColumnParallelLinear(const TpColumnParallelLinear &) = delete;
    TpColumnParallelLinear &operator=(const TpColumnParallelLinear &) = delete;

    // Upload an [n_out, n_in] weight matrix sharded contiguously across ranks along n_out.
    void upload_column_parallel(const uint8_t *host_weight, uint64_t row_bytes);

    // Run parallel local GEMV/GEMM across all TP ranks; rank_outs[r] receives [T, local_n_out].
    void forward_sharded(const std::vector<const float *> &rank_xs, const std::vector<float *> &rank_outs, int32_t T);

    // Run parallel local GEMV/GEMM and gather full [T, n_out] FP32 output on host.
    void forward_gather(const std::vector<const float *> &rank_xs, int32_t T, std::vector<float> &host_out);

    // Compute exact global greedy argmax for T=1 across sharded output rows with O(N) D2H.
    uint32_t forward_argmax(const std::vector<const float *> &rank_xs);

    const maya::multigpu::tp_plan &shard_plan() const { return plan_; }
    uint64_t rank_vram_bytes(size_t rank) const { return rank < rank_vram_.size() ? rank_vram_[rank] : 0ull; }
    uint64_t total_vram_bytes() const;

private:
    void ensure_scratch(size_t r, int32_t T);

    q4_dev_ops             &ops_;
    std::vector<int>        devices_;
    uint32_t                wtype_      = 0;
    int32_t                 n_in_       = 0;
    int32_t                 n_out_      = 0;
    uint64_t                row_bytes_  = 0;
    bool                    repeatable_ = false;
    maya::multigpu::tp_plan plan_;
    std::vector<void *>     d_weights_;
    std::vector<void *>     d_scratch_;
    std::vector<int32_t>    scratch_t_cap_;
    std::vector<uint64_t>   rank_vram_;
};

// Row-parallel sharded quantized linear block across TP=2/3/4/8 GPUs
// (e.g. Attention O-proj or FFN Down) wired directly to MultiGpuAllReduce (TpA2aCommunicator).
class TpRowParallelLinear {
public:
    TpRowParallelLinear(q4_dev_ops &ops, std::vector<int> devices, uint32_t wtype, int32_t n_in, int32_t n_out,
                        bool repeatable = false, TpAllReduceTransport transport = TpAllReduceTransport::Auto);
    ~TpRowParallelLinear();

    TpRowParallelLinear(const TpRowParallelLinear &) = delete;
    TpRowParallelLinear &operator=(const TpRowParallelLinear &) = delete;

    // Upload a row-sharded [n_out, n_in] weight matrix split across ranks along n_in (row-parallel)
    // where each rank r owns contiguous input columns [shard.begin, shard.end) -> partial [T, n_out].
    // NOTE: Requires column-block-aligned shards (e.g. multiple of 32 for Q8_0, 64 for NVFP4/MXFP4).
    void upload_row_parallel(const uint8_t *host_weight, uint64_t full_row_bytes, uint32_t block_elems);

    // Upload a row-sharded [n_out, n_in] weight matrix using an explicit shared producer tp_plan
    // (e.g. from TpColumnParallelLinear::shard_plan() or plan_bw_weighted_tp()), validating block
    // alignment and quant byte ranges so column and row operators share one exact partition (P1-04).
    void upload_row_parallel(const uint8_t *host_weight, uint64_t full_row_bytes, uint32_t block_elems,
                             const maya::multigpu::tp_plan &custom_plan);

    // Validate that this row operator's [begin, end) shard ranges match a producer column plan
    // identically on every rank before launch (P1-04).
    void validate_producer_plan(const maya::multigpu::tp_plan &producer_plan) const;

    // Run parallel GEMV/GEMM across all TP ranks and all-reduce into rank_outs[0] (and broadcast if true).
    // rank_xs[r] holds local input shard [T, local_n_in] on devices_[r].
    // When producer_plan != nullptr, validates identical column/row ranges on every rank before launch.
    void forward(const std::vector<const float *> &rank_xs, const std::vector<float *> &rank_outs, int32_t T,
                 bool broadcast = true, const maya::multigpu::tp_plan *producer_plan = nullptr);

    const maya::multigpu::tp_plan &shard_plan() const { return plan_; }
    uint64_t rank_vram_bytes(size_t rank) const { return rank < rank_vram_.size() ? rank_vram_[rank] : 0ull; }
    uint64_t total_vram_bytes() const;
    TpAllReduceTransport effective_transport() const { return comm_.effective_transport(); }
    const MultiGpuTpStats &stats() const { return comm_.stats(); }

private:
    q4_dev_ops             &ops_;
    std::vector<int>        devices_;
    uint32_t                wtype_      = 0;
    int32_t                 n_in_       = 0;
    int32_t                 n_out_      = 0;
    bool                    repeatable_ = false;
    maya::multigpu::tp_plan plan_;
    std::vector<void *>     d_weights_;
    std::vector<uint64_t>   local_row_bytes_;
    std::vector<uint64_t>   rank_vram_;
    MultiGpuAllReduce       comm_;
};

// Replicated Shared Expert (plus replicated norm/router policy) across TP=2/3/4/8 ranks.
// Every rank stores an identical copy of gate/up/down and executes locally with ZERO AllReduce
// and ZERO peer copies, matching the TP invariant for shared experts, norms, and routers.
class TpReplicatedSharedExpert {
public:
    TpReplicatedSharedExpert(q4_dev_ops &ops, std::vector<int> devices, uint32_t wtype, int32_t n_embd, int32_t n_sff,
                             bool repeatable = false);
    ~TpReplicatedSharedExpert();

    TpReplicatedSharedExpert(const TpReplicatedSharedExpert &) = delete;
    TpReplicatedSharedExpert &operator=(const TpReplicatedSharedExpert &) = delete;

    void upload(const uint8_t *host_gate, const uint8_t *host_up, const uint8_t *host_down,
                uint64_t up_row_bytes, uint64_t down_row_bytes);

    // Execute shared expert on every rank independently (zero peer traffic).
    // rank_xs[r]: [T, n_embd] on devices_[r]; rank_outs[r]: [T, n_embd] on devices_[r].
    // If add_to_out is true, adds shared expert output into rank_outs[r].
    void forward(const std::vector<const float *> &rank_xs, const std::vector<float *> &rank_outs, int32_t T,
                 bool add_to_out = false);

    uint64_t rank_vram_bytes(size_t rank) const { return rank < rank_vram_.size() ? rank_vram_[rank] : 0ull; }
    bool is_replicated_across_ranks() const;
    const MultiGpuTpStats &stats() const { return stats_; }

private:
    struct RankBufs {
        int     dev    = 0;
        void   *d_gate = nullptr;
        void   *d_up   = nullptr;
        void   *d_down = nullptr;
        void   *d_g    = nullptr;
        void   *d_u    = nullptr;
        void   *d_tmp  = nullptr;
        int32_t t_cap  = 0;
    };

    void ensure_scratch(size_t r, int32_t T);

    q4_dev_ops            &ops_;
    std::vector<RankBufs>  ranks_;
    uint32_t               wtype_      = 0;
    int32_t                E_          = 0;
    int32_t                NSFF_       = 0;
    uint64_t               up_rb_      = 0;
    uint64_t               dn_rb_      = 0;
    bool                   repeatable_ = false;
    std::vector<uint64_t>  rank_vram_;
    MultiGpuTpStats        stats_{};
};

// Homogeneous sharded LM Head (head_tp) with mandatory DFly2.1 guard (012242b5).
// When homogeneous TP is active and DFly2.1 does NOT share target lm_head, shards out_w
// across all TP ranks via TpColumnParallelLinear (~1/N VRAM). When guarded by DFly2.1
// (or heterogeneous), keeps the full LM head replicated on rank 0 for df.snap parity.
class TpHeadShard {
public:
    TpHeadShard(q4_dev_ops &ops, std::vector<int> devices, uint32_t wtype, int32_t n_embd, int32_t n_vocab,
                const HeadTpDecision &decision, bool repeatable = false);
    ~TpHeadShard();

    TpHeadShard(const TpHeadShard &) = delete;
    TpHeadShard &operator=(const TpHeadShard &) = delete;

    void upload(const uint8_t *host_lm_head, uint64_t row_bytes);

    // Compute full [T, n_vocab] logits on host (sharded across ranks if head_tp, else rank 0).
    void forward_logits(const std::vector<const float *> &rank_hidden, int32_t T, std::vector<float> &logits_out);

    // Compute greedy argmax for T=1 (sharded across ranks if head_tp, else rank 0).
    uint32_t forward_argmax(const std::vector<const float *> &rank_hidden);

    const HeadTpDecision &decision() const { return decision_; }
    bool head_tp_enabled() const { return decision_.enabled; }
    bool guarded_by_dfly2() const { return decision_.guarded_by_dfly2; }
    uint64_t rank_vram_bytes(size_t rank) const;
    const MultiGpuTpStats &stats() const { return stats_; }

private:
    q4_dev_ops                               &ops_;
    std::vector<int>                          devices_;
    uint32_t                                  wtype_      = 0;
    int32_t                                   E_          = 0;
    int32_t                                   V_          = 0;
    uint64_t                                  row_bytes_  = 0;
    HeadTpDecision                            decision_;
    bool                                      repeatable_ = false;
    std::unique_ptr<TpColumnParallelLinear>   sharded_;
    void                                     *d_full_head_   = nullptr;
    void                                     *d_full_logits_ = nullptr;
    int32_t                                   full_t_cap_    = 0;
    uint64_t                                  full_vram_     = 0;
    MultiGpuTpStats                           stats_{};
};

// Sharded MoE Layer supporting BOTH homogeneous TP=2/3/4/8 and asymmetric Lead+Helper topologies.
// Each GPU stores ONLY the experts assigned to it by ep_plan (1/N VRAM in TP; hot-slice on Lead
// and cold-slice on Helper in Lead+Helper), using MultiGpuAllReduce (TpA2aCommunicator).
class TpMoELayer {
public:
    TpMoELayer(q4_dev_ops &ops, std::vector<int> devices, const maya::multigpu::ep_plan &ep, int lead_rank,
               uint32_t wtype, int32_t n_embd, int32_t n_ff, bool repeatable = false,
               float swiglu_limit = 0.0f, TpAllReduceTransport transport = TpAllReduceTransport::Auto);
    ~TpMoELayer();

    TpMoELayer(const TpMoELayer &) = delete;
    TpMoELayer &operator=(const TpMoELayer &) = delete;

    // Upload expert tensors [n_expert][n_ff, n_embd] (gate, up) and [n_expert][n_embd, n_ff] (down).
    // Only experts owned by rank r are allocated/uploaded to devices_[r].
    void upload_experts(const uint8_t *host_gate, const uint8_t *host_up, const uint8_t *host_down,
                        uint64_t up_row_bytes, uint64_t down_row_bytes);

    // Execute routed MoE layer for T tokens, top-k active experts per token.
    // d_x_lead: [T, n_embd] on lead GPU; sel: host [T * k]; wts: host [T * k];
    // d_out_lead: [T, n_embd] output on lead GPU.
    // Fast-hit path: if all selected experts reside on lead GPU, performs ZERO peer copies!
    void forward(const float *d_x_lead, int32_t T, int32_t k_used, const int32_t *sel, const float *wts,
                 float *d_out_lead);

    uint64_t rank_vram_bytes(size_t rank) const { return rank < rank_vram_.size() ? rank_vram_[rank] : 0ull; }
    uint64_t total_vram_bytes() const;
    TpAllReduceTransport effective_transport() const { return comm_.effective_transport(); }
    const MultiGpuTpStats &stats() const { return stats_; }

private:
    struct RankState {
        int                   dev = 0;
        std::vector<uint32_t> local_eids;          // global expert id for each local slot
        std::vector<int32_t>  global_to_local;     // [n_expert] -> local slot or -1
        void                 *d_gate = nullptr;
        void                 *d_up   = nullptr;
        void                 *d_down = nullptr;
        void                 *d_x    = nullptr;    // [T_cap, n_embd] peer-received input (non-lead)
        void                 *d_g    = nullptr;    // [T_cap, n_ff]
        void                 *d_u    = nullptr;    // [T_cap, n_ff]
        void                 *d_tmp  = nullptr;    // [T_cap, n_embd]
        void                 *d_acc  = nullptr;    // [T_cap, n_embd] partial sum on this rank
        int32_t               t_cap  = 0;
    };

    void ensure_scratch(size_t r, int32_t T);

    q4_dev_ops              &ops_;
    std::vector<int>         devices_;
    maya::multigpu::ep_plan  ep_;
    int                      lead_rank_  = 0;
    uint32_t                 wtype_      = 0;
    int32_t                  E_          = 0;
    int32_t                  NFF_        = 0;
    uint64_t                 up_rb_      = 0;
    uint64_t                 dn_rb_      = 0;
    uint64_t                 up_eb_      = 0;
    uint64_t                 dn_eb_      = 0;
    bool                     repeatable_ = false;
    float                    swiglu_limit_ = 0.0f;
    std::vector<RankState>   ranks_;
    std::vector<uint64_t>    rank_vram_;
    MultiGpuAllReduce        comm_;
    MultiGpuTpStats          stats_{};
};

// Coordinated per-rank TP Graph capture, replay & KV-grow/generation invalidation manager.
// Captures per-rank compute sub-graphs alongside TpA2aCommunicator's graph-safe P2P AllReduce
// and invalidates every rank + communicator graph atomically on KV grow or generation change.
class TpGraphCoordinator {
public:
    using RankEmitFn = std::function<void(size_t rank, const q4_launch &launch)>;

    TpGraphCoordinator(q4_dev_ops &ops, std::vector<int> devices, MultiGpuAllReduce *comm = nullptr,
                       bool enabled = true);
    ~TpGraphCoordinator();

    TpGraphCoordinator(const TpGraphCoordinator &) = delete;
    TpGraphCoordinator &operator=(const TpGraphCoordinator &) = delete;

    void set_enabled(bool enable);
    bool enabled() const { return enabled_ && all_dev_graphs_; }

    // Bump generation and invalidate all captured per-rank + communicator graphs
    // (called on KV grow, reset, slot switch, window_keep, or DFly2.1 snap change).
    void invalidate() noexcept;
    void bump_generation() noexcept;
    uint64_t generation() const { return generation_; }

    // Run one coordinated TP step:
    //   1. Per-rank compute (captured into per-rank CUDA/HIP graphs when key is stable)
    //   2. Optional graph-safe TpA2aCommunicator AllReduce (captured/replayed when P2P mesh active)
    // Automatically invalidates and re-captures when key changes (e.g. kv_cap growth).
    void run_step(const StepGraphKey &key, bool can_capture, const RankEmitFn &emit_rank,
                  const std::vector<const float *> &ar_in = {},
                  const std::vector<float *> &ar_out = {},
                  uint64_t ar_n_floats = 0,
                  const std::vector<const float *> &ar_residual = {});

    bool has_captured_graphs() const { return captured_; }
    bool has_captured_allreduce() const { return ar_graph_id_ >= 0; }
    const MultiGpuTpStats &stats() const { return stats_; }

    // Called by MultiGpuAllReduce before destroying or growing its communicator (P1-11).
    void on_comm_invalidated(bool comm_destroying = false) noexcept;

private:
    q4_dev_ops         &ops_;
    std::vector<int>    devices_;
    MultiGpuAllReduce  *comm_            = nullptr;
    bool                comm_detached_   = false;
    bool                enabled_         = false;
    bool                all_dev_graphs_  = false;
    bool                captured_        = false;
    std::vector<int>    rank_graphs_;
    int                 ar_graph_id_     = -1;
    StepGraphKey        captured_key_{};
    uint64_t            captured_comm_gen_    = 0;
    bool                captured_want_ar_     = false;
    uint64_t            captured_ar_n_floats_ = 0;
    std::vector<const float *> captured_ar_in_;
    std::vector<float *>       captured_ar_out_;
    std::vector<const float *> captured_ar_residual_;
    uint64_t            generation_      = 0;
    MultiGpuTpStats     stats_{};
};

}  // namespace maya::exec
