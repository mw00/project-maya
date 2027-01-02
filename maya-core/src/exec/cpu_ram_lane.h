// Spec: docs/maya-core/spec/modules.md
// SPDX-License-Identifier: Apache-2.0
// Project Maya - Maya-Core
//
// cpu_ram_lane.h - CPU-assisted RAM expert execution lane for discrete GPUs
// (8 GB + 32 GB / single-card rigs). Executes cold RAM-tier experts on CPU
// AVX2/AVX-512 SIMD (q4::cpu::default_lane) via the #2113 thread-safe
// ExpertWorkerPool overlapped with VRAM-tier GPU execution, avoiding slow PCIe
// weight reads while preserving deterministic parity (cos >= 0.99999) and
// dynamic VRAM promotion via ExpertPool (#2166 per-device swap event fence).
#pragma once

#include "cpu/q4_cpu.h"
#include "cpu/q4_cpu_hybrid_sprint.h"
#include "q4_dev.h"
#include "q4_os.h"
#include "src/exec/expert_pool.h"

#include <atomic>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

namespace maya::exec {

enum class MoEActKind : uint8_t {
    SwiGLU       = 0,  // silu(gate) * up (with optional asymmetric swiglu_clamp > 0)
    Relu2Clamped = 1,  // (max(cap * tanh(up / cap), 0))^2 (single up tensor)
    SiTU         = 2,  // (gate_cap * tanh(g/gate_cap) * sigmoid(g)) * (up_cap * tanh(u/up_cap))
};

struct CpuRamLaneStats {
    uint64_t    total_steps          = 0;
    uint64_t    gpu_only_steps       = 0;
    uint64_t    hybrid_steps         = 0;
    uint64_t    row_parallel_steps   = 0;
    uint64_t    group_parallel_steps = 0;
    uint64_t    gpu_expert_evals     = 0;
    uint64_t    cpu_expert_evals     = 0;
    uint64_t    promotions           = 0;
    int         numa_nodes           = 1;
    int         pinned_workers       = 0;
    std::string simd_lane;
};

// Lightweight host-side descriptor for one EXL3 trellis matrix piece (mmap'd or NUMA RAM).
struct Exl3TrellisPieceRef {
    const uint8_t  *trellis      = nullptr;
    const uint16_t *suh          = nullptr;
    const uint16_t *svh          = nullptr;
    uint32_t        n_in         = 0;
    uint32_t        n_out        = 0;
    uint32_t        k2           = 7;
    uint8_t         codebook     = 2;
    // Optional NUMA column-split anonymous RAM backing (part 0 on node 0, part 1 on node 1).
    const uint8_t  *numa_part[2] = {nullptr, nullptr};
    uint32_t        numa_tc0[2]  = {0, 0};  // output 16-column tile start
    uint32_t        numa_tcn[2]  = {0, 0};  // output 16-column tile count
    uint8_t         numa_parts   = 0;       // 0 = direct trellis pointer, 1 or 2 = NUMA RAM parts
};

// One cold routed EXL3 expert scheduled on the NUMA-pinned CPU SIMD lane.
struct Exl3CpuExpertTask {
    uint32_t                             expert_id = 0;
    Exl3TrellisPieceRef                  w1{};  // gate [E -> NFF]
    Exl3TrellisPieceRef                  w3{};  // up   [E -> NFF]
    Exl3TrellisPieceRef                  w2{};  // down [NFF -> E]
    std::vector<std::pair<uint32_t, float>> token_weights;  // (token_idx, route_weight)
};

// Source descriptor for copying one cold EXL3 expert into NUMA-local anonymous RAM.
struct Exl3ColdExpertSpec {
    uint32_t            expert_id = 0;
    Exl3TrellisPieceRef w1{};
    Exl3TrellisPieceRef w3{};
    Exl3TrellisPieceRef w2{};
};

// Shared NUMA-column-split anonymous RAM backing for cold DS4 EXL3 experts.
// Copies cold experts out of NVMe mmap page cache into NUMA-bound hugepage arenas
// (1.0x total RAM footprint via MADV_DONTNEED on copied mmap interiors), enabling
// 100% NUMA-local CPU SIMD execution AND zero-page-fault GPU cold-streaming slices.
class Exl3NumaColdStore {
public:
    Exl3NumaColdStore(uint32_t n_layers, uint32_t n_experts, int numa_nodes, uint64_t budget_bytes);
    ~Exl3NumaColdStore();

    Exl3NumaColdStore(const Exl3NumaColdStore &)            = delete;
    Exl3NumaColdStore &operator=(const Exl3NumaColdStore &) = delete;

    // Proactively releases clean per-node file cache (Linux make_numa_room) and pre-allocates +
    // first-touches NUMA-local 2 MB THP arenas strictly from local-socket workers before bulk copy.
    void prepare_numa_arenas(uint64_t node0_bytes, uint64_t node1_bytes, ExpertWorkerPool *pool = nullptr);

    // Copies any not-yet-resident experts in `specs` for layer `il` into NUMA-bound RAM slabs
    // within `budget_bytes`. Safe to call concurrently across TP ranks; lock-free fast path
    // when all experts are already resident. Returns number of newly populated experts.
    size_t ensure_layer_experts(uint32_t il, const std::vector<Exl3ColdExpertSpec> &specs,
                                ExpertWorkerPool *pool = nullptr, bool release_mmap_pages = false);

    // Lock-free lookup of a stored expert matrix (mat_idx: 0=w1, 1=w3, 2=w2).
    // Returns true and populates `out` (including NUMA column-split pointers) if resident.
    bool lookup_piece(uint32_t il, uint32_t eid, uint32_t mat_idx, Exl3TrellisPieceRef &out) const noexcept;

    // Lock-free slice extraction from NUMA RAM into caller-provided staging buffers for
    // GPU cold-streaming or promotion (zero NVMe page faults).
    bool copy_piece_slice(uint32_t il, uint32_t eid, uint32_t mat_idx,
                          uint32_t k_off, uint32_t k_len, uint32_t n_off, uint32_t n_len,
                          uint8_t *dst_trellis, uint16_t *dst_suh, uint16_t *dst_svh) const noexcept;

    uint64_t used_bytes() const noexcept { return used_bytes_.load(std::memory_order_relaxed); }
    uint64_t budget_bytes() const noexcept { return budget_bytes_; }
    uint64_t remaining_capacity_bytes() const noexcept;
    uint64_t stored_experts() const noexcept { return stored_experts_.load(std::memory_order_relaxed); }
    int      numa_parts() const noexcept { return n_parts_; }
    uint32_t n_layers() const noexcept { return n_layers_; }
    uint32_t n_experts() const noexcept { return n_experts_; }

private:
    struct StoredMat {
        const uint8_t  *part_trellis[2] = {nullptr, nullptr};
        uint32_t        part_tc0[2]     = {0, 0};
        uint32_t        part_tcn[2]     = {0, 0};
        const uint16_t *suh             = nullptr;
        const uint16_t *svh             = nullptr;
        uint32_t        n_in            = 0;
        uint32_t        n_out           = 0;
        uint32_t        k2              = 0;
        uint8_t         codebook        = 0;
        uint8_t         n_parts         = 0;
    };
    struct StoredExpert {
        StoredMat mats[3]{};
    };
    struct ArenaChunk {
        q4::os::host_buffer buf;
        size_t              used = 0;
    };

    uint8_t *alloc_from_arena_locked(int node, size_t nbytes, size_t align = 64u);

    uint32_t n_layers_     = 0;
    uint32_t n_experts_    = 0;
    int      n_parts_      = 1;
    uint64_t budget_bytes_ = 0;
    size_t   chunk_bytes_  = 64ull << 20;

    std::atomic<uint64_t> used_bytes_{0};
    std::atomic<uint64_t> stored_experts_{0};
    std::unique_ptr<std::atomic<const StoredExpert *>[]> slots_;

    mutable std::mutex                          mtx_;
    std::mutex                                  copy_mtx_;
    std::vector<uint8_t>                        claimed_;
    std::vector<ArenaChunk>                     arenas_[2];
    size_t                                      arena_cursor_[2] = {0u, 0u};
    std::vector<std::unique_ptr<StoredExpert>>  owned_nodes_;
};

struct HybridMoEArgs {
    uint32_t       group           = 0;
    // Tensor indices within ExpertPool group:
    //   - SwiGLU / SiTU split: gate_idx, up_idx, down_idx (merged_gu == false)
    //   - SwiGLU / SiTU merged: gate_idx (holds [2*NFF, E]), down_idx (merged_gu == true)
    //   - Relu2Clamped: up_idx (holds [NFF, E]), down_idx (gate_idx ignored)
    uint32_t       gate_idx        = 0;
    uint32_t       up_idx          = 1;
    uint32_t       down_idx        = 2;
    bool           merged_gu       = false;
    MoEActKind     act             = MoEActKind::SwiGLU;
    float          swiglu_clamp    = 0.0f;   // >0: g = min(g, lim), u = clamp(u, -lim, lim) (glm53/ds4/hy4)
    float          gate_cap        = 15.0f;  // SiTU gate_cap or Relu2 clamp cap
    float          up_cap          = 15.0f;  // SiTU up_cap
    int32_t        T               = 1;
    int32_t        E               = 0;
    int32_t        NFF             = 0;
    int32_t        k_used          = 0;
    const float   *d_x             = nullptr;  // [T, E] input on GPU
    const float   *h_x_pre         = nullptr;  // optional [T, E] host input already copied/synced by caller (skips D2H+sync)
    const int32_t *h_sel           = nullptr;  // [T * k_used] expert IDs on host
    const float   *h_wts           = nullptr;  // [T * k_used] routing weights on host
    const float   *h_scale_g       = nullptr;  // optional per-expert gate scale [n_expert] (ik2)
    const float   *h_scale_u       = nullptr;  // optional per-expert up scale [n_expert] (ik2)
    const float   *h_scale_d       = nullptr;  // optional per-expert down scale [n_expert] (ik2)
    const float   *d_shared_add    = nullptr;  // optional [T, E] shared expert partial on GPU to add to d_out
    float         *d_out           = nullptr;  // [T, E] output on GPU
    bool           allow_rebalance = true;
    uint32_t       max_swaps       = 2;
    uint64_t       min_lead        = 2;
    double         min_heat_margin = 2.0;
    // Optional batched GPU MoE callback for VRAM-resident experts (zero host syncs).
    // If d_sel_vram != nullptr, RAM-resident slots are masked to -1 (for T>8 prefill bucketing).
    std::function<void(int32_t *d_sel_vram)> gpu_vram_batch_fn;
    // True when gpu_vram_batch_fn initializes d_out (including d_shared_add fusion).
    bool           gpu_vram_inits_out           = false;
    // True when gpu_vram_batch_fn needs RAM slots masked to -1 in d_sel_vram for T > 8.
    bool           gpu_needs_masked_sel_prefill = false;
    // True when h_sel may contain -1 masked slots (e.g. remote TP/EP rank experts to skip).
    bool           allow_masked_sel             = false;
    // Optional per-slot CPU-vs-PCIe split override mask [T * k_used]: when non-null, slots
    // with cpu_only_mask[i] != 0 run on CPU SIMD while slots with cpu_only_mask[i] == 0 run
    // on GPU (VRAM or 2-bank async PCIe H2D staging).
    const uint8_t *cpu_only_mask                = nullptr;
    // Optional device pointer to selection indices [T * k_used] for staged GPU dispatch.
    const int32_t *d_sel                        = nullptr;
    // Optional multi-wave / 2-bank async DMA batch callback matching ExpertPool's
    // run_gpu_disk_staged_masked / run_gpu_dma_split contract.
    std::function<void(const int32_t *d_sel_use, const std::vector<q4_wdesc> &wdescs, bool accumulate)>
                   gpu_staged_batch_fn;
    // When true and gpu_staged_batch_fn is set, execute GPU-assigned RAM picks via
    // ExpertPool::run_gpu_dma_split overlapped with CpuRamExpertLane CPU execution.
    bool           use_gpu_dma_split            = false;
    // True when caller already synced `launch` after copying `h_x_pre`/`h_sel`/`h_wts`,
    // eliminating a redundant second host sync on `pending_launch_` when same ops/dev/queue.
    bool           caller_synced_launch         = false;
};

class CpuRamExpertLane {
public:
    explicit CpuRamExpertLane(int n_threads = 0, bool numa_pin = false);
    ~CpuRamExpertLane();

    CpuRamExpertLane(const CpuRamExpertLane &)            = delete;
    CpuRamExpertLane &operator=(const CpuRamExpertLane &) = delete;

    // Execute a routed MoE layer splitting VRAM experts (GPU) and RAM experts (CPU SIMD)
    // concurrently, accumulating both partials (+ optional d_shared_add) into args.d_out on GPU.
    // Thread-safe under concurrent callers.
    void execute(q4_dev_ops &ops, const q4_launch &launch, ExpertPool &pool, const HybridMoEArgs &args);

    // Pure host-side evaluation of RAM-tier experts in args.h_sel over h_x[T, E] -> h_out[T, E]
    // (adds into h_out). Completely lock-free across concurrent threads (--parallel / multi-GPU)
    // using per-call scratch and the #2113 thread-safe ExpertWorkerPool.
    uint64_t eval_cpu_experts_host(const ExpertPool &pool, const HybridMoEArgs &args,
                                   const float *h_x, float *h_out);

    // NUMA-pinned multi-threaded AVX2/AVX-512 evaluation of cold routed EXL3 trellis experts
    // over h_x[T, E] -> accumulates weighted outputs deterministically into h_out[T, E].
    // Uses multi-core K-tile splitting for small cold sets (T=1 decode) and expert-level
    // parallelism with batched M-token reuse for large cold sets (T>1 prefill).
    uint64_t eval_exl3_trellis_experts(const std::vector<Exl3CpuExpertTask> &tasks,
                                       const float *h_x, uint32_t T, uint32_t E, uint32_t NFF,
                                       float swiglu_limit, float *h_out);

    void release_device(q4_dev_ops &ops, int dev) noexcept;

    CpuRamLaneStats stats() const;
    const std::string &lane_name() const { return simd_lane_; }
    int n_threads() const { return n_threads_; }
    int numa_nodes() const noexcept { return worker_pool_ ? worker_pool_->numa_nodes() : 1; }
    int pinned_workers() const noexcept { return worker_pool_ ? worker_pool_->pinned_workers() : 0; }
    ExpertWorkerPool *worker_pool() const noexcept { return worker_pool_.get(); }

private:
    struct LocalScratch {
        std::vector<float> g;
        std::vector<float> u;
        std::vector<float> dn;
    };

    void ensure_gpu_scratch_locked(q4_dev_ops &ops, int dev, int32_t T, int32_t E, int32_t NFF);
    void ensure_sel_scratch_locked(q4_dev_ops &ops, int dev, size_t n_sel);
    void ensure_pinned_host_locked(q4_dev_ops &ops, int dev, size_t x_bytes, size_t sel_bytes);
    void eval_cpu_expert_into(const ExpertPool &pool, const HybridMoEArgs &args, uint32_t eid,
                              const float *x_row, float weight, LocalScratch &scr,
                              float *out_row, bool parallel_rows) const;
    void eval_cpu_expert_batch_into(const ExpertPool &pool, const HybridMoEArgs &args, uint32_t eid,
                                    const float *h_x_span, int32_t t0,
                                    const std::vector<std::pair<int32_t, float>> &tok_wt,
                                    LocalScratch &scr, float *out_rows) const;
    void matvec_parallel(const q4::cpu::wmat_view &w, const float *x, float *y, bool allow_parallel) const;

    const q4::cpu::lane               &lane_;
    int                                n_threads_ = 1;
    std::string                        simd_lane_;
    std::shared_ptr<ExpertWorkerPool>  worker_pool_;

    // #2113 Atomic telemetry counters (safe under concurrent --parallel / multi-GPU callers).
    std::atomic<uint64_t> total_steps_{0};
    std::atomic<uint64_t> gpu_only_steps_{0};
    std::atomic<uint64_t> hybrid_steps_{0};
    std::atomic<uint64_t> row_parallel_steps_{0};
    std::atomic<uint64_t> group_parallel_steps_{0};
    std::atomic<uint64_t> gpu_expert_evals_{0};
    std::atomic<uint64_t> cpu_expert_evals_{0};
    std::atomic<uint64_t> promotions_{0};

    // Protects reusable GPU scratch buffers & device execution state.
    mutable std::mutex gpu_exec_mtx_;
    // Buffer ownership (set only when scratch buffers are allocated/freed; never overwritten by queue tracking).
    q4_dev_ops        *buf_ops_          = nullptr;
    int                buf_dev_          = -1;
    // Pending GPU queue work tracking (independent of buffer ownership across handles/queues).
    q4_dev_ops        *pending_ops_        = nullptr;
    q4_launch          pending_launch_{};
    bool               has_pending_gpu_    = false;
    bool               h_pinned_in_flight_ = false;
    bool               pending_dirty_      = false;
    void              *d_g_              = nullptr;
    void              *d_u_              = nullptr;
    void              *d_tmp_            = nullptr;
    void              *d_cpu_part_       = nullptr;
    void              *d_sel_vram_       = nullptr;
    void              *h_x_pinned_       = nullptr;
    void              *h_acc_pinned_     = nullptr;
    void              *h_sel_pinned_     = nullptr;
    int32_t            cap_t_            = 0;
    int32_t            cap_e_            = 0;
    int32_t            cap_nff_          = 0;
    size_t             cap_sel_b_        = 0;
    size_t             cap_hx_b_         = 0;
    size_t             cap_hsel_b_       = 0;

    // Reusable grow-only host buffers for zero-alloc hybrid RAM-expert execution (guarded by gpu_exec_mtx_).
    std::vector<float> cpu_partials_;
    std::vector<float> cpu_gate_buf_;
    std::vector<float> cpu_up_buf_;
    std::vector<float> cpu_x_pack_;
    std::vector<q4::cpu::HybridActPack> cpu_up_packs_;
    std::vector<q4::cpu::HybridActPack> cpu_up_packs_alt_;
    std::vector<q4::cpu::HybridActPack> cpu_dn_packs_;
    std::unordered_map<const void *, int> ram_numa_cache_;

#ifdef _MSC_VER
#pragma warning(push)
#pragma warning(disable : 4324)
#endif
    struct alignas(64) PaddedAtomicInt {
        std::atomic<int> v{0};
    };
#ifdef _MSC_VER
#pragma warning(pop)
#endif

    // Reusable grow-only host scratch buffers for zero-alloc EXL3 trellis CPU lane (H42c3 / RC1 Flow DAG).
    std::mutex                         exl3_exec_mtx_;
    std::vector<float>                 exl3_xsb_;
    std::vector<float>                 exl3_acc_;
    std::vector<float>                 exl3_xhd_;
    std::vector<float>                 exl3_xsd_;
    std::vector<float>                 exl3_accd_;
    std::vector<float>                 exl3_out_;
    std::unique_ptr<PaddedAtomicInt[]> exl3_flow_cnt_;
    size_t                             exl3_flow_cnt_cap_ = 0u;
};

}  // namespace maya::exec
