// SPDX-License-Identifier: Apache-2.0
// Spec: docs/maya-core/spec/backend-table.md
// Project Maya - Maya-Core
//
// q4_dev.h - the device-neutral face of the GPU backends (docs/maya-core/GPU_DESIGN.md, sections 3.1, 3.2, 3.8 and
// 3.10). The schedule of a step (q4_dev_forward.cpp) is written once, against q4_dev_ops: devices, memory, copies,
// events and graphs, plus one method per kernel family of the design's section 4, each taking that family's argument
// struct (maya-core/gpu/q4a_*.h). The CUDA/HIP implementation is gpu/q4g_backend.cu over the device contexts of
// gpu/q4g_ctx.h (q4g_ops_base implements every method here except the kernel families); the SYCL one is
// sycl/q4s_backend.cpp over sycl/q4s_ctx.h (q4s_ops_base); the Metal one metal/q4m_backend.cpp over metal/q4m_ctx.h
// (q4m_ops_base). Every method is declared up front, so the work packages of
// the design's section 8 add kernel bodies and launchers without editing this header.
//
// Host code only: no CUDA, HIP or SYCL type appears here, and the argument structs are only named, so the file builds
// with the host compiler in q4_core as well as in every GPU compilation that includes it.

#pragma once

#include "q4_kv_config.h"
#include "q4_backend.h"   // q4::backend, q4::model, q4::error
#include "q4_gpu_caps.h"  // q4_gpu_caps, MAYA_Q4_GPU_SCALE, MAYA_Q4_GPU_N_SM_OVERRIDE

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <vector>

#include "src/backend/backend_abi.h"

struct q4_wdesc;

// Where an allocation lives.
enum class q4_mem : uint8_t {
    device,       // device memory
    host_pinned,  // page-locked host memory (step records, logits slots, upload staging)
    host_mapped,  // host memory the device reads directly (an integrated GPU's weights that do not fit, the RAM tier)
    host_registered,  // CUDA device alias of a registered host allocation, for streaming KV only
};

// Outcome reported by q4_dev_ops::release_checked when releasing device or pinned storage.
enum class q4_release_status : uint8_t {
    freed = 0,         // Released cleanly with no error.
    freed_with_error,  // Storage was definitely consumed/freed, then release reported an error.
    retained,          // Storage was NOT freed and remains live (safe to retry later).
    unknown,           // Release threw without proving whether storage was consumed (do not double-free).
};

// What the host knows about one device. The fields up to dot_i8 are the design's (3.1); the ones after are G1's.
struct q4_dev_info {
    int         index = 0;
    std::string backend, name, arch;  // "cuda" / "hip" / "sycl" / "metal" / "emu"; "sm_70", "gfx1151", "bmg_g21",
                                      // "apple9", "emu32"
    std::string pci;                  // "0000:01:00.0" when reported by runtime, else empty
    int         warp = 32, n_cu = 0;  // the sub-group width the kernels were built for (checked by the probe)
    uint64_t    mem_total = 0, mem_free = 0, max_alloc = 0;  // max_alloc: 4 GiB on Arc A, 2 GiB when not reported
    bool        integrated = false;                          // APU: host memory is device memory (unified-memory APU)
    bool        mma_f16 = false, mma_bf16 = false, dot_i8 = false;  // what the fast paths may use
    bool        graphs  = false;  // graph_begin / graph_end / graph_launch work; otherwise steps run eagerly (6.3)
    uint64_t    lds_max = 0;      // group-local memory a work-group may use, bytes
    int         cc          = 0;  // CUDA compute capability major * 10 + minor (0 off CUDA)
    uint64_t    smem_per_sm = 0;  // max shared memory per SM / CU, bytes
    uint64_t    smem_optin  = 0;  // max opt-in shared memory per work-group, bytes
    uint64_t    l2_bytes    = 0;  // L2 / LLC / MALL cache size, bytes (0 when unknown)
    double      measured_bw_gbps = 0.0;  // measured streaming read bandwidth in GB/s (heterogeneous multi-GPU; 0 when unmeasured)
    uint32_t    clock_khz        = 0;    // core boost clock in kHz (0 when unknown)
    q4_gpu_caps caps{};           // unified device capabilities and scaling switches
};

// The queue a call is ordered on: each device has two, in-order (CUDA/HIP streams, SYCL in-order queues).
enum : int {
    q4_queue_compute = 0,  // the step: record copy, kernels, logits copy
    q4_queue_copy    = 1,  // weight uploads and expert-tier copies
    q4_n_queues      = 2,
};

struct q4_launch {
    int dev   = 0;
    int queue = 0;  // q4_queue_compute or q4_queue_copy
    maya_dispatch_v1 mode{};
};

// Result of release_checked(), separating actual storage free from queue wait / async diagnostics.
struct q4_release_outcome {
    bool freed             = false;  // true iff p was null, already untracked, or native free succeeded
    bool had_error         = false;  // true iff any queue wait, native free, or async error occurred
    bool callback_invoked  = false;  // true iff native release already invoked an adopted reclaim callback
    bool ownership_unknown = false;  // true iff release threw without proving whether storage was freed

    q4_release_status status() const noexcept {
        if (freed) {
            return had_error ? q4_release_status::freed_with_error : q4_release_status::freed;
        }
        return ownership_unknown ? q4_release_status::unknown : q4_release_status::retained;
    }

    static q4_release_outcome from_status(q4_release_status st,
                                          bool cb_invoked = false) noexcept {
        switch (st) {
            case q4_release_status::freed:
                return {true, false, cb_invoked, false};
            case q4_release_status::freed_with_error:
                return {true, true, cb_invoked, false};
            case q4_release_status::retained:
                return {false, true, cb_invoked, false};
            case q4_release_status::unknown:
            default:
                return {false, true, cb_invoked, true};
        }
    }
};

// Every operation of a GPU backend. A device error throws q4::error naming the call, the code and (for a kernel
// family) the family. Copies, fills, kernels, event records and waits are asynchronous and ordered within their queue;
// the host learns that they are done through an event (event_done, q4_dev_wait). One thread drives an object.
class q4_dev_ops {
    // All partitions of a context see the first use of fast arithmetic, even
    // when a pipeline worker starts its own queue on a later partition.
    std::atomic<bool> used_fast_{false};
    std::atomic<bool> has_destroy_hook_{false};

    struct retained_release {
        int                dev            = 0;
        void *             ptr            = nullptr;
        q4_mem             kind           = q4_mem::device;
        maya_reclaim_cb_v1 on_reclaimed   = nullptr;
        void *             user           = nullptr;
        uint64_t           last_try_epoch = 0u;
    };
    mutable std::mutex            retained_mu_;
    std::vector<retained_release> retained_releases_;
    size_t                        retained_live_slots_ = 0u;
    size_t                        retained_inflight_   = 0u;
    uint64_t                      retained_epoch_      = 0u;
  protected:
    template <class Fn>
    void forward_retained_releases(Fn && fn) noexcept {
        std::lock_guard<std::mutex> lk(retained_mu_);
        size_t keep_n = 0u;
        for (size_t i = 0; i < retained_releases_.size(); ++i) {
            const retained_release & r = retained_releases_[i];
            if (r.ptr == nullptr) continue;
            if (fn(r.dev, r.ptr, r.kind, r.on_reclaimed, r.user)) {
                continue;
            }
            if (keep_n != i) {
                retained_releases_[keep_n] = r;
            }
            ++keep_n;
        }
        retained_releases_.resize(keep_n);
    }
  public:
    void select_class(q4_launch &l, uint32_t cls, bool enabled) {
        l.mode.fast_cls = cls;
        l.mode.fast = enabled;
        if (enabled && !l.mode.any_fast) used_fast_.store(true, std::memory_order_relaxed);
        l.mode.any_fast = enabled || used_fast_.load(std::memory_order_relaxed);
    }
    void begin_step(q4_launch &l) const {
        l.mode.any_fast = used_fast_.load(std::memory_order_relaxed);
    }
    using destroy_hook_fn = void (*)(const q4_dev_ops *) noexcept;
    static void register_destroy_hook(destroy_hook_fn fn) noexcept;
    void enable_destroy_hook() noexcept { has_destroy_hook_.store(true, std::memory_order_release); }
    virtual ~q4_dev_ops();
    // Null for in-process test doubles. A pack advertises each optional entry.
    virtual const maya_backend_ops_v1 *table() const { return nullptr; }
    virtual std::string fast_entries(int) const { return {}; }

    // Host-side test seam and canonical fallbacks. Only the C table crosses the pack boundary.
    virtual void fb(const q4_launch &, const q4a_fb &) { throw q4::error("missing support kernel"); }
    virtual uint32_t load_kernel_blob(int, const void *, size_t) { throw q4::error("no blob loader"); }
    virtual uint32_t get_kernel_fn(uint32_t, const char *, size_t) { throw q4::error("no blob symbols"); }
    virtual void launch_custom(const q4_launch &, uint32_t, uint32_t, uint32_t, const void *, size_t, uint32_t) {
        throw q4::error("no blob launcher");
    }
    virtual void reserve_fast(int, uint64_t) {}
    virtual void reserve_fitq(int, uint64_t) {}
    virtual void reserve_tc(int, const q4_tc_budget &) {}
    virtual void set_bp4_head(int, const uint8_t *, int32_t, float, void *) {}
    virtual uint64_t kernels2_launches() const { return 0; }
    virtual void mm_multi(const q4_launch &, const q4a_mm *, int);
    virtual void hc_combine_norm(const q4_launch &, const q4a_hc_combine &, const q4a_norm &);
    virtual bool shexp_gu_swiglu(const q4_launch &, const q4a_mm &, const q4a_mm &, float *) { return false; }
    virtual bool shexp_down_swiglu(const q4_launch &, const q4a_mm &, const float *, int32_t) { return false; }
    virtual bool shexp_pf_fused(const q4_launch &, const q4a_mm &, const q4a_mm &, const q4a_mm &) { return false; }
    virtual bool gdn_step_t1(const q4_launch &, const q4a_gdn &) { return false; }
    virtual bool gdn_conv_prep(const q4_launch &, const q4a_gdn &) { return false; }
    virtual bool gdn_pf_compact_ok(const q4_launch &, const q4a_gdn &) { return false; }
    virtual bool gdn_out_rot_mm(const q4_launch &, const q4a_gdn &, const q4a_mm &) { return false; }
    virtual bool embed_raw_supported(uint32_t) const { return false; }
    virtual bool embed_raw(const q4_launch &, const uint8_t *, uint32_t, uint64_t, int32_t, int32_t, int32_t,
                           float *) {
        return false;
    }
    virtual bool moe_pf_up(const q4_launch &, const q4a_moe &) { return false; }
    virtual bool moe_pf_up_bf16(const q4_launch &, const q4a_moe &) { return false; }
    virtual bool moe_pf_down_bf16(const q4_launch &, const q4a_moe &, bool /*gu_bf16*/, const q4a_fb & /*comb*/) {
        return false;
    }
    virtual bool hc_dec_fused_ok(const q4_launch &) { return false; }
    virtual bool hc_norm_down_inj(const q4_launch &, const q4a_norm & /*n*/, const q4a_mm & /*down*/,
                                  const q4a_mm & /*inj*/, float * /*rstd_out*/) {
        return false;
    }
    virtual bool hc_up_mix_recomp(const q4_launch &, const q4a_hc_mix & /*m*/, const float * /*res*/,
                                  const float * /*nw*/, int32_t /*w_groups*/, const float * /*rstd*/) {
        return false;
    }
    virtual bool fitq_moe_down_hc(const q4_launch &, const q4a_moe & /*a*/, const float * /*hc_inj*/) {
        return false;
    }
    virtual bool fitq_moe_down_hc_norm(const q4_launch &, const q4a_moe & /*a*/, const q4a_hc_combine & /*c*/,
                                       const q4a_norm & /*n*/) {
        return false;
    }
    virtual bool fitq_moe_down_split(const q4_launch &, const q4a_moe & /*a*/, int /*phase*/) { return false; }
    virtual bool window_commit(const q4_launch &, const q4a_win_commit & /*a*/) { return false; }

    // Canonical structural block fallbacks. Backends override these to
    // provide a nullable fast path; the base runs the CPU reference code.
    virtual void norm_rope_ext(const q4_launch & l, const maya_norm_rope_desc & a);
    virtual void epilogue_ext(const q4_launch & l, const maya_epilogue_desc & a);
    virtual void kda_ext(const q4_launch & l, const maya_kda_desc & a);
    virtual void mla_ext(const q4_launch & l, const maya_mla_desc & a);
    virtual void msa_ext(const q4_launch & l, const maya_msa_desc & a);
    virtual void swa_ext(const q4_launch & l, const maya_swa_desc & a);
    virtual void hc_stream_ext(const q4_launch & l, const maya_hc_stream_desc & a);
    virtual void kv_step_ext(const q4_launch & l, const maya_kv_step_desc & a);
    virtual void ik2_ext(const q4_launch & l, const q4a_ik2 & a);
    virtual void nc_ext(const q4_launch & l, const q4a_nc & a);
    virtual void glm53_ext(const q4_launch & l, const q4a_glm53 & a);
    virtual void ds4_ext(const q4_launch & l, const q4a_ds4 & a);
    virtual void hy4_ext(const q4_launch & l, const q4a_hy4 & a);

    // Optional live multi-GPU TP 1-hop P2P BF16 AllReduce communicator hooks (backed by TpA2aCommunicator on CUDA/HIP).
    virtual bool tp_comm_create(const int32_t * /*devs*/, size_t /*n_devs*/, size_t /*max_floats*/,
                                uint8_t /*mode*/, bool /*high_prio*/, int32_t * /*comm_id_out*/,
                                uint8_t * /*effective_mode_out*/, bool * /*full_p2p_out*/) {
        return false;
    }
    virtual void tp_comm_destroy(int32_t /*comm_id*/) {}
    virtual void tp_comm_all_reduce(int32_t /*comm_id*/, const float *const * /*rank_in*/,
                                    float *const * /*rank_out*/, size_t /*n_floats*/,
                                    const float *const * /*rank_residual*/, bool /*sync_after*/) {
        throw q4::error("tp_comm_all_reduce: not supported by backend");
    }
    virtual bool tp_comm_all_reduce_fp32(int32_t /*comm_id*/, const float *const * /*rank_in*/,
                                         float *const * /*rank_out*/, size_t /*n_floats*/,
                                         const float *const * /*rank_residual*/, bool /*sync_after*/) {
        return false;
    }
    virtual int32_t tp_comm_capture(int32_t /*comm_id*/, const float *const * /*rank_in*/,
                                    float *const * /*rank_out*/, size_t /*n_floats*/,
                                    const float *const * /*rank_residual*/) {
        return -1;
    }
    virtual void tp_comm_replay(int32_t /*comm_id*/, int32_t /*graph_id*/) {
        throw q4::error("tp_comm_replay: not supported by backend");
    }
    virtual void tp_comm_free_graph(int32_t /*comm_id*/, int32_t /*graph_id*/) {}
    virtual void tp_comm_sync(int32_t /*comm_id*/) {}
    virtual bool tp_comm_supports_rank_sync(int32_t /*comm_id*/, size_t /*n_floats*/) const { return false; }
    virtual bool tp_comm_all_reduce_rank(int32_t /*comm_id*/, const q4_launch & /*l*/, int32_t /*rank*/,
                                         const float * /*in_ptr*/, float * /*out_ptr*/, size_t /*n_floats*/,
                                         const float * /*residual_ptr*/) {
        return false;
    }
    virtual bool tp_comm_all_reduce_rank_hc(int32_t /*comm_id*/, const q4_launch & /*l*/, int32_t /*rank*/,
                                            const float * /*in_ptr*/, float * /*out_ptr*/, size_t /*n_floats*/,
                                            float * /*hc_streams*/, const float * /*hc_post*/,
                                            const float * /*hc_norm_w*/, uint32_t /*hc_E*/, int32_t /*hc_count*/,
                                            float /*hc_eps*/) {
        return false;
    }
    virtual bool tp_comm_graph_barrier_info(int32_t /*comm_id*/, size_t *max_floats_out) {
        if (max_floats_out) *max_floats_out = 0u;
        return false;
    }
    virtual void tp_comm_graph_barrier_begin_step(int32_t /*comm_id*/, uint32_t /*seq_stride*/) {
        throw q4::error("tp_comm_graph_barrier_begin_step: not supported by backend");
    }
    virtual void tp_comm_graph_barrier_rank(int32_t /*comm_id*/, int32_t /*rank*/, const float * /*in_ptr*/,
                                            float * /*out_ptr*/, size_t /*n_floats*/, uint32_t /*seq_off*/,
                                            const float * /*residual_ptr*/) {
        throw q4::error("tp_comm_graph_barrier_rank: not supported by backend");
    }
    virtual bool tp_comm_check_barrier_fault(int32_t /*comm_id*/, uint32_t * /*seq_out*/, uint32_t * /*rank_out*/,
                                             uint32_t * /*peer_out*/, uint32_t * /*block_out*/) {
        return false;
    }
    struct q4_tp_comm_meta {
        uint64_t instance_id      = 0;
        uint64_t direct_graph_gen = 0;
        uint64_t rs_graph_gen     = 0;
        bool     peer_disabled    = false;
        bool     valid            = false;
    };
    struct q4_tp_comm_last_call {
        uint8_t  algo            = 0;
        uint8_t  wire_fmt        = 0;
        uint64_t wire_bytes      = 0;
        uint64_t host_wire_bytes = 0;
        uint64_t peer_wire_bytes = 0;
        uint64_t n_floats        = 0;
        uint64_t generation      = 0;
        uint32_t n_ranks         = 0;
        bool     used_host_path  = false;
        bool     has_residual    = false;
        bool     valid           = false;
    };
    virtual bool tp_comm_get_meta(int32_t /*comm_id*/, q4_tp_comm_meta * out) const {
        if (out) *out = q4_tp_comm_meta{};
        return false;
    }
    virtual bool tp_comm_get_last_call(int32_t /*comm_id*/, q4_tp_comm_last_call * out) const {
        if (out) *out = q4_tp_comm_last_call{};
        return false;
    }
    virtual void tp_comm_flush_rank_accounting(int32_t /*comm_id*/, bool /*from_graph_replay*/,
                                               uint32_t /*replayed_collectives*/, uint64_t /*replayed_wire_bytes*/) {}

    // Optional GPU-resident DFlash2 drafter kernels (CUDA/HIP/SYCL; H37).
    virtual bool dflash2_conv(const q4_launch &, const q4a_dflash2_conv &) { return false; }
    virtual bool dflash2_selector(const q4_launch &, const q4a_dflash2_selector &) { return false; }
    virtual bool dflash2_attn(const q4_launch &, const q4a_dflash2_attn &) { return false; }


    // Monotonic generation bumped whenever FITQ split-K scratch is reallocated or recovered after fault.
    virtual uint64_t fitq_scratch_generation(int /*dev*/) const { return 0u; }
    // Monotonic generation bumped whenever any capture-visible device scratch (FITQ, fast Q8, TC, MoE prefill) moves or is released.
    virtual uint64_t graph_scratch_generation(int dev) const { return fitq_scratch_generation(dev); }

    // ---- devices
    virtual int         n_devices() const = 0;
    virtual q4_dev_info info(int dev) const = 0;

    // ---- memory (throws q4::error when the device is out of memory or bytes passes info().max_alloc)
    virtual void * alloc(int dev, size_t bytes, q4_mem kind)  = 0;
    // nullptr: nothing. Work queued before the call that still uses p finishes first (CUDA and HIP free memory only
    // then; the SYCL context waits for every queue).
    virtual void   release(int dev, void * p, q4_mem kind)    = 0;
    // Release p while reporting whether storage was actually freed separately from wait/async diagnostics.
    virtual q4_release_outcome release_checked(int dev, void * p, q4_mem kind,
                                               std::string * err_out = nullptr) noexcept {
        if (err_out != nullptr) err_out->clear();
        if (p == nullptr) return {true, false, false, false};
        try {
            release(dev, p, kind);
            return {true, false, false, false};
        } catch (const std::exception & ex) {
            if (err_out != nullptr) {
                try { *err_out = ex.what(); } catch (...) {}
            }
            return {false, true, false, true};
        } catch (...) {
            if (err_out != nullptr) {
                try { *err_out = "release failed"; } catch (...) {}
            }
            return {false, true, false, true};
        }
    }
    // Convenience 4-state wrapper around release_checked() for exception_ptr callers.
    q4_release_status release_checked_status(int dev, void * p, q4_mem kind,
                                             std::exception_ptr * err_out = nullptr) noexcept {
        if (err_out != nullptr) *err_out = nullptr;
        std::string err;
        const q4_release_outcome r = release_checked(dev, p, kind, err_out != nullptr ? &err : nullptr);
        const q4_release_status st = r.status();
        if (st != q4_release_status::freed && err_out != nullptr && !err.empty()) {
            try {
                *err_out = std::make_exception_ptr(q4::error(err));
            } catch (...) {}
        }
        return st;
    }
    // Transfer deferred reclamation bookkeeping for an unretired allocation to the backend.
    // The backend invokes on_reclaimed(user) ONLY when it actually frees p after proving the device drained.
    virtual bool   adopt_deferred_release(int dev, void * p, q4_mem kind,
                                          maya_reclaim_cb_v1 on_reclaimed, void * user) noexcept {
        (void) dev;
        (void) p;
        (void) kind;
        (void) on_reclaimed;
        (void) user;
        return false;
    }
    // Pre-reserve surviving owner slots against cumulative live allocations so refusal-time retention
    // never allocates inside noexcept paths even when all N live allocations fail adoption at teardown.
    virtual void reserve_retained_release_slots(size_t extra_slots) {
        std::lock_guard<std::mutex> lk(retained_mu_);
        const size_t max_sz = std::numeric_limits<size_t>::max();
        const size_t new_live =
            (extra_slots > max_sz - retained_live_slots_) ? max_sz : (retained_live_slots_ + extra_slots);
        const size_t active =
            (retained_releases_.size() > max_sz - retained_inflight_)
                ? max_sz
                : (retained_releases_.size() + retained_inflight_);
        const size_t want = (active > max_sz - new_live) ? max_sz : (active + new_live);
        if (retained_releases_.capacity() < want) {
            const size_t cur_cap = retained_releases_.capacity();
            const size_t dbl_cap = (cur_cap > max_sz / 2u) ? max_sz : (cur_cap * 2u);
            const size_t grown   = std::max<size_t>(want, std::max<size_t>(dbl_cap, 16u));
            retained_releases_.reserve(grown);
        }
        retained_live_slots_ = new_live;
    }
    virtual void release_retained_release_slots(size_t count = 1u) noexcept {
        std::lock_guard<std::mutex> lk(retained_mu_);
        retained_live_slots_ = (retained_live_slots_ > count) ? (retained_live_slots_ - count) : 0u;
    }
    // Attach a retryable cleanup/completion record to this surviving backend owner when adopt_deferred_release()
    // returns false and the model or pool is being destroyed.
    virtual bool retain_unadopted_release(int dev, void * p, q4_mem kind,
                                          maya_reclaim_cb_v1 on_reclaimed, void * user) noexcept {
        if (p == nullptr) return false;
        try {
            std::lock_guard<std::mutex> lk(retained_mu_);
            for (auto & r : retained_releases_) {
                if (r.ptr == p && r.dev == dev && r.kind == kind) {
                    if (on_reclaimed != nullptr && r.on_reclaimed == nullptr) {
                        r.on_reclaimed = on_reclaimed;
                        r.user         = user;
                    }
                    return true;
                }
            }
            // Maintain invariant: capacity() >= size() + retained_inflight_ so in-flight retry items can always
            // be re-inserted without allocation or dropping.
            const size_t max_sz = std::numeric_limits<size_t>::max();
            const size_t need   = (retained_releases_.size() + retained_inflight_ >= max_sz)
                                      ? max_sz
                                      : (retained_releases_.size() + retained_inflight_ + 1u);
            if (retained_releases_.capacity() < need) {
                retained_releases_.reserve(need);
            }
            retained_releases_.push_back(retained_release{dev, p, kind, on_reclaimed, user, 0u});
            if (retained_live_slots_ > 0u) --retained_live_slots_;
            return true;
        } catch (...) {
            return false;
        }
    }
    size_t retained_unadopted_count() const noexcept {
        std::lock_guard<std::mutex> lk(retained_mu_);
        return retained_releases_.size();
    }
    size_t retained_unadopted_capacity() const noexcept {
        std::lock_guard<std::mutex> lk(retained_mu_);
        return retained_releases_.capacity();
    }
    // Retry draining, transferring, or freeing every retained unadopted record while this backend is still alive.
    // Keeps retained_releases_ storage in place (zero capacity loss, zero allocations, zero dropped entries)
    // and enforces single-owner callback invocation (native entry OR retained record, never both).
    // Returns the number of records still unresolved after this pass.
    size_t retry_retained_releases() noexcept {
        uint64_t my_epoch = 0u;
        {
            std::lock_guard<std::mutex> lk(retained_mu_);
            if (retained_releases_.empty()) return 0u;
            my_epoch = ++retained_epoch_;
        }
        size_t scan = 0u;
        for (;;) {
            retained_release r{};
            {
                std::lock_guard<std::mutex> lk(retained_mu_);
                while (scan < retained_releases_.size() &&
                       retained_releases_[scan].last_try_epoch >= my_epoch) {
                    ++scan;
                }
                if (scan >= retained_releases_.size()) {
                    return retained_releases_.size();
                }
                r = retained_releases_[scan];
                retained_releases_[scan] = retained_releases_.back();
                retained_releases_.pop_back();
                ++retained_inflight_;
            }
            bool resolved = false;
            if (r.ptr == nullptr) {
                resolved = true;
            } else {
                // F5.1.3 single-owner handoff: try transferring ownership to native adoption FIRST so native
                // becomes the sole callback owner; only invoke r.on_reclaimed here if native did not adopt
                // AND did not already fire an attached callback during release_checked().
                if (adopt_deferred_release(r.dev, r.ptr, r.kind, r.on_reclaimed, r.user)) {
                    resolved = true;
                    bool drained = true;
                    try {
                        sync(q4_launch{r.dev, q4_queue_compute, {}});
                        sync(q4_launch{r.dev, q4_queue_copy, {}});
                    } catch (...) {
                        drained = false;
                    }
                    if (drained) {
                        (void) release_checked(r.dev, r.ptr, r.kind, nullptr);
                    }
                } else {
                    bool drained = true;
                    try {
                        sync(q4_launch{r.dev, q4_queue_compute, {}});
                        sync(q4_launch{r.dev, q4_queue_copy, {}});
                    } catch (...) {
                        drained = false;
                    }
                    if (drained) {
                        const q4_release_outcome res = release_checked(r.dev, r.ptr, r.kind, nullptr);
                        if (res.freed) {
                            if (r.on_reclaimed != nullptr && !res.callback_invoked) {
                                r.on_reclaimed(r.user);
                            }
                            resolved = true;
                        }
                    }
                }
            }
            {
                std::lock_guard<std::mutex> lk(retained_mu_);
                if (retained_inflight_ > 0u) --retained_inflight_;
                if (!resolved) {
                    r.last_try_epoch = my_epoch;
                    bool merged      = false;
                    for (auto & ex : retained_releases_) {
                        if (ex.ptr == r.ptr && ex.dev == r.dev && ex.kind == r.kind) {
                            if (r.on_reclaimed != nullptr && ex.on_reclaimed == nullptr) {
                                ex.on_reclaimed = r.on_reclaimed;
                                ex.user         = r.user;
                            }
                            ex.last_try_epoch = my_epoch;
                            merged            = true;
                            break;
                        }
                    }
                    if (!merged) {
                        // Invariant guarantees size() < capacity(): push_back cannot allocate or throw.
                        retained_releases_.push_back(r);
                    }
                }
            }
        }
    }

    // Original allocation for DMA to a registered mapping, whose GPU alias can differ.
    virtual void * mapped_host_base(void * mapping) const { return mapping; }
    // Device-accessible pointer for a host_mapped allocation (may differ from the host pointer on HIP/non-UVA).
    virtual void * device_ptr(void * host_mapped) const { return host_mapped; }

    // ---- copies, any direction between device, pinned and mapped memory. A copy from or to pageable host memory
    // (any host address that alloc did not return) is synchronous: when it returns, the source may be reused and the
    // destination holds the bytes.
    virtual void copy(const q4_launch & l, void * dst, const void * src, size_t n) = 0;
    // Between two devices: after the work queued so far on the source device's compute queue, by peer access when
    // the pair has it, else staged through host memory; the destination device's compute queue waits for the copy
    // (an event inside the call), so the work queued there afterwards sees the bytes. Not while either compute queue
    // is being captured into a graph (throws q4::error): a split step copies between its devices' graphs.
    virtual void copy_peer(int dst_dev, void * dst, int src_dev, const void * src, size_t n) = 0;
    // memset (seq_clear zeroes a state); into pageable host memory: synchronous, as copy
    virtual void fill(const q4_launch & l, void * dst, int byte, size_t n) = 0;

    // ---- events: small integer handles, valid until event_free
    virtual int  event_record(const q4_launch & l)          = 0;  // done when everything queued before it is done
    virtual void event_wait(const q4_launch & l, int ev)    = 0;  // the queue waits for ev (device-side wait)
    virtual bool event_done(int ev)                          = 0;  // host poll, never blocks
    virtual void event_free(int ev)                          = 0;  // an unknown handle is ignored
    virtual void sync(const q4_launch & l)                   = 0;  // the host waits until the queue is empty

    // ---- graphs (info().graphs): capture the calls queued on l between begin and end, replay them later
    virtual void graph_begin(const q4_launch & l)            = 0;
    virtual int  graph_end(const q4_launch & l)              = 0;
    virtual void graph_launch(const q4_launch & l, int graph) = 0;
    virtual void graph_free(int graph)                       = 0;  // an unknown handle is ignored

    // ---- kernel families (design section 4; Q4_DEV_FAMILIES in backend_abi.h lists them with their argument structs)
    virtual void mm(const q4_launch & l, const q4a_mm & a)             = 0;  // 4.2, 4.3: GEMV (T <= 8) or GEMM
    virtual void quant_q8(const q4_launch & l, const q4a_mm & a)       = 0;  // 4.2: int8 blocks of x (q4k_gemv_q8)
    virtual void norm(const q4_launch & l, const q4a_norm & a)         = 0;  // 4.4 (with the RoPE of 4.5)
    virtual void rope(const q4_launch & l, const q4a_rope & a)         = 0;  // 4.5
    virtual void elem(const q4_launch & l, const q4a_elem & a)         = 0;  // G5: swiglu and other elementwise ops
    virtual void steer(const q4_launch & l, const q4a_steer & a)       = 0;  // --ablate: y -= s (y . dir) dir per row
    virtual void hc_up_mix(const q4_launch & l, const q4a_hc & a)      = 0;  // 4.6 step 3
    virtual void hc_combine(const q4_launch & l, const q4a_hc & a)     = 0;  // 4.6
    virtual void router(const q4_launch & l, const q4a_router & a)     = 0;  // 4.7
    virtual void moe_count(const q4_launch & l, const q4a_moe & a)     = 0;  // 4.7 prefill: tokens per expert
    virtual void moe_scan(const q4_launch & l, const q4a_moe & a)      = 0;  // 4.7 prefill: offsets and tiles
    virtual void moe_fill(const q4_launch & l, const q4a_moe & a)      = 0;  // 4.7 prefill: slot lists
    virtual void moe_up(const q4_launch & l, const q4a_moe & a)        = 0;  // 4.7
    virtual void moe_down(const q4_launch & l, const q4a_moe & a)      = 0;  // 4.7
    virtual void attn_prep(const q4_launch & l, const q4a_attn_prep & a) = 0;  // 4.8.2
    virtual void qsa_pool(const q4_launch & l, const q4a_qsa & a)      = 0;  // 4.8.3
    virtual void qsa_score(const q4_launch & l, const q4a_qsa & a)     = 0;  // 4.8.5
    virtual void qsa_topk(const q4_launch & l, const q4a_qsa & a)      = 0;  // 4.8.6
    virtual void attn(const q4_launch & l, const q4a_attn & a)         = 0;  // 4.8.7
    virtual void attn_merge(const q4_launch & l, const q4a_attn & a)   = 0;  // 4.8.7
    virtual void gdn_conv(const q4_launch & l, const q4a_gdn & a)      = 0;  // 4.9
    virtual void gdn_prep(const q4_launch & l, const q4a_gdn & a)      = 0;  // 4.9
    virtual void gdn_scan(const q4_launch & l, const q4a_gdn & a)      = 0;  // 4.9
    virtual void gdn_wy(const q4_launch & l, const q4a_gdn & a)        = 0;  // 4.9 (fast prefill)
    virtual void gdn_out(const q4_launch & l, const q4a_gdn & a)       = 0;  // 4.9
    virtual void ple_gate(const q4_launch & l, const q4a_ple & a)      = 0;  // 4.10
    virtual void ple_conv(const q4_launch & l, const q4a_ple & a)      = 0;  // 4.10
    virtual void embed(const q4_launch & l, const q4a_head & a)        = 0;  // 4.13: token rows, hc copies
    virtual void mtp_in(const q4_launch & l, const q4a_head & a)       = 0;  // 4.11
    virtual void draft_pick(const q4_launch & l, const q4a_head & a)   = 0;  // 4.11
    // Optional HIP multi-GPU fast path: exact IEEE FP32 argmax + finite check over `n_rows` logit rows (`n_vocab`
    // floats each), writing int32 token IDs (-1 if any float in that row is NaN or +/-inf) to `out_dev`.
    virtual bool argmax_rows(const q4_launch & l, const float * logits, int32_t n_rows, int32_t n_vocab,
                             void * scratch, int32_t * out_dev) {
        (void) l;
        (void) logits;
        (void) n_rows;
        (void) n_vocab;
        (void) scratch;
        (void) out_dev;
        return false;
    }
    // Optional: the top k (1 .. Q4A_ROW_K) of each of `n_rows` logits rows (`n_vocab` floats each) by (logit
    // descending, id ascending), as q4a_top entries at out_dev[r * (Q4A_ROW_K + 1) + j], j < k; entry Q4A_ROW_K of a
    // row holds v = 1 when the row has a NaN or an infinity, else 0. scratch: q4k_row_top_scratch_bytes(n_rows),
    // out_dev: q4k_row_top_out_bytes(n_rows). false: not offered (the caller copies the rows instead).
    virtual bool top_rows(const q4_launch & l, const float * logits, int32_t n_rows, int32_t n_vocab, int32_t k,
                          void * scratch, void * out_dev) {
        (void) l;
        (void) logits;
        (void) n_rows;
        (void) n_vocab;
        (void) k;
        (void) scratch;
        (void) out_dev;
        return false;
    }
    // Optional exact GPU nucleus / top-p sampler directly on device logits [n_vocab] (F31).
    // Writes the sampled token id (-1 if all logits are -inf/NaN) to a.out_token on device.
    // Returns false when not offered by the backend (caller falls back to host q4::sampler).
    virtual bool topp_sample(const q4_launch & l, const q4a_topp & a) {
        (void) l;
        (void) a;
        return false;
    }
    virtual void decode_rows(const q4_launch & l, const q4a_mm & a)    = 0;  // 4.1 (tests): whole rows of a.w into a.y
    virtual void selftest(const q4_launch & l, const q4a_selftest & a) = 0;  // G0 (tests): gpu/q4k_selftest.h
};

// The host's wait for an event (design 3.8): spin about 50 us, yield between polls up to 2 ms, then sleep about
// 250 us between polls (on Windows through a high-resolution waitable timer, since Sleep() rounds up to the 15.6 ms
// timer tick), so no two polls are more than about a millisecond apart (HIP on Windows releases queued launches only
// when the host queries). q4_dev_step.cpp.
void q4_dev_wait(q4_dev_ops & ops, int ev);

// A bump allocator over chunks from q4_dev_ops::alloc (design 3.2): the persistent arena (KV pages, state slots,
// restore points: taken once, at start) and the per-step scratch arena (reset at every step). After reset() the same
// sequence of take() calls returns the same addresses, so a captured graph sees stable buffers. A request larger than
// the chunk size gets a chunk of its own. One thread uses an arena.
class q4_arena {
  public:
    q4_arena(q4_dev_ops & ops, int dev, q4_mem kind, uint64_t chunk_bytes = 256ull << 20) :
        ops_(ops), dev_(dev), kind_(kind), chunk_bytes_(chunk_bytes) {
        if (chunk_bytes_ == 0) {
            throw q4::error("q4_arena: the chunk size must be above zero");
        }
    }

    // Never throws: after a device fault (a sticky CUDA error, an asynchronous SYCL one) release reports the fault
    // again, and the chunks are then left to the runtime's teardown.
    ~q4_arena() {
        for (chunk & c : chunks_) {
            try {
                ops_.release(dev_, c.p, kind_);
            } catch (...) {
            }
        }
    }

    q4_arena(const q4_arena &)             = delete;
    q4_arena & operator=(const q4_arena &) = delete;

    // `bytes` at an address aligned to `align` (a power of two, at most 4096); never nullptr (throws q4::error)
    void * take(uint64_t bytes, uint64_t align = 256) {
        if (align == 0 || (align & (align - 1)) != 0 || align > 4096) {
            throw q4::error("q4_arena: the alignment must be a power of two up to 4096");
        }
        const uint64_t want = bytes == 0 ? 1 : bytes;
        for (; cur_ < chunks_.size(); ++cur_) {
            chunk &        c    = chunks_[cur_];
            const uint64_t base = (uint64_t) (uintptr_t) c.p;  // aligned as an address, as a new chunk is below
            const uint64_t off  = ((base + c.used + align - 1) & ~(align - 1)) - base;
            if (off <= c.size && want <= c.size - off) {
                c.used = off + want;
                return c.p + off;
            }
        }
        // a new chunk: room for the request at any alignment of the chunk's base
        const uint64_t size = want + align > chunk_bytes_ ? want + align : chunk_bytes_;
        chunk          c;
        c.p    = static_cast<uint8_t *>(ops_.alloc(dev_, (size_t) size, kind_));
        c.size = size;
        const uint64_t off = ((uint64_t) (uintptr_t) c.p + align - 1) / align * align - (uint64_t) (uintptr_t) c.p;
        c.used = off + want;
        chunks_.push_back(c);
        cur_ = chunks_.size() - 1;
        return c.p + off;
    }

    // every chunk empty again (kept)
    void reset() {
        for (chunk & c : chunks_) {
            c.used = 0;
        }
        cur_ = 0;
    }

    uint64_t used() const {  // bytes handed out since the last reset, alignment padding included
        uint64_t n = 0;
        for (const chunk & c : chunks_) {
            n += c.used;
        }
        return n;
    }

    uint64_t reserved() const {  // bytes the chunks hold
        uint64_t n = 0;
        for (const chunk & c : chunks_) {
            n += c.size;
        }
        return n;
    }

    size_t n_chunks() const { return chunks_.size(); }

  private:
    struct chunk {
        uint8_t * p    = nullptr;
        uint64_t  size = 0, used = 0;
    };

    q4_dev_ops &       ops_;
    int                dev_;
    q4_mem             kind_;
    uint64_t           chunk_bytes_;
    std::vector<chunk> chunks_;
    size_t             cur_ = 0;
};

#if defined(_WIN32)
// Synchronous single-worker-thread Windows WDDM Runtime D0 keepalive for discrete HIP GPUs.
// Headless secondary PCI adapters (e.g. dual Radeon PRO W7900D) enter WDDM Runtime D3 power sleep
// after ~15-20s of inactivity when EnableRuntimePowerManagement is active, deadlocking cross-GPU
// PAL fences on the next post-idle submission. Pulsing a 64-byte H2D + D2D + sync on the owning
// worker thread while serve_session waits cleanly between turns keeps all discrete HIP adapters in D0
// with zero background threads and zero concurrent HIP calls during load or active inference.
struct q4_win_hip_d0_keepalive {
    bool                 probed = false;
    std::vector<uint8_t> eligible;
    std::vector<void *>  dev_bufs;
    std::vector<void *>  pin_bufs;
    uint64_t             pulses = 0;

    bool pulse(q4_dev_ops & ops) noexcept {
        try {
            const int n = ops.n_devices();
            if (n <= 0) return false;
            if (!probed || (int) eligible.size() != n) {
                release(&ops);
                eligible.assign((size_t) n, 0u);
                dev_bufs.assign((size_t) n, nullptr);
                pin_bufs.assign((size_t) n, nullptr);
                for (int d = 0; d < n; ++d) {
                    const q4_dev_info di = ops.info(d);
                    if (di.backend == std::string("hip") && !di.integrated) {
                        void * db = ops.alloc(d, 128u, q4_mem::device);
                        void * pb = ops.alloc(d, 64u, q4_mem::host_pinned);
                        if (db != nullptr && pb != nullptr) {
                            std::memset(pb, 0x5A, 64u);
                            dev_bufs[(size_t) d] = db;
                            pin_bufs[(size_t) d] = pb;
                            eligible[(size_t) d] = 1u;
                        } else {
                            if (pb != nullptr) ops.release(d, pb, q4_mem::host_pinned);
                            if (db != nullptr) ops.release(d, db, q4_mem::device);
                        }
                    }
                }
                probed = true;
            }
            bool any_ok = false;
            for (int d = 0; d < n; ++d) {
                if (!eligible[(size_t) d]) continue;
                auto * db = static_cast<uint8_t *>(dev_bufs[(size_t) d]);
                void * pb = pin_bufs[(size_t) d];
                if (db == nullptr || pb == nullptr) continue;
                const q4_launch lc{d, q4_queue_compute};
                ops.copy(lc, db, pb, 64u);
                ops.copy(lc, db + 64u, db, 64u);
                ops.sync(lc);
                const q4_launch lcp{d, q4_queue_copy};
                ops.copy(lcp, db, pb, 64u);
                ops.sync(lcp);
                any_ok = true;
            }
            if (any_ok) {
                ++pulses;
            }
            return any_ok;
        } catch (...) {
            return false;
        }
    }

    void release(q4_dev_ops * ops) noexcept {
        if (ops != nullptr) {
            for (size_t d = 0; d < dev_bufs.size(); ++d) {
                if (pin_bufs[d] != nullptr) {
                    try {
                        ops->release((int) d, pin_bufs[d], q4_mem::host_pinned);
                    } catch (...) {
                    }
                    pin_bufs[d] = nullptr;
                }
                if (dev_bufs[d] != nullptr) {
                    try {
                        ops->release((int) d, dev_bufs[d], q4_mem::device);
                    } catch (...) {
                    }
                    dev_bufs[d] = nullptr;
                }
            }
        }
        eligible.clear();
        dev_bufs.clear();
        pin_bufs.clear();
        probed = false;
    }
};
#endif

namespace q4 {

// The GPU backend's options (design 3.10). q4_backend.h has only make_cpu_backend; these are declared here until its
// owner adds them there.
struct gpu_backend_options {
    std::vector<int>   devices;                       // empty: every device of the built backend
    std::vector<float> split;                         // layer split proportions per device (empty: by free memory)
    std::vector<int>   layer_counts;                  // exact layer count per device (empty: auto or split)
    int64_t            n_ctx        = 4096;           // inputs a sequence may hold
    int32_t            n_seq_max    = 4;
    uint32_t           n_ubatch     = 512;            // inputs per step at most
    std::string        kv_type      = "f16";          // "f16", "q8", "f32"
    bool               mtp          = false;          // MTP block alongside (draft())
    bool               repeatable   = false;          // canonical paths only (5.3)
    int                prefill      = -1;             // batched prompt steps (4.7): -1 = with the fast paths, off
                                                      // with --repeatable; 0 / 1 forces it (MAYA_Q4_GPU_PREFILL)
    bool               graphs       = true;           // capture decode steps (6.3)
    uint64_t           vram_reserve = 512ull << 20;   // bytes left free per device (fallback)
    std::vector<uint64_t> vram_reserves;              // optional per-GPU --reserve-gb bytes
    uint64_t           ram_experts  = 0;              // bytes of RAM for the expert tier (0: what the plan needs)
    int                lane_threads  = 0;             // CPU lane threads (0: hardware threads - 1)
    int64_t            ple_cache_mb  = -1;            // PLE row cache (4.10): -1 = min(512, RAM/16) MiB, 0 = none
    int32_t            verify_window = 8;             // max inputs for device-side verify window (0: off)
    // The calibration store (q4_cal.h) for what the backend measures on this PC at its start, and the model's and
    // the engine's parts of a record's key there. An empty cal_file: measured at every start, kept nowhere.
    std::string        cal_file, cal_model, cal_engine;
    int32_t kv_resident = 0; // positive: mapped KV with a bounded cache per slot and layer
    bool kv_prefetch = true;
    bool kv_host_register = false;
    bool kv_host_dma = false;
    std::optional<kv_config> kv_override;             // resolved pair and tail when explicitly selected
    bool               cal_remeasure = false;         // measure again what the store has
    bool per_slot_verify = false; // reserve a rollback window per sequence for interleaved verification
};

// The GPU backend over the model (design 3.10): defined by whichever of q4_gpu (CUDA, HIP), q4_sycl or q4_metal is
// linked; Q4_WITH_CUDA, Q4_WITH_HIP, Q4_WITH_SYCL or Q4_WITH_METAL tells the program which. The model must outlive the backend. Throws
// q4::error when no device can run it.
std::unique_ptr<backend> make_gpu_backend(const model & m, const gpu_backend_options & opt);

// Its two halves (proposed; G12 defines them): the q4_dev_ops of the linked GPU library, and the device-neutral
// backend over any q4_dev_ops (q4_dev_backend.cpp), which tests run over the CPU emulation's.
std::unique_ptr<q4_dev_ops> make_gpu_dev_ops(const gpu_backend_options & opt);
std::vector<q4_dev_info>    probe_gpu_devices();
std::unique_ptr<q4_dev_ops> make_gpu_native_test_ops(const gpu_backend_options &);
std::unique_ptr<q4_dev_ops> make_sycl_native_test_ops(const gpu_backend_options &);
std::unique_ptr<backend>    make_dev_backend(const model & m, const gpu_backend_options & opt,
                                             std::unique_ptr<q4_dev_ops> ops);

}  // namespace q4
