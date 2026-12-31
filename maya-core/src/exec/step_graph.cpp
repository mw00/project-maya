// Spec: docs/maya-core/spec/modules.md
// SPDX-License-Identifier: Apache-2.0
// Spec: docs/maya-core/spec/backend-table.md
// Project Maya - Maya-Core
//
// step_graph.cpp - reusable CUDA/HIP T=1 and batched B=1..8 decode-step graph
// capture & replay helper.
#include "step_graph.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <new>
#include <stdexcept>
#include <string>

namespace maya::exec {
namespace {

constexpr size_t kAlign = 256u;
constexpr size_t kArgmaxScratchBytes = 64u * 1024u;  // >= q4k_row_argmax_scratch_bytes(1)
constexpr size_t kBatchArgmaxScratchBytes = kMaxBatchSlots * kArgmaxScratchBytes;

// RAII owning handle guard for captured graphs through publication (Finding 16):
// frees the captured handle automatically if vector growth or any subsequent step throws.
class ScopedGraphHandle {
public:
    explicit ScopedGraphHandle(q4_dev_ops *ops, int h = -1) noexcept : ops_(ops), h_(h) {}
    ScopedGraphHandle(const ScopedGraphHandle &) = delete;
    ScopedGraphHandle &operator=(const ScopedGraphHandle &) = delete;
    ~ScopedGraphHandle() noexcept { reset(); }

    int &raw_ref() noexcept { return h_; }
    int get() const noexcept { return h_; }

    int release() noexcept {
        const int out = h_;
        h_            = -1;
        return out;
    }

    void reset() noexcept {
        if (h_ >= 0 && ops_ != nullptr) {
            try {
                ops_->graph_free(h_);
            } catch (...) {
            }
        }
        h_ = -1;
    }

private:
    q4_dev_ops *ops_ = nullptr;
    int         h_   = -1;
};

size_t align_up(size_t n) {
    return ((n + kAlign - 1u) / kAlign) * kAlign;
}

std::string to_lower_ascii(const char *s) {
    std::string out;
    if (!s) return out;
    out.reserve(std::char_traits<char>::length(s));
    for (const unsigned char *p = reinterpret_cast<const unsigned char *>(s); *p != 0; ++p) {
        out.push_back(static_cast<char>(std::tolower(*p)));
    }
    return out;
}

bool is_fatal_device_fault_msg(const std::string &low) {
    return low.find("illegal memory") != std::string::npos ||
           low.find("illegal address") != std::string::npos ||
           low.find("illegal instruction") != std::string::npos ||
           low.find("device-side assert") != std::string::npos ||
           low.find("ecc uncorrectable") != std::string::npos ||
           low.find("unspecified launch failure") != std::string::npos ||
           low.find("device lost") != std::string::npos ||
           low.find("context is destroyed") != std::string::npos;
}

bool is_recoverable_capture_msg(const std::string &low, bool is_bad_alloc, bool in_capture_api) {
    if (is_fatal_device_fault_msg(low)) return false;
    if (is_bad_alloc) return true;
    if (in_capture_api) return true;
    return low.find("capture") != std::string::npos ||
           low.find("graph") != std::string::npos ||
           low.find("out of memory") != std::string::npos ||
           low.find("oom") != std::string::npos ||
           low.find("alloc") != std::string::npos ||
           low.find("not supported") != std::string::npos ||
           low.find("unsupported") != std::string::npos ||
           low.find("not permitted") != std::string::npos;
}

StepGraphFailurePhase classify_end_phase(const std::string &low, bool is_bad_alloc) {
    if (is_bad_alloc ||
        low.find("instantiate") != std::string::npos ||
        low.find("finalize") != std::string::npos ||
        low.find("out of memory") != std::string::npos ||
        low.find("oom") != std::string::npos) {
        return StepGraphFailurePhase::Instantiate;
    }
    return StepGraphFailurePhase::End;
}

void record_failure(StepGraphFailureInfo *dst, StepGraphFailurePhase phase,
                    const std::string &msg, bool aborted_cleanly) {
    if (dst != nullptr && !dst->has_failure) {
        dst->has_failure     = true;
        dst->phase           = phase;
        dst->aborted_cleanly = aborted_cleanly;
        dst->message         = msg;
    }
}

void update_abort_status(StepGraphFailureInfo *dst, bool aborted_cleanly) {
    if (dst != nullptr && dst->has_failure) {
        dst->aborted_cleanly = aborted_cleanly;
    }
}

// Abort an abandoned stream capture cleanly. Returns true if rollback is verified.
bool abort_abandoned_capture(q4_dev_ops &ops, const q4_launch &launch) noexcept {
    try {
        const int abandoned = ops.graph_end(launch);
        if (abandoned >= 0) {
            try {
                ops.graph_free(abandoned);
            } catch (...) {
            }
        }
        return true;
    } catch (const std::exception &ex) {
        const std::string low = to_lower_ascii(ex.what());
        // In CUDA/HIP/SYCL, ending an already-invalidated capture exits capture mode and throws a capture error.
        if (is_fatal_device_fault_msg(low)) {
            return false;
        }
        return true;
    } catch (...) {
        return false;
    }
}

}  // namespace

bool capture_graph_safe(q4_dev_ops &ops, const q4_launch &launch, int &graph_handle,
                        const std::function<void()> &emit_fn, const std::function<void()> &disarm_fn,
                        StepGraphFailureInfo *first_failure, uint64_t *capture_failures) {
    bool capturing = false;
    try {
        ops.graph_begin(launch);
        capturing = true;
    } catch (const std::exception &ex) {
        const bool is_oom = dynamic_cast<const std::bad_alloc *>(&ex) != nullptr;
        const std::string msg = ex.what();
        const std::string low = to_lower_ascii(msg.c_str());
        record_failure(first_failure, StepGraphFailurePhase::Begin, msg, /*aborted_cleanly=*/true);
        if (capture_failures) ++(*capture_failures);
        if (disarm_fn) disarm_fn();
        if (is_recoverable_capture_msg(low, is_oom, /*in_capture_api=*/true)) {
            return false;
        }
        throw;
    } catch (...) {
        record_failure(first_failure, StepGraphFailurePhase::Begin, "unknown graph_begin exception", true);
        if (capture_failures) ++(*capture_failures);
        if (disarm_fn) disarm_fn();
        throw;
    }

    try {
        emit_fn();
    } catch (const std::exception &ex) {
        const bool is_oom = dynamic_cast<const std::bad_alloc *>(&ex) != nullptr;
        const std::string msg = ex.what();
        const std::string low = to_lower_ascii(msg.c_str());
        // Record first failure metadata BEFORE unwinding.
        record_failure(first_failure, StepGraphFailurePhase::Emit, msg, /*aborted_cleanly=*/false);
        if (capture_failures) ++(*capture_failures);
        const bool aborted = capturing ? abort_abandoned_capture(ops, launch) : true;
        update_abort_status(first_failure, aborted);
        if (disarm_fn) disarm_fn();
        if (aborted && is_recoverable_capture_msg(low, is_oom, /*in_capture_api=*/false)) {
            return false;
        }
        throw;
    } catch (...) {
        record_failure(first_failure, StepGraphFailurePhase::Emit, "unknown emit exception", false);
        if (capture_failures) ++(*capture_failures);
        const bool aborted = capturing ? abort_abandoned_capture(ops, launch) : true;
        update_abort_status(first_failure, aborted);
        if (disarm_fn) disarm_fn();
        throw;
    }

    try {
        graph_handle = ops.graph_end(launch);
        return true;
    } catch (const std::exception &ex) {
        const bool is_oom = dynamic_cast<const std::bad_alloc *>(&ex) != nullptr;
        const std::string msg = ex.what();
        const std::string low = to_lower_ascii(msg.c_str());
        const StepGraphFailurePhase ph = classify_end_phase(low, is_oom);
        const bool fatal = is_fatal_device_fault_msg(low);
        record_failure(first_failure, ph, msg, /*aborted_cleanly=*/!fatal);
        if (capture_failures) ++(*capture_failures);
        graph_handle = -1;
        if (disarm_fn) disarm_fn();
        if (!fatal && is_recoverable_capture_msg(low, is_oom, /*in_capture_api=*/true)) {
            return false;
        }
        throw;
    } catch (...) {
        record_failure(first_failure, StepGraphFailurePhase::End, "unknown graph_end exception", false);
        if (capture_failures) ++(*capture_failures);
        graph_handle = -1;
        if (disarm_fn) disarm_fn();
        throw;
    }
}

StepGraph::~StepGraph() { release(); }

void *StepGraph::alloc_tracked(size_t bytes, q4_mem kind) {
    const size_t sz = align_up(bytes == 0 ? kAlign : bytes);
    if (on_pre_alloc_) on_pre_alloc_(1u);
    void *p = ops_->alloc(dev_, sz, kind);
    if (on_alloc_) on_alloc_(sz, kind);
    return p;
}

void StepGraph::free_tracked(void *&p, size_t &bytes, q4_mem kind) noexcept {
    if (!p || !ops_) return;
    void *const ptr = p;
    const size_t b  = bytes;
    p               = nullptr;
    bytes           = 0;
    const q4_release_status st = ops_->release_checked_status(dev_, ptr, kind, nullptr);
    if (st == q4_release_status::freed || st == q4_release_status::freed_with_error) {
        if (on_free_bytes_) {
            on_free_bytes_(static_cast<uint64_t>(b), kind);
        } else if (on_free_) {
            on_free_(kind);
        }
    } else if (on_failed_release_) {
        on_failed_release_(ptr, dev_, kind, st,
                           kind == q4_mem::device ? static_cast<uint64_t>(b) : 0u);
    }
}

void StepGraph::init(q4_dev_ops &ops, int dev, uint32_t vocab_size, bool enabled,
                     AllocHook on_alloc, FreeHook on_free,
                     PreAllocHook on_pre_alloc, FreeBytesHook on_free_bytes,
                     FailedReleaseHook on_failed_release) {
    release();
    ops_               = &ops;
    dev_               = dev;
    vocab_size_        = vocab_size;
    dev_graphs_        = ops.info(dev).graphs;
    enabled_           = enabled && dev_graphs_;
    on_alloc_          = std::move(on_alloc);
    on_free_           = std::move(on_free);
    on_pre_alloc_      = std::move(on_pre_alloc);
    on_free_bytes_     = std::move(on_free_bytes);
    on_failed_release_ = std::move(on_failed_release);

    try {
        d_step_state_     = alloc_tracked(2u * sizeof(int32_t), q4_mem::device);
        d_step_state_b_   = align_up(2u * sizeof(int32_t));
        // Ring-buffered pinned staging slots so back-to-back async run_void() calls
        // never overwrite h_step_state_ before a prior non-blocking H2D DMA completes.
        const size_t h_st_bytes = static_cast<size_t>(kStepStateSlots) * 2u * sizeof(int32_t);
        h_step_state_     = alloc_tracked(h_st_bytes, q4_mem::host_pinned);
        h_step_state_b_   = align_up(h_st_bytes);
        step_state_slot_  = 0;
        void_in_flight_   = 0;
        d_argmax_scratch_ = alloc_tracked(kArgmaxScratchBytes, q4_mem::device);
        d_argmax_scr_b_   = align_up(kArgmaxScratchBytes);
        d_argmax_out_     = alloc_tracked(sizeof(int32_t), q4_mem::device);
        d_argmax_out_b_   = align_up(sizeof(int32_t));
        h_argmax_out_     = alloc_tracked(sizeof(int32_t), q4_mem::host_pinned);
        h_argmax_out_b_   = align_up(sizeof(int32_t));
    } catch (...) {
        release();
        throw;
    }
}

void StepGraph::set_enabled(bool enable) {
    if (!enable) invalidate();
    enabled_ = enable && dev_graphs_;
}

void StepGraph::invalidate_batch() noexcept {
    ++invalidation_epoch_;
    if (ops_ != nullptr) {
        if (graph_batch_argmax_ >= 0) {
            try {
                ops_->graph_free(graph_batch_argmax_);
            } catch (...) {
            }
            graph_batch_argmax_ = -1;
            ++stats_.batch_invalidations;
            ++stats_.invalidations;
        }
        if (graph_batch_logits_ >= 0) {
            try {
                ops_->graph_free(graph_batch_logits_);
            } catch (...) {
            }
            graph_batch_logits_ = -1;
            ++stats_.batch_invalidations;
            ++stats_.invalidations;
        }
    }
    key_batch_argmax_ = BatchStepGraphKey{};
    key_batch_logits_ = BatchStepGraphKey{};
}

void StepGraph::invalidate() noexcept {
    ++invalidation_epoch_;
    if (ops_ != nullptr) {
        if (void_in_flight_ > 0) {
            try {
                ops_->sync(q4_launch{dev_, q4_queue_compute});
            } catch (...) {
            }
            void_in_flight_ = 0;
        }
        if (graph_argmax_ >= 0) {
            try {
                ops_->graph_free(graph_argmax_);
            } catch (...) {
            }
            graph_argmax_ = -1;
            ++stats_.invalidations;
        }
        if (graph_logits_ >= 0) {
            try {
                ops_->graph_free(graph_logits_);
            } catch (...) {
            }
            graph_logits_ = -1;
            ++stats_.invalidations;
        }
        if (graph_void_ >= 0) {
            try {
                ops_->graph_free(graph_void_);
            } catch (...) {
            }
            graph_void_ = -1;
            ++stats_.invalidations;
        }
    }
    key_argmax_ = StepGraphKey{};
    key_logits_ = StepGraphKey{};
    key_void_   = StepGraphKey{};
    invalidate_segments();
    invalidate_batch();
}

std::pair<const int32_t *, const int32_t *> StepGraph::prepare_step_state(const q4_launch &launch,
                                                                          uint32_t token, uint32_t position) {
    if (!ops_) throw std::runtime_error("StepGraph: not initialized");
    upload_step_state(launch, token, position);
    const int32_t *d_tok = static_cast<const int32_t *>(d_step_state_);
    return {d_tok, d_tok + 1};
}

void StepGraph::invalidate_segments() noexcept {
    ++invalidation_epoch_;
    if (ops_ != nullptr) {
        bool any = false;
        for (int &gh : seg_graphs_) {
            if (gh >= 0) {
                try {
                    ops_->graph_free(gh);
                } catch (...) {
                }
                gh  = -1;
                any = true;
            }
        }
        if (any) ++stats_.invalidations;
    }
    seg_graphs_.clear();
    key_seg_ = StepGraphKey{};
}

bool StepGraph::has_segment(uint32_t seg_id, const StepGraphKey &key) const noexcept {
    if (!ops_ || !enabled_ || !dev_graphs_) return false;
    return seg_id < seg_graphs_.size() && seg_graphs_[seg_id] >= 0 && key == key_seg_;
}

bool StepGraph::capture_segment_only(const q4_launch &launch, uint32_t seg_id, const StepGraphKey &key,
                                     const std::function<void()> &emit_fn) {
    if (!ops_ || !enabled_ || !dev_graphs_) return false;
    if (!seg_graphs_.empty() && key != key_seg_) {
        invalidate_segments();
    }
    if (seg_id < seg_graphs_.size() && seg_graphs_[seg_id] >= 0) {
        return true;
    }
    const uint64_t epoch_before = invalidation_epoch_;
    ScopedGraphHandle gh(ops_);
    auto disarm = [this]() {
        enabled_ = false;
        invalidate();
    };
    const bool ok =
        capture_graph_safe(*ops_, launch, gh.raw_ref(), emit_fn, disarm, &first_failure_, &stats_.capture_failures);
    if (ok && gh.get() >= 0) {
        // Guard against capture-time invalidation (e.g. scratch realloc or disarm
        // inside emit_fn): never publish into a cleared or mismatched seg_graphs_.
        if (invalidation_epoch_ != epoch_before || !enabled_ || !dev_graphs_) {
            gh.reset();
            ++stats_.fallbacks;
            return false;
        }
        const bool was_empty = seg_graphs_.empty();
        if (seg_id >= seg_graphs_.size()) {
            seg_graphs_.resize(static_cast<size_t>(seg_id) + 1u, -1);
        }
        if (was_empty) {
            key_seg_ = key;
        }
        seg_graphs_[seg_id] = gh.release();
        ++stats_.captures;
        return true;
    }
    ++stats_.fallbacks;
    return false;
}

void StepGraph::launch_segment(const q4_launch &launch, uint32_t seg_id) {
    if (!ops_ || seg_id >= seg_graphs_.size() || seg_graphs_[seg_id] < 0) {
        throw std::runtime_error("StepGraph::launch_segment: segment not captured");
    }
    try {
        ops_->graph_launch(launch, seg_graphs_[seg_id]);
        ++stats_.replays;
    } catch (const std::exception &ex) {
        record_failure(&first_failure_, StepGraphFailurePhase::Launch, ex.what(), /*aborted_cleanly=*/true);
        enabled_ = false;
        invalidate();
        throw;
    }
}

void StepGraph::run_segment(const q4_launch &launch, uint32_t seg_id, const StepGraphKey &key,
                            const std::function<void()> &emit_fn) {
    if (!ops_ || !enabled_ || !dev_graphs_) {
        emit_fn();
        return;
    }
    if (!seg_graphs_.empty() && key != key_seg_) {
        invalidate_segments();
    }
    if (seg_id < seg_graphs_.size() && seg_graphs_[seg_id] >= 0) {
        try {
            ops_->graph_launch(launch, seg_graphs_[seg_id]);
            ++stats_.replays;
            return;
        } catch (const std::exception &ex) {
            record_failure(&first_failure_, StepGraphFailurePhase::Launch, ex.what(), /*aborted_cleanly=*/true);
            enabled_ = false;
            invalidate();
            throw;
        }
    }
    const uint64_t epoch_before = invalidation_epoch_;
    ScopedGraphHandle gh(ops_);
    auto disarm = [this]() {
        enabled_ = false;
        invalidate();
    };
    const bool ok =
        capture_graph_safe(*ops_, launch, gh.raw_ref(), emit_fn, disarm, &first_failure_, &stats_.capture_failures);
    if (ok && gh.get() >= 0) {
        if (invalidation_epoch_ != epoch_before || !enabled_ || !dev_graphs_) {
            gh.reset();
            emit_fn();
            ++stats_.fallbacks;
            return;
        }
        const bool was_empty = seg_graphs_.empty();
        if (seg_id >= seg_graphs_.size()) {
            seg_graphs_.resize(static_cast<size_t>(seg_id) + 1u, -1);
        }
        if (was_empty) {
            key_seg_ = key;
        }
        const int published = gh.release();
        seg_graphs_[seg_id] = published;
        ++stats_.captures;
        try {
            ops_->graph_launch(launch, published);
            ++stats_.replays;
        } catch (const std::exception &ex) {
            record_failure(&first_failure_, StepGraphFailurePhase::Launch, ex.what(), /*aborted_cleanly=*/true);
            enabled_ = false;
            invalidate();
            throw;
        }
    } else {
        emit_fn();
        ++stats_.fallbacks;
    }
}

void StepGraph::release() noexcept {
    if (ops_ != nullptr) {
        // Drain any asynchronous run_void() graph replay or H2D DMA on the non-blocking
        // compute stream before freeing d_step_state_ / h_step_state_ / scratch buffers.
        try {
            ops_->sync(q4_launch{dev_, q4_queue_compute});
        } catch (...) {
        }
        void_in_flight_ = 0;
    }
    invalidate();
    free_tracked(d_step_state_, d_step_state_b_, q4_mem::device);
    free_tracked(h_step_state_, h_step_state_b_, q4_mem::host_pinned);
    free_tracked(d_argmax_scratch_, d_argmax_scr_b_, q4_mem::device);
    free_tracked(d_argmax_out_, d_argmax_out_b_, q4_mem::device);
    free_tracked(h_argmax_out_, h_argmax_out_b_, q4_mem::host_pinned);
    free_tracked(h_logits_pinned_, h_logits_pin_b_, q4_mem::host_pinned);
    free_tracked(d_batch_state_, d_batch_state_b_, q4_mem::device);
    free_tracked(h_batch_state_, h_batch_state_b_, q4_mem::host_pinned);
    free_tracked(d_batch_argmax_scr_, d_batch_argmax_sb_, q4_mem::device);
    free_tracked(d_batch_argmax_out_, d_batch_argmax_ob_, q4_mem::device);
    free_tracked(h_batch_argmax_out_, h_batch_argmax_hb_, q4_mem::host_pinned);
    free_tracked(h_batch_logits_pin_, h_batch_logits_pb_, q4_mem::host_pinned);
    ops_             = nullptr;
    vocab_size_      = 0;
    enabled_         = false;
    dev_graphs_      = false;
    step_state_slot_ = 0;
    void_in_flight_  = 0;
}

void StepGraph::ensure_batch_buffers(uint32_t active_count, bool need_logits) {
    if (active_count == 0u || active_count > kMaxBatchSlots) {
        throw std::runtime_error("StepGraph: active_count must be in 1..8");
    }
    const size_t state_need = 2u * kMaxBatchSlots * sizeof(int32_t);
    if (!d_batch_state_ || d_batch_state_b_ < state_need) {
        free_tracked(d_batch_state_, d_batch_state_b_, q4_mem::device);
        d_batch_state_   = alloc_tracked(state_need, q4_mem::device);
        d_batch_state_b_ = align_up(state_need);
    }
    if (!h_batch_state_ || h_batch_state_b_ < state_need) {
        free_tracked(h_batch_state_, h_batch_state_b_, q4_mem::host_pinned);
        h_batch_state_   = alloc_tracked(state_need, q4_mem::host_pinned);
        h_batch_state_b_ = align_up(state_need);
    }
    if (!d_batch_argmax_scr_ || d_batch_argmax_sb_ < kBatchArgmaxScratchBytes) {
        free_tracked(d_batch_argmax_scr_, d_batch_argmax_sb_, q4_mem::device);
        d_batch_argmax_scr_ = alloc_tracked(kBatchArgmaxScratchBytes, q4_mem::device);
        d_batch_argmax_sb_  = align_up(kBatchArgmaxScratchBytes);
    }
    const size_t arg_need = kMaxBatchSlots * sizeof(int32_t);
    if (!d_batch_argmax_out_ || d_batch_argmax_ob_ < arg_need) {
        free_tracked(d_batch_argmax_out_, d_batch_argmax_ob_, q4_mem::device);
        d_batch_argmax_out_ = alloc_tracked(arg_need, q4_mem::device);
        d_batch_argmax_ob_  = align_up(arg_need);
    }
    if (!h_batch_argmax_out_ || h_batch_argmax_hb_ < arg_need) {
        free_tracked(h_batch_argmax_out_, h_batch_argmax_hb_, q4_mem::host_pinned);
        h_batch_argmax_out_ = alloc_tracked(arg_need, q4_mem::host_pinned);
        h_batch_argmax_hb_  = align_up(arg_need);
    }
    if (need_logits) {
        const size_t log_need = static_cast<size_t>(active_count) * static_cast<size_t>(vocab_size_) * sizeof(float);
        if (!h_batch_logits_pin_ || h_batch_logits_pb_ < log_need) {
            free_tracked(h_batch_logits_pin_, h_batch_logits_pb_, q4_mem::host_pinned);
            h_batch_logits_pin_ = alloc_tracked(log_need, q4_mem::host_pinned);
            h_batch_logits_pb_  = align_up(log_need);
        }
    }
}

void StepGraph::upload_batch_state(const q4_launch &launch, const uint32_t *tokens, const uint32_t *positions,
                                   uint32_t active_count) {
    int32_t *h_st = static_cast<int32_t *>(h_batch_state_);
    for (uint32_t i = 0; i < active_count; ++i) {
        h_st[i]                   = static_cast<int32_t>(tokens[i]);
        h_st[kMaxBatchSlots + i]  = static_cast<int32_t>(positions[i]);
    }
    ops_->copy(launch, d_batch_state_, h_st, 2u * kMaxBatchSlots * sizeof(int32_t));
}

bool StepGraph::emit_batch_argmax(const q4_launch &launch, const float *d_batch_logits, uint32_t active_count) {
    if (!ops_ || !d_batch_logits || active_count == 0u || active_count > kMaxBatchSlots) return false;
    if (!d_batch_argmax_scr_ || !d_batch_argmax_out_) return false;
    return ops_->argmax_rows(launch, d_batch_logits, static_cast<int32_t>(active_count),
                             static_cast<int32_t>(vocab_size_), d_batch_argmax_scr_,
                             static_cast<int32_t *>(d_batch_argmax_out_));
}

void StepGraph::ensure_logits_pinned() {
    const size_t need = static_cast<size_t>(vocab_size_) * sizeof(float);
    if (h_logits_pinned_ != nullptr && h_logits_pin_b_ >= need) return;
    if (h_logits_pinned_ != nullptr && ops_ != nullptr) {
        ops_->sync(q4_launch{dev_, q4_queue_compute});
    }
    free_tracked(h_logits_pinned_, h_logits_pin_b_, q4_mem::host_pinned);
    h_logits_pinned_ = alloc_tracked(need, q4_mem::host_pinned);
    h_logits_pin_b_  = align_up(need);
}

void StepGraph::upload_step_state(const q4_launch &launch, uint32_t token, uint32_t position) {
    if (void_in_flight_ >= kStepStateSlots) {
        ops_->sync(launch);
        void_in_flight_ = 0;
    }
    const uint32_t slot = step_state_slot_ % kStepStateSlots;
    step_state_slot_    = (slot + 1u) % kStepStateSlots;
    int32_t *h_st       = static_cast<int32_t *>(h_step_state_) + static_cast<size_t>(slot) * 2u;
    h_st[0]             = static_cast<int32_t>(token);
    h_st[1]             = static_cast<int32_t>(position);
    ops_->copy(launch, d_step_state_, h_st, 2u * sizeof(int32_t));
}

bool StepGraph::emit_argmax(const q4_launch &launch, const float *d_logits) {
    if (!ops_ || !d_logits || !d_argmax_scratch_ || !d_argmax_out_) return false;
    return ops_->argmax_rows(launch, d_logits, 1, static_cast<int32_t>(vocab_size_),
                             d_argmax_scratch_, static_cast<int32_t *>(d_argmax_out_));
}

uint32_t StepGraph::run_argmax(const q4_launch &launch, uint32_t token, uint32_t position,
                               const StepGraphKey &key, bool can_capture, const EmitFn &emit_fn) {
    if (!ops_) throw std::runtime_error("StepGraph: not initialized");
    upload_step_state(launch, token, position);
    const int32_t *d_tok = static_cast<const int32_t *>(d_step_state_);
    const int32_t *d_pos = d_tok + 1;

    if (enabled_ && dev_graphs_ && can_capture) {
        if (graph_argmax_ >= 0 && key != key_argmax_) {
            try {
                ops_->graph_free(graph_argmax_);
            } catch (...) {
            }
            graph_argmax_ = -1;
            ++stats_.invalidations;
        }
        bool ready = (graph_argmax_ >= 0);
        if (!ready) {
            const uint64_t epoch_before = invalidation_epoch_;
            ScopedGraphHandle gh(ops_);
            auto disarm = [this]() {
                enabled_ = false;
                invalidate();
            };
            ready = capture_graph_safe(
                *ops_, launch, gh.raw_ref(),
                [&]() { emit_fn(d_tok, d_pos, /*with_argmax=*/true); },
                disarm, &first_failure_, &stats_.capture_failures);
            if (ready && gh.get() >= 0) {
                if (invalidation_epoch_ != epoch_before || !enabled_ || !dev_graphs_) {
                    gh.reset();
                    ready = false;
                } else {
                    graph_argmax_ = gh.release();
                    key_argmax_   = key;
                    ++stats_.captures;
                }
            } else {
                ready = false;
            }
        }
        if (ready) {
            try {
                ops_->graph_launch(launch, graph_argmax_);
                ++stats_.replays;
            } catch (const std::exception &ex) {
                record_failure(&first_failure_, StepGraphFailurePhase::Launch, ex.what(), /*aborted_cleanly=*/true);
                enabled_ = false;
                invalidate();
                throw;
            }
        } else {
            emit_fn(d_tok, d_pos, /*with_argmax=*/true);
            ++stats_.fallbacks;
        }
    } else {
        emit_fn(d_tok, d_pos, /*with_argmax=*/true);
        ++stats_.fallbacks;
    }

    int32_t *h_out = static_cast<int32_t *>(h_argmax_out_);
    ops_->copy(launch, h_out, d_argmax_out_, sizeof(int32_t));
    ops_->sync(launch);
    void_in_flight_ = 0;
    const int32_t best = h_out[0];
    if (best < 0 || static_cast<uint32_t>(best) >= vocab_size_) {
        throw std::runtime_error("StepGraph: non-finite logits or invalid argmax");
    }
    return static_cast<uint32_t>(best);
}

std::vector<float> StepGraph::run_logits(const q4_launch &launch, uint32_t token, uint32_t position,
                                         const StepGraphKey &key, bool can_capture,
                                         const float *d_logits, const EmitFn &emit_fn) {
    if (!ops_) throw std::runtime_error("StepGraph: not initialized");
    ensure_logits_pinned();
    upload_step_state(launch, token, position);
    const int32_t *d_tok = static_cast<const int32_t *>(d_step_state_);
    const int32_t *d_pos = d_tok + 1;

    if (enabled_ && dev_graphs_ && can_capture) {
        if (graph_logits_ >= 0 && key != key_logits_) {
            try {
                ops_->graph_free(graph_logits_);
            } catch (...) {
            }
            graph_logits_ = -1;
            ++stats_.invalidations;
        }
        bool ready = (graph_logits_ >= 0);
        if (!ready) {
            const uint64_t epoch_before = invalidation_epoch_;
            ScopedGraphHandle gh(ops_);
            auto disarm = [this]() {
                enabled_ = false;
                invalidate();
            };
            ready = capture_graph_safe(
                *ops_, launch, gh.raw_ref(),
                [&]() { emit_fn(d_tok, d_pos, /*with_argmax=*/false); },
                disarm, &first_failure_, &stats_.capture_failures);
            if (ready && gh.get() >= 0) {
                if (invalidation_epoch_ != epoch_before || !enabled_ || !dev_graphs_) {
                    gh.reset();
                    ready = false;
                } else {
                    graph_logits_ = gh.release();
                    key_logits_   = key;
                    ++stats_.captures;
                }
            } else {
                ready = false;
            }
        }
        if (ready) {
            try {
                ops_->graph_launch(launch, graph_logits_);
                ++stats_.replays;
            } catch (const std::exception &ex) {
                record_failure(&first_failure_, StepGraphFailurePhase::Launch, ex.what(), /*aborted_cleanly=*/true);
                enabled_ = false;
                invalidate();
                throw;
            }
        } else {
            emit_fn(d_tok, d_pos, /*with_argmax=*/false);
            ++stats_.fallbacks;
        }
    } else {
        emit_fn(d_tok, d_pos, /*with_argmax=*/false);
        ++stats_.fallbacks;
    }

    float *h_log = static_cast<float *>(h_logits_pinned_);
    ops_->copy(launch, h_log, d_logits, static_cast<size_t>(vocab_size_) * sizeof(float));
    ops_->sync(launch);
    void_in_flight_ = 0;
    std::vector<float> logits(h_log, h_log + vocab_size_);
    for (float l : logits) {
        if (!std::isfinite(l)) {
            throw std::runtime_error("StepGraph: non-finite logits");
        }
    }
    return logits;
}

void StepGraph::run_void(const q4_launch &launch, uint32_t token, uint32_t position,
                         const StepGraphKey &key, bool can_capture, const EmitFn &emit_fn) {
    if (!ops_) throw std::runtime_error("StepGraph: not initialized");
    upload_step_state(launch, token, position);
    const int32_t *d_tok = static_cast<const int32_t *>(d_step_state_);
    const int32_t *d_pos = d_tok + 1;

    if (enabled_ && dev_graphs_ && can_capture) {
        if (graph_void_ >= 0 && key != key_void_) {
            try {
                ops_->graph_free(graph_void_);
            } catch (...) {
            }
            graph_void_ = -1;
            ++stats_.invalidations;
        }
        bool ready = (graph_void_ >= 0);
        if (!ready) {
            const uint64_t epoch_before = invalidation_epoch_;
            ScopedGraphHandle gh(ops_);
            auto disarm = [this]() {
                enabled_ = false;
                invalidate();
            };
            ready = capture_graph_safe(
                *ops_, launch, gh.raw_ref(),
                [&]() { emit_fn(d_tok, d_pos, /*with_argmax=*/false); },
                disarm, &first_failure_, &stats_.capture_failures);
            if (ready && gh.get() >= 0) {
                if (invalidation_epoch_ != epoch_before || !enabled_ || !dev_graphs_) {
                    gh.reset();
                    ready = false;
                } else {
                    graph_void_ = gh.release();
                    key_void_   = key;
                    ++stats_.captures;
                }
            } else {
                ready = false;
            }
        }
        if (ready) {
            try {
                ops_->graph_launch(launch, graph_void_);
                ++stats_.replays;
            } catch (const std::exception &ex) {
                record_failure(&first_failure_, StepGraphFailurePhase::Launch, ex.what(), /*aborted_cleanly=*/true);
                enabled_ = false;
                invalidate();
                throw;
            }
        } else {
            emit_fn(d_tok, d_pos, /*with_argmax=*/false);
            ++stats_.fallbacks;
        }
    } else {
        emit_fn(d_tok, d_pos, /*with_argmax=*/false);
        ++stats_.fallbacks;
    }
    ++void_in_flight_;
}

BatchGraphKeyTransition StepGraph::run_batch_argmax(const q4_launch &launch, const uint32_t *tokens,
                                                    const uint32_t *positions, uint32_t active_count,
                                                    const BatchStepGraphKey &key, bool can_capture,
                                                    const BatchEmitFn &emit_fn, std::vector<uint32_t> &argmax_out) {
    if (!ops_) throw std::runtime_error("StepGraph: not initialized");
    ensure_batch_buffers(active_count, /*need_logits=*/false);
    upload_batch_state(launch, tokens, positions, active_count);
    const int32_t *d_tok = static_cast<const int32_t *>(d_batch_state_);
    const int32_t *d_pos = d_tok + kMaxBatchSlots;

    BatchGraphKeyTransition tr{};
    if (enabled_ && dev_graphs_ && can_capture) {
        if (graph_batch_argmax_ >= 0 && key != key_batch_argmax_) {
            try {
                ops_->graph_free(graph_batch_argmax_);
            } catch (...) {
            }
            graph_batch_argmax_ = -1;
            ++stats_.batch_invalidations;
            ++stats_.invalidations;
            tr.invalidated = true;
        }
        bool ready = (graph_batch_argmax_ >= 0);
        if (!ready) {
            const uint64_t epoch_before = invalidation_epoch_;
            ScopedGraphHandle gh(ops_);
            auto disarm = [this]() {
                enabled_ = false;
                invalidate();
            };
            ready = capture_graph_safe(
                *ops_, launch, gh.raw_ref(),
                [&]() { emit_fn(d_tok, d_pos, active_count, /*with_argmax=*/true); },
                disarm, &first_failure_, &stats_.capture_failures);
            if (ready && gh.get() >= 0) {
                if (invalidation_epoch_ != epoch_before || !enabled_ || !dev_graphs_) {
                    gh.reset();
                    ready = false;
                } else {
                    graph_batch_argmax_ = gh.release();
                    key_batch_argmax_   = key;
                    ++stats_.batch_captures;
                    ++stats_.captures;
                    tr.captured = true;
                }
            } else {
                ready = false;
            }
        }
        if (ready) {
            try {
                ops_->graph_launch(launch, graph_batch_argmax_);
                ++stats_.batch_replays;
                ++stats_.replays;
                tr.replayed = !tr.captured;
            } catch (const std::exception &ex) {
                record_failure(&first_failure_, StepGraphFailurePhase::Launch, ex.what(), /*aborted_cleanly=*/true);
                enabled_ = false;
                invalidate();
                throw;
            }
        } else {
            emit_fn(d_tok, d_pos, active_count, /*with_argmax=*/true);
            ++stats_.batch_fallbacks;
            ++stats_.fallbacks;
        }
    } else {
        emit_fn(d_tok, d_pos, active_count, /*with_argmax=*/true);
        ++stats_.batch_fallbacks;
        ++stats_.fallbacks;
    }

    int32_t *h_out = static_cast<int32_t *>(h_batch_argmax_out_);
    ops_->copy(launch, h_out, d_batch_argmax_out_, static_cast<size_t>(active_count) * sizeof(int32_t));
    ops_->sync(launch);
    void_in_flight_ = 0;
    argmax_out.resize(active_count);
    for (uint32_t i = 0; i < active_count; ++i) {
        const int32_t best = h_out[i];
        if (best < 0 || static_cast<uint32_t>(best) >= vocab_size_) {
            throw std::runtime_error("StepGraph: non-finite batch logits or invalid argmax");
        }
        argmax_out[i] = static_cast<uint32_t>(best);
    }
    return tr;
}

BatchGraphKeyTransition StepGraph::run_batch_logits(const q4_launch &launch, const uint32_t *tokens,
                                                    const uint32_t *positions, uint32_t active_count,
                                                    const BatchStepGraphKey &key, bool can_capture,
                                                    const float *d_batch_logits, const BatchEmitFn &emit_fn,
                                                    std::vector<std::vector<float>> &logits_out) {
    if (!ops_) throw std::runtime_error("StepGraph: not initialized");
    ensure_batch_buffers(active_count, /*need_logits=*/true);
    upload_batch_state(launch, tokens, positions, active_count);
    const int32_t *d_tok = static_cast<const int32_t *>(d_batch_state_);
    const int32_t *d_pos = d_tok + kMaxBatchSlots;

    BatchGraphKeyTransition tr{};
    if (enabled_ && dev_graphs_ && can_capture) {
        if (graph_batch_logits_ >= 0 && key != key_batch_logits_) {
            try {
                ops_->graph_free(graph_batch_logits_);
            } catch (...) {
            }
            graph_batch_logits_ = -1;
            ++stats_.batch_invalidations;
            ++stats_.invalidations;
            tr.invalidated = true;
        }
        bool ready = (graph_batch_logits_ >= 0);
        if (!ready) {
            const uint64_t epoch_before = invalidation_epoch_;
            ScopedGraphHandle gh(ops_);
            auto disarm = [this]() {
                enabled_ = false;
                invalidate();
            };
            ready = capture_graph_safe(
                *ops_, launch, gh.raw_ref(),
                [&]() { emit_fn(d_tok, d_pos, active_count, /*with_argmax=*/false); },
                disarm, &first_failure_, &stats_.capture_failures);
            if (ready && gh.get() >= 0) {
                if (invalidation_epoch_ != epoch_before || !enabled_ || !dev_graphs_) {
                    gh.reset();
                    ready = false;
                } else {
                    graph_batch_logits_ = gh.release();
                    key_batch_logits_   = key;
                    ++stats_.batch_captures;
                    ++stats_.captures;
                    tr.captured = true;
                }
            } else {
                ready = false;
            }
        }
        if (ready) {
            try {
                ops_->graph_launch(launch, graph_batch_logits_);
                ++stats_.batch_replays;
                ++stats_.replays;
                tr.replayed = !tr.captured;
            } catch (const std::exception &ex) {
                record_failure(&first_failure_, StepGraphFailurePhase::Launch, ex.what(), /*aborted_cleanly=*/true);
                enabled_ = false;
                invalidate();
                throw;
            }
        } else {
            emit_fn(d_tok, d_pos, active_count, /*with_argmax=*/false);
            ++stats_.batch_fallbacks;
            ++stats_.fallbacks;
        }
    } else {
        emit_fn(d_tok, d_pos, active_count, /*with_argmax=*/false);
        ++stats_.batch_fallbacks;
        ++stats_.fallbacks;
    }

    float *h_log = static_cast<float *>(h_batch_logits_pin_);
    const size_t total_floats = static_cast<size_t>(active_count) * static_cast<size_t>(vocab_size_);
    ops_->copy(launch, h_log, d_batch_logits, total_floats * sizeof(float));
    ops_->sync(launch);
    void_in_flight_ = 0;
    logits_out.resize(active_count);
    for (uint32_t i = 0; i < active_count; ++i) {
        const float *row = h_log + static_cast<size_t>(i) * static_cast<size_t>(vocab_size_);
        logits_out[i].assign(row, row + vocab_size_);
        for (float l : logits_out[i]) {
            if (!std::isfinite(l)) {
                throw std::runtime_error("StepGraph: non-finite batch logits");
            }
        }
    }
    return tr;
}

void StepGraph::swap(StepGraph &o) noexcept {
    std::swap(ops_, o.ops_);
    std::swap(dev_, o.dev_);
    std::swap(vocab_size_, o.vocab_size_);
    std::swap(enabled_, o.enabled_);
    std::swap(dev_graphs_, o.dev_graphs_);
    std::swap(on_alloc_, o.on_alloc_);
    std::swap(on_free_, o.on_free_);
    std::swap(d_step_state_, o.d_step_state_);
    std::swap(d_step_state_b_, o.d_step_state_b_);
    std::swap(h_step_state_, o.h_step_state_);
    std::swap(h_step_state_b_, o.h_step_state_b_);
    std::swap(d_argmax_scratch_, o.d_argmax_scratch_);
    std::swap(d_argmax_scr_b_, o.d_argmax_scr_b_);
    std::swap(d_argmax_out_, o.d_argmax_out_);
    std::swap(d_argmax_out_b_, o.d_argmax_out_b_);
    std::swap(h_argmax_out_, o.h_argmax_out_);
    std::swap(h_argmax_out_b_, o.h_argmax_out_b_);
    std::swap(h_logits_pinned_, o.h_logits_pinned_);
    std::swap(h_logits_pin_b_, o.h_logits_pin_b_);
    std::swap(step_state_slot_, o.step_state_slot_);
    std::swap(void_in_flight_, o.void_in_flight_);
    std::swap(d_batch_state_, o.d_batch_state_);
    std::swap(d_batch_state_b_, o.d_batch_state_b_);
    std::swap(h_batch_state_, o.h_batch_state_);
    std::swap(h_batch_state_b_, o.h_batch_state_b_);
    std::swap(d_batch_argmax_scr_, o.d_batch_argmax_scr_);
    std::swap(d_batch_argmax_sb_, o.d_batch_argmax_sb_);
    std::swap(d_batch_argmax_out_, o.d_batch_argmax_out_);
    std::swap(d_batch_argmax_ob_, o.d_batch_argmax_ob_);
    std::swap(h_batch_argmax_out_, o.h_batch_argmax_out_);
    std::swap(h_batch_argmax_hb_, o.h_batch_argmax_hb_);
    std::swap(h_batch_logits_pin_, o.h_batch_logits_pin_);
    std::swap(h_batch_logits_pb_, o.h_batch_logits_pb_);
    std::swap(graph_argmax_, o.graph_argmax_);
    std::swap(graph_logits_, o.graph_logits_);
    std::swap(graph_void_, o.graph_void_);
    std::swap(graph_batch_argmax_, o.graph_batch_argmax_);
    std::swap(graph_batch_logits_, o.graph_batch_logits_);
    std::swap(seg_graphs_, o.seg_graphs_);
    std::swap(key_seg_, o.key_seg_);
    std::swap(key_argmax_, o.key_argmax_);
    std::swap(key_logits_, o.key_logits_);
    std::swap(key_void_, o.key_void_);
    std::swap(key_batch_argmax_, o.key_batch_argmax_);
    std::swap(key_batch_logits_, o.key_batch_logits_);
    std::swap(invalidation_epoch_, o.invalidation_epoch_);
    std::swap(stats_, o.stats_);
    std::swap(first_failure_, o.first_failure_);
    std::swap(on_pre_alloc_, o.on_pre_alloc_);
    std::swap(on_free_bytes_, o.on_free_bytes_);
    std::swap(on_failed_release_, o.on_failed_release_);
}

}  // namespace maya::exec
