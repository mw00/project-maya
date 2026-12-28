#pragma once

#include <algorithm>
#include <atomic>
#include <chrono>
#include <climits>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <mutex>
#include <string>
#include <thread>
#include <vector>
#if defined(_MSC_VER)
#include <intrin.h>
#endif

namespace maya::ds4 {

inline void ds4_state_relax() {
#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)
#if defined(_MSC_VER)
    _mm_pause();
#else
    __builtin_ia32_pause();
#endif
#elif defined(__aarch64__)
    asm volatile("yield");
#else
    std::this_thread::yield();
#endif
}

// Acquire/release atomic helpers over plain 32-bit unsigned host-mapped flag words shared between
// CPU threads and GPU streams (C++17-compatible across GCC, Clang, NVCC/MSVC, and TSan).
inline unsigned ds4_flag_load_acquire(const unsigned* p) {
#if defined(__GNUC__) || defined(__clang__)
    return __atomic_load_n(p, __ATOMIC_ACQUIRE);
#elif defined(_MSC_VER)
    static_assert(sizeof(long) == sizeof(uint32_t) && sizeof(unsigned) == sizeof(uint32_t), "32-bit flag word");
#if defined(_M_X64) || defined(_M_IX86)
    const unsigned v = *reinterpret_cast<const volatile unsigned*>(p);
    _ReadWriteBarrier();
    return v;
#else
    return static_cast<unsigned>(
        _InterlockedOr(const_cast<volatile long*>(reinterpret_cast<const volatile long*>(p)), 0L));
#endif
#elif defined(__cpp_lib_atomic_ref) && __cpp_lib_atomic_ref >= 201806L
    return std::atomic_ref<unsigned>(*const_cast<unsigned*>(p)).load(std::memory_order_acquire);
#else
    const unsigned v = *reinterpret_cast<const volatile unsigned*>(p);
    std::atomic_thread_fence(std::memory_order_acquire);
    return v;
#endif
}

inline void ds4_flag_store_release(unsigned* p, unsigned v) {
#if defined(__GNUC__) || defined(__clang__)
    __atomic_store_n(p, v, __ATOMIC_RELEASE);
#elif defined(_MSC_VER)
    static_assert(sizeof(long) == sizeof(uint32_t) && sizeof(unsigned) == sizeof(uint32_t), "32-bit flag word");
#if defined(_M_X64) || defined(_M_IX86)
    _ReadWriteBarrier();
    *reinterpret_cast<volatile unsigned*>(p) = v;
#else
    (void) _InterlockedExchange(reinterpret_cast<volatile long*>(p), static_cast<long>(v));
#endif
#elif defined(__cpp_lib_atomic_ref) && __cpp_lib_atomic_ref >= 201806L
    std::atomic_ref<unsigned>(*p).store(v, std::memory_order_release);
#else
    std::atomic_thread_fence(std::memory_order_release);
    *reinterpret_cast<volatile unsigned*>(p) = v;
#endif
}

inline void ds4_flag_store_seq_cst(unsigned* p, unsigned v) {
#if defined(__GNUC__) || defined(__clang__)
    __atomic_store_n(p, v, __ATOMIC_SEQ_CST);
#elif defined(_MSC_VER)
    static_assert(sizeof(long) == sizeof(uint32_t) && sizeof(unsigned) == sizeof(uint32_t), "32-bit flag word");
    (void) _InterlockedExchange(reinterpret_cast<volatile long*>(p), static_cast<long>(v));
#elif defined(__cpp_lib_atomic_ref) && __cpp_lib_atomic_ref >= 201806L
    std::atomic_ref<unsigned>(*p).store(v, std::memory_order_seq_cst);
#else
    std::atomic_thread_fence(std::memory_order_seq_cst);
    *reinterpret_cast<volatile unsigned*>(p) = v;
    std::atomic_thread_fence(std::memory_order_seq_cst);
#endif
}

// Chunk admission & yield/stop boundary state shared across GPU worker threads and late Engram waits.
// Admitted chunks (< halt_k) finish cleanly across soft yields and multi-GPU Stops; only real device
// or reader failures (eg_abort) or a single-GPU hard Stop abort mid-chunk.
struct ChunkAdmissionState {
    enum class LateEngramWait { kOk = 0, kHalted = 1, kAborted = 2 };

    std::atomic<bool> halt{false};
    std::atomic<bool> yielding{false};
    mutable std::mutex mu;
    int halt_k = INT_MAX;
    int halt_seen = -1;

    void reset_run() {
        halt.store(false, std::memory_order_release);
        yielding.store(false, std::memory_order_release);
        std::lock_guard<std::mutex> lk(mu);
        halt_k = INT_MAX;
        halt_seen = -1;
    }

    bool admit_chunk(int k) {
        std::lock_guard<std::mutex> lk(mu);
        if (k >= halt_k) return false;
        halt_seen = std::max(halt_seen, k);
        return true;
    }

    void request_halt(bool is_stop) {
        yielding.store(!is_stop, std::memory_order_release);
        {
            std::lock_guard<std::mutex> lk(mu);
            if (halt_k == INT_MAX) halt_k = halt_seen + 1;
        }
        halt.store(true, std::memory_order_release);
    }

    bool past_halt(int k) const {
        if (!halt.load(std::memory_order_acquire)) return false;
        std::lock_guard<std::mutex> lk(mu);
        return k >= halt_k;
    }

    bool halt_now(size_t n_devs) const {
        return n_devs == 1 && halt.load(std::memory_order_acquire) && !yielding.load(std::memory_order_acquire);
    }

    int admitted_limit() const {
        std::lock_guard<std::mutex> lk(mu);
        return halt_k;
    }

    LateEngramWait wait_late_engram(const std::atomic<unsigned>& layer_seq, unsigned target_seq, int k, size_t n_devs,
                                    const std::atomic<bool>& eg_abort) const {
        while ((int) (layer_seq.load(std::memory_order_acquire) - target_seq) < 0) {
            if (eg_abort.load(std::memory_order_acquire)) return LateEngramWait::kAborted;
            if (halt_now(n_devs) || past_halt(k)) return LateEngramWait::kHalted;
            std::this_thread::sleep_for(std::chrono::microseconds(20));
        }
        return LateEngramWait::kOk;
    }
};

// Synchronization state shared between CPU prefill workers and TP GPU ranks.
// Soft yields and multi-GPU Stop let already-admitted chunks complete; only real
// member/event failures set abort/failed and publish a distinct failed_seq status.
struct CpuPrefillSync {
    std::atomic<uint64_t> x16_rec_seq[2][16] = {};
    std::atomic<uint64_t> ready_seq[2] = {};
    std::atomic<uint64_t> done_seq[2] = {};
    std::atomic<uint64_t> failed_seq[2] = {};
    std::atomic<bool> abort{false};
    std::atomic<bool> failed{false};

    void mark_abort() {
        failed.store(true, std::memory_order_release);
        abort.store(true, std::memory_order_release);
    }

    void mark_job_failed(int sl, uint64_t seq) {
        failed.store(true, std::memory_order_release);
        abort.store(true, std::memory_order_release);
        failed_seq[sl].store(seq, std::memory_order_release);
        ready_seq[sl].store(seq, std::memory_order_release);
    }

    void mark_job_ok(int sl, uint64_t seq) {
        ready_seq[sl].store(seq, std::memory_order_release);
    }

    bool slot_failed(int sl, uint64_t seq) const {
        return failed_seq[sl].load(std::memory_order_acquire) >= seq || failed.load(std::memory_order_acquire);
    }

    // Waits until slot `sl` is free for reuse (two-slot ring: done_seq >= seq - 2).
    // Ignores soft yield / halt so already-admitted chunks complete cleanly; aborts only on real failure.
    bool wait_slot_reuse(int sl, uint64_t seq) const {
        if (seq < 3) return !abort.load(std::memory_order_acquire);
        int spins = 0;
        while (done_seq[sl].load(std::memory_order_acquire) < seq - 2) {
            if (abort.load(std::memory_order_acquire)) return false;
            if (++spins > 2000) std::this_thread::sleep_for(std::chrono::microseconds(20));
            else ds4_state_relax();
        }
        return !abort.load(std::memory_order_acquire);
    }

    // Waits until member `m` has recorded its x16 input event for `seq`.
    // Ignores soft yield / halt so already-admitted chunks complete cleanly; aborts only on real failure.
    bool wait_member_x16(int sl, int m, uint64_t seq) const {
        int spins = 0;
        while (x16_rec_seq[sl][m].load(std::memory_order_acquire) < seq) {
            if (abort.load(std::memory_order_acquire)) return false;
            if (++spins > 2000) std::this_thread::sleep_for(std::chrono::microseconds(20));
            else ds4_state_relax();
        }
        return !abort.load(std::memory_order_acquire);
    }

    // Resets all per-run cancellation flags and slot counters together once worker/reducer/copies are drained.
    void reset_run() {
        abort.store(false, std::memory_order_release);
        failed.store(false, std::memory_order_release);
        for (int sl = 0; sl < 2; ++sl) {
            ready_seq[sl].store(0, std::memory_order_release);
            done_seq[sl].store(0, std::memory_order_release);
            failed_seq[sl].store(0, std::memory_order_release);
            for (int m = 0; m < 16; ++m) x16_rec_seq[sl][m].store(0, std::memory_order_release);
        }
    }
};

// Per-run abort/wakeup state for HostReducer: separates permanent teardown (`stop`) from
// recoverable per-run failure (`run_abort`/`run_failed`), tracks the highest registered
// wait sequence per slot before any rank enqueues a GPU wait, stops new admission on failure,
// and guarantees wakeup for every registered slot even when the lead never submitted a job.
struct HostReducerSync {
    enum class WaitResult { kOk = 0, kRunAborted = 1, kStopped = 2 };
    static constexpr int kMaxSlots = 4;

    std::atomic<bool> stop{false};
    std::atomic<bool> run_abort{false};
    std::atomic<bool> run_failed{false};

    mutable std::mutex wait_mu;
    bool slot_has_wait[kMaxSlots] = {};
    unsigned slot_max_wait[kMaxSlots] = {};

    // Called by every rank before enqueuing a host-reduced GPU wait.
    // Returns false once the run is aborted or stopped, preventing new GPU waits from being admitted.
    bool register_wait(int slot, unsigned seq) {
        std::lock_guard<std::mutex> lk(wait_mu);
        if (stop.load(std::memory_order_acquire) || run_abort.load(std::memory_order_acquire)) return false;
        if (slot >= 0 && slot < kMaxSlots) {
            if (!slot_has_wait[slot] || (int) (seq - slot_max_wait[slot]) > 0) {
                slot_max_wait[slot] = seq;
                slot_has_wait[slot] = true;
            }
        }
        return true;
    }

    void abort_run() {
        std::lock_guard<std::mutex> lk(wait_mu);
        run_failed.store(true, std::memory_order_release);
        run_abort.store(true, std::memory_order_release);
    }

    void abort_and_wake(unsigned* bflags, int nm, int slots, int ar_blocks) {
        std::lock_guard<std::mutex> lk(wait_mu);
        run_failed.store(true, std::memory_order_release);
        run_abort.store(true, std::memory_order_release);
        wake_all_registered_locked(bflags, nm, slots, ar_blocks);
    }

    void wake_all_registered(unsigned* bflags, int nm, int slots, int ar_blocks) const {
        std::lock_guard<std::mutex> lk(wait_mu);
        wake_all_registered_locked(bflags, nm, slots, ar_blocks);
    }

    void wake_slot_for_abort(unsigned* bflags, int nm, int slots, int ar_blocks, int slot, int p_from, int NP,
                             unsigned job_seq) const {
        unsigned wseq = job_seq;
        int p_lo = p_from;
        int p_hi = NP;
        {
            std::lock_guard<std::mutex> lk(wait_mu);
            if (slot >= 0 && slot < kMaxSlots && slot_has_wait[slot] && (int) (slot_max_wait[slot] - wseq) > 0) {
                wseq = slot_max_wait[slot];
                p_lo = 0;
                p_hi = ar_blocks;
            }
        }
        wake_output_flags(bflags, nm, slots, ar_blocks, slot, p_lo, p_hi, wseq);
    }

    void reset_run() {
        std::lock_guard<std::mutex> lk(wait_mu);
        run_abort.store(false, std::memory_order_release);
        run_failed.store(false, std::memory_order_release);
        for (int sl = 0; sl < kMaxSlots; ++sl) {
            slot_has_wait[sl] = false;
            slot_max_wait[sl] = 0;
        }
    }

    bool failed() const { return run_failed.load(std::memory_order_acquire); }
    bool aborted() const { return run_abort.load(std::memory_order_acquire) || stop.load(std::memory_order_acquire); }

    WaitResult wait_member_flags(const unsigned* rf, int nm, int fs, unsigned seq) {
        for (int m = 0; m < nm; ++m) {
            int spins = 0;
            while ((int) (ds4_flag_load_acquire(rf + (size_t) m * (size_t) fs) - seq) < 0) {
                if (stop.load(std::memory_order_acquire)) return WaitResult::kStopped;
                if (run_abort.load(std::memory_order_acquire)) {
                    run_failed.store(true, std::memory_order_release);
                    return WaitResult::kRunAborted;
                }
                if (++spins > 2000) std::this_thread::sleep_for(std::chrono::microseconds(20));
                else ds4_state_relax();
            }
        }
        return WaitResult::kOk;
    }

    WaitResult wait_cpu_ready(const std::atomic<uint64_t>* ready_seq, const std::atomic<uint64_t>* failed_seq,
                              const std::atomic<bool>* abort_flag, uint64_t wait_seq) {
        if (ready_seq == nullptr) return WaitResult::kOk;
        int spins = 0;
        while (ready_seq->load(std::memory_order_acquire) < wait_seq) {
            if (stop.load(std::memory_order_acquire)) return WaitResult::kStopped;
            if (run_abort.load(std::memory_order_acquire)) {
                run_failed.store(true, std::memory_order_release);
                return WaitResult::kRunAborted;
            }
            if (abort_flag != nullptr && abort_flag->load(std::memory_order_acquire)) {
                abort_run();
                return WaitResult::kRunAborted;
            }
            if (++spins > 2000) std::this_thread::sleep_for(std::chrono::microseconds(20));
            else ds4_state_relax();
        }
        if ((failed_seq != nullptr && failed_seq->load(std::memory_order_acquire) >= wait_seq) ||
            (abort_flag != nullptr && abort_flag->load(std::memory_order_acquire))) {
            abort_run();
            return WaitResult::kRunAborted;
        }
        return WaitResult::kOk;
    }

    static void wake_output_flags(unsigned* bflags, int nm, int slots, int ar_blocks, int slot, int p_from, int NP,
                                  unsigned seq) {
        if (bflags == nullptr) return;
        for (int q = p_from; q < NP; ++q) {
            ds4_flag_store_seq_cst(bflags + (((size_t) nm * (size_t) slots + (size_t) slot) * (size_t) ar_blocks +
                                             (size_t) q) *
                                                8u,
                                   seq);
        }
    }

private:
    void wake_all_registered_locked(unsigned* bflags, int nm, int slots, int ar_blocks) const {
        if (bflags == nullptr) return;
        const int lim = slots < kMaxSlots ? slots : kMaxSlots;
        for (int sl = 0; sl < lim; ++sl) {
            if (slot_has_wait[sl]) {
                wake_output_flags(bflags, nm, slots, ar_blocks, sl, 0, ar_blocks, slot_max_wait[sl]);
            }
        }
    }
};

// Registered-wait & abort wakeup state for TP-sharded indexer host-mapped flags (ix_flag / ix_ack).
struct ShardedIndexSync {
    std::atomic<bool> aborted{false};
    mutable std::mutex mu;
    bool has_seq[2] = {false, false};
    unsigned max_seq[2] = {0u, 0u};

    bool register_wait(int isl, unsigned seq) {
        std::lock_guard<std::mutex> lk(mu);
        if (aborted.load(std::memory_order_acquire)) return false;
        if (isl == 0 || isl == 1) {
            if (!has_seq[isl] || (int) (seq - max_seq[isl]) > 0) {
                max_seq[isl] = seq;
                has_seq[isl] = true;
            }
        }
        return true;
    }

    bool is_aborted() const { return aborted.load(std::memory_order_acquire); }

    void abort_and_wake(unsigned* const ix_flag[2], unsigned* const ix_ack[2], int nm) {
        std::lock_guard<std::mutex> lk(mu);
        aborted.store(true, std::memory_order_release);
        wake_locked(ix_flag, ix_ack, nm);
    }

    void wake_if_aborted(unsigned* const ix_flag[2], unsigned* const ix_ack[2], int nm) const {
        if (!aborted.load(std::memory_order_acquire)) return;
        std::lock_guard<std::mutex> lk(mu);
        wake_locked(ix_flag, ix_ack, nm);
    }

    void reset_run() {
        std::lock_guard<std::mutex> lk(mu);
        aborted.store(false, std::memory_order_release);
        has_seq[0] = has_seq[1] = false;
        max_seq[0] = max_seq[1] = 0u;
    }

private:
    void wake_locked(unsigned* const ix_flag[2], unsigned* const ix_ack[2], int nm) const {
        if (nm <= 0) return;
        for (int isl = 0; isl < 2; ++isl) {
            if (!has_seq[isl]) continue;
            const unsigned wseq = max_seq[isl];
            for (int m = 0; m < nm; ++m) {
                if (ix_flag[isl] != nullptr) ds4_flag_store_seq_cst(ix_flag[isl] + (size_t) m * 32u, wseq);
                if (ix_ack[isl] != nullptr) ds4_flag_store_seq_cst(ix_ack[isl] + (size_t) m * 32u, wseq);
            }
        }
    }
};

// Registered-wait & abort wakeup state for cross-group hand-off and KV-source host-mapped flags
// (hand_flag, hand_ack, src x_flag/x_flag1, src x_ack). Before enqueuing a stream wait, either
// observe its completion on the host (when host_timeout > 0) or register it for abort_and_wake()
// to release on failure.
struct ChunkSignalSync {
    struct Entry {
        unsigned* flags = nullptr;
        int n = 0;
        int stride = 0;
        unsigned max_seq = 0;
    };

    std::atomic<bool> aborted{false};
    std::atomic<bool> timed_out{false};
    mutable std::mutex mu;
    std::vector<Entry> entries;

    bool register_wait(unsigned* flags, int n, int stride, unsigned seq) {
        // Do not hold mu while waiting: a peer worker or coordinator can need it to abort the run.
        // The stream wait still follows for GPU memory ordering, but it never waits ahead of an
        // unsubmitted upstream signal.
        if (host_timeout.count() > 0 && flags != nullptr && n > 0) {
            bool have_deadline = false;
            std::chrono::steady_clock::time_point deadline{};
            for (int i = 0; i < n; ++i) {
                const unsigned* p = flags + (size_t) i * (size_t) stride;
                int spins = 0;
                while ((int) (ds4_flag_load_acquire(p) - seq) < 0) {
                    if (is_aborted()) return false;
                    if (!have_deadline) {
                        deadline = std::chrono::steady_clock::now() + host_timeout;
                        have_deadline = true;
                    }
                    if (++spins > 200) {
                        if (std::chrono::steady_clock::now() >= deadline) {
                            const unsigned cur = ds4_flag_load_acquire(p);
                            if ((int) (cur - seq) >= 0) break;
                            timed_out.store(true, std::memory_order_release);
                            std::fprintf(stderr,
                                         "ds4: chunk hand-off timed out after %lld ms at %u waiting for %u\n",
                                         (long long) host_timeout.count(), cur, seq);
                            abort_and_wake();
                            return false;
                        }
                        std::this_thread::sleep_for(std::chrono::microseconds(50));
                    } else {
                        ds4_state_relax();
                    }
                }
            }
            return !is_aborted();
        }
        std::lock_guard<std::mutex> lk(mu);
        if (aborted.load(std::memory_order_acquire)) return false;
        if (flags == nullptr || n <= 0) return true;
        for (Entry& e : entries) {
            if (e.flags == flags && e.n == n && e.stride == stride) {
                if ((int) (seq - e.max_seq) > 0) e.max_seq = seq;
                return true;
            }
        }
        entries.push_back({flags, n, stride, seq});
        return true;
    }

    bool is_aborted() const { return aborted.load(std::memory_order_acquire); }
    bool is_timed_out() const { return timed_out.load(std::memory_order_acquire); }
    const char* abort_reason() const { return is_timed_out() ? "chunk hand-off timed out" : "chunk run aborted"; }

    void abort_and_wake() {
        std::lock_guard<std::mutex> lk(mu);
        aborted.store(true, std::memory_order_release);
        wake_locked();
    }

    void wake_if_aborted() const {
        if (!aborted.load(std::memory_order_acquire)) return;
        std::lock_guard<std::mutex> lk(mu);
        wake_locked();
    }

    void reset_run(std::chrono::milliseconds wait_on_host = {}) {
        std::lock_guard<std::mutex> lk(mu);
        host_timeout = wait_on_host;
        aborted.store(false, std::memory_order_release);
        timed_out.store(false, std::memory_order_release);
        entries.clear();
    }

private:
    std::chrono::milliseconds host_timeout{};   // set before worker submission, immutable during the run

    void wake_locked() const {
        for (const Entry& e : entries) {
            if (e.flags == nullptr) continue;
            for (int i = 0; i < e.n; ++i) {
                unsigned* p = e.flags + (size_t) i * (size_t) e.stride;
                const unsigned cur = ds4_flag_load_acquire(p);
                if ((int) (cur - e.max_seq) < 0) ds4_flag_store_seq_cst(p, e.max_seq);
            }
        }
    }
};

// Retire every submitted flow read in [base, n_read) before clearing item storage, unpinning
// store slots, freeing layer-cache memory, or reusing staging buffers. Returns true only when
// every submitted item has reached left == 0 and been unpinned; returns false (preserving items,
// staging indices, and store pins) on timeout or missing queue so the caller can require reload.
template <class ItemDeque, class WaitFn, class UnpinFn>
bool retire_submitted_flow_reads(ItemDeque& items, size_t base, size_t n_read, WaitFn&& wait_any, UnpinFn&& unpin_item,
                                 int timeout_ms = 30000) {
    const size_t avail_end = base + items.size();
    const size_t end = n_read < avail_end ? n_read : avail_end;
    if (base >= end) return true;
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms);
    for (size_t i = base; i < end; ++i) {
        auto& it = items[i - base];
        while (it.left.load(std::memory_order_acquire) != 0) {
            if (std::chrono::steady_clock::now() >= deadline) return false;
            if (!wait_any(500)) {
                if (it.left.load(std::memory_order_acquire) != 0) return false;
                break;
            }
        }
        if (!unpin_item(it)) return false;
    }
    return true;
}

// Race-free atomic sticky failure and per-run chunk reset flags shared across GPU workers and the coordinator.
// Multiple ranks may report failure concurrently; only the single coordinator clears need_chunk_reset after all
// workers are idle and reset has completed.
struct ChunkDrainFlags {
    std::atomic<bool> drain_broken{false};
    std::atomic<bool> need_chunk_reset{false};

    bool is_drain_broken() const { return drain_broken.load(std::memory_order_acquire); }
    bool need_reset() const { return need_chunk_reset.load(std::memory_order_acquire); }
    void mark_drain_broken() {
        drain_broken.store(true, std::memory_order_release);
        need_chunk_reset.store(true, std::memory_order_release);
    }
    void mark_need_reset() { need_chunk_reset.store(true, std::memory_order_release); }
    void clear_need_reset() { need_chunk_reset.store(false, std::memory_order_release); }
};

enum class StreamPollStatus { kDone = 0, kPending = 1, kError = 2 };

enum class DrainFaultKind { kNone = 0, kCudaError = 1, kDrainTimeout = 2, kFlowRetire = 3 };

inline const char* drain_fault_kind_name(DrainFaultKind kind) {
    switch (kind) {
        case DrainFaultKind::kCudaError: return "cuda_error";
        case DrainFaultKind::kDrainTimeout: return "drain_timeout";
        case DrainFaultKind::kFlowRetire: return "flow_retire";
        default: return "none";
    }
}

struct DrainFaultInfo {
    DrainFaultKind kind = DrainFaultKind::kNone;
    int cuda_err = 0;
    std::string cuda_name;
    std::string cuda_msg;
    int dev_id = -1;
    std::string stream_label;
    int chunk_idx = -1;
    int layer_first = -1;
    int layer_last = -1;
    int at_layer = -1;
    std::string stage;
};

inline std::string format_drain_fault(const DrainFaultInfo& info) {
    std::string out = std::string("kind=") + drain_fault_kind_name(info.kind);
    if (info.cuda_err != 0 || !info.cuda_name.empty() || !info.cuda_msg.empty()) {
        out += " cuda=";
        out += !info.cuda_name.empty() ? info.cuda_name : "unknown";
        char buf[64];
        std::snprintf(buf, sizeof buf, " (%d", info.cuda_err);
        out += buf;
        if (!info.cuda_msg.empty()) {
            out += ": ";
            out += info.cuda_msg;
        }
        out += ")";
    }
    char num[128];
    std::snprintf(num, sizeof num, " dev=%d stream=", info.dev_id);
    out += num;
    out += !info.stream_label.empty() ? info.stream_label : "unknown";
    std::snprintf(num, sizeof num, " chunk=%d", info.chunk_idx);
    out += num;
    if (info.layer_first >= 0 && info.layer_last >= info.layer_first) {
        std::snprintf(num, sizeof num, " layers=%d..%d", info.layer_first, info.layer_last);
        out += num;
    } else {
        out += " layers=none";
    }
    if (info.at_layer >= 0) {
        std::snprintf(num, sizeof num, " at_layer=%d", info.at_layer);
        out += num;
    }
    if (!info.stage.empty()) {
        out += " stage=";
        out += info.stage;
    }
    return out;
}

// Thread-safe first-fault latch: preserves the earliest non-success drain fault across concurrent GPU ranks
// so later cascade errors never overwrite the root failure site.
class FirstDrainFault {
public:
    bool record(const DrainFaultInfo& info) {
        if (info.kind == DrainFaultKind::kNone) return false;
        std::lock_guard<std::mutex> lk(mu_);
        if (has_fault_.load(std::memory_order_relaxed)) return false;
        info_ = info;
        has_fault_.store(true, std::memory_order_release);
        return true;
    }
    bool has_fault() const { return has_fault_.load(std::memory_order_acquire); }
    DrainFaultInfo get() const {
        std::lock_guard<std::mutex> lk(mu_);
        return info_;
    }
    std::string format() const {
        std::lock_guard<std::mutex> lk(mu_);
        if (!has_fault_.load(std::memory_order_relaxed)) return {};
        return format_drain_fault(info_);
    }

private:
    mutable std::mutex mu_;
    std::atomic<bool> has_fault_{false};
    DrainFaultInfo info_{};
};

template <class StreamT>
struct LabeledStream {
    StreamT stream{};
    const char* label = "";
};

// Bounded stream drain over a sequence of labeled streams. Preserves the exact stream label, failure kind
// (cuda_error vs drain_timeout), and raw error code of the first failing stream.
template <class StreamRange, class QueryFn, class WakeFn, class OnFaultFn>
bool drain_labeled_streams_bounded(const StreamRange& streams, QueryFn&& query_stream, WakeFn&& wake_aborted,
                                   OnFaultFn&& on_first_fault, std::chrono::steady_clock::time_point deadline,
                                   bool stop_on_error) {
    bool all_ok = true;
    bool notified = false;
    auto report_fault = [&](const char* label, DrainFaultKind kind, int err_code) {
        all_ok = false;
        if (!notified) {
            notified = true;
            on_first_fault(label != nullptr ? label : "unknown", kind, err_code);
        }
    };
    for (const auto& entry : streams) {
        if (entry.stream == nullptr) continue;
        for (;;) {
            wake_aborted();
            int err_code = 0;
            const StreamPollStatus status = query_stream(entry.stream, err_code);
            if (status == StreamPollStatus::kDone) break;
            if (status == StreamPollStatus::kError) {
                report_fault(entry.label, DrainFaultKind::kCudaError, err_code);
                if (stop_on_error) return false;
                break;
            }
            if (std::chrono::steady_clock::now() >= deadline) {
                report_fault(entry.label, DrainFaultKind::kDrainTimeout, 0);
                if (stop_on_error) return false;
                break;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
    }
    return all_ok;
}

// Bounded stream drain over a sequence of streams. Never blocks indefinitely: polls each non-null stream until
// done, error, or the shared deadline expires. Invokes on_first_error() immediately on the first stream error or
// timeout so peer ranks and coordinator observe the abort without waiting for stalled streams.
template <class StreamRange, class QueryFn, class WakeFn, class OnErrorFn>
bool drain_streams_bounded(const StreamRange& streams, QueryFn&& query_stream, WakeFn&& wake_aborted,
                           OnErrorFn&& on_first_error, std::chrono::steady_clock::time_point deadline,
                           bool stop_on_error) {
    bool all_ok = true;
    bool notified = false;
    auto report_err = [&]() {
        all_ok = false;
        if (!notified) {
            notified = true;
            on_first_error();
        }
    };
    for (auto st : streams) {
        if (st == nullptr) continue;
        for (;;) {
            wake_aborted();
            const StreamPollStatus status = query_stream(st);
            if (status == StreamPollStatus::kDone) break;
            if (status == StreamPollStatus::kError) {
                report_err();
                if (stop_on_error) return false;
                break;
            }
            if (std::chrono::steady_clock::now() >= deadline) {
                report_err();
                if (stop_on_error) return false;
                break;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
    }
    return all_ok;
}

}  // namespace maya::ds4
