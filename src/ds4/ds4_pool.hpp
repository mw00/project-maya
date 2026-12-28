// src/ds4/ds4_pool.hpp - the DeepSeek engine's CPU workers: run(n, fn) runs fn(0..n-1) on the workers and the caller and
// returns when every job is done.  The design is glmfast::Workers' (src/core/glm_fast_state.hpp): one 64-bit ticket
// (generation << 32 | next index) claimed by CAS, so a worker that wakes late for an older batch can never take a job
// of the current one; idle workers spin for a while, then sleep on a condition variable.
#pragma once

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <deque>
#include <functional>
#include <mutex>
#include <thread>
#include <vector>

#include "ds4_os.hpp"
#if defined(_MSC_VER)
#include <intrin.h>
#endif

namespace maya::ds4 {

inline void cpu_relax() {
#if defined(_MSC_VER)
    _mm_pause();
#elif defined(__x86_64__) || defined(_M_X64)
    __builtin_ia32_pause();
#elif defined(__powerpc64__) || defined(__ppc64__) || defined(__PPC64__)
    __asm__ __volatile__("or 27,27,27" ::: "memory");   // POWER9: the low-priority spin hint
#endif
}

class Pool {
public:
    explicit Pool(int n, const std::vector<int>& cpus = {}, int spin_us = 200) : spin_us_(spin_us) {
        for (int i = 0; i < n; ++i) {
            th_.emplace_back([this] { loop(); });
            if (!cpus.empty()) os::pin_thread(th_.back(), cpus[(size_t) i % cpus.size()]);
        }
    }
    ~Pool() {
        quit_.store(true);
        {
            std::lock_guard<std::mutex> lk(mu_);
        }
        cv_.notify_all();
        for (auto& t : th_) t.join();
    }
    int size() const { return (int) th_.size() + 1; }

    /// One batch at a time: the pool has one batch's state (fn_, n_, done_), so a second thread's run() or start()
    /// waits for the first's to end (#1421, #2113: two threads overlapping batches mixed fn_ or outlived stack lambdas).
    /// Uncontended, the lock is all it costs.
    void run(int n, const std::function<void(int)>& fn) {
        start(n, fn);
        help();
        wait();
    }
    /// The batch goes to the workers; the caller may help() and must wait() before fn goes out of scope.  (Two pools
    /// - one a NUMA node - run at once this way: start both, help one, wait for both.)
    /// Acquires call_mu_ until the matching wait() returns, keeping start()..wait() mutually exclusive with run().
    void start(int n, const std::function<void(int)>& fn) {
        if (!call_mu_.try_lock()) {
            if (!shared_said_.exchange(true))
                std::fprintf(stderr, "ds4: two threads ran one CPU worker pool at once: the second waits for the first\n");
            call_mu_.lock();
        }
        n_ = n;
        if (n <= 0) {
            fn_.store(nullptr, std::memory_order_release);
            return;
        }
        uint64_t g = (gen_.load(std::memory_order_relaxed) + 1) & 0xffffffffu;
        if (g == 0) g = 1;
        ticket_.store((g << 32) | 0x7fffffffu, std::memory_order_seq_cst);
        fn_.store(&fn, std::memory_order_release);
        total_.store(n, std::memory_order_release);
        done_.store(0, std::memory_order_relaxed);
        ticket_.store(g << 32, std::memory_order_release);
        gen_.store(g, std::memory_order_release);
        // (store -> load: without the fence x86 may read sleeping_ before gen_ is visible, and a worker going to sleep
        // at that instant - its fetch_add, then gen_ - misses both the generation and the notify)
        std::atomic_thread_fence(std::memory_order_seq_cst);
        if (sleeping_.load(std::memory_order_acquire) > 0) {
            std::lock_guard<std::mutex> slk(mu_);
            cv_.notify_all();
        }
    }
    void help() {
        if (n_ > 0) work(gen_.load(std::memory_order_acquire));
    }
    void wait() {
        if (n_ > 0) {
            while (done_.load(std::memory_order_acquire) < n_) cpu_relax();
            n_ = 0;
        }
        fn_.store(nullptr, std::memory_order_release);
        call_mu_.unlock();
    }

private:
    void work(uint64_t g) {
        int local_done = 0;
        const std::function<void(int)>* fn = nullptr;
        const int nthr = (int) th_.size() + 1;
        // One job a ticket, as before #1717: contiguous blocks of n / (2 x threads) jobs measured 13.6% slower decode
        // on 3 V100s with DeepSeek-V4.1-Flash-1214 Maya-XS (CPU lane: ~4,200 experts a token, 20 threads; 49.8 vs
        // 57.7 tok/s, back to 56.9 with this; Jupiter, 15 Dec 2026) - uneven expert costs leave threads idle at the
        // end of a block.  (nthr is kept for a measured return to blocks.)
        (void) nthr;
        for (;;) {
            uint64_t t = ticket_.load(std::memory_order_acquire);
            if ((t >> 32) != g) break;
            const int n = total_.load(std::memory_order_acquire);
            const int i0 = (int) (t & 0xffffffffu);
            if (i0 >= n) break;
            if (!ticket_.compare_exchange_weak(t, t + 1, std::memory_order_acq_rel, std::memory_order_acquire))
                continue;
            if (fn == nullptr) fn = fn_.load(std::memory_order_acquire);
            (*fn)(i0);
            ++local_done;
        }
        if (local_done > 0) done_.fetch_add(local_done, std::memory_order_acq_rel);
    }
    void loop() {
        uint64_t seen = 0;   // (gen_ at construction: a batch start()ed before this thread first ran is still new)
        for (;;) {
            const auto t0 = std::chrono::steady_clock::now();
            uint64_t g;
            unsigned spin = 0;   // (the clock read every 256 spins only: the loop itself is a few ns, the vDSO
            for (;;) {           //  clock_gettime it made each iteration was a third of the lane's samples)
                g = gen_.load(std::memory_order_acquire);
                if (g != seen || quit_.load(std::memory_order_relaxed)) break;
                cpu_relax();
                if ((++spin & 0xffu) == 0 &&
                    std::chrono::steady_clock::now() - t0 > std::chrono::microseconds(spin_us_)) {
                    std::unique_lock<std::mutex> lk(mu_);
                    sleeping_.fetch_add(1);
                    cv_.wait(lk, [&] { return gen_.load() != seen || quit_.load(); });
                    sleeping_.fetch_sub(1);
                }
            }
            if (quit_.load()) return;
            seen = g;
            work(g);
        }
    }

    std::vector<std::thread> th_;
    int spin_us_;
    int n_ = 0;   // the current batch's size (protected by call_mu_)
    std::atomic<const std::function<void(int)>*> fn_{nullptr};
    alignas(64) std::atomic<uint64_t> ticket_{0};
    alignas(64) std::atomic<uint64_t> gen_{0};
    alignas(64) std::atomic<int> total_{0};
    alignas(64) std::atomic<int> done_{0};
    std::atomic<int> sleeping_{0};
    std::atomic<bool> quit_{false};
    std::mutex mu_;
    std::condition_variable cv_;
    std::mutex call_mu_;                     // start()..wait() and run() callers, one at a time
    std::atomic<bool> shared_said_{false};   // (its log line once)
};

/// (DS4_FLOW_DOWN_PART) rows [0, rows) of a matrix `pitch` bytes a row: each row's bytes [off, off + len) moved to the
/// front of the same buffer, side by side (row r to r len).  In place: row r's target ends at (r + 1) len, never past
/// row r + 1's bytes ((r + 1) pitch + off, len <= pitch), and memmove takes a row's overlap with itself
inline void compact_rows(uint8_t* base, size_t rows, size_t pitch, size_t off, size_t len) {
    for (size_t r = 0; r < rows; ++r) std::memmove(base + r * len, base + r * pitch + off, len);
}

/// File reads on threads of their own, in the order they were pushed, the pusher never waiting: the prompt path's
/// streamed experts (each part of an expert a job), unbuffered where the job has a direct descriptor and its range is
/// not all in the page cache already (the disk straight into dst, the cache neither used nor disturbed), buffered
/// otherwise or when the unbuffered read fails - the bytes land at dst + off % os::kDirectAlign either way.  A job's `left` is
/// counted down when it is done (`bad` set if it failed); wait_any() sleeps until some job finished or the timeout.
class IoQueue {
public:
    struct Job {
        os::fd_t fd = os::kBadFd, dfd = os::kBadFd;
        uint64_t off = 0, len = 0;
        uint8_t* dst = nullptr;
        std::atomic<int>* left = nullptr;
        std::atomic<bool>* bad = nullptr;
        const uint8_t* mem = nullptr;   // non-null: a copy of len bytes from memory to dst instead of a read
        const void* map = nullptr;      // the range in the file's mapping: all in the page cache, it is read buffered
        uint8_t* keep = nullptr;        // non-null (a read): the len bytes read copied here as well
        // non-null: a copy of len bytes out of device ddev's memory to dst by dcopy (the caller's, so this header
        // needs no GPU runtime) instead of a read - DS4_FLOW_HELPER's experts out of the helper's pool
        const void* dmem = nullptr;
        int ddev = -1;
        bool (*dcopy)(int dev, void* dst, const void* src, size_t n) = nullptr;
        // non-null (a buffered read several readers share - DS4_FLOW_DOWN_SHARE): counted once read (or failed); the
        // share_n-th count drops the range from the page cache (fd, off, len) and starts the count again
        std::atomic<uint8_t>* share = nullptr;
        int share_n = 0;
        // nonzero (DS4_FLOW_DOWN_PART): once read (or copied), the bytes are crows rows cpitch apart, of which each
        // row's [coff, coff + clen) is kept - compacted to the front of where they landed (compact_rows), before `left`
        // counts
        size_t crows = 0, cpitch = 0, coff = 0, clen = 0;
        int tag = -1;   // optional profiling tag (0/1: stripe part)
    };
    explicit IoQueue(int n, bool iocp_direct = false) {
#if defined(_WIN32)
        const char* iv = std::getenv("DS4_IO_IOCP");
        const bool iocp_env = !(iv != nullptr && std::atoi(iv) == 0);
        if (iocp_direct && iocp_env) {
            iocp_ = CreateIoCompletionPort(INVALID_HANDLE_VALUE, nullptr, 0, 1);
            if (iocp_ != nullptr) {
                const char* qe = std::getenv("DS4_IO_QD");
                const char* qpe = std::getenv("DS4_IO_QD_PRE");
                iocp_qd_ = qe != nullptr ? std::max(8, std::min(64, std::atoi(qe))) : 24;
                iocp_qd_pre_ = qpe != nullptr ? std::max(4, std::min(iocp_qd_, std::atoi(qpe)))
                                              : std::min(iocp_qd_, std::max(8, iocp_qd_ - 8));
                use_iocp_ = true;
                th_.emplace_back([this] { iocp_loop(); });
                const int mem_th = std::max(2, std::min(6, n));
                for (int i = 0; i < mem_th; ++i) th_.emplace_back([this] { mem_loop(); });
                return;
            }
        }
#else
        (void) iocp_direct;
#endif
        for (int i = 0; i < n; ++i) th_.emplace_back([this] { loop(); });
    }
    ~IoQueue() {
        {
            std::lock_guard<std::mutex> lk(mu_);
            quit_ = true;
        }
#if defined(_WIN32)
        if (use_iocp_ && iocp_ != nullptr) PostQueuedCompletionStatus(iocp_, 0, kWakeKey, nullptr);
#endif
        cv_.notify_all();
        for (auto& t : th_) t.join();
#if defined(_WIN32)
        if (iocp_ != nullptr) CloseHandle(iocp_);
#endif
    }
    bool iocp_active() const {
#if defined(_WIN32)
        return use_iocp_;
#else
        return false;
#endif
    }
    void push(const Job* jobs, int n) {
#if defined(_WIN32)
        if (use_iocp_) {
            int n_io = 0, n_mem = 0;
            {
                std::lock_guard<std::mutex> lk(mu_);
                for (int i = 0; i < n; ++i) {
                    if (jobs[i].mem != nullptr || jobs[i].dmem != nullptr) {
                        mq_.push_back(jobs[i]);
                        ++n_mem;
                    } else {
                        q_.push_back(jobs[i]);
                        ++n_io;
                    }
                }
            }
            if (n_io > 0 && iocp_inflight_.load(std::memory_order_seq_cst) < iocp_qd_)
                PostQueuedCompletionStatus(iocp_, 0, kWakeKey, nullptr);
            if (n_mem == 1) cv_.notify_one();
            else if (n_mem > 1) cv_.notify_all();
            return;
        }
#endif
        {
            std::lock_guard<std::mutex> lk(mu_);
            for (int i = 0; i < n; ++i) q_.push_back(jobs[i]);
        }
        if (n == 1) cv_.notify_one();
        else cv_.notify_all();
    }
    void push_prefetch(const Job* jobs, int n) {
        {
            std::lock_guard<std::mutex> lk(mu_);
            for (int i = 0; i < n; ++i) pq_.push_back(jobs[i]);
        }
#if defined(_WIN32)
        if (use_iocp_) {
            if (iocp_inflight_.load(std::memory_order_seq_cst) < iocp_qd_)
                PostQueuedCompletionStatus(iocp_, 0, kWakeKey, nullptr);
            return;
        }
#endif
        if (n == 1) cv_.notify_one();
        else cv_.notify_all();
    }
    void clear_prefetch() {
        std::deque<Job> dropped;
        {
            std::lock_guard<std::mutex> lk(mu_);
            dropped.swap(pq_);
        }
        for (const Job& j : dropped) {
            if (j.bad != nullptr) j.bad->store(true, std::memory_order_release);
            if (j.left != nullptr) j.left->fetch_sub(1, std::memory_order_acq_rel);
        }
    }
    void wait_any(int us) {
        const uint64_t seen = done_.load(std::memory_order_acquire);
        // Short spin avoids OS condition_variable wakeup latency (~0.3-0.5 ms on Windows) when NVMe completions
        // arrive every ~0.1-0.2 ms.
        for (int s = 0; s < 256; ++s) {
            if (done_.load(std::memory_order_acquire) != seen) return;
            cpu_relax();
        }
        waiters_.fetch_add(1, std::memory_order_seq_cst);
        {
            std::unique_lock<std::mutex> lk(done_mu_);
            done_cv_.wait_for(lk, std::chrono::microseconds(us),
                              [&] { return done_.load(std::memory_order_seq_cst) != seen; });
        }
        waiters_.fetch_sub(1, std::memory_order_release);
    }
    double busy_ms() const { return busy_us_.load(std::memory_order_relaxed) / 1000.0; }
    uint64_t direct_bytes() const { return direct_.load(std::memory_order_relaxed); }
    uint64_t buffered_bytes() const { return buffered_.load(std::memory_order_relaxed); }
    uint64_t device_bytes() const { return device_.load(std::memory_order_relaxed); }
    void set_prof(bool on) { prof_on_.store(on, std::memory_order_relaxed); }
    void reset_prof() {
        for (int i = 0; i < 2; ++i) {
            part_bytes_[i].store(0, std::memory_order_relaxed);
            part_ns_[i].store(0, std::memory_order_relaxed);
            part_cnt_[i].store(0, std::memory_order_relaxed);
        }
        mem_bytes_.store(0, std::memory_order_relaxed);
        mem_ns_.store(0, std::memory_order_relaxed);
        mem_cnt_.store(0, std::memory_order_relaxed);
    }
    std::string prof_summary() const {
        char buf[256];
        const uint64_t c0 = part_cnt_[0].load(std::memory_order_relaxed);
        const uint64_t c1 = part_cnt_[1].load(std::memory_order_relaxed);
        const uint64_t cm = mem_cnt_.load(std::memory_order_relaxed);
        const double b0 = (double) part_bytes_[0].load(std::memory_order_relaxed) / 1e9;
        const double b1 = (double) part_bytes_[1].load(std::memory_order_relaxed) / 1e9;
        const double bm = (double) mem_bytes_.load(std::memory_order_relaxed) / 1e9;
        const double ms0 = (double) part_ns_[0].load(std::memory_order_relaxed) / 1e6;
        const double ms1 = (double) part_ns_[1].load(std::memory_order_relaxed) / 1e6;
        const double msm = (double) mem_ns_.load(std::memory_order_relaxed) / 1e6;
        std::snprintf(buf, sizeof buf,
                      "part0=%llu (%.1f GB, %.3f ms/read) part1=%llu (%.1f GB, %.3f ms/read) ram_copy=%llu (%.1f GB, %.3f ms/copy)",
                      (unsigned long long) c0, b0, c0 ? ms0 / (double) c0 : 0.0,
                      (unsigned long long) c1, b1, c1 ? ms1 / (double) c1 : 0.0,
                      (unsigned long long) cm, bm, cm ? msm / (double) cm : 0.0);
        return buf;
    }

private:
    void notify_done() {
        done_.fetch_add(1, std::memory_order_seq_cst);
        if (waiters_.load(std::memory_order_seq_cst) > 0) {
            std::lock_guard<std::mutex> lk(done_mu_);
            done_cv_.notify_all();
        }
    }
    void loop() {
        for (;;) {
            Job j;
            {
                std::unique_lock<std::mutex> lk(mu_);
                cv_.wait(lk, [&] { return quit_ || !q_.empty() || !pq_.empty(); });
                if (quit_ && q_.empty() && pq_.empty()) return;
                if (!q_.empty()) {
                    j = q_.front();
                    q_.pop_front();
                } else {
                    j = pq_.front();
                    pq_.pop_front();
                }
            }
            const auto t0 = std::chrono::steady_clock::now();
            const uint64_t lead = j.off % os::kDirectAlign;
            bool ok = false;
            if (j.dmem != nullptr) {
                ok = j.dcopy != nullptr && j.dcopy(j.ddev, j.dst, j.dmem, (size_t) j.len);
                if (ok) device_.fetch_add(j.len, std::memory_order_relaxed);
            } else if (j.mem != nullptr) {
                std::memcpy(j.dst, j.mem, (size_t) j.len);
                ok = true;
            } else if (j.dfd != os::kBadFd && !(j.map != nullptr && os::resident(j.map, (size_t) j.len)) &&
                       os::pread_direct(j.dfd, j.dst, j.len, j.off)) {   // (the page cache's ones: buffered, below)
                ok = true;
                direct_.fetch_add(j.len, std::memory_order_relaxed);
            } else if (os::pread_par(j.fd, j.dst + lead, j.len, j.off)) {
                ok = true;
                buffered_.fetch_add(j.len, std::memory_order_relaxed);
            }
            if (ok && j.keep != nullptr && j.mem == nullptr && j.dmem == nullptr)
                std::memcpy(j.keep, j.dst + lead, (size_t) j.len);
            if (ok && j.crows > 0)   // (a copy's bytes land at dst, a read's at dst + lead)
                compact_rows(j.dst + (j.mem != nullptr || j.dmem != nullptr ? 0 : lead), j.crows, j.cpitch, j.coff,
                             j.clen);
            if (j.share != nullptr && (int) j.share->fetch_add(1, std::memory_order_acq_rel) + 1 >= j.share_n) {
                j.share->store(0, std::memory_order_release);
                if (j.fd != os::kBadFd) os::advise(j.fd, j.off, j.len, false);
            }
            busy_us_.fetch_add((uint64_t) std::chrono::duration_cast<std::chrono::microseconds>(
                                   std::chrono::steady_clock::now() - t0).count(),
                               std::memory_order_relaxed);
            if (!ok && j.bad != nullptr) j.bad->store(true, std::memory_order_release);
            if (j.left != nullptr) j.left->fetch_sub(1, std::memory_order_acq_rel);
            notify_done();
        }
    }
#if defined(_WIN32)
    static constexpr ULONG_PTR kWakeKey = 1;
    static constexpr ULONG_PTR kIoKey = 2;
    void finish_job(const Job& j, bool ok, uint64_t lead, bool direct) {
        if (ok && direct) direct_.fetch_add(j.len, std::memory_order_relaxed);
        if (ok && j.keep != nullptr && j.mem == nullptr && j.dmem == nullptr)
            std::memcpy(j.keep, j.dst + lead, (size_t) j.len);
        if (ok && j.crows > 0)
            compact_rows(j.dst + (j.mem != nullptr || j.dmem != nullptr ? 0 : lead), j.crows, j.cpitch, j.coff, j.clen);
        if (j.share != nullptr && (int) j.share->fetch_add(1, std::memory_order_acq_rel) + 1 >= j.share_n) {
            j.share->store(0, std::memory_order_release);
            if (j.fd != os::kBadFd) os::advise(j.fd, j.off, j.len, false);
        }
        if (!ok && j.bad != nullptr) j.bad->store(true, std::memory_order_release);
        if (j.left != nullptr) j.left->fetch_sub(1, std::memory_order_acq_rel);
        notify_done();
    }
    void run_sync_job(const Job& j) {
        const uint64_t lead = j.off % os::kDirectAlign;
        bool ok = false;
        if (j.dmem != nullptr) {
            ok = j.dcopy != nullptr && j.dcopy(j.ddev, j.dst, j.dmem, (size_t) j.len);
            if (ok) device_.fetch_add(j.len, std::memory_order_relaxed);
        } else if (j.mem != nullptr) {
            const bool pr = prof_on_.load(std::memory_order_relaxed);
            const auto tm0 = pr ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
            std::memcpy(j.dst, j.mem, (size_t) j.len);
            if (pr) {
                const uint64_t ns = (uint64_t) std::chrono::duration_cast<std::chrono::nanoseconds>(
                    std::chrono::steady_clock::now() - tm0).count();
                mem_bytes_.fetch_add(j.len, std::memory_order_relaxed);
                mem_ns_.fetch_add(ns, std::memory_order_relaxed);
                mem_cnt_.fetch_add(1, std::memory_order_relaxed);
            }
            ok = true;
        } else if (j.dfd != os::kBadFd && !(j.map != nullptr && os::resident(j.map, (size_t) j.len)) &&
                   os::pread_direct(j.dfd, j.dst, j.len, j.off)) {
            finish_job(j, true, lead, true);
            return;
        } else if (os::pread_par(j.fd, j.dst + lead, j.len, j.off)) {
            ok = true;
            buffered_.fetch_add(j.len, std::memory_order_relaxed);
        }
        finish_job(j, ok, lead, false);
    }
    void iocp_loop() {
        struct Slot {
            OVERLAPPED ov{};
            Job j{};
            HANDLE ph = INVALID_HANDLE_VALUE;
            uint64_t a0 = 0, need = 0, want = 0, got = 0;
            std::chrono::steady_clock::time_point t0{};
            bool prof = false;
            bool active = false;
        };
        const int Q = iocp_qd_;
        const int Q_pre = iocp_qd_pre_;
        std::vector<Slot> slots((size_t) Q);
        std::vector<int> free_list;
        free_list.reserve((size_t) Q);
        for (int i = Q - 1; i >= 0; --i) free_list.push_back(i);
        std::vector<std::pair<os::fd_t, HANDLE>> bound_fds;
        std::vector<os::fd_t> bad_fds;
        auto get_priv_handle = [&](os::fd_t f) -> HANDLE {
            for (const auto& kv : bound_fds) if (kv.first == f) return kv.second;
            for (os::fd_t b : bad_fds) if (b == f) return INVALID_HANDLE_VALUE;
            wchar_t path[4096];
            const DWORD plen = GetFinalPathNameByHandleW((HANDLE) f, path, 4096, FILE_NAME_NORMALIZED);
            HANDLE ph = (plen > 0 && plen < 4096)
                            ? CreateFileW(path, GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING,
                                          FILE_ATTRIBUTE_NORMAL | FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED, nullptr)
                            : INVALID_HANDLE_VALUE;
            if (ph != INVALID_HANDLE_VALUE && CreateIoCompletionPort(ph, iocp_, kIoKey, 0) != nullptr) {
                bound_fds.push_back({f, ph});
                return ph;
            }
            if (ph != INVALID_HANDLE_VALUE) CloseHandle(ph);
            bad_fds.push_back(f);
            return INVALID_HANDLE_VALUE;
        };
        struct ClosePriv {
            std::vector<std::pair<os::fd_t, HANDLE>>& v;
            ~ClosePriv() { for (const auto& kv : v) CloseHandle(kv.second); }
        } close_priv_{bound_fds};
        auto issue_chunk = [&](Slot& sl, HANDLE ph) -> bool {
            const uint64_t cur = sl.a0 + sl.got;
            const DWORD chunk = (DWORD) std::min<uint64_t>(sl.need - sl.got, 1ull << 30);
            std::memset(&sl.ov, 0, sizeof(OVERLAPPED));
            sl.ov.Offset = (DWORD) (cur & 0xffffffffu);
            sl.ov.OffsetHigh = (DWORD) (cur >> 32);
            const BOOL ok = ReadFile(ph, sl.j.dst + sl.got, chunk, nullptr, &sl.ov);
            return ok || GetLastError() == ERROR_IO_PENDING;
        };

        int inflight = 0;
        auto last_t = std::chrono::steady_clock::now();
        for (;;) {
            // Drain queues: demand q_ uses up to Q slots; prefetch pq_ capped at Q_pre so demand misses never starve.
            while (!free_list.empty()) {
                Job j;
                bool have = false;
                {
                    std::lock_guard<std::mutex> lk(mu_);
                    if (!q_.empty()) { j = q_.front(); q_.pop_front(); have = true; }
                    else if (!pq_.empty() && inflight < Q_pre) { j = pq_.front(); pq_.pop_front(); have = true; }
                }
                if (!have) break;
                HANDLE ph = INVALID_HANDLE_VALUE;
                const bool can_direct = j.dmem == nullptr && j.mem == nullptr && j.dfd != os::kBadFd &&
                                        j.dst != nullptr && j.len > 0 &&
                                        (((uintptr_t) j.dst & (os::kDirectAlign - 1)) == 0) &&
                                        !(j.map != nullptr && os::resident(j.map, (size_t) j.len)) &&
                                        (ph = get_priv_handle(j.dfd)) != INVALID_HANDLE_VALUE;
                if (!can_direct) {
                    run_sync_job(j);
                    continue;
                }
                const int si = free_list.back();
                Slot& sl = slots[(size_t) si];
                sl.j = j;
                sl.ph = ph;
                sl.a0 = j.off & ~(os::kDirectAlign - 1);
                sl.need = os::direct_span(j.off, j.len);
                sl.want = (j.off - sl.a0) + j.len;
                sl.got = 0;
                sl.prof = prof_on_.load(std::memory_order_relaxed) && (j.tag == 0 || j.tag == 1);
                if (sl.prof) sl.t0 = std::chrono::steady_clock::now();
                if (issue_chunk(sl, ph)) {
                    free_list.pop_back();
                    sl.active = true;
                    ++inflight;
                    iocp_inflight_.store(inflight, std::memory_order_seq_cst);
                } else {
                    run_sync_job(j);
                }
            }

            if (inflight == 0) {
                std::lock_guard<std::mutex> lk(mu_);
                if (quit_ && q_.empty() && pq_.empty()) return;
                if (!q_.empty() || !pq_.empty()) continue;
            }
            DWORD bytes = 0;
            ULONG_PTR key = 0;
            LPOVERLAPPED ov = nullptr;
            const BOOL ok = GetQueuedCompletionStatus(iocp_, &bytes, &key, &ov, INFINITE);
            const auto t_now = std::chrono::steady_clock::now();
            if (inflight > 0) {
                const uint64_t dt_us =
                    (uint64_t) std::chrono::duration_cast<std::chrono::microseconds>(t_now - last_t).count();
                busy_us_.fetch_add(dt_us * (uint64_t) inflight, std::memory_order_relaxed);
            }
            last_t = t_now;
            if (key == kWakeKey || ov == nullptr) continue;

            // Process this completion and immediately drain any other ready completions without blocking.
            BOOL ok_cur = ok;
            for (;;) {
                Slot* sl = reinterpret_cast<Slot*>(ov);
                const int si = (int) (sl - slots.data());
                bool completed = true;
                bool read_ok = false;
                if (ok_cur) {
                    sl->got += (uint64_t) bytes;
                    if (sl->got < sl->need && bytes > 0 && ((uint64_t) bytes % os::kDirectAlign) == 0) {
                        if (issue_chunk(*sl, sl->ph)) completed = false;
                    } else {
                        read_ok = sl->got >= sl->want;
                    }
                }
                if (completed) {
                    const Job cj = sl->j;
                    if (sl->prof && (cj.tag == 0 || cj.tag == 1) && t_now > sl->t0) {
                        const uint64_t ns = (uint64_t) std::chrono::duration_cast<std::chrono::nanoseconds>(
                            t_now - sl->t0).count();
                        part_bytes_[cj.tag].fetch_add(cj.len, std::memory_order_relaxed);
                        part_ns_[cj.tag].fetch_add(ns, std::memory_order_relaxed);
                        part_cnt_[cj.tag].fetch_add(1, std::memory_order_relaxed);
                    }
                    sl->prof = false;
                    sl->active = false;
                    free_list.push_back(si);
                    --inflight;
                    iocp_inflight_.store(inflight, std::memory_order_seq_cst);
                    const uint64_t lead = cj.off % os::kDirectAlign;
                    if (read_ok) {
                        finish_job(cj, true, lead, true);
                    } else {
                        // Fallback to buffered pread_par if direct failed.
                        const bool bok = os::pread_par(cj.fd, cj.dst + lead, cj.len, cj.off);
                        if (bok) buffered_.fetch_add(cj.len, std::memory_order_relaxed);
                        finish_job(cj, bok, lead, false);
                    }
                }
                // Non-blocking drain of any already-queued completions before submitting next batch.
                bytes = 0;
                key = 0;
                ov = nullptr;
                ok_cur = GetQueuedCompletionStatus(iocp_, &bytes, &key, &ov, 0);
                if (ov == nullptr || key == kWakeKey) break;
            }
        }
    }
    void mem_loop() {
        for (;;) {
            Job j;
            {
                std::unique_lock<std::mutex> lk(mu_);
                cv_.wait(lk, [&] { return quit_ || !mq_.empty(); });
                if (quit_ && mq_.empty()) return;
                j = mq_.front();
                mq_.pop_front();
            }
            run_sync_job(j);
        }
    }
    HANDLE iocp_ = nullptr;
    bool use_iocp_ = false;
    int iocp_qd_ = 24;
    int iocp_qd_pre_ = 16;
    std::atomic<int> iocp_inflight_{0};
    std::deque<Job> mq_;
#endif
    std::vector<std::thread> th_;
    std::mutex mu_, done_mu_;
    std::condition_variable cv_, done_cv_;
    std::deque<Job> q_, pq_;
    std::atomic<uint64_t> done_{0};
    std::atomic<int> waiters_{0};
    bool quit_ = false;
    std::atomic<uint64_t> busy_us_{0}, direct_{0}, buffered_{0}, device_{0};
    std::atomic<bool> prof_on_{false};
    std::atomic<uint64_t> part_bytes_[2]{{0}, {0}}, part_ns_[2]{{0}, {0}}, part_cnt_[2]{{0}, {0}};
    std::atomic<uint64_t> mem_bytes_{0}, mem_ns_{0}, mem_cnt_{0};
};

}  // namespace maya::ds4
