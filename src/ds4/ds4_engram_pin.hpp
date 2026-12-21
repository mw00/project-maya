// src/ds4/ds4_engram_pin.hpp - bounded read-ahead for the Engram RAM lock loop (host only).
#pragma once

#include <algorithm>
#include <array>
#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <mutex>
#include <thread>
#include <vector>

namespace maya::ds4 {

// Unset, empty, invalid or <=1 keeps the serial loop. Accept unsigned decimal digits only, saturating at 32.
// Exactly "auto" uses up to eight hardware threads (one if unknown).
inline int parse_engram_pin_threads(const char* v) {
    if (!v || !*v) return 1;
    if (std::strcmp(v, "auto") == 0) return (int) std::clamp(std::thread::hardware_concurrency(), 1u, 8u);
    int n = 0;
    for (; *v; ++v) {
        if (*v < '0' || *v > '9') return 1;
        n = std::min(32, n * 10 + (*v - '0'));
    }
    return std::max(1, n);
}

// begin and length describe the validated mapping, including any bytes before the tensor on its first page.
struct EngramPinPlan {
    static constexpr size_t kChunk = 256ull << 20;
    static constexpr size_t kSlots = 8;  // at most 2 GiB issued but not yet locked
    const uint64_t begin, length;
    const int threads;
    const uint64_t chunks, window;
    size_t read_size = kChunk;

    EngramPinPlan(uint64_t off, uint64_t bytes, int n)
        : begin(off), length(bytes), threads(std::clamp(n, 1, 32)),
          chunks(bytes / kChunk + (bytes % kChunk != 0)),
          window(std::min<uint64_t>(chunks, std::clamp<size_t>(2 * threads, 4, kSlots))) {
        // Split reads, never locks, if there are more readers than chunks in the window.
        for (uint64_t jobs = window; jobs && jobs < (uint64_t) threads; jobs *= 2) read_size /= 2;
    }

    size_t size_at(uint64_t pos, size_t limit = kChunk) const {
        return pos < length ? (size_t) std::min<uint64_t>(limit, length - pos) : 0;
    }
};

// Workers read disjoint slices out of order. Only the caller pins, and only a successful pin frees a slot.
class EngramPinWindow {
public:
    template<class Read, class Pin, class Rollback>
    static bool run(const EngramPinPlan& plan, Read read, Pin pin, Rollback rollback) {
        try {
            if (EngramPinWindow().run_workers(plan, read, pin)) return true;
        } catch (...) {
            // Even construction of a condition variable can fail before any worker starts.
        }
        rollback();
        return false;
    }

private:
    template<class Read, class Pin>
    bool run_workers(const EngramPinPlan& plan, Read& read, Pin& pin) {
        const uint64_t ahead = plan.window * EngramPinPlan::kChunk;
        auto worker = [&] {
            try {
                for (;;) {
                    std::unique_lock<std::mutex> lk(mu_);
                    space_.wait(lk, [&] { return abort_ || next_ == plan.length || next_ - locked_ < ahead; });
                    if (abort_ || next_ == plan.length) return;
                    const uint64_t pos = next_;
                    const size_t size = plan.size_at(pos, plan.read_size);
                    next_ += size;
                    lk.unlock();
                    if (!read(plan.begin + pos, size, abort_)) { cancel(); return; }
                    lk.lock();
                    ready_[slot(pos)] += size;
                    lk.unlock();
                    ready_cv_.notify_one();
                }
            } catch (...) {
                cancel();  // e.g. a worker could not allocate its scratch buffer
            }
        };

        std::vector<std::thread> workers;
        try {
            for (int i = 0; i < plan.threads && !abort_; ++i) workers.emplace_back(worker);
            while (locked_ < plan.length) {
                const size_t size = plan.size_at(locked_);
                const size_t i = slot(locked_);
                std::unique_lock<std::mutex> lk(mu_);
                ready_cv_.wait(lk, [&] { return abort_ || ready_[i] == size; });
                if (abort_) break;
                lk.unlock();
                if (!pin(locked_, size)) { cancel(); break; }
                lk.lock();
                ready_[i] = 0;
                locked_ += size;
                lk.unlock();
                space_.notify_all();
            }
        } catch (...) {
            cancel();  // also join any threads started before a thread creation failure
        }
        for (auto& t : workers) t.join();
        return !abort_;
    }

    static size_t slot(uint64_t pos) { return (size_t) (pos / EngramPinPlan::kChunk % EngramPinPlan::kSlots); }
    void cancel() {
        {
            std::lock_guard<std::mutex> lk(mu_);
            abort_ = true;
        }
        space_.notify_all();
        ready_cv_.notify_one();
    }
    std::mutex mu_;
    std::condition_variable space_, ready_cv_;
    std::atomic<bool> abort_{false};
    uint64_t next_ = 0, locked_ = 0;
    std::array<size_t, EngramPinPlan::kSlots> ready_{};
};

}  // namespace maya::ds4
