// src/hy4/hy4_engram_io.hpp - Bounded row LRU cache and Linux O_DIRECT reader for maya-hy4's Engram table.
//
// Keeps the Engram table out of system RAM by default: O_DIRECT (Linux only, opt-in or auto where benchmarked)
// bypasses OS page cache thrashing on tight-RAM hosts, while a strictly bounded 8-way set-associative exact LRU
// cache (HY4_ENGRAM_LRU_MB, 0 = zero bytes allocated) absorbs repeated n-gram lookups across prefill and decode.
// Every path (LRU hit, O_DIRECT read, or mmap fallback) returns the exact same table bytes and BF16 row scale.
#pragma once

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>
#include <vector>

#if defined(__linux__)
#include <cerrno>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace hy4 {

class EngramIo {
public:
    static constexpr size_t kWays = 8;
    static constexpr size_t kStripes = 64;
    static constexpr uint64_t kDirectAlign = 4096;
    static constexpr uint64_t kMaxLruMb = 4096;

    struct Config {
        const uint8_t* mmap_table = nullptr;
        size_t table_bytes = 0;
        uint64_t total_rows = 0;
        size_t row_bytes = 0;
        std::string table_path;
        uint64_t table_base_off = 0;

        const uint8_t* mmap_scale = nullptr;
        size_t scale_bytes = 0;
        std::string scale_path;

        bool request_direct = false;
        bool request_direct_scales = true;
        uint64_t lru_budget_bytes = 0;
    };

    struct Stats {
        uint64_t lookups = 0;
        uint64_t hits = 0;
        uint64_t misses = 0;
        uint64_t direct_reads = 0;
        uint64_t mmap_reads = 0;
        uint64_t evictions = 0;
    };

    EngramIo() = default;
    EngramIo(const EngramIo&) = delete;
    EngramIo& operator=(const EngramIo&) = delete;
    ~EngramIo() { close(); }

    static uint64_t parse_lru_mb(const char* env, uint64_t default_mb) {
        if (env == nullptr || *env == '\0') return default_mb;
        char* end = nullptr;
        const long long v = std::strtoll(env, &end, 10);
        if (end == env) return default_mb;
        if (v <= 0) return 0;
        const uint64_t u = static_cast<uint64_t>(v);
        return (std::min)(u, kMaxLruMb);
    }

    static bool parse_bool_env(const char* env, bool default_val) {
        if (env == nullptr || *env == '\0') return default_val;
        if (env[0] == '0' && env[1] == '\0') return false;
        if (env[0] == '1' && env[1] == '\0') return true;
        std::string s(env);
        for (char& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
        if (s == "0" || s == "off" || s == "false" || s == "no") return false;
        if (s == "1" || s == "on" || s == "true" || s == "yes") return true;
        return std::atoi(env) != 0;
    }

    bool init(const Config& cfg) {
        close();
        if (cfg.mmap_table == nullptr || cfg.row_bytes == 0 || cfg.total_rows == 0) return false;
        if (cfg.table_bytes < cfg.total_rows * static_cast<uint64_t>(cfg.row_bytes)) return false;

        mmap_table_ = cfg.mmap_table;
        table_bytes_ = cfg.table_bytes;
        total_rows_ = cfg.total_rows;
        row_bytes_ = cfg.row_bytes;
        table_base_off_ = cfg.table_base_off;

        mmap_scale_ = cfg.mmap_scale;
        scale_bytes_ = cfg.scale_bytes;
        has_scales_ = (mmap_scale_ != nullptr && scale_bytes_ >= total_rows_ * 2ULL);
        entry_bytes_ = row_bytes_ + (has_scales_ ? 2u : 0u);

        for (size_t i = 0; i < kStripes; ++i) {
            stripes_[i].lookups = 0;
            stripes_[i].hits = 0;
            stripes_[i].evictions = 0;
            stripes_[i].direct_reads.store(0, std::memory_order_relaxed);
            stripes_[i].mmap_reads.store(0, std::memory_order_relaxed);
            stripes_[i].no_lru_lookups.store(0, std::memory_order_relaxed);
        }

        // Strictly bounded 8-way set-associative exact LRU cache.
        // Budget 0 allocates zero bytes (completely zero-RAM safe).
        n_sets_ = 0;
        budget_bytes_ = 0;
        if (cfg.lru_budget_bytes > 0) {
            const size_t bytes_per_set = sizeof(SetMeta) + kWays * entry_bytes_;
            const uint64_t max_sets_for_table = (total_rows_ + kWays - 1) / kWays;
            uint64_t sets = cfg.lru_budget_bytes / static_cast<uint64_t>(bytes_per_set);
            sets = (std::min)(sets, max_sets_for_table);
            if (sets > 0) {
                n_sets_ = static_cast<size_t>(sets);
                sets_.assign(n_sets_, SetMeta{});
                for (SetMeta& s : sets_) {
                    for (size_t w = 0; w < kWays; ++w) {
                        s.key[w] = 0;
                        s.order[w] = static_cast<uint8_t>(w);
                    }
                }
                payload_.assign(n_sets_ * kWays * entry_bytes_, 0);
                budget_bytes_ = static_cast<uint64_t>(n_sets_) * static_cast<uint64_t>(bytes_per_set);
            }
        }

        init_direct(cfg);
        initialized_ = true;
        return true;
    }

    void close() {
        close_direct();
        sets_.clear();
        sets_.shrink_to_fit();
        payload_.clear();
        payload_.shrink_to_fit();
        mmap_table_ = nullptr;
        mmap_scale_ = nullptr;
        table_bytes_ = 0;
        scale_bytes_ = 0;
        total_rows_ = 0;
        row_bytes_ = 0;
        entry_bytes_ = 0;
        table_base_off_ = 0;
        n_sets_ = 0;
        budget_bytes_ = 0;
        has_scales_ = false;
        initialized_ = false;
    }

    bool initialized() const { return initialized_; }
    bool lru_enabled() const { return n_sets_ > 0; }
    bool direct_active() const { return direct_active_.load(std::memory_order_acquire); }
    bool scale_direct_active() const { return scale_direct_active_.load(std::memory_order_acquire); }
    uint64_t capacity() const { return static_cast<uint64_t>(n_sets_) * kWays; }
    uint64_t budget_bytes() const { return budget_bytes_; }
    size_t row_bytes() const { return row_bytes_; }
    bool has_scales() const { return has_scales_; }

    // Fast path: checks the bounded LRU cache only.
    // On hit: copies row bytes (+ raw BF16 scale if scale_out != nullptr && has_scales) and returns true.
    // On miss (or when LRU is disabled): returns false without doing I/O.
    bool lookup_cached(uint64_t row, uint8_t* dst, uint16_t* scale_out) {
        if (n_sets_ == 0 || row >= total_rows_) return false;
        const size_t set_idx = static_cast<size_t>(mix64(row) % static_cast<uint64_t>(n_sets_));
        Stripe& st = stripes_[set_idx & (kStripes - 1)];
        const uint64_t want = row + 1ULL;
        std::lock_guard<std::mutex> lk(st.mu);
        ++st.lookups;
        SetMeta& m = sets_[set_idx];
        for (size_t w = 0; w < kWays; ++w) {
            if (m.key[w] == want) {
                ++st.hits;
                touch_lru(m, static_cast<uint8_t>(w));
                const uint8_t* src = slot_ptr(set_idx, w);
                std::memcpy(dst, src, row_bytes_);
                if (scale_out != nullptr && has_scales_) {
                    std::memcpy(scale_out, src + row_bytes_, 2);
                }
                return true;
            }
        }
        return false;
    }

    // Advisory page-cache read-ahead for a single miss when reading via mmap (no-op under O_DIRECT or non-Linux).
    void willneed(uint64_t row) const {
#if defined(__linux__)
        if (direct_active_.load(std::memory_order_relaxed) || mmap_table_ == nullptr || row >= total_rows_) return;
        const uintptr_t a = reinterpret_cast<uintptr_t>(mmap_table_ + row * static_cast<uint64_t>(row_bytes_));
        const uintptr_t b = a & ~static_cast<uintptr_t>(4095);
        (void) ::madvise(reinterpret_cast<void*>(b), (a - b) + row_bytes_, MADV_WILLNEED);
        if (has_scales_ && !scale_direct_active_.load(std::memory_order_relaxed)) {
            const uintptr_t sa = reinterpret_cast<uintptr_t>(mmap_scale_ + row * 2ULL);
            const uintptr_t sb = sa & ~static_cast<uintptr_t>(4095);
            (void) ::madvise(reinterpret_cast<void*>(sb), (sa - sb) + 2u, MADV_WILLNEED);
        }
#else
        (void) row;
#endif
    }

    // Reads one missed row from O_DIRECT (falling back to mmap on refusal/non-Linux), fills dst (+ scale_out),
    // and inserts the entry into the bounded LRU cache if enabled.
    void read_miss(uint64_t row, uint8_t* dst, uint16_t* scale_out) {
        if (row >= total_rows_) return;
        const uint64_t h = mix64(row);
        const size_t stripe_idx =
            n_sets_ > 0 ? (static_cast<size_t>(h % static_cast<uint64_t>(n_sets_)) & (kStripes - 1))
                        : static_cast<size_t>(h & (kStripes - 1));
        Stripe& st = stripes_[stripe_idx];
        if (n_sets_ == 0) {
            st.no_lru_lookups.fetch_add(1, std::memory_order_relaxed);
        }

        uint16_t sb = 0;
        bool used_direct = false;
#if defined(__linux__)
        if (direct_active_.load(std::memory_order_acquire)) {
            const uint64_t off = table_base_off_ + row * static_cast<uint64_t>(row_bytes_);
            if (pread_direct_bytes(direct_fd_, off, row_bytes_, dst, direct_active_, direct_fallback_logged_,
                                   "Engram table")) {
                used_direct = true;
            }
        }
#endif
        if (used_direct) {
            st.direct_reads.fetch_add(1, std::memory_order_relaxed);
        } else {
            std::memcpy(dst, mmap_table_ + row * static_cast<uint64_t>(row_bytes_), row_bytes_);
            st.mmap_reads.fetch_add(1, std::memory_order_relaxed);
        }

        if (has_scales_) {
            bool scale_direct_ok = false;
#if defined(__linux__)
            if (scale_direct_active_.load(std::memory_order_acquire)) {
                uint8_t sbuf[2];
                if (pread_direct_bytes(scale_direct_fd_, row * 2ULL, 2u, sbuf, scale_direct_active_,
                                       scale_fallback_logged_, "Engram scales")) {
                    std::memcpy(&sb, sbuf, 2);
                    scale_direct_ok = true;
                }
            }
#endif
            if (!scale_direct_ok) {
                std::memcpy(&sb, mmap_scale_ + row * 2ULL, 2);
            }
            if (scale_out != nullptr) *scale_out = sb;
        }

        if (n_sets_ > 0) {
            const size_t set_idx = static_cast<size_t>(h % static_cast<uint64_t>(n_sets_));
            const uint64_t want = row + 1ULL;
            std::lock_guard<std::mutex> lk(st.mu);
            SetMeta& m = sets_[set_idx];
            for (size_t w = 0; w < kWays; ++w) {
                if (m.key[w] == want) {
                    touch_lru(m, static_cast<uint8_t>(w));
                    return;
                }
            }
            const uint8_t victim = m.order[kWays - 1];
            if (m.key[victim] != 0) ++st.evictions;
            for (size_t i = kWays - 1; i > 0; --i) m.order[i] = m.order[i - 1];
            m.order[0] = victim;
            m.key[victim] = want;
            uint8_t* slot = slot_ptr(set_idx, victim);
            std::memcpy(slot, dst, row_bytes_);
            if (has_scales_) std::memcpy(slot + row_bytes_, &sb, 2);
        }
    }

    // Convenience single-row fetch: returns true on LRU hit, false on miss.
    bool fetch(uint64_t row, uint8_t* dst, uint16_t* scale_out) {
        if (lookup_cached(row, dst, scale_out)) return true;
        read_miss(row, dst, scale_out);
        return false;
    }

    Stats stats() const {
        Stats out{};
        for (size_t i = 0; i < kStripes; ++i) {
            const Stripe& st = stripes_[i];
            std::lock_guard<std::mutex> lk(st.mu);
            const uint64_t l = st.lookups + st.no_lru_lookups.load(std::memory_order_relaxed);
            out.lookups += l;
            out.hits += st.hits;
            out.evictions += st.evictions;
            out.direct_reads += st.direct_reads.load(std::memory_order_relaxed);
            out.mmap_reads += st.mmap_reads.load(std::memory_order_relaxed);
        }
        out.misses = out.lookups >= out.hits ? (out.lookups - out.hits) : 0;
        return out;
    }

private:
    struct SetMeta {
        uint64_t key[kWays];
        uint8_t order[kWays];
    };

    struct alignas(64) Stripe {
        mutable std::mutex mu;
        uint64_t lookups = 0;
        uint64_t hits = 0;
        uint64_t evictions = 0;
        std::atomic<uint64_t> direct_reads{0};
        std::atomic<uint64_t> mmap_reads{0};
        std::atomic<uint64_t> no_lru_lookups{0};
    };

    static inline uint64_t mix64(uint64_t x) {
        x ^= x >> 33;
        x *= 0xff51afd7ed558ccdULL;
        x ^= x >> 33;
        x *= 0xc4ceb9fe1a85ec53ULL;
        x ^= x >> 33;
        return x;
    }

    static inline void touch_lru(SetMeta& m, uint8_t way) {
        size_t pos = 0;
        while (pos < kWays && m.order[pos] != way) ++pos;
        if (pos == 0 || pos >= kWays) return;
        for (size_t i = pos; i > 0; --i) m.order[i] = m.order[i - 1];
        m.order[0] = way;
    }

    uint8_t* slot_ptr(size_t set_idx, size_t way) {
        return payload_.data() + (set_idx * kWays + way) * entry_bytes_;
    }

    void init_direct(const Config& cfg) {
        direct_active_.store(false, std::memory_order_relaxed);
        scale_direct_active_.store(false, std::memory_order_relaxed);
#if defined(__linux__)
        direct_fallback_logged_.store(false, std::memory_order_relaxed);
        scale_fallback_logged_.store(false, std::memory_order_relaxed);
        if (cfg.request_direct && !cfg.table_path.empty()) {
            const int fd = ::open(cfg.table_path.c_str(), O_RDONLY | O_DIRECT);
            if (fd >= 0) {
                // Probe row 0 via O_DIRECT so unsupported filesystems (tmpfs/FUSE/etc.) fall back cleanly at init.
                std::vector<uint8_t> probe(row_bytes_);
                std::atomic<bool> ok_flag{true};
                std::atomic<bool> silent_flag{true};
                if (pread_direct_bytes(fd, table_base_off_, row_bytes_, probe.data(), ok_flag, silent_flag,
                                       "Engram table")) {
                    direct_fd_ = fd;
                    direct_active_.store(true, std::memory_order_release);
                } else {
                    ::close(fd);
                }
            }
        }
        if (direct_active_.load(std::memory_order_acquire) && cfg.request_direct_scales && has_scales_ &&
            !cfg.scale_path.empty()) {
            const int sfd = ::open(cfg.scale_path.c_str(), O_RDONLY | O_DIRECT);
            if (sfd >= 0) {
                uint8_t probe[2] = {0, 0};
                std::atomic<bool> ok_flag{true};
                std::atomic<bool> silent_flag{true};
                if (pread_direct_bytes(sfd, 0ULL, 2u, probe, ok_flag, silent_flag, "Engram scales")) {
                    scale_direct_fd_ = sfd;
                    scale_direct_active_.store(true, std::memory_order_release);
                } else {
                    ::close(sfd);
                }
            }
        }
        if (has_scales_ && !scale_direct_active_.load(std::memory_order_acquire)) {
            const uintptr_t a = reinterpret_cast<uintptr_t>(mmap_scale_);
            const uintptr_t b = a & ~static_cast<uintptr_t>(4095);
            (void) ::madvise(reinterpret_cast<void*>(b), scale_bytes_ + (a - b), MADV_RANDOM);
        }
#else
        (void) cfg;
#endif
    }

    void close_direct() {
        direct_active_.store(false, std::memory_order_release);
        scale_direct_active_.store(false, std::memory_order_release);
#if defined(__linux__)
        if (direct_fd_ >= 0) {
            ::close(direct_fd_);
            direct_fd_ = -1;
        }
        if (scale_direct_fd_ >= 0) {
            ::close(scale_direct_fd_);
            scale_direct_fd_ = -1;
        }
#endif
    }

#if defined(__linux__)
    struct AlignedBounce {
        void* ptr = nullptr;
        size_t cap = 0;
        ~AlignedBounce() {
            if (ptr != nullptr) std::free(ptr);
        }
        uint8_t* ensure(size_t bytes) {
            if (bytes > cap) {
                void* nb = nullptr;
                if (::posix_memalign(&nb, static_cast<size_t>(kDirectAlign), bytes) != 0 || nb == nullptr) {
                    return nullptr;
                }
                if (ptr != nullptr) std::free(ptr);
                ptr = nb;
                cap = bytes;
            }
            return static_cast<uint8_t*>(ptr);
        }
    };

    static bool pread_direct_bytes(int fd, uint64_t off, size_t n, uint8_t* out, std::atomic<bool>& active_flag,
                                   std::atomic<bool>& logged_flag, const char* label) {
        if (fd < 0 || n == 0) return false;
        const uint64_t lo = off & ~(kDirectAlign - 1ULL);
        const uint64_t delta = off - lo;
        const uint64_t hi = (off + static_cast<uint64_t>(n) + kDirectAlign - 1ULL) & ~(kDirectAlign - 1ULL);
        const size_t span = static_cast<size_t>(hi - lo);
        thread_local AlignedBounce bounce;
        uint8_t* buf = bounce.ensure(span);
        if (buf == nullptr) return false;

        size_t got_total = 0;
        while (got_total < span) {
            const ssize_t r = ::pread(fd, buf + got_total, span - got_total, static_cast<off_t>(lo + got_total));
            if (r < 0 && errno == EINTR) continue;
            if (r < 0) {
                const int err = errno;
                active_flag.store(false, std::memory_order_release);
                if (!logged_flag.exchange(true, std::memory_order_acq_rel)) {
                    std::fprintf(stderr,
                                 "maya-hy4: O_DIRECT read of %s failed (errno %d: %s); falling back to mmap\n",
                                 label, err, std::strerror(err));
                }
                return false;
            }
            if (r == 0) break;  // EOF on short final block
            got_total += static_cast<size_t>(r);
            if ((static_cast<size_t>(r) & static_cast<size_t>(kDirectAlign - 1ULL)) != 0) break;
        }
        if (got_total < static_cast<size_t>(delta) + n) {
            active_flag.store(false, std::memory_order_release);
            if (!logged_flag.exchange(true, std::memory_order_acq_rel)) {
                std::fprintf(stderr, "maya-hy4: short O_DIRECT read of %s; falling back to mmap\n", label);
            }
            return false;
        }
        std::memcpy(out, buf + delta, n);
        return true;
    }

    int direct_fd_ = -1;
    int scale_direct_fd_ = -1;
    std::atomic<bool> direct_fallback_logged_{false};
    std::atomic<bool> scale_fallback_logged_{false};
#endif

    const uint8_t* mmap_table_ = nullptr;
    size_t table_bytes_ = 0;
    uint64_t total_rows_ = 0;
    size_t row_bytes_ = 0;
    uint64_t table_base_off_ = 0;

    const uint8_t* mmap_scale_ = nullptr;
    size_t scale_bytes_ = 0;
    bool has_scales_ = false;
    size_t entry_bytes_ = 0;

    size_t n_sets_ = 0;
    uint64_t budget_bytes_ = 0;
    bool initialized_ = false;
    std::atomic<bool> direct_active_{false};
    std::atomic<bool> scale_direct_active_{false};

    std::vector<SetMeta> sets_;
    std::vector<uint8_t> payload_;
    Stripe stripes_[kStripes];
};

}  // namespace hy4
