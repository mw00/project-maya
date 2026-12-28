// src/ds4/ds4_store.hpp - the RAM expert store (--ssd-cache; opt-in): the CPU lane's experts that are read in place (a
// GGUF's routed experts the GPUs do not hold, --mmap-experts) kept whole in RAM slots of the store's own instead of the
// OS page cache - which knows nothing of which experts are hot, reads a page at a time as the lane faults, and gives
// them up to any other I/O.
//  - a slot holds one expert: its three matrices, each in a region of whole 4096-byte pages, read from the model's
//    files past the page cache (Linux: O_DIRECT - Pack's dfds; elsewhere, or where the file system refuses it, through
//    the buffered handles), so each read lands its matrix at the region's start + (file offset % 4096): nothing is moved
//    after the read, and a matrix lies at the page offset the file's mapping has it at
//  - layers are grouped into exact page-aligned size classes so mixed-quant models do not pad smaller layers to the
//    largest layer's slot size
//  - which expert gives way: lru (the least recently asked for) or lfu (the lowest heat - its asks, decayed layer by
//    layer), never one a window is computing (pinned) or one still being read
//  - reads queue by kind: a demand read (the CPU lane waits for it) always before a guess (the lookahead's); a guess
//    asked for becomes a demand read, and a guess still queued once the token is past its layer is dropped unread
//  - the slots come in chunks as they are first needed, while `grow_room` of RAM stays free beside them; watch() gives
//    chunks back from the end when the free RAM falls below `floor`
//  - optional GPU zero-copy pinning (map_chunk / unmap_chunk / pin_budget): chunks are pinned synchronously during load
//    preload, then set_runtime_mode() defers any runtime pins/unmaps to drain_gpu_work() at GPU-idle quiescent points so
//    watch()/shrink() never calls cudaHostUnregister while holding mu_ or while a GPU kernel spins on the CPU lane
//  - put(): an expert whose bytes are in memory already (one the VRAM cache gives back to the CPU lane) copied into a
//    slot - no read
// Host code only (no GPU runtime): tests/ds4_store_test.cpp runs it over a file of fake experts.
#pragma once

#include "ds4_os.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace maya::ds4 {

/// --ssd-cache auto's size: the RAM free now less `room` (the system's and the owner's programs), at most `cap` (every
/// expert it could hold); 0 below `min` (too little to be worth a store)
inline uint64_t store_auto_bytes(uint64_t avail, uint64_t room, uint64_t cap, uint64_t min) {
    if (avail == ~uint64_t{0} || avail <= room) return 0;
    const uint64_t b = std::min(avail - room, cap);
    return b >= min ? b : 0;
}

class ExpertStore {
public:
    static constexpr uint64_t kAlign = os::kDirectAlign;
    /// a layer's experts in the files: expert e's matrix r (0 gate, 1 up, 2 down) is bytes[r] at off[r] + e stride[r]
    /// of file file[r] (n_exp 0: a layer the store does not cover)
    struct Geo {
        int n_exp = 0;
        int file[3] = {-1, -1, -1};
        uint64_t off[3] = {0, 0, 0}, stride[3] = {0, 0, 0}, bytes[3] = {0, 0, 0};
    };
    /// the model's files: each one's handle for buffered reads from any thread (os::open_par), its unbuffered one
    /// (os::open_direct; kBadFd: none) and its path (for `unbuffered`)
    struct Files {
        std::vector<os::fd_t> buf, direct;
        std::vector<std::string> paths;
    };
    enum Policy { kLru = 0, kLfu = 1, kHyp = 2 };
    /// (tests) a read about to start
    struct ReadNote {
        int layer, e, r;
        bool guess;
        const uint8_t* dst;   // (where the aligned read starts: a page boundary)
        uint64_t off, len;
    };
    struct Cfg {
        size_t budget = 0;                     // bytes at most (whole slots)
        size_t floor = (size_t) 4 << 30;       // free RAM below this: watch() gives chunks back
        size_t grow_room = (size_t) 8 << 30;   // a new chunk only while this much RAM stays free beside it
        size_t chunk_slots = 32;               // slots a chunk (the unit of growing and of giving back)
        Policy policy = kLru;
        int readers = 8;                       // reading threads
        float decay = 0.9f;                    // lfu: a layer's heats x decay every `decay_every` asks of the layer
        int decay_every = 256;
        int hyp_k = 64;                        // hyp: random candidates sampled per eviction (O(1))
        // (Windows) each reader its own FILE_FLAG_NO_BUFFERING handles (os::open_unbuffered) - Windows' unbuffered
        // reads of a mapped file take a slow path (ds4_os.hpp), so off by default there: the buffered handles
        bool unbuffered = false;
        std::function<uint64_t()> ram_avail;   // the RAM this process can still get (null or ~0: unknown)
        std::function<void(const ReadNote&)> before_read;   // (tests) called by a reader before each read
        std::function<uint8_t*(void*, size_t)> map_chunk;   // optional: pin & map chunk for GPU zero-copy -> device ptr
        std::function<void(void*)> unmap_chunk;             // optional: unpin chunk before os::anon_free
        size_t pin_budget = 0;                              // optional max bytes to pin (0: unlimited)
        int max_guess_inflight = 0;                         // 0: unlimited; >0: cap guess reads & run only when demand_inflight==0
        int warm_idle_ms = 25;                              // WS3: idle quiescence before firing background warm reads (ms)
    };
    /// counters (any thread): asks served from a slot, asks read (or not: no_slot), the lookahead's guesses (asked for
    /// later, given up unasked, dropped unread), slots given up for another expert, reads failed, experts put, bytes
    /// read (of them unbuffered), the CPU lane's waits for reads, chunks given back
    struct Counts {
        std::atomic<int64_t> hits{0}, misses{0}, no_slot{0}, guesses{0}, guess_used{0}, guess_wasted{0}, cancelled{0},
            evicted{0}, failed{0}, put{0}, bytes{0}, direct_bytes{0}, wait_ns{0}, shrunk{0},
            warm_loaded{0}, warm_used{0};
        std::atomic<int64_t> direct_off{0};   // files whose unbuffered reads failed where buffered ones worked
    };
    /// a window's experts of one layer from begin() to release(): st[i] kHit (in its slot, pinned - mat() reads it),
    /// kMiss (its read under way, the slot pinned), kNone (no slot to be had, or its read failed: read it in place)
    static constexpr uint8_t kHit = 0, kMiss = 1, kNone = 2;
    struct Hold {
        int layer = -1;
        std::vector<int> e, slot;
        std::vector<uint8_t> st;
        std::vector<char> given;   // (next) handed out already
    };

    ExpertStore() = default;
    ExpertStore(const ExpertStore&) = delete;
    ExpertStore& operator=(const ExpertStore&) = delete;
    ~ExpertStore() {
        {
            std::lock_guard<std::mutex> lk(w_mu_);
            w_quit_ = true;
        }
        w_cv_.notify_all();
        if (w_th_.joinable()) w_th_.join();
        {
            std::lock_guard<std::mutex> lk(q_mu_);
            quit_.store(true, std::memory_order_release);
            demand_q_.clear();
            guess_q_.clear();
            warm_q_.clear();
        }
        q_cv_.notify_all();
        for (std::thread& t : th_) t.join();   // (a read under way ends first: it writes into a chunk)
        for (const Chunk& c : retired_pinned_) {
            if (c.dev_ptr != nullptr && cfg_.unmap_chunk) cfg_.unmap_chunk(c.ptr);
            os::anon_free(c.ptr, c.bytes);
        }
        retired_pinned_.clear();
        for (const SClass& sc : classes_) {
            for (const Chunk& c : sc.chunks) {
                if (c.dev_ptr != nullptr && cfg_.unmap_chunk) cfg_.unmap_chunk(c.ptr);
                os::anon_free(c.ptr, c.bytes);
            }
        }
    }

    /// a single layer's page-aligned slot bytes, region offsets (tr), and region sizes (room)
    static size_t layer_slot_bytes(const Geo& g, size_t* tr = nullptr, size_t* room = nullptr) {
        size_t off = 0;
        for (int r = 0; r < 3; ++r) {
            const size_t rm = (size_t) ((g.bytes[r] + 2 * kAlign - 1) / kAlign * kAlign);
            if (tr != nullptr) tr[r] = off;
            if (room != nullptr) room[r] = rm;
            off += rm;
        }
        return off;
    }

    /// a slot's bytes for these layers, and where matrix r's region starts in it (tr): each region holds the aligned
    /// read's span of the layers' largest matrix r - the matrix and its lead, whole pages
    static size_t slot_layout(const std::vector<Geo>& geo, size_t* tr = nullptr) {
        size_t off = 0;
        for (int r = 0; r < 3; ++r) {
            size_t room = 0;
            for (const Geo& g : geo)
                if (g.n_exp > 0) room = std::max<size_t>(room, (size_t) ((g.bytes[r] + 2 * kAlign - 1) / kAlign * kAlign));
            if (tr != nullptr) tr[r] = off;
            off += room;
        }
        return off;
    }

    bool init(const Cfg& c, const std::vector<Geo>& geo, const Files& files, std::string& err) {
        cfg_ = c;
        geo_ = geo;
        files_ = files;
        for (const Geo& g : geo_)
            for (int r = 0; r < 3 && g.n_exp > 0; ++r)
                if (g.file[r] < 0 || (size_t) g.file[r] >= files_.buf.size() || g.bytes[r] == 0) {
                    err = "the RAM store: a layer's expert matrix in no file";
                    return false;
                }
        slot_bytes_ = slot_layout(geo_, tr_);
        if (slot_bytes_ == 0) {
            err = "the RAM store: no layer of experts to hold";
            return false;
        }
        // Group layers into exact page-aligned size classes so smaller layers do not waste padding RAM.
        cls_of_.assign(geo_.size(), -1);
        classes_.clear();
        uint64_t total_cap = 0;
        for (size_t l = 0; l < geo_.size(); ++l) {
            const Geo& g = geo_[l];
            if (g.n_exp <= 0) continue;
            size_t tr[3] = {}, rm[3] = {};
            const size_t sb = layer_slot_bytes(g, tr, rm);
            int ci = -1;
            for (size_t k = 0; k < classes_.size(); ++k) {
                if (classes_[k].room[0] == rm[0] && classes_[k].room[1] == rm[1] && classes_[k].room[2] == rm[2]) {
                    ci = (int) k;
                    break;
                }
            }
            if (ci < 0) {
                SClass sc;
                for (int r = 0; r < 3; ++r) { sc.tr[r] = tr[r]; sc.room[r] = rm[r]; }
                sc.slot_bytes = sb;
                sc.chunk_slots = std::max<size_t>(1, cfg_.chunk_slots);
                classes_.push_back(sc);
                ci = (int) classes_.size() - 1;
            }
            cls_of_[l] = ci;
            classes_[(size_t) ci].total_exps += (size_t) g.n_exp;
            total_cap += (uint64_t) g.n_exp * (uint64_t) sb;
        }
        if (classes_.empty() || total_cap == 0) {
            err = "the RAM store: no layer of experts to hold";
            return false;
        }
        // Split budget proportionally across size classes by each class's total bytes.
        size_t used_b = 0;
        for (SClass& sc : classes_) {
            const double share = (double) ((uint64_t) sc.total_exps * (uint64_t) sc.slot_bytes) / (double) total_cap;
            const size_t want = (size_t) ((double) cfg_.budget * share / (double) sc.slot_bytes);
            sc.nmax = std::min(sc.total_exps, want);
            used_b += sc.nmax * sc.slot_bytes;
        }
        // Distribute remaining budget round-robin to any class that still has capacity.
        for (bool added = true; added;) {
            added = false;
            for (SClass& sc : classes_) {
                if (sc.nmax < sc.total_exps && used_b + sc.slot_bytes <= cfg_.budget) {
                    ++sc.nmax;
                    used_b += sc.slot_bytes;
                    added = true;
                }
            }
        }
        nmax_ = 0;
        max_chunk_bytes_ = 0;
        for (SClass& sc : classes_) {
            sc.first = nmax_;
            nmax_ += sc.nmax;
            max_chunk_bytes_ =
                std::max(max_chunk_bytes_, std::min(sc.chunk_slots, std::max<size_t>(1, sc.nmax)) * sc.slot_bytes);
        }
        budget_bytes_ = used_b;
        if (nmax_ == 0) {
            err = "the RAM store: its size holds no expert";
            return false;
        }
        chunk_slots_ = std::max<size_t>(1, cfg_.chunk_slots);
        no_direct_.reset(new std::atomic<bool>[files_.buf.size() + 1]);
        for (size_t i = 0; i <= files_.buf.size(); ++i) no_direct_[i].store(false, std::memory_order_relaxed);
        slots_.reset(new Slot[nmax_]);
        for (size_t k = 0; k < classes_.size(); ++k) {
            const SClass& sc = classes_[k];
            for (size_t i = 0; i < sc.nmax; ++i) slots_[sc.first + i].cls = (int) k;
        }
        where_.resize(geo_.size());
        heat_.resize(geo_.size());
        asks_.assign(geo_.size(), 0);
        for (size_t l = 0; l < geo_.size(); ++l) {
            where_[l].assign((size_t) std::max(0, geo_[l].n_exp), -1);
            heat_[l].assign((size_t) std::max(0, geo_[l].n_exp), 0.0f);
        }
        // Hardware-generic QD=1/drive warmup concurrency: derive distinct backing files (n_parts), capped by readers.
        {
            std::vector<std::string> uniq_p;
            for (const std::string& pf : files_.paths) {
                if (!pf.empty() && std::find(uniq_p.begin(), uniq_p.end(), pf) == uniq_p.end()) uniq_p.push_back(pf);
            }
            const int n_parts = std::max(1, (int) uniq_p.size());
            const int n_rd = std::max(1, cfg_.readers);
            const int r_cap = std::max(1, n_rd > 1 ? n_rd / 2 : 1);
            max_warm_inflight_ = std::min(n_parts, r_cap);
            warm_idle_ns_ = (int64_t) std::max(0, cfg_.warm_idle_ms) * 1000000LL;
            last_active_ns_.store(0, std::memory_order_relaxed);
        }
        for (int i = 0; i < std::max(1, cfg_.readers); ++i) th_.emplace_back([this] { reader(); });
        return true;
    }

    size_t slot_bytes() const { return slot_bytes_; }
    size_t budget_bytes() const { return budget_bytes_; }
    size_t num_classes() const { return classes_.size(); }
    bool pinned() const { return pinned_bytes_.load(std::memory_order_relaxed) > 0; }
    size_t pinned_bytes() const { return pinned_bytes_.load(std::memory_order_relaxed); }
    /// Switch to runtime mode after startup preload: never invoke GPU pin/unpin callbacks while holding mu_ or from
    /// background/service threads (where cudaHostUnregister would deadlock with GPU spin-wait kernels).
    void set_runtime_mode() {
        std::lock_guard<std::mutex> lk(mu_);
        runtime_mode_ = true;
    }
    /// Unpin every pinned chunk immediately (only call when the GPU is idle, e.g. load-time lane teardown).
    void unpin_all() {
        std::vector<uint8_t*> ptrs;
        {
            std::lock_guard<std::mutex> lk(mu_);
            pin_ok_ = false;
            pending_pin_n_.store(0, std::memory_order_release);
            for (SClass& sc : classes_) {
                for (Chunk& ch : sc.chunks) {
                    if (ch.dev_ptr != nullptr) {
                        ptrs.push_back(ch.ptr);
                        ch.dev_ptr = nullptr;
                    }
                }
                for (size_t i = 0; i < sc.nalloc; ++i) slots_[sc.first + i].dev_base = nullptr;
            }
            pinned_bytes_.store(0, std::memory_order_relaxed);
        }
        if (cfg_.unmap_chunk)
            for (uint8_t* p : ptrs) cfg_.unmap_chunk(p);
    }
    /// deferred pins / unpins wait for drain_gpu_work (any thread; lock-free)
    bool gpu_work_pending() const {
        return retired_n_.load(std::memory_order_acquire) != 0 || pending_pin_n_.load(std::memory_order_acquire) != 0;
    }
    /// Execute deferred GPU unmaps/frees and runtime chunk pins at a GPU-idle quiescent point (main thread, after
    /// stream sync). Fast path is a single atomic check with zero locking.
    void drain_gpu_work() {
        if (!gpu_work_pending()) return;
        std::vector<Chunk> unmap_list;
        {
            std::lock_guard<std::mutex> lk(mu_);
            unmap_list.swap(retired_pinned_);
            retired_n_.store(0, std::memory_order_release);
        }
        for (const Chunk& ch : unmap_list) {
            if (ch.dev_ptr != nullptr && cfg_.unmap_chunk) cfg_.unmap_chunk(ch.ptr);
            os::anon_free(ch.ptr, ch.bytes);
        }
        while (pending_pin_n_.load(std::memory_order_acquire) > 0) {
            uint8_t* ptr = nullptr;
            size_t bytes = 0;
            {
                std::lock_guard<std::mutex> lk(mu_);
                if (!pin_ok_ || !cfg_.map_chunk) {
                    pending_pin_n_.store(0, std::memory_order_release);
                    break;
                }
                bool found = false;
                for (SClass& sc : classes_) {
                    for (Chunk& ch : sc.chunks) {
                        if (ch.dev_ptr == nullptr &&
                            (cfg_.pin_budget == 0 ||
                             pinned_bytes_.load(std::memory_order_relaxed) + ch.bytes <= cfg_.pin_budget)) {
                            ptr = ch.ptr;
                            bytes = ch.bytes;
                            pinning_ptr_ = ptr;
                            found = true;
                            break;
                        }
                    }
                    if (found) break;
                }
                if (!found) {
                    pending_pin_n_.store(0, std::memory_order_release);
                    break;
                }
            }
            uint8_t* dp = cfg_.map_chunk(ptr, bytes);
            {
                std::lock_guard<std::mutex> lk(mu_);
                pinning_ptr_ = nullptr;
                if (dp == nullptr) {
                    pin_ok_ = false;
                    pending_pin_n_.store(0, std::memory_order_release);
                    break;
                }
                bool attached = false;
                for (SClass& sc : classes_) {
                    size_t off = 0;
                    for (Chunk& ch : sc.chunks) {
                        const size_t c_slots = ch.bytes / sc.slot_bytes;
                        if (ch.ptr == ptr) {
                            ch.dev_ptr = dp;
                            const size_t base_idx = sc.first + off;
                            for (size_t i = 0; i < c_slots; ++i)
                                slots_[base_idx + i].dev_base = dp + i * sc.slot_bytes;
                            pinned_bytes_.fetch_add(bytes, std::memory_order_relaxed);
                            attached = true;
                            break;
                        }
                        off += c_slots;
                    }
                    if (attached) break;
                }
                if (!attached) {
                    retired_pinned_.push_back({ptr, bytes, dp});
                    retired_n_.store(retired_pinned_.size(), std::memory_order_release);
                }
            }
        }
    }
    size_t slots_max() const { return nmax_; }
    size_t slots_now() const {   // (allocated)
        std::lock_guard<std::mutex> lk(mu_);
        return nalloc_;
    }
    size_t held() const {   // (slots holding an expert, or reading one)
        std::lock_guard<std::mutex> lk(mu_);
        size_t f = 0;
        for (const SClass& sc : classes_) f += sc.free.size();
        return nalloc_ - f;
    }
    const Counts& counts() const { return counts_; }
    bool covers(int layer) const { return layer >= 0 && layer < (int) geo_.size() && geo_[(size_t) layer].n_exp > 0; }
    /// where expert e's matrix r lies in its slot: the region's start + its file offset's lead
    uint64_t lead(int layer, int e, int r) const {
        const Geo& g = geo_[(size_t) layer];
        return (g.off[r] + (uint64_t) e * g.stride[r]) % kAlign;
    }

    /// The window's experts es[0..n) of `layer` (distinct): the ones held pinned, the others' reads started as demand
    /// reads (a guess under way for one becomes a demand read).  next() hands them out as they can be computed;
    /// release() ends the hold.
    void begin(int layer, const int* es, int n, Hold& h) {
        h.layer = layer;
        h.e.assign(es, es + n);
        h.slot.assign((size_t) n, -1);
        h.st.assign((size_t) n, kNone);
        h.given.assign((size_t) n, 0);
        if (!covers(layer)) return;
        last_active_ns_.store(now_ns(), std::memory_order_relaxed);
        bool queued = false;
        {
            std::lock_guard<std::mutex> lk(mu_);
            for (int i = 0; i < n; ++i) {
                const int e = es[i];
                if (e < 0 || e >= geo_[(size_t) layer].n_exp) continue;
                ask(layer, e);
                int s = where_[(size_t) layer][(size_t) e];
                if (s >= 0) {
                    settle(s);   // (a failed read lets its slot go)
                    s = where_[(size_t) layer][(size_t) e];
                }
                if (s >= 0) {
                    Slot& sp = slots_[(size_t) s];
                    if (sp.guess) {
                        counts_.guess_used.fetch_add(1, std::memory_order_relaxed);
                        sp.guess = false;
                        if (sp.state == kLoading) promote(s);
                    } else {
                        if (sp.warm) {
                            counts_.warm_used.fetch_add(1, std::memory_order_relaxed);
                            sp.warm = false;
                        }
                        if (sp.state == kReady) counts_.hits.fetch_add(1, std::memory_order_relaxed);
                    }
                    ++sp.pin;
                    sp.last_ask = ++ask_clock_;
                    if (cfg_.policy != kHyp) {
                        unlink(s);
                        link_back(s);
                    }
                    h.slot[(size_t) i] = s;
                    h.st[(size_t) i] = sp.state == kReady ? kHit : kMiss;
                    continue;
                }
                counts_.misses.fetch_add(1, std::memory_order_relaxed);
                s = take_slot(cls_of_[(size_t) layer], true);
                if (s < 0) {
                    counts_.no_slot.fetch_add(1, std::memory_order_relaxed);
                    continue;
                }
                fill(s, layer, e, false, 1, false, false);
                queued = true;
                h.slot[(size_t) i] = s;
                h.st[(size_t) i] = kMiss;
            }
        }
        if (queued) q_cv_.notify_all();
    }
    /// The hold's experts not handed out yet that can be computed now, into `out`: the held ones and the ones without
    /// a slot at once, a miss once its read has landed (failed: kNone, read it in place).  wait: until there is at least
    /// one.  False: none left.
    bool next(Hold& h, std::vector<int>& out, bool wait) {
        out.clear();
        std::chrono::steady_clock::time_point t0{};
        bool waited = false;
        for (;;) {
            uint64_t seen;
            {
                std::lock_guard<std::mutex> lk(done_mu_);   // (before the look: a read landing after it wakes the wait)
                seen = done_;
            }
            bool pending = false;
            {
                std::lock_guard<std::mutex> lk(mu_);
                for (size_t i = 0; i < h.st.size(); ++i) {
                    if (h.given[i]) continue;
                    if (h.st[i] == kMiss) {
                        const int s = h.slot[i];
                        Slot& sp = slots_[(size_t) s];
                        if (sp.left.load(std::memory_order_acquire) > 0) {
                            pending = true;
                            continue;
                        }
                        settle(s);
                        if (sp.state == kReady && sp.layer == h.layer && sp.e == h.e[i]) {
                            h.st[i] = kHit;
                        } else {   // (failed: its slot went)
                            h.st[i] = kNone;
                            h.slot[i] = -1;
                        }
                    }
                    h.given[i] = 1;
                    out.push_back((int) i);
                }
            }
            if (!out.empty() || !pending || !wait) break;
            if (!waited) {
                waited = true;
                t0 = std::chrono::steady_clock::now();
            }
            std::unique_lock<std::mutex> lk(done_mu_);
            done_cv_.wait_for(lk, std::chrono::milliseconds(2), [&] { return done_ != seen; });
        }
        if (waited)
            counts_.wait_ns.fetch_add(
                (int64_t) std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - t0).count(),
                std::memory_order_relaxed);
        return !out.empty();
    }
    /// expert i's matrix r in its slot (kHit), else null (read it in place)
    const uint8_t* mat(const Hold& h, int i, int r) const {
        if (h.st[(size_t) i] != kHit) return nullptr;
        const Slot& sp = slots_[(size_t) h.slot[(size_t) i]];
        return sp.base + classes_[(size_t) sp.cls].tr[r] + lead(h.layer, h.e[(size_t) i], r);
    }
    void release(Hold& h) {
        if (!covers(h.layer)) return;
        std::lock_guard<std::mutex> lk(mu_);
        for (size_t i = 0; i < h.slot.size(); ++i) {
            const int s = h.slot[i];
            if (s < 0) continue;
            Slot& sp = slots_[(size_t) s];
            if (sp.layer == h.layer && sp.e == h.e[i] && sp.pin > 0) --sp.pin;
            h.slot[i] = -1;
        }
    }

    /// The lookahead's guess: (layer, e) read behind every demand read, unpinned, unless it is here or on its way.
    bool guess(int layer, int e) {
        if (!covers(layer) || e < 0 || e >= geo_[(size_t) layer].n_exp) return false;
        last_active_ns_.store(now_ns(), std::memory_order_relaxed);
        std::lock_guard<std::mutex> lk(mu_);
        if (where_[(size_t) layer][(size_t) e] >= 0) return false;
        if (cfg_.max_guess_inflight > 0) {
            std::lock_guard<std::mutex> qk(q_mu_);
            if (guess_q_.size() >= (size_t) cfg_.max_guess_inflight * 4) return false;
        }
        const int s = take_slot(cls_of_[(size_t) layer], true, true);
        if (s < 0) return false;
        fill(s, layer, e, true, 0, false);
        counts_.guesses.fetch_add(1, std::memory_order_relaxed);
        return true;
    }
    /// The guesses for layers up to `layer` (the token is past them) still all queued: dropped unread, their slots
    /// free; one being read already finishes.  Returns how many.
    size_t cancel_stale(int layer) {
        std::lock_guard<std::mutex> lk(mu_);
        std::vector<std::pair<int, int>> n;   // (slot, its jobs queued)
        {
            std::lock_guard<std::mutex> qk(q_mu_);
            if (guess_q_.empty()) return 0;
            for (const Job& j : guess_q_) {
                if (j.layer > layer) continue;
                auto it = std::find_if(n.begin(), n.end(), [&](const std::pair<int, int>& x) { return x.first == j.slot; });
                if (it == n.end()) n.push_back({j.slot, 1});
                else ++it->second;
            }
            n.erase(std::remove_if(n.begin(), n.end(),
                                   [&](const std::pair<int, int>& x) {
                                       const Slot& sp = slots_[(size_t) x.first];
                                       return x.second < 3 || !sp.guess || sp.pin > 0;
                                   }),
                    n.end());
            if (n.empty()) return 0;
            guess_q_.erase(std::remove_if(guess_q_.begin(), guess_q_.end(),
                                          [&](const Job& j) {
                                              return std::find_if(n.begin(), n.end(), [&](const std::pair<int, int>& x) {
                                                         return x.first == j.slot;
                                                     }) != n.end();
                                          }),
                           guess_q_.end());
        }
        for (const auto& x : n) {
            slots_[(size_t) x.first].left.store(0, std::memory_order_release);
            drop(x.first);
        }
        counts_.cancelled.fetch_add((int64_t) n.size(), std::memory_order_relaxed);
        return n.size();
    }

    /// Reads the experts of `list` (layer, expert; hottest first) into free slots - none given up for them - and
    /// returns once they are in: the first ones that fit, `leave` slots left over.  Each later one is put before the
    /// earlier ones in the policy's order, so the coldest is the first to give way.  Returns how many were read.
    /// WS3: Lazy, lowest-priority background warmup hints (plain (layer, expert) pairs; NEVER allocates slots eagerly
    /// so shrink() is never blocked). Replaces any previous conversation's remaining warmup queue.
    void warm_hint(const std::vector<std::pair<int, int>>& list) {
        const size_t cap = std::min<size_t>(std::max<size_t>(1, nmax_ / 6), 512);
        bool any = false;
        {
            std::lock_guard<std::mutex> lk(q_mu_);
            warm_q_.clear();
            for (const auto& kv : list) {
                if (warm_q_.size() >= cap) break;
                const int l = kv.first, e = kv.second;
                if (!covers(l) || e < 0 || e >= geo_[(size_t) l].n_exp) continue;
                warm_q_.push_back({l, e});
            }
            any = !warm_q_.empty() && warm_pause_depth_ == 0;
        }
        if (any) q_cv_.notify_all();
    }
    void clear_warm() {
        std::lock_guard<std::mutex> lk(q_mu_);
        warm_q_.clear();
    }
    size_t warm_pending() const {
        std::lock_guard<std::mutex> lk(q_mu_);
        return warm_q_.size();
    }
    void set_warm_paused(bool paused) {
        bool wake = false;
        {
            std::lock_guard<std::mutex> lk(q_mu_);
            if (paused) ++warm_pause_depth_;
            else if (warm_pause_depth_ > 0) --warm_pause_depth_;
            warm_paused_.store(warm_pause_depth_ > 0, std::memory_order_release);
            wake = warm_pause_depth_ == 0 && !warm_q_.empty() &&
                   demand_inflight_ == 0 && guess_inflight_ == 0 && guess_q_.empty() &&
                   warm_inflight_ < max_warm_inflight_;
        }
        if (wake) q_cv_.notify_all();
    }
    struct WarmPause {
        ExpertStore* s = nullptr;
        explicit WarmPause(ExpertStore* st) : s(st) { if (s) s->set_warm_paused(true); }
        ~WarmPause() { if (s) s->set_warm_paused(false); }
        WarmPause(const WarmPause&) = delete;
        WarmPause& operator=(const WarmPause&) = delete;
    };

    size_t preload(const std::vector<std::pair<int, int>>& list, size_t leave, const std::vector<float>* heats = nullptr) {
        std::vector<int> mine;
        {
            std::lock_guard<std::mutex> lk(mu_);
            const size_t room = nmax_ > leave ? nmax_ - leave : 0;
            for (size_t k = 0; k < list.size() && mine.size() < room; ++k) {
                const int layer = list[k].first, e = list[k].second;
                if (!covers(layer) || e < 0 || e >= geo_[(size_t) layer].n_exp) continue;
                if (where_[(size_t) layer][(size_t) e] >= 0) continue;
                const int s = take_slot(cls_of_[(size_t) layer], false);
                if (s < 0) continue;
                fill(s, layer, e, false, 0, true, false);
                if (heats != nullptr && k < heats->size() && (*heats)[k] > heat_[(size_t) layer][(size_t) e])
                    heat_[(size_t) layer][(size_t) e] = (*heats)[k];
                mine.push_back(s);
            }
        }
        if (!mine.empty()) q_cv_.notify_all();
        for (;;) {
            uint64_t seen;
            {
                std::lock_guard<std::mutex> lk(done_mu_);
                seen = done_;
            }
            bool busy = false;
            for (int s : mine) busy = busy || slots_[(size_t) s].left.load(std::memory_order_acquire) > 0;
            if (!busy) break;
            std::unique_lock<std::mutex> lk(done_mu_);
            done_cv_.wait_for(lk, std::chrono::milliseconds(5), [&] { return done_ != seen; });
        }
        std::lock_guard<std::mutex> lk(mu_);
        size_t n = 0;
        for (int s : mine) {
            settle(s);
            n += slots_[(size_t) s].state == kReady ? 1 : 0;
        }
        return n;
    }

    /// An expert whose bytes are in memory already (src[r]: its matrix r) copied into a slot - one given up for it if
    /// need be - and held from now on.  False: it is here already, or no slot could be had.
    bool put(int layer, int e, const uint8_t* const src[3]) {
        if (!covers(layer) || e < 0 || e >= geo_[(size_t) layer].n_exp) return false;
        int s;
        {
            std::lock_guard<std::mutex> lk(mu_);
            if (where_[(size_t) layer][(size_t) e] >= 0) return false;
            s = take_slot(cls_of_[(size_t) layer], true);
            if (s < 0) return false;
            Slot& sp = slots_[(size_t) s];   // (loading, pinned: nothing takes it while the copy runs)
            sp.layer = layer;
            sp.e = e;
            sp.pin = 1;
            sp.guess = false;
            sp.state = kLoading;
            sp.bad.store(false, std::memory_order_relaxed);
            sp.left.store(1, std::memory_order_relaxed);
            where_[(size_t) layer][(size_t) e] = s;
            link_back(s);
        }
        const Geo& g = geo_[(size_t) layer];
        const Slot& sp_put = slots_[(size_t) s];
        const SClass& sc_put = classes_[(size_t) sp_put.cls];
        for (int r = 0; r < 3; ++r) std::memcpy(sp_put.base + sc_put.tr[r] + lead(layer, e, r), src[r], (size_t) g.bytes[r]);
        {
            std::lock_guard<std::mutex> lk(mu_);
            Slot& sp = slots_[(size_t) s];
            sp.left.store(0, std::memory_order_release);
            --sp.pin;
            settle(s);
        }
        counts_.put.fetch_add(1, std::memory_order_relaxed);
        landed();   // (a window waiting for it as a miss)
        return true;
    }

    /// (layer, e) here and read: its slot pinned (an ask - the policy sees it), else -1.  mat_of() reads it until
    /// unpin().  Nothing is read for an expert not here.
    int acquire(int layer, int e, bool touch = true) {
        if (!covers(layer) || e < 0 || e >= geo_[(size_t) layer].n_exp) return -1;
        std::lock_guard<std::mutex> lk(mu_);
        const int s = where_[(size_t) layer][(size_t) e];
        if (s < 0) return -1;
        settle(s);
        Slot& sp = slots_[(size_t) s];
        if (sp.state != kReady || sp.layer != layer || sp.e != e) return -1;
        if (touch) ask(layer, e);
        if (sp.guess) {
            counts_.guess_used.fetch_add(1, std::memory_order_relaxed);
            sp.guess = false;
        } else {
            if (sp.warm) {
                counts_.warm_used.fetch_add(1, std::memory_order_relaxed);
                sp.warm = false;
            }
            if (touch) counts_.hits.fetch_add(1, std::memory_order_relaxed);
        }
        ++sp.pin;
        if (touch) {
            sp.last_ask = ++ask_clock_;
            if (cfg_.policy != kHyp) {
                unlink(s);
                link_back(s);
            }
        }
        return s;
    }
    const uint8_t* mat_of(int s, int r) const {
        const Slot& sp = slots_[(size_t) s];
        return sp.base + classes_[(size_t) sp.cls].tr[r] + lead(sp.layer, sp.e, r);
    }
    uint64_t dev_mat_of(int s, int r) const {
        const Slot& sp = slots_[(size_t) s];
        if (sp.dev_base == nullptr) return 0ull;
        return (uint64_t) (sp.dev_base + classes_[(size_t) sp.cls].tr[r] + lead(sp.layer, sp.e, r));
    }
    bool is_pinned_slot(int s) const {
        return s >= 0 && slots_[(size_t) s].dev_base != nullptr;
    }
    void unpin(int s) {
        std::lock_guard<std::mutex> lk(mu_);
        if (slots_[(size_t) s].pin > 0) --slots_[(size_t) s].pin;
    }
    /// Snapshot which experts of `layer` are ready in the store (one lock for the whole layer):
    /// 0 = absent, 1 = ready (unpinned), 2 = ready (GPU-pinned).
    void has_layer(int layer, std::vector<uint8_t>& out) const {
        if (!covers(layer)) {
            out.clear();
            return;
        }
        const int ne = geo_[(size_t) layer].n_exp;
        out.assign((size_t) ne, 0);
        std::lock_guard<std::mutex> lk(mu_);
        const auto& w = where_[(size_t) layer];
        for (int e = 0; e < ne; ++e) {
            const int s = w[(size_t) e];
            if (s < 0) continue;
            const Slot& sp = slots_[(size_t) s];
            if (sp.state == kReady ||
                (sp.state == kLoading && sp.left.load(std::memory_order_acquire) == 0 && !sp.bad.load(std::memory_order_acquire)))
                out[(size_t) e] = sp.dev_base != nullptr ? 2 : 1;
        }
    }
    /// (layer, e) here and read now (no pin: the answer may change at once - for estimates)
    bool has(int layer, int e) const {
        if (!covers(layer) || e < 0 || e >= geo_[(size_t) layer].n_exp) return false;
        std::lock_guard<std::mutex> lk(mu_);
        const int s = where_[(size_t) layer][(size_t) e];
        if (s < 0) return false;
        const Slot& sp = slots_[(size_t) s];
        return sp.state == kReady ||
               (sp.state == kLoading && sp.left.load(std::memory_order_acquire) == 0 && !sp.bad.load(std::memory_order_acquire));
    }
    /// (layer, e) here, ready, and in a GPU-pinned chunk (zero-copy PCIe streamable)
    bool has_pinned(int layer, int e) const {
        if (!covers(layer) || e < 0 || e >= geo_[(size_t) layer].n_exp) return false;
        std::lock_guard<std::mutex> lk(mu_);
        const int s = where_[(size_t) layer][(size_t) e];
        if (s < 0) return false;
        const Slot& sp = slots_[(size_t) s];
        return sp.dev_base != nullptr &&
               (sp.state == kReady ||
                (sp.state == kLoading && sp.left.load(std::memory_order_acquire) == 0 && !sp.bad.load(std::memory_order_acquire)));
    }

    /// The free RAM looked at: below `floor` chunks are given back from the end (stopping at one with a slot in use -
    /// pinned or reading) until it is back above it; a new chunk is allowed again once grow_room beside it is free.
    /// Returns the chunks given back.
    size_t watch() {
        const uint64_t av = cfg_.ram_avail ? cfg_.ram_avail() : ~uint64_t{0};
        std::vector<Chunk> free_unpinned, free_pinned;
        size_t gave = 0;
        {
            std::lock_guard<std::mutex> lk(mu_);
            for (const SClass& sc : classes_) {
                for (int s = sc.head; s >= 0;) {   // (the reads that landed: a failed one's slot back)
                    const int nx = slots_[(size_t) s].next;
                    settle(s);
                    s = nx;
                }
            }
            if (av == ~uint64_t{0}) return 0;
            const size_t cb = std::max<size_t>(1, max_chunk_bytes_);
            if (av < cfg_.floor) {
                size_t pending_free = 0;
                for (const Chunk& ch : retired_pinned_) pending_free += ch.bytes;
                const size_t want = (size_t) (cfg_.floor - av);
                if (want > pending_free) gave = shrink(want - pending_free, free_unpinned, free_pinned);
                grow_ok_ = false;
            } else {
                grow_ok_ = av >= (uint64_t) cfg_.grow_room + cb;
            }
        }
        for (const Chunk& ch : free_pinned) {
            if (ch.dev_ptr != nullptr && cfg_.unmap_chunk) cfg_.unmap_chunk(ch.ptr);
            os::anon_free(ch.ptr, ch.bytes);
        }
        for (const Chunk& ch : free_unpinned) os::anon_free(ch.ptr, ch.bytes);
        return gave;
    }

    /// watch() every `ms` on a thread of its own until the store ends (so the free RAM is never read on the CPU lane's
    /// way)
    void watch_every(int ms) {
        if (ms <= 0 || w_th_.joinable()) return;
        w_th_ = std::thread([this, ms] {
            std::unique_lock<std::mutex> lk(w_mu_);
            while (!w_cv_.wait_for(lk, std::chrono::milliseconds(ms), [&] { return w_quit_; })) {
                lk.unlock();
                watch();
                lk.lock();
            }
        });
    }

private:
    static constexpr uint8_t kFree = 0, kLoading = 1, kReady = 2;
    struct Chunk {
        uint8_t* ptr = nullptr;
        size_t bytes = 0;
        uint8_t* dev_ptr = nullptr;
    };
    struct SClass {
        size_t tr[3] = {0, 0, 0};
        size_t room[3] = {0, 0, 0};
        size_t slot_bytes = 0;
        size_t chunk_slots = 32;
        size_t first = 0, nmax = 0, nalloc = 0;
        size_t total_exps = 0;
        std::vector<Chunk> chunks;
        std::vector<int> free;
        int head = -1, tail = -1;
    };
    struct Slot {
        uint8_t* base = nullptr;            // (page-aligned; null: its chunk is not allocated)
        uint8_t* dev_base = nullptr;        // (GPU-mapped device address when chunk is pinned, else null)
        int cls = -1;
        int layer = -1, e = -1, pin = 0;
        uint8_t state = kFree;              // (mu_)
        bool guess = false;                 // read on a guess, not asked for since
        bool warm = false;                  // read by WS3 background warmup (isolated from guess stats)
        uint64_t last_ask = 0;
        int prev = -1, next = -1;           // the policy's order (oldest first): every slot not free
        std::atomic<int> left{0};           // its matrices' reads still to land
        std::atomic<bool> bad{false};       // a read failed
    };
    struct Job {
        int slot = -1, layer = -1, e = -1, r = 0, file = -1;
        uint64_t off = 0, len = 0;
        uint8_t* dst = nullptr;
        bool guess = false;
    };

    void link_back(int s) {
        Slot& sp = slots_[(size_t) s];
        SClass& sc = classes_[(size_t) sp.cls];
        sp.prev = sc.tail;
        sp.next = -1;
        if (sc.tail >= 0) slots_[(size_t) sc.tail].next = s;
        else sc.head = s;
        sc.tail = s;
    }
    void link_front(int s) {
        Slot& sp = slots_[(size_t) s];
        SClass& sc = classes_[(size_t) sp.cls];
        sp.next = sc.head;
        sp.prev = -1;
        if (sc.head >= 0) slots_[(size_t) sc.head].prev = s;
        else sc.tail = s;
        sc.head = s;
    }
    void unlink(int s) {
        Slot& sp = slots_[(size_t) s];
        SClass& sc = classes_[(size_t) sp.cls];
        if (sp.prev >= 0) slots_[(size_t) sp.prev].next = sp.next;
        else if (sc.head == s) sc.head = sp.next;
        if (sp.next >= 0) slots_[(size_t) sp.next].prev = sp.prev;
        else if (sc.tail == s) sc.tail = sp.prev;
        sp.prev = sp.next = -1;
    }
    void ask(int layer, int e) {   // (lfu's heat)
        heat_[(size_t) layer][(size_t) e] += 1.0f;
        if ((cfg_.policy == kLfu || cfg_.policy == kHyp) && cfg_.decay_every > 0 && ++asks_[(size_t) layer] % (uint64_t) cfg_.decay_every == 0)
            for (float& x : heat_[(size_t) layer]) x *= cfg_.decay;
    }
    // the slot empty again (its expert forgotten, its place in the order gone)
    void drop(int s) {
        Slot& sp = slots_[(size_t) s];
        if (sp.layer >= 0 && sp.e >= 0 && where_[(size_t) sp.layer][(size_t) sp.e] == s)
            where_[(size_t) sp.layer][(size_t) sp.e] = -1;
        unlink(s);
        sp.layer = sp.e = -1;
        sp.pin = 0;
        sp.guess = false;
        sp.warm = false;
        sp.state = kFree;
        classes_[(size_t) sp.cls].free.push_back(s);
    }
    // a slot whose reads have all landed: read (whole) or empty again (a read failed)
    void settle(int s) {
        Slot& sp = slots_[(size_t) s];
        if (sp.state != kLoading || sp.left.load(std::memory_order_acquire) > 0) return;
        if (!sp.bad.load(std::memory_order_acquire)) {
            sp.state = kReady;
            return;
        }
        counts_.failed.fetch_add(1, std::memory_order_relaxed);
        drop(s);
    }
    // a guess's queued reads now demand reads (mu_ held)
    void promote(int s) {
        {
            std::lock_guard<std::mutex> qk(q_mu_);
            for (auto it = guess_q_.begin(); it != guess_q_.end();) {
                if (it->slot == s) {
                    Job j = *it;
                    j.guess = false;
                    demand_q_.push_back(j);
                    it = guess_q_.erase(it);
                } else {
                    ++it;
                }
            }
        }
        q_cv_.notify_all();
    }
    // slot s takes (layer, e): its three reads queued (mu_ held).  front: first in the policy's order (preload)
    void fill(int s, int layer, int e, bool guess, int pin, bool front, bool notify = true) {
        Slot& sp = slots_[(size_t) s];
        sp.layer = layer;
        sp.e = e;
        sp.pin = pin;
        sp.guess = guess;
        sp.warm = false;
        sp.last_ask = ++ask_clock_;
        sp.state = kLoading;
        sp.bad.store(false, std::memory_order_relaxed);
        sp.left.store(3, std::memory_order_release);
        where_[(size_t) layer][(size_t) e] = s;
        if (front) link_front(s);
        else link_back(s);
        const Geo& g = geo_[(size_t) layer];
        const SClass& sc = classes_[(size_t) sp.cls];
        {
            std::lock_guard<std::mutex> qk(q_mu_);
            for (int r = 0; r < 3; ++r) {
                Job j;
                j.slot = s;
                j.layer = layer;
                j.e = e;
                j.r = r;
                j.file = g.file[r];
                j.off = g.off[r] + (uint64_t) e * g.stride[r];
                j.len = g.bytes[r];
                j.dst = sp.base + sc.tr[r];
                j.guess = guess;
                (guess ? guess_q_ : demand_q_).push_back(j);
            }
        }
        if (notify) q_cv_.notify_all();
        counts_.bytes.fetch_add((int64_t) (g.bytes[0] + g.bytes[1] + g.bytes[2]), std::memory_order_relaxed);
    }
    // a chunk more for class k, while the budget and the free RAM allow (mu_ held)
    bool grow(int k) {
        if (k < 0 || (size_t) k >= classes_.size()) return false;
        SClass& sc = classes_[(size_t) k];
        if (!grow_ok_ || sc.nalloc >= sc.nmax) return false;
        const size_t n = std::min(sc.chunk_slots, sc.nmax - sc.nalloc), bytes = n * sc.slot_bytes;
        const uint64_t av = cfg_.ram_avail ? cfg_.ram_avail() : ~uint64_t{0};
        if (av != ~uint64_t{0} && av < (uint64_t) bytes + cfg_.grow_room) {
            grow_ok_ = false;   // (until watch() sees the room)
            return false;
        }
        uint8_t* p = (uint8_t*) os::anon_alloc(bytes, -1, 1);
        if (p == nullptr) {
            grow_ok_ = false;
            return false;
        }
        uint8_t* dp = nullptr;
        if (pin_ok_ && cfg_.map_chunk &&
            (cfg_.pin_budget == 0 || pinned_bytes_.load(std::memory_order_relaxed) + bytes <= cfg_.pin_budget)) {
            if (!runtime_mode_) {
                dp = cfg_.map_chunk(p, bytes);
                if (dp != nullptr) {
                    pinned_bytes_.fetch_add(bytes, std::memory_order_relaxed);
                } else {
                    pin_ok_ = false;
                }
            } else {
                pending_pin_n_.fetch_add(1, std::memory_order_release);
            }
        }
        sc.chunks.push_back({p, bytes, dp});
        const size_t base_idx = sc.first + sc.nalloc;
        for (size_t i = n; i-- > 0;) {   // (the lowest first out of free)
            Slot& sp = slots_[base_idx + i];
            sp.base = p + i * sc.slot_bytes;
            sp.dev_base = dp != nullptr ? dp + i * sc.slot_bytes : nullptr;
            sc.free.push_back((int) (base_idx + i));
        }
        sc.nalloc += n;
        nalloc_ += n;
        return true;
    }
    // the slot to give up in class k: the oldest unpinned read one (lru), or of those the lowest heat (lfu).
    // -1: none - or a landed read failed on the way and freed its slot (mu_ held)
    float hyp_score(const Slot& sp) const {
        const uint64_t age = ask_clock_ >= sp.last_ask ? ask_clock_ - sp.last_ask + 1 : 1;
        return heat_[(size_t) sp.layer][(size_t) sp.e] / (float) age;
    }
    int victim(int k, bool for_guess = false) {
        SClass& sc = classes_[(size_t) k];
        if (cfg_.policy == kHyp && sc.nalloc > 0) {
            const int n_sample = std::max(1, std::min(256, cfg_.hyp_k));
            int best = -1, best_g = -1;
            float bs = 0.0f, bgs = 0.0f;
            for (int i = 0; i < n_sample; ++i) {
                hyp_rng_ ^= hyp_rng_ << 13;
                hyp_rng_ ^= hyp_rng_ >> 7;
                hyp_rng_ ^= hyp_rng_ << 17;
                const int s = (int) (sc.first + (hyp_rng_ % sc.nalloc));
                Slot& sp = slots_[(size_t) s];
                if (sp.state == kLoading) {
                    settle(s);
                    if (!sc.free.empty()) return -1;
                }
                if (sp.state == kReady && sp.pin == 0) {
                    const float scv = hyp_score(sp);
                    if (for_guess && sp.guess && (best_g < 0 || scv < bgs)) {
                        best_g = s;
                        bgs = scv;
                    }
                    if (best < 0 || scv < bs) {
                        best = s;
                        bs = scv;
                    }
                }
            }
            if (for_guess) {
                if (best_g >= 0) return best_g;
                if (best >= 0) {
                    const Slot& sb = slots_[(size_t) best];
                    const uint64_t age = ask_clock_ >= sb.last_ask ? ask_clock_ - sb.last_ask + 1 : 1;
                    if (age * 8 >= sc.nalloc || heat_[(size_t) sb.layer][(size_t) sb.e] < 1.0f) return best;
                }
                return -1;
            }
            if (best >= 0) return best;
        }
        int best = -1, best_g = -1;
        float bh = 0.0f;
        for (int s = sc.head; s >= 0;) {
            Slot& sp = slots_[(size_t) s];
            const int nx = sp.next;
            if (sp.state == kLoading) {
                settle(s);
                if (!sc.free.empty()) return -1;
            }
            if (sp.state == kReady && sp.pin == 0) {
                if (cfg_.policy == kLru) return s;
                if (for_guess && sp.guess && best_g < 0) best_g = s;
                const float h = (cfg_.policy == kHyp && !for_guess) ? hyp_score(sp)
                                                                    : heat_[(size_t) sp.layer][(size_t) sp.e];
                if (best < 0 || h < bh) {
                    best = s;
                    bh = h;
                    if (!for_guess && bh <= 0.0f) return best;   // heat is non-negative: first 0.0 wins ties
                }
            }
            s = nx;
        }
        if (for_guess) {
            if (best_g >= 0) return best_g;   // recycle an unasked guess before touching a warm slot
            if (best >= 0 && bh >= 1.0f) return -1;   // protect actively warm LFU slots from speculative guesses
        }
        return best;
    }
    // a slot for a new expert of class k: a free one, a new chunk's, or (evict) one given up (mu_ held); -1: none
    int take_slot(int k, bool evict, bool for_guess = false) {
        if (k < 0 || (size_t) k >= classes_.size()) return -1;
        SClass& sc = classes_[(size_t) k];
        if (sc.free.empty()) grow(k);
        if (sc.free.empty() && evict) {
            const int v = victim(k, for_guess);
            if (v >= 0) {
                if (slots_[(size_t) v].guess) counts_.guess_wasted.fetch_add(1, std::memory_order_relaxed);
                counts_.evicted.fetch_add(1, std::memory_order_relaxed);
                drop(v);
            }
        }
        if (sc.free.empty()) return -1;
        const int s = sc.free.back();
        sc.free.pop_back();
        return s;
    }
    // chunks detached from the end across classes until `want_bytes` is reclaimed (mu_ held);
    // caller unmaps/frees `free_pinned` and `free_unpinned` outside mu_
    size_t shrink(size_t want_bytes, std::vector<Chunk>& free_unpinned, std::vector<Chunk>& free_pinned) {
        size_t done = 0, reclaimed = 0;
        while (reclaimed < want_bytes) {
            int pick = -1;
            size_t best_chunks = 0;
            for (size_t k = 0; k < classes_.size(); ++k) {
                SClass& sc = classes_[k];
                if (sc.chunks.empty()) continue;
                const size_t c = sc.chunks.size() - 1;
                if (sc.chunks[c].ptr == pinning_ptr_) continue;
                const size_t c_slots = sc.chunks[c].bytes / sc.slot_bytes;
                const size_t first_off = sc.nalloc - c_slots;
                bool busy = false;
                for (size_t i = first_off; i < sc.nalloc && !busy; ++i) {
                    const int sid = (int) (sc.first + i);
                    settle(sid);
                    busy = slots_[(size_t) sid].state == kLoading || slots_[(size_t) sid].pin > 0;
                }
                if (!busy && sc.chunks.size() > best_chunks) {
                    best_chunks = sc.chunks.size();
                    pick = (int) k;
                }
            }
            if (pick < 0) break;
            SClass& sc = classes_[(size_t) pick];
            const size_t c = sc.chunks.size() - 1;
            const Chunk ch = sc.chunks[c];
            const size_t c_slots = ch.bytes / sc.slot_bytes;
            const size_t first_off = sc.nalloc - c_slots;
            const size_t first_sid = sc.first + first_off;
            const size_t end_sid = sc.first + sc.nalloc;
            for (size_t sid = first_sid; sid < end_sid; ++sid)
                if (slots_[sid].state != kFree) {
                    counts_.evicted.fetch_add(1, std::memory_order_relaxed);
                    drop((int) sid);
                }
            sc.free.erase(std::remove_if(sc.free.begin(), sc.free.end(), [&](int s) { return (size_t) s >= first_sid; }),
                          sc.free.end());
            for (size_t sid = first_sid; sid < end_sid; ++sid) {
                slots_[sid].base = nullptr;
                slots_[sid].dev_base = nullptr;
            }
            if (ch.dev_ptr != nullptr && cfg_.unmap_chunk) {
                pinned_bytes_.fetch_sub(ch.bytes, std::memory_order_relaxed);
                if (runtime_mode_) {
                    retired_pinned_.push_back(ch);
                    retired_n_.store(retired_pinned_.size(), std::memory_order_release);
                } else {
                    free_pinned.push_back(ch);
                }
            } else {
                free_unpinned.push_back(ch);
            }
            sc.chunks.pop_back();
            sc.nalloc = first_off;
            nalloc_ -= c_slots;
            reclaimed += ch.bytes;
            ++done;
            counts_.shrunk.fetch_add(1, std::memory_order_relaxed);
        }
        return done;
    }
    void landed() {
        {
            std::lock_guard<std::mutex> lk(done_mu_);
            ++done_;
        }
        done_cv_.notify_all();
    }
    // one matrix into its region: unbuffered (the aligned span, the bytes landing at dst + the lead), else buffered
    // straight to where they belong.  A file whose unbuffered read fails where the buffered one then works (a file
    // system or a USB bridge that opens with O_DIRECT but refuses its reads) is read buffered from then on
    bool read(const Job& j, std::vector<os::fd_t>& own, std::vector<char>& tried) {
        const size_t f = (size_t) j.file;
        bool direct_failed = false;
        if (f < files_.direct.size() && files_.direct[f] != os::kBadFd && !no_direct_[f].load(std::memory_order_relaxed)) {
            if (os::pread_direct(files_.direct[f], j.dst, j.len, j.off)) {
                counts_.direct_bytes.fetch_add((int64_t) j.len, std::memory_order_relaxed);
                return true;
            }
            direct_failed = true;
        }
        if (cfg_.unbuffered && f < files_.paths.size()) {
            if (own.size() <= f) {
                own.resize(f + 1, os::kBadFd);
                tried.resize(f + 1, 0);
            }
            if (!tried[f]) {
                tried[f] = 1;
                own[f] = os::open_unbuffered(files_.paths[f]);
            }
            if (own[f] != os::kBadFd && os::pread_unbuffered(own[f], j.dst, j.len, j.off)) {
                counts_.direct_bytes.fetch_add((int64_t) j.len, std::memory_order_relaxed);
                return true;
            }
        }
        const bool ok = f < files_.buf.size() && files_.buf[f] != os::kBadFd &&
                        os::pread_par(files_.buf[f], j.dst + j.off % kAlign, j.len, j.off);
        if (ok && direct_failed && !no_direct_[f].exchange(true)) {
            counts_.direct_off.fetch_add(1, std::memory_order_relaxed);
            std::fprintf(stderr, "ds4: RAM store: unbuffered reads of file %zu fail - it is read through the page cache\n", f);
        }
        return ok;
    }
    void reader() {
        std::vector<os::fd_t> own;   // (unbuffered: this reader's own handles, opened as first needed)
        std::vector<char> tried;
        for (;;) {
            Job j;
            int job_kind = 0;   // 0=demand, 1=guess, 2=warm
            std::pair<int, int> warm_target{-1, -1};
            {
                std::unique_lock<std::mutex> lk(q_mu_);
                for (;;) {
                    const bool can_guess = !guess_q_.empty() &&
                                           (cfg_.max_guess_inflight <= 0 ||
                                            (demand_inflight_ == 0 && guess_inflight_ < cfg_.max_guess_inflight));
                    const bool warm_ready = !warm_q_.empty() && warm_pause_depth_ == 0 && demand_inflight_ == 0 &&
                                            guess_inflight_ == 0 && guess_q_.empty() && warm_inflight_ < max_warm_inflight_;
                    if (quit_.load(std::memory_order_acquire) || !demand_q_.empty() || can_guess) break;
                    if (warm_ready) {
                        const int64_t la = last_active_ns_.load(std::memory_order_relaxed);
                        const int64_t el = la > 0 ? (now_ns() - la) : warm_idle_ns_;
                        if (el >= warm_idle_ns_) break;
                        const int64_t rem = std::max<int64_t>(1000000LL, warm_idle_ns_ - el);
                        q_cv_.wait_for(lk, std::chrono::nanoseconds(rem));
                        continue;
                    }
                    q_cv_.wait(lk);
                }
                if (quit_.load(std::memory_order_acquire)) break;
                if (!demand_q_.empty()) {
                    j = demand_q_.front();
                    demand_q_.pop_front();
                    ++demand_inflight_;
                    job_kind = 0;
                } else if (!guess_q_.empty() &&
                           (cfg_.max_guess_inflight <= 0 ||
                            (demand_inflight_ == 0 && guess_inflight_ < cfg_.max_guess_inflight))) {
                    j = guess_q_.front();
                    guess_q_.pop_front();
                    ++guess_inflight_;
                    job_kind = 1;
                } else {
                    warm_target = warm_q_.front();
                    warm_q_.pop_front();
                    ++warm_inflight_;
                    job_kind = 2;
                }
            }
            if (job_kind == 2) {
                // WS3 lazy background warmup: q_mu_ is UNLOCKED before locking mu_ (strict lock order: mu_ -> q_mu_).
                Job wj[3];
                int nj = 0, sid = -1;
                {
                    std::lock_guard<std::mutex> lk(mu_);
                    const int wl = warm_target.first, we = warm_target.second;
                    if (!quit_.load(std::memory_order_acquire) && !warm_paused_.load(std::memory_order_acquire) && covers(wl) &&
                        we >= 0 && we < geo_[(size_t) wl].n_exp && where_[(size_t) wl][(size_t) we] < 0) {
                        const int s = take_slot(cls_of_[(size_t) wl], true, /*for_guess=*/true);
                        if (s >= 0) {
                            Slot& sp = slots_[(size_t) s];
                            sp.layer = wl;
                            sp.e = we;
                            sp.pin = 0;
                            sp.guess = false;
                            sp.warm = true;
                            sp.last_ask = ++ask_clock_;
                            sp.state = kLoading;
                            sp.bad.store(false, std::memory_order_relaxed);
                            if (heat_[(size_t) wl][(size_t) we] < 1.0f) heat_[(size_t) wl][(size_t) we] = 1.0f;
                            const Geo& g = geo_[(size_t) wl];
                            const SClass& sc = classes_[(size_t) sp.cls];
                            nj = 3;
                            sp.left.store(3, std::memory_order_release);
                            where_[(size_t) wl][(size_t) we] = s;
                            link_back(s);
                            int64_t total_len = 0;
                            for (int r = 0; r < 3; ++r) {
                                const uint64_t off = g.off[r] + (uint64_t) we * g.stride[r];
                                wj[r] = Job{s, wl, we, r, g.file[r], off, g.bytes[r],
                                            sp.base + sc.tr[r], false};
                                total_len += (int64_t) g.bytes[r];
                            }
                            counts_.bytes.fetch_add(total_len, std::memory_order_relaxed);
                            sid = s;
                        }
                    }
                }
                if (sid >= 0) {
                    bool all_ok = true;
                    Slot& sp = slots_[(size_t) sid];
                    for (int r = 0; r < nj; ++r) {
                        if (cfg_.before_read) cfg_.before_read(ReadNote{wj[r].layer, wj[r].e, wj[r].r, false, wj[r].dst, wj[r].off, wj[r].len});
                        const bool ok = read(wj[r], own, tried);
                        if (!ok) {
                            all_ok = false;
                            sp.bad.store(true, std::memory_order_release);
                        }
                        if (sp.left.fetch_sub(1, std::memory_order_acq_rel) == 1) landed();
                    }
                    if (all_ok) counts_.warm_loaded.fetch_add(1, std::memory_order_relaxed);
                }
                bool wake_guess = false, wake_warm = false;
                {
                    std::lock_guard<std::mutex> lk(q_mu_);
                    --warm_inflight_;
                    wake_guess = cfg_.max_guess_inflight > 0 && !guess_q_.empty() &&
                                 demand_inflight_ == 0 && guess_inflight_ < cfg_.max_guess_inflight;
                    wake_warm = !warm_q_.empty() && warm_pause_depth_ == 0 && demand_inflight_ == 0 &&
                                guess_inflight_ == 0 && guess_q_.empty() && warm_inflight_ < max_warm_inflight_;
                }
                if (wake_guess) q_cv_.notify_all();
                else if (wake_warm) q_cv_.notify_one();
                continue;
            }
            if (cfg_.before_read) cfg_.before_read(ReadNote{j.layer, j.e, j.r, j.guess, j.dst, j.off, j.len});
            const bool ok = read(j, own, tried);
            bool wake_guess = false, wake_warm = false;
            {
                std::lock_guard<std::mutex> lk(q_mu_);
                if (job_kind == 1) --guess_inflight_;
                else --demand_inflight_;
                wake_guess = cfg_.max_guess_inflight > 0 && !guess_q_.empty() &&
                             demand_inflight_ == 0 && guess_inflight_ < cfg_.max_guess_inflight;
                wake_warm = !warm_q_.empty() && warm_pause_depth_ == 0 && demand_inflight_ == 0 &&
                            guess_inflight_ == 0 && guess_q_.empty() && warm_inflight_ < max_warm_inflight_;
            }
            if (wake_guess) q_cv_.notify_all();
            else if (wake_warm) q_cv_.notify_one();
            Slot& sp = slots_[(size_t) j.slot];
            if (!ok) sp.bad.store(true, std::memory_order_release);
            if (sp.left.fetch_sub(1, std::memory_order_acq_rel) == 1) landed();
        }
        for (os::fd_t f : own) os::close_fd(f);
    }

    Cfg cfg_;
    std::vector<Geo> geo_;
    Files files_;
    size_t tr_[3] = {0, 0, 0};   // max layout (legacy)
    size_t slot_bytes_ = 0, budget_bytes_ = 0, max_chunk_bytes_ = 0, nmax_ = 0, nalloc_ = 0, chunk_slots_ = 1;
    std::vector<SClass> classes_;
    std::vector<int> cls_of_;
    std::unique_ptr<Slot[]> slots_;
    std::vector<std::vector<int>> where_;   // [layer][e]: its slot, -1
    std::vector<std::vector<float>> heat_;
    std::vector<uint64_t> asks_;
    bool grow_ok_ = true;
    bool pin_ok_ = true;
    bool runtime_mode_ = false;
    uint8_t* pinning_ptr_ = nullptr;
    std::vector<Chunk> retired_pinned_;
    std::atomic<size_t> retired_n_{0};
    std::atomic<size_t> pending_pin_n_{0};
    std::atomic<size_t> pinned_bytes_{0};
    mutable std::mutex mu_;   // (the slots' bookkeeping; before q_mu_ when both)
    mutable std::mutex q_mu_;
    std::condition_variable q_cv_;
    std::deque<Job> demand_q_, guess_q_;
    std::deque<std::pair<int, int>> warm_q_;
    int demand_inflight_ = 0, guess_inflight_ = 0, warm_inflight_ = 0;
    int warm_pause_depth_ = 0, max_warm_inflight_ = 1;
    int64_t warm_idle_ns_ = 25000000LL;
    std::atomic<int64_t> last_active_ns_{0};
    std::atomic<bool> warm_paused_{false};
    static int64_t now_ns() {
        return std::chrono::duration_cast<std::chrono::nanoseconds>(
                   std::chrono::steady_clock::now().time_since_epoch()).count();
    }
    std::atomic<bool> quit_{false};
    std::mutex done_mu_;
    std::condition_variable done_cv_;
    uint64_t done_ = 0;
    std::unique_ptr<std::atomic<bool>[]> no_direct_;   // [file]: unbuffered reads fail there
    std::vector<std::thread> th_;
    std::mutex w_mu_;   // (watch_every's thread)
    std::condition_variable w_cv_;
    bool w_quit_ = false;
    std::thread w_th_;
    uint64_t ask_clock_ = 0;
    uint64_t hyp_rng_ = 0x9e3779b97f4a7c15ull;
    Counts counts_;
};

}  // namespace maya::ds4
