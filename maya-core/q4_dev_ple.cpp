// Project Maya - Maya-Core
// SPDX-License-Identifier: Apache-2.0
// Spec: docs/maya-core/spec/modules.md
//
// q4_dev_ple.cpp - the PLE row cache (q4_dev_ple.h; docs/maya-core/GPU_DESIGN.md section 4.10).

#include "q4_dev_ple.h"

#include "q4_fitq.h"
#include "q4_gguf.h"
#include "q4_model.h"
#include "q4_quant.h"
#include "q4_threads.h"

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <cstdlib>
#include <cstring>
#include <limits>

#if defined(__unix__) || defined(__APPLE__)
#    include <fcntl.h>
#    include <sys/mman.h>
#    include <unistd.h>
#    define Q4_PLE_MADVISE 1
#    if defined(O_DIRECT)
#        define Q4_PLE_ODIRECT 1
#    endif
#endif

namespace {

[[noreturn]] void fail(const std::string & msg) {
    throw q4::error("q4_dev_ple: " + msg);
}

// asks the OS to start reading the pages of [p, p + n) (a hint: errors are ignored)
void will_need(const uint8_t * p, uint64_t n) {
#if defined(Q4_PLE_MADVISE)
    static const uint64_t page = (uint64_t) sysconf(_SC_PAGESIZE) > 0 ? (uint64_t) sysconf(_SC_PAGESIZE) : 4096;
    const uint64_t        a    = (uint64_t) reinterpret_cast<uintptr_t>(p) / page * page;
    const uint64_t        e    = ((uint64_t) reinterpret_cast<uintptr_t>(p) + n + page - 1) / page * page;
    (void) posix_madvise(reinterpret_cast<void *>((uintptr_t) a), (size_t) (e - a), POSIX_MADV_WILLNEED);
#else
    (void) p;
    (void) n;
#endif
}

// Copies one row from the backing table (GGUF flat array or FITQ sharded table) into a cache slot of t.row_bytes.
void copy_table_row(const q4_ple_table & t, uint64_t row, uint8_t * dst) {
    if (t.fitq == nullptr) {
        std::memcpy(dst, t.data + row * t.row_bytes, (size_t) t.row_bytes);
        return;
    }
    uint32_t si = 0;
    uint64_t lr = 0;
    t.fitq->locate(row, si, lr);
    const q4::fitq_table_shard & sh = t.fitq->shards[si];
    const uint16_t               sc = sh.scale != nullptr ? sh.scale[lr] : 0u;
    const uint16_t               z  = 0u;
    std::memcpy(dst + 0, &si, 4);
    std::memcpy(dst + 4, &sc, 2);
    std::memcpy(dst + 6, &z, 2);
    std::memcpy(dst + 8, sh.data + lr * sh.row_bytes, (size_t) sh.row_bytes);
    if (8 + sh.row_bytes < t.row_bytes) {
        std::memset(dst + 8 + sh.row_bytes, 0, (size_t) (t.row_bytes - 8 - sh.row_bytes));
    }
}

void hint_table_row(const q4_ple_table & t, uint64_t row) {
    if (t.fitq == nullptr) {
        will_need(t.data + row * t.row_bytes, t.row_bytes);
        return;
    }
    uint32_t si = 0;
    uint64_t lr = 0;
    t.fitq->locate(row, si, lr);
    const q4::fitq_table_shard & sh = t.fitq->shards[si];
    if (sh.scale != nullptr) {
        will_need(reinterpret_cast<const uint8_t *>(sh.scale + lr), 2);
    }
    will_need(sh.data + lr * sh.row_bytes, sh.row_bytes);
}

// Asks the OS to start reading rows [r0, r1) in whole runs (one madvise per shard run instead of one per row). A
// range hint this size lets the kernel issue large reads through its readahead instead of faulting pages one at a time.
void hint_table_rows(const q4_ple_table & t, uint64_t r0, uint64_t r1) {
    if (r1 <= r0 || t.row_bytes == 0) {
        return;
    }
    if (t.fitq == nullptr) {
        will_need(t.data + r0 * t.row_bytes, (r1 - r0) * t.row_bytes);
        return;
    }
    uint64_t r = r0;
    while (r < r1) {
        uint32_t si = 0;
        uint64_t lr = 0;
        t.fitq->locate(r, si, lr);
        const q4::fitq_table_shard & sh = t.fitq->shards[si];
        const uint64_t               n =
            std::min<uint64_t>(r1 - r, sh.row_start + sh.n_rows > r ? sh.row_start + sh.n_rows - r : r1 - r);
        if (sh.scale != nullptr) {
            will_need(reinterpret_cast<const uint8_t *>(sh.scale + lr), n * sizeof(uint16_t));
        }
        will_need(sh.data + lr * sh.row_bytes, n * sh.row_bytes);
        r += n;
    }
}

#if defined(Q4_PLE_ODIRECT)
// Direct (un-cached) read of [foff, foff + n) into an aligned buffer, aligned down to 4 KiB and rounded up to a 4 KiB
// length as O_DIRECT wants. `out` points at foff inside buf. Used by the whole-table read: the mapping's page-fault
// path burns CPU per page on network filesystems, while an O_DIRECT read of the same bytes is a plain network read
// with almost no CPU and leaves the page cache untouched.
bool pread_aligned(int fd, uint8_t * buf, size_t cap, uint64_t foff, size_t n, const uint8_t *& out) {
    if (n == 0) {
        out = buf;
        return true;
    }
    const size_t   a      = 4096;
    const uint64_t astart = foff & ~((uint64_t) a - 1);
    const size_t   need   = (size_t) (foff - astart) + n;
    const size_t   alen   = (need + a - 1) / a * a;
    if (alen > cap) {
        return false;
    }
    size_t have = 0;
    while (have < alen) {
        const ssize_t r = ::pread(fd, buf + have, alen - have, (off_t) (astart + have));
        if (r < 0) {
            if (errno == EINTR) {
                continue;
            }
            return false;
        }
        if (r == 0) {
            break;
        }
        have += (size_t) r;
        if (have % a != 0) {
            break;  // a short non-aligned read cannot be continued with O_DIRECT
        }
    }
    if (have < need) {
        return false;
    }
    out = buf + (size_t) (foff - astart);
    return true;
}
#endif

bool slot_equals_row(const q4_ple_table & t, uint64_t row, const uint8_t * slot_ptr) {
    if (t.fitq == nullptr) {
        return std::memcmp(slot_ptr, t.data + row * t.row_bytes, (size_t) t.row_bytes) == 0;
    }
    std::vector<uint8_t> tmp((size_t) t.row_bytes);
    copy_table_row(t, row, tmp.data());
    return std::memcmp(slot_ptr, tmp.data(), (size_t) t.row_bytes) == 0;
}

}  // namespace

// ================================================================================================================
// the table

q4_ple_table q4_ple_table_of(const q4::model & m) {
    const q4::gguf_tensor * tab = m.w().ple_tok_embd;
    if (!m.hp().has_ple() || tab == nullptr) {
        fail("the model has no PLE table");
    }
    if (tab->type == q4::T_FITQ_TABLE) {
        if (tab->fqt == nullptr || tab->fqt->total_rows == 0 ||
            tab->fqt->total_rows > (uint64_t) std::numeric_limits<uint32_t>::max() || tab->fqt->head_dim < 1) {
            fail("the FITQ PLE table's descriptor is not usable");
        }
        q4_ple_table t;
        t.data      = nullptr;
        t.fitq      = tab->fqt;
        t.n_rows    = tab->fqt->total_rows;
        t.type      = q4::T_FITQ_TABLE;
        t.head_dim  = tab->fqt->head_dim;
        t.row_bytes = 8ull + tab->fqt->max_row_bytes;  // [u32 shard_idx | u16 scale | u16 pad | raw row bytes]
        t.has_scale = m.w().ple_tok_embd_scale != nullptr;
        t.scale     = m.w().ple_scale;
        return t;
    }
    if (!q4::quant_can_dequantize(tab->type)) {
        fail(std::string("the PLE table's type ") + q4::type_name(tab->type) + " cannot be decoded");
    }
    q4_ple_table t;
    t.data      = tab->data;
    t.n_rows    = (uint64_t) tab->nrows();
    t.type      = tab->type;
    t.head_dim  = (int32_t) tab->ne[0];
    t.row_bytes = q4::row_bytes(tab->type, tab->ne[0]);
    t.has_scale = m.w().ple_tok_embd_scale != nullptr;
    t.scale     = m.w().ple_scale;
    if (t.n_rows == 0 || t.n_rows > (uint64_t) std::numeric_limits<uint32_t>::max() || t.head_dim < 1 ||
        t.n_rows * t.row_bytes > tab->nbytes) {
        fail("the PLE table's shape is not usable");
    }
    return t;
}

void q4_ple_decode(const q4_ple_table & t, const uint8_t * src, float * dst) {
    if (t.fitq != nullptr) {
        uint32_t si = 0;
        uint16_t sc = 0;
        std::memcpy(&si, src + 0, 4);
        std::memcpy(&sc, src + 4, 2);
        t.fitq->decode_shard_row(si, sc, src + 8, dst);
    } else {
        q4::dequantize_row(t.type, src, dst, t.head_dim);
    }
    if (t.has_scale) {
        for (int32_t i = 0; i < t.head_dim; ++i) {
            dst[i] = dst[i] * t.scale;
        }
    }
}

void q4_ple_decode_row(const q4_ple_table & t, uint64_t row, float * dst) {
    if (t.fitq != nullptr) {
        t.fitq->decode_row(row, dst);
        if (t.has_scale) {
            for (int32_t i = 0; i < t.head_dim; ++i) {
                dst[i] = dst[i] * t.scale;
            }
        }
        return;
    }
    q4_ple_decode(t, t.data + row * t.row_bytes, dst);
}

// ================================================================================================================
// q4_row_index

q4_row_index::q4_row_index(uint32_t cap) {
    if (cap > (1u << 30)) {
        fail("a row index of " + std::to_string(cap) + " slots");
    }
    uint32_t n    = 2;
    uint32_t bits = 1;
    while (n < 2 * (uint64_t) cap) {
        n <<= 1;
        ++bits;
    }
    tab_.assign(n, none);
    row_of_.assign(cap, none);
    mask_  = n - 1;
    shift_ = 32 - bits;
}

uint32_t q4_row_index::find(uint32_t row) const {
    for (uint32_t i = home(row);; i = (i + 1) & mask_) {
        const uint32_t s = tab_[i];
        if (s == none) {
            return none;
        }
        if (row_of_[s] == row) {
            return s;
        }
    }
}

void q4_row_index::insert(uint32_t row, uint32_t slot) {
    if (slot >= row_of_.size() || size_ >= row_of_.size()) {
        fail("row index: no room");
    }
    uint32_t i = home(row);
    while (tab_[i] != none) {
        if (row_of_[tab_[i]] == row) {
            fail("row index: row " + std::to_string(row) + " is already present");
        }
        i = (i + 1) & mask_;
    }
    tab_[i]       = slot;
    row_of_[slot] = row;
    ++size_;
}

bool q4_row_index::erase(uint32_t row) {
    uint32_t i = home(row);
    for (;; i = (i + 1) & mask_) {
        const uint32_t s = tab_[i];
        if (s == none) {
            return false;
        }
        if (row_of_[s] == row) {
            break;
        }
    }
    row_of_[tab_[i]] = none;
    // backward shift: move every later entry of the run whose home is not in (i, j] into the hole
    uint32_t j = i;
    for (;;) {
        j = (j + 1) & mask_;
        if (tab_[j] == none) {
            break;
        }
        const uint32_t k    = home(row_of_[tab_[j]]);
        const bool     stay = i <= j ? (i < k && k <= j) : (i < k || k <= j);
        if (!stay) {
            tab_[i] = tab_[j];
            i       = j;
        }
    }
    tab_[i] = none;
    --size_;
    return true;
}

void q4_row_index::clear() {
    std::fill(tab_.begin(), tab_.end(), none);
    std::fill(row_of_.begin(), row_of_.end(), none);
    size_ = 0;
}

std::string q4_row_index::check() const {
    std::vector<uint8_t> seen(row_of_.size(), 0);
    uint32_t             n = 0;
    for (uint32_t b = 0; b < (uint32_t) tab_.size(); ++b) {
        const uint32_t s = tab_[b];
        if (s == none) {
            continue;
        }
        if (s >= row_of_.size()) {
            return "bucket " + std::to_string(b) + " names slot " + std::to_string(s);
        }
        if (seen[s]++) {
            return "slot " + std::to_string(s) + " is in two buckets";
        }
        ++n;
        // no empty bucket between the entry's home and its bucket
        for (uint32_t i = home(row_of_[s]); i != b; i = (i + 1) & mask_) {
            if (tab_[i] == none) {
                return "row " + std::to_string(row_of_[s]) + " is cut off from its home";
            }
        }
        if (find(row_of_[s]) != s) {
            return "row " + std::to_string(row_of_[s]) + " is found elsewhere";
        }
    }
    for (uint32_t s = 0; s < (uint32_t) row_of_.size(); ++s) {
        if (!seen[s] && row_of_[s] != none) {
            return "slot " + std::to_string(s) + " has a row but no bucket";
        }
    }
    if (n != size_) {
        return "count " + std::to_string(size_) + " for " + std::to_string(n) + " entries";
    }
    return {};
}

// ================================================================================================================
// q4_ple_prefault

namespace {

// the table's bytes (FITQ: each shard's rows and scales), one span at a time:
//   mode 0 adds up their bytes, 1 asks the OS to read them ahead, 2 reads one byte of every page in file order and
//   returns early (with 0) once *stop is set
uint64_t ple_spans(const q4_ple_table & t, int mode, uint64_t page, const std::atomic_bool * stop) {
    uint64_t total = 0;
    auto     one   = [&](const uint8_t * p, uint64_t n) {
        if (p == nullptr || n == 0) {
            return true;
        }
        total += n;
        if (mode == 1) {
            will_need(p, n);
        } else if (mode == 2) {
            const uint64_t a    = (uint64_t) (uintptr_t) p;
            uint8_t        sink = 0;
            for (uint64_t o = (page - a % page) % page; o < n; o += page) {
                if (o % (page * 4096) < page && stop->load(std::memory_order_relaxed)) {
                    return false;  // looked at once every 4096 pages
                }
                sink ^= *(const volatile uint8_t *) (p + o);
            }
            (void) sink;
        }
        return true;
    };
    if (t.fitq != nullptr) {
        for (const q4::fitq_table_shard & sh : t.fitq->shards) {
            if (!one(sh.data, sh.n_rows * sh.row_bytes) ||
                !one((const uint8_t *) sh.scale, sh.scale != nullptr ? sh.n_rows * 2 : 0)) {
                return 0;
            }
        }
    } else if (!one(t.data, t.n_rows * t.row_bytes)) {
        return 0;
    }
    return total;
}

}  // namespace

void q4_ple_prefault::start(const q4_ple_table & t) {
#if defined(Q4_PLE_MADVISE) && defined(_SC_PHYS_PAGES)
    if (th_.joinable()) {
        return;
    }
    const char * e     = std::getenv("MAYA_Q4_PLE_PREFAULT");
    const bool   force = e != nullptr && (std::strcmp(e, "1") == 0 || std::strcmp(e, "on") == 0);
    if (e != nullptr && (std::strcmp(e, "0") == 0 || std::strcmp(e, "off") == 0)) {
        return;
    }
    const long     pages = sysconf(_SC_PHYS_PAGES);
    const long     psize = sysconf(_SC_PAGESIZE);
    const uint64_t total = ple_spans(t, 0, 4096, nullptr);
    if (total == 0 || pages <= 0 || psize <= 0 || (!force && total > (uint64_t) pages * (uint64_t) psize / 4)) {
        return;
    }
    const uint64_t page = (uint64_t) psize;
    th_                 = std::thread([this, t, page] {
        ple_spans(t, 1, page, &stop_);  // the hint first: the kernel reads ahead in big requests
        ple_spans(t, 2, page, &stop_);  // then a read of every page, as the hint may be cut short
    });
#else
    (void) t;
#endif
}

q4_ple_prefault::~q4_ple_prefault() {
    stop_.store(true, std::memory_order_relaxed);
    if (th_.joinable()) {
        th_.join();
    }
}

// ================================================================================================================
// q4_ple_cache

uint64_t q4_ple_cache::rows_for_budget(const q4_ple_table & t, uint64_t bytes) {
    if (t.row_bytes == 0) {
        return 0;
    }
    return std::min<uint64_t>(bytes / t.row_bytes, t.n_rows);
}

uint64_t q4_ple_cache::default_budget() {
    uint64_t budget = 512ull << 20;
#if defined(Q4_PLE_MADVISE) && defined(_SC_PHYS_PAGES)
    const long pages = sysconf(_SC_PHYS_PAGES);
    const long psize = sysconf(_SC_PAGESIZE);
    if (pages > 0 && psize > 0) {
        budget = std::min<uint64_t>(budget, (uint64_t) pages * (uint64_t) psize / 16);
    }
#endif
    return budget;
}

q4_ple_cache::q4_ple_cache(const q4_ple_table & t, uint64_t cap_rows, bool background) : t_(t) {
    if ((t_.data == nullptr && t_.fitq == nullptr) || t_.n_rows == 0 || t_.row_bytes == 0 || t_.head_dim < 1) {
        fail("an empty table");
    }
    if (cap_rows >= t_.n_rows) {
        whole_ = true;
        cap_   = t_.n_rows;
        slab_.resize((size_t) (cap_ * t_.row_bytes));
        wst_.reset(new std::atomic<uint8_t>[(size_t) cap_]);
        for (uint64_t r = 0; r < cap_; ++r) {
            wst_[(size_t) r].store(st_empty, std::memory_order_relaxed);
        }
        if (background) {
            loader_ = std::thread([this] { background_load(); });
        } else {
            background_load();
        }
        return;
    }
    if (cap_rows > (1u << 30)) {
        cap_rows = 1u << 30;
    }
    cap_ = cap_rows;
    if (cap_ > 0) {
        slab_.resize((size_t) (cap_ * t_.row_bytes));
        idx_ = q4_row_index((uint32_t) cap_);
        st_.assign((size_t) cap_, st_empty);
        ref_.assign((size_t) cap_, 0);
        pins_.assign((size_t) cap_, 0);
        tag_.assign((size_t) cap_, 0);
    }
}

q4_ple_cache::~q4_ple_cache() {
    stop_.store(true);
    if (loader_.joinable()) {
        loader_.join();
    }
}

void q4_ple_cache::background_load() {
    // In table order, each thread on its own contiguous run; a row a lookup already claimed is skipped. Reading the
    // table through the mapping is CPU-bound per page on network/FUSE filesystems (about 6 MB/s on one thread), so a
    // whole table is split over threads, each asking for the next block to be read ahead in one piece.
    const uint64_t rb        = t_.row_bytes;
    int            n_threads = (int) std::min<unsigned>(16u, std::max<unsigned>(1u, std::thread::hardware_concurrency()));
    if (const char * e = std::getenv("MAYA_Q4_PLE_LOAD_THREADS")) {
        const int n = std::atoi(e);
        if (n > 0) {
            n_threads = std::min(n, 64);
        }
    }
    if (n_threads <= 1 || cap_ < 4096) {
        n_threads = 1;
    }
#if defined(Q4_PLE_ODIRECT)
    // FITQ sharded table: read the rows straight from the container file with O_DIRECT (no page cache, little CPU),
    // in 4 MiB runs per thread, and build the cache rows in place. Falls back to the mapping below on any failure.
    // MAYA_Q4_O_DIRECT=off/0 forces the mapping (for measuring the FS-Cache/page-cache path).
    const char * od_env      = std::getenv("MAYA_Q4_O_DIRECT");
    const bool   od_enabled = od_env == nullptr || *od_env == '\0' ||
                               !(std::strcmp(od_env, "0") == 0 || std::strcmp(od_env, "off") == 0 ||
                                 std::strcmp(od_env, "false") == 0 || std::strcmp(od_env, "no") == 0);
    bool direct_ok = od_enabled && t_.fitq != nullptr && !t_.fitq->file_path.empty();
    if (direct_ok) {
        for (const q4::fitq_table_shard & sh : t_.fitq->shards) {
            if (sh.data_off == 0 || sh.row_bytes == 0 || (sh.scale != nullptr && sh.scale_off == 0)) {
                direct_ok = false;
                break;
            }
        }
    }
    if (direct_ok) {
        const int fd = ::open(t_.fitq->file_path.c_str(), O_RDONLY | O_DIRECT);
        if (fd >= 0) {
            std::atomic<bool> failed{false};
            const uint64_t    block_bytes = 4ull << 20;
            const auto        direct_work = [this, fd, rb, block_bytes, &failed](uint64_t r0, uint64_t r1) {
                uint8_t * dbuf = nullptr;
                uint8_t * sbuf = nullptr;
                if (posix_memalign(reinterpret_cast<void **>(&dbuf), 4096, (size_t) block_bytes + 16384) != 0) {
                    failed.store(true, std::memory_order_relaxed);
                    return;
                }
                if (posix_memalign(reinterpret_cast<void **>(&sbuf), 4096, (size_t) block_bytes + 16384) != 0) {
                    std::free(dbuf);
                    failed.store(true, std::memory_order_relaxed);
                    return;
                }
                const size_t dcap = (size_t) block_bytes + 16384;
                const size_t scap = (size_t) block_bytes + 16384;
                uint64_t     done = 0, bytes = 0;
                uint64_t     r = r0;
                while (r < r1 && !failed.load(std::memory_order_relaxed) && !stop_.load(std::memory_order_relaxed)) {
                    uint32_t si = 0;
                    uint64_t lr = 0;
                    t_.fitq->locate(r, si, lr);
                    const q4::fitq_table_shard & sh     = t_.fitq->shards[si];
                    const uint64_t               sh_end = sh.row_start + sh.n_rows;
                    const uint64_t               rpb =
                        std::max<uint64_t>(1, block_bytes / std::max<uint64_t>(1, sh.row_bytes));
                    uint64_t rows = std::min<uint64_t>(r1, sh_end) - r;
                    if (rows > rpb) {
                        rows = rpb;
                    }
                    const uint8_t * src = nullptr;
                    if (!pread_aligned(fd, dbuf, dcap, sh.data_off + lr * sh.row_bytes, (size_t) (rows * sh.row_bytes),
                                       src)) {
                        failed.store(true, std::memory_order_relaxed);
                        break;
                    }
                    const uint16_t * scs = nullptr;
                    if (sh.scale != nullptr) {
                        const uint8_t * sp = nullptr;
                        if (!pread_aligned(fd, sbuf, scap, sh.scale_off + lr * 2, (size_t) (rows * 2), sp)) {
                            failed.store(true, std::memory_order_relaxed);
                            break;
                        }
                        scs = reinterpret_cast<const uint16_t *>(sp);
                    }
                    for (uint64_t i = 0; i < rows && !stop_.load(std::memory_order_relaxed); ++i) {
                        const uint64_t row  = r + i;
                        uint8_t        want = st_empty;
                        if (wst_[(size_t) row].compare_exchange_strong(want, st_loading, std::memory_order_acquire)) {
                            uint8_t *      dst  = slab_.data() + row * rb;
                            const uint32_t si32 = si;
                            const uint16_t sc   = scs != nullptr ? scs[i] : 0u;
                            const uint16_t z    = 0u;
                            std::memcpy(dst + 0, &si32, 4);
                            std::memcpy(dst + 4, &sc, 2);
                            std::memcpy(dst + 6, &z, 2);
                            std::memcpy(dst + 8, src + i * sh.row_bytes, (size_t) sh.row_bytes);
                            if (8 + sh.row_bytes < rb) {
                                std::memset(dst + 8 + sh.row_bytes, 0, (size_t) (rb - 8 - sh.row_bytes));
                            }
                            wst_[(size_t) row].store(st_ready, std::memory_order_release);
                            done += 1;
                            bytes += rb;
                        }
                    }
                    r += rows;
                }
                if (done != 0) {
                    std::lock_guard<std::mutex> lk(mu_);
                    c_.rows_bg += done;
                    c_.bytes_read += bytes;
                }
                std::free(dbuf);
                std::free(sbuf);
            };
            const uint64_t per = (cap_ + (uint64_t) n_threads - 1) / (uint64_t) n_threads;
            if (n_threads == 1) {
                direct_work(0, cap_);
            } else {
                std::vector<std::thread> threads;
                threads.reserve((size_t) n_threads - 1);
                for (int t = 1; t < n_threads; ++t) {
                    const uint64_t r0 = std::min<uint64_t>(cap_, (uint64_t) t * per);
                    const uint64_t r1 = std::min<uint64_t>(cap_, r0 + per);
                    if (r0 < r1) {
                        threads.emplace_back(direct_work, r0, r1);
                    }
                }
                direct_work(0, std::min<uint64_t>(cap_, per));
                for (std::thread & th : threads) {
                    th.join();
                }
            }
            ::close(fd);
            if (!failed.load()) {
                return;
            }
        }
    }
#endif
    const uint64_t block = std::max<uint64_t>(1, (8ull << 20) / std::max<uint64_t>(1, rb));  // rows per read-ahead hint
    const auto     work  = [this, rb, block](uint64_t r0, uint64_t r1) {
        uint64_t done = 0, bytes = 0;
        for (uint64_t r = r0; r < r1 && !stop_.load(std::memory_order_relaxed);) {
            const uint64_t e = std::min<uint64_t>(r1, r + block);
            hint_table_rows(t_, r, e);
            for (; r < e && !stop_.load(std::memory_order_relaxed); ++r) {
                uint8_t want = st_empty;
                if (wst_[(size_t) r].compare_exchange_strong(want, st_loading, std::memory_order_acquire)) {
                    copy_table_row(t_, r, slab_.data() + r * rb);
                    wst_[(size_t) r].store(st_ready, std::memory_order_release);
                    done += 1;
                    bytes += rb;
                }
            }
        }
        if (done != 0) {
            std::lock_guard<std::mutex> lk(mu_);
            c_.rows_bg += done;
            c_.bytes_read += bytes;
        }
    };
    if (n_threads == 1) {
        work(0, cap_);
        return;
    }
    std::vector<std::thread> threads;
    threads.reserve((size_t) n_threads - 1);
    const uint64_t per = (cap_ + (uint64_t) n_threads - 1) / (uint64_t) n_threads;
    for (int t = 1; t < n_threads; ++t) {
        const uint64_t r0 = std::min<uint64_t>(cap_, (uint64_t) t * per);
        const uint64_t r1 = std::min<uint64_t>(cap_, r0 + per);
        if (r0 < r1) {
            threads.emplace_back(work, r0, r1);
        }
    }
    work(0, std::min<uint64_t>(cap_, per));
    for (std::thread & th : threads) {
        th.join();
    }
}

void q4_ple_cache::wait_loaded() {
    if (loader_.joinable()) {
        loader_.join();
    }
}

uint32_t q4_ple_cache::victim() {
    if (n_used_ < cap_) {
        return n_used_++;
    }
    for (uint64_t step = 0; step < 2 * cap_; ++step) {
        const uint32_t s = hand_;
        hand_            = (uint32_t) ((hand_ + 1) % cap_);
        if (pins_[s] != 0 || st_[s] == st_loading) {
            continue;
        }
        if (ref_[s]) {
            ref_[s] = 0;
            continue;
        }
        return s;
    }
    return direct;
}

void q4_ple_cache::load_rows(const std::vector<uint32_t> & slots, q4::thread_pool * pool) {
    const uint64_t rb   = t_.row_bytes;
    const auto     copy = [&](int64_t b, int64_t e) {
        for (int64_t i = b; i < e; ++i) {
            const uint32_t s   = slots[(size_t) i];
            const uint32_t row = idx_.row_of(s);  // stable: the slot is loading, so nobody evicts it
            copy_table_row(t_, row, slab_.data() + (uint64_t) s * rb);
        }
    };
    if (slots.size() > 1) {
        for (uint32_t s : slots) {
            hint_table_row(t_, idx_.row_of(s));
        }
    }
    if (pool != nullptr && slots.size() > 1) {
        pool->parallel_for((int64_t) slots.size(), copy, 1);
    } else {
        copy(0, (int64_t) slots.size());
    }
}

void q4_ple_cache::pin_whole(const uint32_t * rows, size_t n, uint32_t * slots, bool batch, q4::thread_pool * pool) {
    const uint64_t        rb = t_.row_bytes;
    std::vector<uint32_t> mine;  // rows this call claimed
    uint64_t              hits = 0, waits = 0;
    for (size_t i = 0; i < n; ++i) {
        const uint32_t r = rows[i];
        slots[i]         = r;
        uint8_t st = wst_[r].load(std::memory_order_acquire);
        if (st == st_ready) {
            ++hits;
            continue;
        }
        uint8_t want = st_empty;
        if (wst_[r].compare_exchange_strong(want, st_loading, std::memory_order_acquire)) {
            if (batch) {
                mine.push_back(r);
            } else {
                copy_table_row(t_, r, slab_.data() + (uint64_t) r * rb);
                wst_[r].store(st_ready, std::memory_order_release);
                std::lock_guard<std::mutex> lk(mu_);
                c_.rows_read += 1;
                c_.bytes_read += rb;
            }
        } else {
            ++waits;  // a duplicate of a row claimed above, or one another thread (or the background read) claimed
        }
    }
    if (!mine.empty()) {
        std::sort(mine.begin(), mine.end());
        const auto copy = [&](int64_t b, int64_t e) {
            for (int64_t i = b; i < e; ++i) {
                const uint64_t r = mine[(size_t) i];
                copy_table_row(t_, r, slab_.data() + r * rb);
                wst_[(size_t) r].store(st_ready, std::memory_order_release);
            }
        };
        for (uint32_t r : mine) {
            hint_table_row(t_, r);
        }
        if (pool != nullptr && mine.size() > 1) {
            pool->parallel_for((int64_t) mine.size(), copy, 1);
        } else {
            copy(0, (int64_t) mine.size());
        }
    }
    // rows another thread is loading: wait until they are there
    for (size_t i = 0; i < n; ++i) {
        while (wst_[rows[i]].load(std::memory_order_acquire) != st_ready) {
            std::this_thread::yield();
        }
    }
    std::lock_guard<std::mutex> lk(mu_);
    c_.lookups += n;
    c_.hits += hits;
    c_.waits += waits;
    c_.rows_read += mine.size();
    c_.bytes_read += mine.size() * rb;
}

void q4_ple_cache::pin(const uint32_t * rows, size_t n, uint32_t * slots, bool batch, q4::thread_pool * pool) {
    if (n == 0) {
        return;
    }
    for (size_t i = 0; i < n; ++i) {
        if ((uint64_t) rows[i] >= t_.n_rows) {
            fail("row " + std::to_string(rows[i]) + " is outside the table");
        }
    }
    if (whole_) {
        pin_whole(rows, n, slots, batch, pool);
        return;
    }
    if (!batch) {
        // row by row: each lookup completes (and its miss is read) before the next one
        for (size_t i = 0; i < n; ++i) {
            pin(rows + i, 1, slots + i, true, nullptr);
        }
        return;
    }
    std::vector<uint32_t> load;
    bool                  wait = false;
    {
        std::lock_guard<std::mutex> lk(mu_);
        c_.lookups += n;
        const uint32_t call = ++serial_;  // tags the slots this call reads
        for (size_t i = 0; i < n; ++i) {
            const uint32_t r = rows[i];
            if (cap_ == 0) {
                slots[i] = direct;
                c_.bypass += 1;
                continue;
            }
            uint32_t s = idx_.find(r);
            if (s != q4_row_index::none) {
                ++pins_[s];
                ref_[s]  = 1;
                slots[i] = s;
                if (st_[s] == st_ready) {
                    c_.hits += 1;
                } else {
                    c_.waits += 1;  // being read: by this call (a duplicate row) or by another thread
                    if (tag_[s] != call) {
                        wait = true;  // another thread is reading it
                    }
                }
                continue;
            }
            s = victim();
            if (s == direct) {
                slots[i] = direct;
                c_.bypass += 1;
                continue;
            }
            if (st_[s] != st_empty) {
                idx_.erase(idx_.row_of(s));
            }
            idx_.insert(r, s);
            st_[s]   = st_loading;
            tag_[s]  = call;
            pins_[s] = 1;
            ref_[s]  = 1;
            slots[i] = s;
            load.push_back(s);
        }
    }
    if (!load.empty()) {
        // in file order
        std::sort(load.begin(), load.end(), [&](uint32_t a, uint32_t b) { return idx_.row_of(a) < idx_.row_of(b); });
        load_rows(load, pool);
        std::lock_guard<std::mutex> lk(mu_);
        for (uint32_t s : load) {
            st_[s] = st_ready;
        }
        c_.rows_read += load.size();
        c_.bytes_read += load.size() * t_.row_bytes;
        cv_.notify_all();
    }
    if (wait) {
        // slots another thread is still reading
        std::unique_lock<std::mutex> lk(mu_);
        cv_.wait(lk, [&] {
            for (size_t i = 0; i < n; ++i) {
                if (slots[i] != direct && st_[slots[i]] != st_ready) {
                    return false;
                }
            }
            return true;
        });
    }
}

void q4_ple_cache::unpin(const uint32_t * slots, size_t n) {
    if (whole_ || n == 0) {
        return;
    }
    std::lock_guard<std::mutex> lk(mu_);
    for (size_t i = 0; i < n; ++i) {
        if (slots[i] != direct && pins_[slots[i]] > 0) {
            --pins_[slots[i]];
        }
    }
}

const uint8_t * q4_ple_cache::row_data(uint32_t row, uint32_t slot) const {
    if (slot == direct) {
        return t_.data + (uint64_t) row * t_.row_bytes;
    }
    return slab_.data() + (uint64_t) slot * t_.row_bytes;
}

void q4_ple_cache::gather(const uint32_t * rows, size_t n, float * dst, bool prefetch, q4::thread_pool * pool) {
    if (n == 0) {
        return;
    }
    std::vector<uint32_t> slots(n);
    pin(rows, n, slots.data(), prefetch, prefetch ? pool : nullptr);
    const auto decode = [&](int64_t b, int64_t e) {
        for (int64_t i = b; i < e; ++i) {
            float * out = dst + (size_t) i * (size_t) t_.head_dim;
            if (t_.fitq != nullptr && slots[(size_t) i] == direct) {
                q4_ple_decode_row(t_, rows[i], out);
            } else {
                q4_ple_decode(t_, row_data(rows[i], slots[(size_t) i]), out);
            }
        }
    };
    try {
        if (pool != nullptr && n > 64) {
            pool->parallel_for((int64_t) n, decode, 64);
        } else {
            decode(0, (int64_t) n);
        }
    } catch (...) {
        unpin(slots.data(), n);
        throw;
    }
    unpin(slots.data(), n);
}

void q4_ple_cache::prefetch(const uint32_t * rows, size_t n, q4::thread_pool * pool) {
    if (n == 0 || cap_ == 0) {
        return;
    }
    std::vector<uint32_t> slots(n);
    pin(rows, n, slots.data(), true, pool);
    unpin(slots.data(), n);
}

q4_ple_cache::counters q4_ple_cache::stats() const {
    std::lock_guard<std::mutex> lk(mu_);
    return c_;
}

bool q4_ple_cache::resident(uint32_t row) const {
    if (whole_) {
        return (uint64_t) row < t_.n_rows && wst_[row].load(std::memory_order_acquire) == st_ready;
    }
    std::lock_guard<std::mutex> lk(mu_);
    if (cap_ == 0) {
        return false;
    }
    const uint32_t s = idx_.find(row);
    return s != q4_row_index::none && st_[s] == st_ready;
}

uint64_t q4_ple_cache::n_pinned() const {
    if (whole_) {
        return 0;
    }
    std::lock_guard<std::mutex> lk(mu_);
    uint64_t                    n = 0;
    for (uint32_t p : pins_) {
        n += p != 0;
    }
    return n;
}

std::string q4_ple_cache::check() const {
    if (whole_) {
        for (uint64_t r = 0; r < cap_; ++r) {
            const uint8_t st = wst_[(size_t) r].load(std::memory_order_acquire);
            if (st == st_ready && !slot_equals_row(t_, r, slab_.data() + r * t_.row_bytes)) {
                return "row " + std::to_string(r) + " differs from the table";
            }
        }
        return {};
    }
    std::lock_guard<std::mutex> lk(mu_);
    if (cap_ == 0) {
        return {};
    }
    std::string e = idx_.check();
    if (!e.empty()) {
        return e;
    }
    uint32_t used = 0;
    for (uint32_t s = 0; s < (uint32_t) cap_; ++s) {
        const uint32_t row = idx_.row_of(s);
        if (st_[s] == st_empty) {
            if (row != q4_row_index::none || pins_[s] != 0) {
                return "empty slot " + std::to_string(s) + " holds a row or a pin";
            }
            continue;
        }
        ++used;
        if (s >= n_used_) {
            return "slot " + std::to_string(s) + " is in use past the slots handed out";
        }
        if (row == q4_row_index::none || idx_.find(row) != s) {
            return "slot " + std::to_string(s) + " is not indexed";
        }
        if (st_[s] == st_ready && !slot_equals_row(t_, row, slab_.data() + (uint64_t) s * t_.row_bytes)) {
            return "slot " + std::to_string(s) + " (row " + std::to_string(row) + ") differs from the table";
        }
    }
    if (used != idx_.size()) {
        return "slots in use " + std::to_string(used) + ", index entries " + std::to_string(idx_.size());
    }
    return {};
}
