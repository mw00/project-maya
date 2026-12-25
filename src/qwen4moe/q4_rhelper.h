// Project Maya - qwen4moe
// SPDX-License-Identifier: LicenseRef-Maya-Attribution-1.0
// Original synchronous cold-helper transport. See docs/qwen4moe/RHELPER.md.
// This is a new wire schema: both processes must use version 5. It does not
// implement graph passes, promotion, profiling, or device-mapped publication.
#pragma once
#include "q4_rhelper_identity.h"

#include <array>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <new>
#include <stdexcept>
#include <string>
#include <thread>
#if defined(__linux__)
#include <fcntl.h>
#include <sys/file.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace q4 {

inline constexpr uint32_t kQ4RhMagic = 0x51345248;
inline constexpr uint32_t kQ4RhVersion = 5;
inline constexpr uint32_t kQ4RhSlots = 2;
inline constexpr uint32_t kQ4RhJobSlots = 64;
inline constexpr uint32_t kQ4RhFlagPrefill = 1;
inline constexpr uint32_t kQ4RhFlagZeroOut = 2;
// Kept only for the existing caller's explicit rejection diagnostic.
inline constexpr uint32_t kQ4RhFlagPromote = 4;
inline constexpr uint32_t Q4_RH_MODE_COLD = 0;

struct Q4RhConfig {
    uint32_t n_layer = 0, n_exp = 0, L = 0, k = 0, max_T = 0, has_mtp = 0, mode = 0;
    uint32_t total_layers() const { return n_layer + has_mtp; }
};

struct Q4RhJob {
    int32_t layer_idx = 0;
    int32_t T = 0;
    uint32_t flags = 0;
    uint32_t data_slot = 0;
};

// A release/acquire channel per direction. No shared pointer or native size_t
// appears on the wire. Immutable geometry is published by initialized, masks by
// bits_ready/helper_ready, inputs by job_seq, and outputs by done_seq.
struct alignas(64) Q4RhHdr {
    uint32_t magic = kQ4RhMagic;
    uint32_t version = kQ4RhVersion;
    uint64_t region_bytes = 0;
    uint32_t header_bytes = sizeof(Q4RhHdr);
    Q4RhConfig geometry;
    Q4RhIdentity lead_identity, helper_identity;
    std::atomic<uint32_t> identity_ready{0}, identity_accepted{0};
    std::atomic<uint32_t> initialized{0};
    std::atomic<uint32_t> helper_claim{0};
    std::atomic<uint32_t> bits_ready{0}, helper_ready{0}, lead_ready{0};
    std::atomic<uint32_t> quit{0}, dead{0};
    alignas(64) std::atomic<uint64_t> job_seq{0};
    alignas(64) std::atomic<uint64_t> done_seq{0};
    alignas(64) std::atomic<uint64_t> helper_pick_seen{0}, helper_pick_hits{0};
    uint64_t helper_vram_total = 0, helper_vram_free = 0, helper_vram_bytes = 0;
    uint64_t helper_exps_held = 0;
    uint32_t helper_integrated = 0;
    char helper_pci[32] = {};
    char helper_desc[192] = {};
};
static_assert(sizeof(Q4RhJob) == 16);
static_assert(std::atomic<uint64_t>::is_always_lock_free && std::atomic<uint32_t>::is_always_lock_free,
              "helper IPC needs process-shared lock-free atomics");

// Layout is a checked arena, not an externally supplied offset table. Every
// section begins on a cache line. A helper recomputes it before mapping data.
struct Q4RhLayout {
    size_t bytes = sizeof(Q4RhHdr);
    size_t jobs = 0, lead = 0, helper = 0, order = 0;
    std::array<size_t, kQ4RhSlots> lat{}, ids{}, wts{}, out{};

    static size_t product(size_t a, size_t b) {
        if (b && a > std::numeric_limits<size_t>::max() / b)
            throw std::overflow_error("helper layout multiplication overflow");
        return a * b;
    }

    size_t reserve(size_t count, size_t width) {
        const size_t length = product(count, width);
        const size_t limit = std::numeric_limits<size_t>::max();
        if (bytes > limit - 63) throw std::overflow_error("helper layout alignment overflow");
        const size_t start = (bytes + 63) & ~size_t(63);
        if (length > limit - start) throw std::overflow_error("helper layout extent overflow");
        bytes = start + length;
        return start;
    }

    explicit Q4RhLayout(const Q4RhConfig & c) {
        // The kernels use signed 32-bit sizes and flattened pair indices.
        if (!c.n_layer || c.n_layer > 4096 || !c.n_exp || c.n_exp > 65536 ||
            !c.L || c.L > 65536 || !c.k || c.k > c.n_exp ||
            !c.max_T || c.max_T > 65536 || c.has_mtp > 1 || c.mode != Q4_RH_MODE_COLD)
            throw std::invalid_argument("helper requires bounded nonzero cold geometry (MTP is 0 or 1)");
        const size_t pairs = product(c.max_T, c.k);
        const size_t rows = product(c.max_T, c.L);
        if (pairs > size_t(INT32_MAX) || rows > size_t(INT32_MAX))
            throw std::invalid_argument("helper flattened tensor exceeds signed kernel indexing");
        const size_t experts = product(c.total_layers(), c.n_exp);
        jobs = reserve(kQ4RhJobSlots, sizeof(Q4RhJob));
        lead = reserve(experts, sizeof(uint8_t));
        helper = reserve(experts, sizeof(uint8_t));
        // Required by the lead integration, but never used for cold placement.
        order = reserve(experts, sizeof(uint16_t));
        for (size_t s = 0; s != kQ4RhSlots; ++s) {
            lat[s] = reserve(rows, sizeof(float));
            ids[s] = reserve(pairs, sizeof(int32_t));
            wts[s] = reserve(pairs, sizeof(float));
            out[s] = reserve(rows, sizeof(float));
        }
        reserve(0, 1);  // include the final alignment in the canonical extent
        if (bytes > size_t(INT64_MAX)) throw std::overflow_error("helper region exceeds file offsets");
    }
};

inline bool q4_rh_validate_job(const Q4RhConfig & c, const Q4RhJob & j,
                               uint64_t expected, uint64_t published, std::string & error) {
    error.clear();
    if (!expected || expected == UINT64_MAX || published != expected)
        error = "helper job sequence is not the next exact generation";
    else if (j.layer_idx < 0 || uint32_t(j.layer_idx) >= c.total_layers())
        error = "helper job layer is outside the planned model";
    else if (j.T < 1 || uint32_t(j.T) > c.max_T)
        error = "helper job token extent is outside the slot";
    else if (j.data_slot != ((expected - 1) % kQ4RhSlots))
        error = "helper job uses the wrong alternating data slot";
    else if (j.flags & ~kQ4RhFlagPrefill)
        error = "helper cold request contains unsupported flags";
    else if (c.mode != Q4_RH_MODE_COLD)
        error = "helper job is not cold mode";
    return error.empty();
}

inline bool q4_rh_validate_router_ids(const int32_t * ids, int32_t tokens, uint32_t k,
                                      uint32_t experts, std::string & error) {
    error.clear();
    const uint64_t count = tokens > 0 ? uint64_t(tokens) * k : 0;
    if (!ids || !count || count > INT32_MAX || !experts) {
        error = "helper router tensor has invalid dimensions";
        return false;
    }
    for (uint64_t p = 0; p != count; ++p) {
        if (ids[p] < 0 || uint32_t(ids[p]) >= experts) {
            error = "helper router tensor contains an invalid expert id";
            return false;
        }
    }
    return true;
}

// Legacy enumerator spellings are the only compatibility surface needed by the
// forward caller; they do not imply a shared protocol with any other engine.
enum Q4RhLeadAckStatus { NC_RH_ACK_WAIT, NC_RH_ACK_OK, NC_RH_ACK_ERROR };
inline Q4RhLeadAckStatus q4_rh_check_lead_ack(uint64_t done, uint64_t wanted, uint32_t dead) {
    if (dead || !wanted || wanted == UINT64_MAX || done > wanted) return NC_RH_ACK_ERROR;
    return done == wanted ? NC_RH_ACK_OK : NC_RH_ACK_WAIT;
}
inline void q4_rh_cpu_relax() { std::this_thread::yield(); }

// Owning region: never copy or move it while the engine holds its raw views.
// The lead retains an advisory exclusive file lock for its whole lifetime.
// This distinguishes a live lead from an abandoned name after SIGKILL.
struct Q4RhRegion {
    std::string name;
    int shm_fd = -1;
    Q4RhConfig cfg;
    Q4RhHdr * hdr = nullptr;
    Q4RhJob * jobs = nullptr;
    uint8_t * lead_vram_mask = nullptr;
    uint8_t * helper_mask = nullptr;
    uint16_t * expert_order = nullptr;
    std::array<float *, kQ4RhSlots> slot_lat{}, slot_wts{}, slot_out{};
    std::array<int32_t *, kQ4RhSlots> slot_ids{};

    Q4RhRegion() = default;
    Q4RhRegion(const Q4RhRegion &) = delete;
    Q4RhRegion & operator=(const Q4RhRegion &) = delete;
    ~Q4RhRegion() { close(); }

    // A replacement lead unlinks the old generation after the original lead
    // dies. Its attached helper must release its device allocations as well.
    bool generation_replaced() const noexcept {
#if defined(__linux__)
        struct stat opened{};
        return shm_fd >= 0 && ::fstat(shm_fd, &opened) == 0 && opened.st_nlink == 0;
#else
        return false;
#endif
    }

    void close() noexcept {
#if defined(__linux__)
        if (hdr) {
            if (owner_) hdr->quit.store(1, std::memory_order_release);
            else if (claimed_) hdr->dead.store(1, std::memory_order_release);
        }
        if (owner_ && shm_fd >= 0) unlink_if_same(shm_fd);
        if (mapping_) ::munmap(mapping_, mapped_bytes_);
        if (shm_fd >= 0) ::close(shm_fd);
#endif
        mapping_ = nullptr;
        mapped_bytes_ = 0;
        shm_fd = -1;
        owner_ = claimed_ = false;
        hdr = nullptr;
        jobs = nullptr;
        lead_vram_mask = helper_mask = nullptr;
        expert_order = nullptr;
        slot_lat.fill(nullptr); slot_ids.fill(nullptr);
        slot_wts.fill(nullptr); slot_out.fill(nullptr);
        cfg = {};
        name.clear();
    }

    bool open_lead(const std::string & requested, uint32_t layers, uint32_t experts,
                   uint32_t width, uint32_t top_k, uint32_t tokens, uint32_t mtp,
                   uint32_t mode, std::string & error, const Q4RhIdentity * identity = nullptr) {
        close();
        try {
            set_name(requested);
            const Q4RhConfig geometry{layers, experts, width, top_k, tokens, mtp, mode};
            const Q4RhLayout layout(geometry);
            if (identity && (!identity->valid() || identity->layers != layers || identity->experts != experts ||
                             identity->width != width || identity->top_k != top_k || identity->mtp != mtp))
                throw std::invalid_argument("helper identity does not match the published geometry");
#if defined(__linux__)
            platform_check();
            create_object();
            if (::ftruncate(shm_fd, static_cast<off_t>(layout.bytes))) system_error("size shared memory");
            // Reserve backing pages before touching them: an overfull tmpfs must
            // produce an error, not a SIGBUS halfway through initialization.
            const int allocation = ::posix_fallocate(shm_fd, 0, static_cast<off_t>(layout.bytes));
            if (allocation) throw std::runtime_error(std::string("reserve helper memory: ") + std::strerror(allocation));
            map_object(layout.bytes);
            std::memset(mapping_, 0, mapped_bytes_);
            auto * header = ::new (mapping_) Q4RhHdr;
            header->geometry = geometry;
            if (identity) header->lead_identity = *identity;
            header->region_bytes = layout.bytes;
            bind(geometry, layout);
            for (size_t j = 0; j != kQ4RhJobSlots; ++j) ::new (jobs + j) Q4RhJob;
            hdr->initialized.store(1, std::memory_order_release);
            error.clear();
            return true;
#else
            (void) layout;
            throw std::runtime_error("helper transport requires Linux");
#endif
        } catch (const std::exception & e) {
            error = e.what();
            close();
            return false;
        }
    }

    bool open_helper(const std::string & requested, uint32_t layers, uint32_t experts,
                     uint32_t width, uint32_t top_k, int timeout_s, std::string & error,
                     const Q4RhIdentity * identity = nullptr) {
        close();
        try {
            set_name(requested);
#if defined(__linux__)
            platform_check();
            // Validate local expectations even when the named object is absent.
            (void) Q4RhLayout(Q4RhConfig{layers, experts, width, top_k, 1, 0, Q4_RH_MODE_COLD});
            if (timeout_s < 0 || timeout_s > 3600) throw std::invalid_argument("invalid helper attach timeout");
            const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(timeout_s);
            for (;;) {
                shm_fd = ::shm_open(object_name_.c_str(), O_RDWR | O_CLOEXEC | O_NOFOLLOW, 0600);
                if (shm_fd < 0 && errno != ENOENT) system_error("open helper region");
                if (shm_fd >= 0) {
                    struct stat st{};
                    if (::fstat(shm_fd, &st)) system_error("inspect helper region");
                    if (st.st_uid != ::geteuid()) throw std::runtime_error("helper region belongs to another user");
                    // The family/version prefix is fixed across schemas. Read
                    // it without assuming the rest of an older header's shape.
                    uint32_t prefix[2]{};
                    if (st.st_size >= static_cast<off_t>(sizeof(prefix))) {
                        if (::pread(shm_fd, prefix, sizeof(prefix), 0) != sizeof(prefix))
                            throw std::runtime_error("helper cannot read the wire prefix");
                        if ((prefix[0] && prefix[0] != kQ4RhMagic) || (prefix[1] && prefix[1] != kQ4RhVersion))
                            throw std::runtime_error("helper wire schema mismatch; rebuild both peers (version 5)");
                    }
                    // A header may still be under construction. Do not map a
                    // short object, and never trust its advertised byte extent.
                    if (st.st_size >= static_cast<off_t>(sizeof(Q4RhHdr))) {
                        map_object(sizeof(Q4RhHdr));
                        const auto * probe = static_cast<const Q4RhHdr *>(mapping_);
                        if (probe->initialized.load(std::memory_order_acquire)) {
                            if (probe->magic != kQ4RhMagic || probe->version != kQ4RhVersion ||
                                probe->header_bytes != sizeof(Q4RhHdr))
                                throw std::runtime_error("helper wire schema mismatch; rebuild both peers (version 5)");
                            const Q4RhConfig geometry = probe->geometry;
                            const Q4RhLayout layout(geometry);
                            if (geometry.n_layer != layers || geometry.n_exp != experts ||
                                geometry.L != width || geometry.k != top_k)
                                throw std::runtime_error("helper model geometry does not match the lead");
                            if (probe->region_bytes != layout.bytes || st.st_size != static_cast<off_t>(layout.bytes))
                                throw std::runtime_error("helper region size does not match its checked layout");
                            ::munmap(mapping_, mapped_bytes_);
                            mapping_ = nullptr;
                            map_object(layout.bytes);
                            bind(geometry, layout);
                            // There must still be a live lock-holding lead.
                            if (::flock(shm_fd, LOCK_EX | LOCK_NB) == 0) {
                                ::flock(shm_fd, LOCK_UN);
                                throw std::runtime_error("helper cannot attach to an abandoned region");
                            }
                            if (errno != EWOULDBLOCK) system_error("check helper lead lock");
                            uint32_t unclaimed = 0;
                            if (!hdr->helper_claim.compare_exchange_strong(unclaimed, 1, std::memory_order_acq_rel))
                                throw std::runtime_error("helper region already claimed; use a fresh lead generation");
                            claimed_ = true;
                            if (hdr->quit.load(std::memory_order_acquire) || hdr->dead.load(std::memory_order_acquire) ||
                                hdr->job_seq.load(std::memory_order_acquire) || hdr->done_seq.load(std::memory_order_acquire))
                                throw std::runtime_error("helper cannot attach to a cancelled or used generation");
                            if (identity) {
                                if (!(*identity == hdr->lead_identity) || geometry.has_mtp != identity->mtp)
                                    throw std::runtime_error("helper identity mismatch or absent/unsupported lead proof");
                                hdr->helper_identity = *identity;
                                hdr->identity_ready.store(1, std::memory_order_release);
                            }
                            error.clear();
                            return true;
                        }
                        ::munmap(mapping_, mapped_bytes_);
                        mapping_ = nullptr;
                        mapped_bytes_ = 0;
                    }
                    ::close(shm_fd);
                    shm_fd = -1;
                }
                if (std::chrono::steady_clock::now() >= deadline)
                    throw std::runtime_error("helper attachment timed out waiting for an initialized region");
                std::this_thread::sleep_for(std::chrono::milliseconds(10));
            }
#else
            (void) layers; (void) experts; (void) width; (void) top_k; (void) timeout_s;
            throw std::runtime_error("helper transport requires Linux");
#endif
        } catch (const std::exception & e) {
            error = e.what();
            close();
            return false;
        }
    }

private:
    void * mapping_ = nullptr;
    size_t mapped_bytes_ = 0;
    bool owner_ = false, claimed_ = false;
    std::string object_name_;

    void set_name(const std::string & requested) {
        name = requested;
        if (!name.empty() && name.front() == '/') name.erase(0, 1);
        if (name.empty() || name.size() > 180 || name == "." || name == "..")
            throw std::invalid_argument("invalid helper shared-memory name");
        for (unsigned char ch : name) {
            const bool letter = (ch >= 'a' && ch <= 'z') || (ch >= 'A' && ch <= 'Z');
            if (!letter && !(ch >= '0' && ch <= '9') && ch != '-' && ch != '_' && ch != '.')
                throw std::invalid_argument("helper name must be a single ASCII filename");
        }
        object_name_ = '/' + name;
    }

#if defined(__linux__)
    static void platform_check() {
        const uint32_t word = 1;
        const bool little = *reinterpret_cast<const unsigned char *>(&word) == 1;
        if (sizeof(void *) != 8 || !little)
            throw std::runtime_error("helper IPC requires a 64-bit little-endian Linux build");
    }
    [[noreturn]] static void system_error(const char * action) {
        const int reason = errno;
        throw std::runtime_error(std::string(action) + ": " + std::strerror(reason));
    }
    void unlink_if_same(int fd) noexcept {
        // Never let an old owner's destructor unlink a replacement generation.
        const int current = ::shm_open(object_name_.c_str(), O_RDONLY | O_CLOEXEC | O_NOFOLLOW, 0600);
        if (current < 0) return;
        struct stat a{}, b{};
        if (!::fstat(fd, &a) && !::fstat(current, &b) && a.st_dev == b.st_dev && a.st_ino == b.st_ino)
            ::shm_unlink(object_name_.c_str());
        ::close(current);
    }
    void create_object() {
        for (int attempt = 0; attempt != 2; ++attempt) {
            shm_fd = ::shm_open(object_name_.c_str(), O_RDWR | O_CREAT | O_EXCL | O_CLOEXEC, 0600);
            if (shm_fd >= 0) {
                owner_ = true;
                if (::flock(shm_fd, LOCK_EX | LOCK_NB)) system_error("lock new helper region");
                // A competing creator may have inspected the name between
                // shm_open and flock. Never publish an already unlinked inode.
                struct stat created{};
                if (::fstat(shm_fd, &created)) system_error("inspect new helper region");
                if (!created.st_nlink)
                    throw std::runtime_error("helper name changed during creation; retry with a fresh name");
                return;
            }
            if (errno != EEXIST) system_error("create helper region");
            const int abandoned = ::shm_open(object_name_.c_str(), O_RDWR | O_CLOEXEC | O_NOFOLLOW, 0600);
            if (abandoned < 0) system_error("inspect previous helper region");
            struct stat st{};
            const bool ours = !::fstat(abandoned, &st) && st.st_uid == ::geteuid();
            if (!ours || ::flock(abandoned, LOCK_EX | LOCK_NB)) {
                ::close(abandoned);
                throw std::runtime_error("helper name is owned by a live lead or another user");
            }
            unlink_if_same(abandoned);
            ::close(abandoned);
        }
        throw std::runtime_error("helper name changed during stale-region reclamation");
    }
    void map_object(size_t length) {
        void * result = ::mmap(nullptr, length, PROT_READ | PROT_WRITE, MAP_SHARED, shm_fd, 0);
        if (result == MAP_FAILED) system_error("map helper region");
        mapping_ = result;
        mapped_bytes_ = length;
    }
    template<class T> T * at(size_t offset) { return reinterpret_cast<T *>(static_cast<char *>(mapping_) + offset); }
    void bind(const Q4RhConfig & geometry, const Q4RhLayout & layout) {
        cfg = geometry;
        hdr = at<Q4RhHdr>(0);
        jobs = at<Q4RhJob>(layout.jobs);
        lead_vram_mask = at<uint8_t>(layout.lead);
        helper_mask = at<uint8_t>(layout.helper);
        expert_order = at<uint16_t>(layout.order);
        for (size_t s = 0; s != kQ4RhSlots; ++s) {
            slot_lat[s] = at<float>(layout.lat[s]);
            slot_ids[s] = at<int32_t>(layout.ids[s]);
            slot_wts[s] = at<float>(layout.wts[s]);
            slot_out[s] = at<float>(layout.out[s]);
        }
    }
#endif
};

// Second direction of negotiation. Acceptance precedes helper GPU construction,
// weight upload, and helper_ready. Raw open_* remains for transport-only tests;
// production startup always supplies a measured manifest and waits for acceptance.
inline bool q4_rh_accept_identity(Q4RhRegion & r, std::string & error) {
    if (!r.hdr || !r.hdr->identity_ready.load(std::memory_order_acquire)) return false;
    if (!(r.hdr->lead_identity == r.hdr->helper_identity)) {
        error = "helper identity: peer proof differs from the lead manifest";
        r.hdr->dead.store(1, std::memory_order_release);
        return false;
    }
    r.hdr->identity_accepted.store(1, std::memory_order_release);
    error.clear();
    return true;
}
} // namespace q4
