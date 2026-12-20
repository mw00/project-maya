// Project Maya - nemochonk
// Cross-vendor multi-GPU remote helper IPC over POSIX shared memory (/dev/shm).
// Allows any two maya-nemochonk builds (e.g. CUDA lead + AMD HIP helper, AMD HIP lead + NVIDIA CUDA helper,
// CUDA/HIP + Intel SYCL helper, or two processes of the same backend) to share MoE experts across GPUs of
// different vendors on a single Linux host with zero cross-vendor driver coupling.
#pragma once

#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string>
#include <thread>

#if !defined(_WIN32)
#include <cerrno>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace nc {

static constexpr uint32_t kNcRhMagic    = 0x4E435248u;  // "NCRH"
static constexpr uint32_t kNcRhVersion  = 2u;
static constexpr uint32_t kNcRhSlots    = 2u;
static constexpr uint32_t kNcRhJobSlots = 64u;

enum NcRhMode : uint32_t {
    NC_RH_MODE_COLD = 0u,  // Helper loads experts that did not fit in Lead VRAM (complementary VRAM extension)
    NC_RH_MODE_HOT  = 1u,  // Helper loads hottest experts from top of profile (fast discrete helper + UMA lead)
};

struct NcRhJob {
    int32_t  layer_idx;  // 0..n_layer-1 for trunk, n_layer for MTP
    int32_t  T;          // active token count (1..max_T)
    uint32_t flags;      // bit 0: prefill (T > 8)
    uint32_t data_slot;  // 0..kNcRhSlots-1 index into slot_lat/ids/wts/out
};

struct alignas(64) NcRhHdr {
    uint32_t magic;
    uint32_t version;
    uint32_t n_layer;     // trunk layers (total masks cover n_layer + has_mtp)
    uint32_t n_exp;       // routed experts per MoE layer
    uint32_t L;           // latent dimension
    uint32_t k;           // top-k experts per token
    uint32_t max_T;       // max batch size supported per job
    uint32_t has_mtp;     // 1 if MTP layer is included at index n_layer
    uint32_t mode;        // NcRhMode
    uint32_t pad0;

    std::atomic<uint32_t> bits_ready;    // Lead published lead_vram_mask
    std::atomic<uint32_t> helper_ready;  // Helper loaded VRAM experts & published helper_mask
    std::atomic<uint32_t> lead_ready;    // Lead finished setup & entered serving
    std::atomic<uint32_t> quit;          // Lead shutting down cleanly
    std::atomic<uint32_t> dead;          // Helper failed / exited unexpectedly
    uint32_t pad1;

    alignas(64) std::atomic<uint64_t> job_seq;    // Incremented by Lead after writing job + input buffers
    alignas(64) std::atomic<uint64_t> done_seq;   // Written by Helper after writing output buffer
    alignas(64) std::atomic<uint64_t> graph_job_base; // Base job_seq for full-graph multi-layer dispatch
    alignas(64) std::atomic<uint64_t> pass_seq;   // Incremented by Lead once per full-pass graph launch
    uint32_t                          pass_T;
    uint32_t                          pass_n_layers;
    int32_t                           pass_layers[kNcRhJobSlots];
    alignas(64) std::atomic<uint32_t> pack_seq32; // Written by Lead GPU pack kernel (mapped zero-copy D2H)
    std::atomic<uint32_t>             gpu_timeout; // Set by Lead GPU wait kernel if Helper timed out / died

    uint64_t helper_vram_bytes;
    uint64_t helper_vram_total;
    uint64_t helper_vram_free;
    uint64_t helper_ws_bytes;
    uint64_t helper_trunk_vram_bytes;
    uint64_t helper_mtp_vram_bytes;
    uint64_t helper_trunk_slots;
    uint64_t helper_exps_held;
    uint64_t helper_pcie_exps;
    uint32_t helper_integrated;
    uint32_t pad2;
    char     helper_pci[32];
    char     helper_desc[128];
};

static inline void nc_rh_cpu_relax() {
#if defined(_MSC_VER)
    std::this_thread::yield();
#elif defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__)) && !defined(__CUDA_ARCH__) && !defined(__HIP_DEVICE_COMPILE__)
    __asm__ __volatile__("pause" ::: "memory");
#elif defined(__aarch64__) && (defined(__GNUC__) || defined(__clang__)) && !defined(__CUDA_ARCH__) && !defined(__HIP_DEVICE_COMPILE__)
    __asm__ __volatile__("yield" ::: "memory");
#else
    std::this_thread::yield();
#endif
}

struct NcRhRegion {
    std::string name;
    bool        is_creator = false;
    bool        pinned_gpu = false;
    uint8_t *   base       = nullptr;
    size_t      bytes      = 0;

    NcRhHdr * hdr            = nullptr;
    NcRhJob * jobs           = nullptr;
    uint8_t * lead_vram_mask = nullptr;  // [(n_layer + 1) * n_exp]
    uint8_t * helper_mask    = nullptr;  // [(n_layer + 1) * n_exp]
    uint16_t * expert_order  = nullptr;  // [(n_layer + 1) * n_exp] hot-to-cold expert order from Lead

    float *   slot_lat[kNcRhSlots] = {};
    int32_t * slot_ids[kNcRhSlots] = {};
    float *   slot_wts[kNcRhSlots] = {};
    float *   slot_out[kNcRhSlots] = {};

    // Optional GPU-mapped device pointers (via cudaHostRegisterMapped + cudaHostGetDevicePointer)
    uint8_t *           dev_base        = nullptr;
    volatile uint32_t * dev_pack_seq32  = nullptr;
    volatile uint32_t * dev_quit        = nullptr;
    volatile uint32_t * dev_dead        = nullptr;
    volatile uint32_t * dev_gpu_timeout = nullptr;
    volatile uint64_t * dev_job_seq        = nullptr;
    volatile uint64_t * dev_done_seq       = nullptr;
    volatile uint64_t * dev_graph_job_base = nullptr;
    float *             dev_slot_lat[kNcRhSlots] = {};
    int32_t *           dev_slot_ids[kNcRhSlots] = {};
    float *             dev_slot_wts[kNcRhSlots] = {};
    float *             dev_slot_out[kNcRhSlots] = {};

    size_t off_lat[kNcRhSlots] = {};
    size_t off_ids[kNcRhSlots] = {};
    size_t off_wts[kNcRhSlots] = {};
    size_t off_out[kNcRhSlots] = {};

    static size_t align_page(size_t n) { return (n + 4095u) & ~size_t(4095u); }

    static size_t compute_layout(uint32_t n_layer, uint32_t n_exp, uint32_t L, uint32_t k, uint32_t max_T,
                                 size_t & o_jobs, size_t & o_lmask, size_t & o_hmask, size_t & o_ord,
                                 size_t o_lat[kNcRhSlots], size_t o_ids[kNcRhSlots],
                                 size_t o_wts[kNcRhSlots], size_t o_out[kNcRhSlots]) {
        size_t off = align_page(sizeof(NcRhHdr));
        o_jobs     = off;
        off       += align_page(sizeof(NcRhJob) * kNcRhJobSlots);
        const size_t mask_b = (size_t) (n_layer + 1u) * (size_t) n_exp;
        o_lmask    = off;
        off       += align_page(mask_b);
        o_hmask    = off;
        off       += align_page(mask_b);
        o_ord      = off;
        off       += align_page(mask_b * sizeof(uint16_t));
        const size_t lat_b = (size_t) max_T * (size_t) L * sizeof(float);
        const size_t kw_b  = (size_t) max_T * (size_t) k * sizeof(float);
        for (uint32_t s = 0; s < kNcRhSlots; ++s) {
            o_lat[s] = off; off += align_page(lat_b);
            o_ids[s] = off; off += align_page(kw_b);
            o_wts[s] = off; off += align_page(kw_b);
            o_out[s] = off; off += align_page(lat_b);
        }
        return off;
    }

    static std::string normalize_shm_name(const std::string & raw) {
        if (raw.empty()) { return {}; }
        return (raw[0] == '/') ? raw : ("/" + raw);
    }

    void bind_ptrs(uint32_t n_layer, uint32_t n_exp, uint32_t L, uint32_t k, uint32_t max_T) {
        size_t o_jobs = 0, o_lmask = 0, o_hmask = 0, o_ord = 0;
        bytes = compute_layout(n_layer, n_exp, L, k, max_T, o_jobs, o_lmask, o_hmask, o_ord,
                               off_lat, off_ids, off_wts, off_out);
        hdr            = reinterpret_cast<NcRhHdr *>(base);
        jobs           = reinterpret_cast<NcRhJob *>(base + o_jobs);
        lead_vram_mask = base + o_lmask;
        helper_mask    = base + o_hmask;
        expert_order   = reinterpret_cast<uint16_t *>(base + o_ord);
        for (uint32_t s = 0; s < kNcRhSlots; ++s) {
            slot_lat[s] = reinterpret_cast<float *>(base + off_lat[s]);
            slot_ids[s] = reinterpret_cast<int32_t *>(base + off_ids[s]);
            slot_wts[s] = reinterpret_cast<float *>(base + off_wts[s]);
            slot_out[s] = reinterpret_cast<float *>(base + off_out[s]);
        }
    }

    void bind_dev_ptrs(uint8_t * dbase) {
        dev_base = dbase;
        if (!dbase) {
            dev_pack_seq32  = nullptr;
            dev_quit        = nullptr;
            dev_dead        = nullptr;
            dev_gpu_timeout = nullptr;
            dev_job_seq        = nullptr;
            dev_done_seq       = nullptr;
            dev_graph_job_base = nullptr;
            for (uint32_t s = 0; s < kNcRhSlots; ++s) {
                dev_slot_lat[s] = nullptr;
                dev_slot_ids[s] = nullptr;
                dev_slot_wts[s] = nullptr;
                dev_slot_out[s] = nullptr;
            }
            return;
        }
        dev_pack_seq32  = reinterpret_cast<volatile uint32_t *>(dbase + offsetof(NcRhHdr, pack_seq32));
        dev_quit        = reinterpret_cast<volatile uint32_t *>(dbase + offsetof(NcRhHdr, quit));
        dev_dead        = reinterpret_cast<volatile uint32_t *>(dbase + offsetof(NcRhHdr, dead));
        dev_gpu_timeout = reinterpret_cast<volatile uint32_t *>(dbase + offsetof(NcRhHdr, gpu_timeout));
        dev_job_seq        = reinterpret_cast<volatile uint64_t *>(dbase + offsetof(NcRhHdr, job_seq));
        dev_done_seq       = reinterpret_cast<volatile uint64_t *>(dbase + offsetof(NcRhHdr, done_seq));
        dev_graph_job_base = reinterpret_cast<volatile uint64_t *>(dbase + offsetof(NcRhHdr, graph_job_base));
        for (uint32_t s = 0; s < kNcRhSlots; ++s) {
            dev_slot_lat[s] = reinterpret_cast<float *>(dbase + off_lat[s]);
            dev_slot_ids[s] = reinterpret_cast<int32_t *>(dbase + off_ids[s]);
            dev_slot_wts[s] = reinterpret_cast<float *>(dbase + off_wts[s]);
            dev_slot_out[s] = reinterpret_cast<float *>(dbase + off_out[s]);
        }
    }

    bool open_lead(const std::string & shm_name, uint32_t n_layer, uint32_t n_exp, uint32_t L, uint32_t k,
                   uint32_t max_T, bool has_mtp, uint32_t mode, std::string & err) {
#if defined(_WIN32)
        (void) shm_name; (void) n_layer; (void) n_exp; (void) L; (void) k; (void) max_T; (void) has_mtp; (void) mode;
        err = "cross-vendor remote helper (--rhelper) is currently Linux-only";
        return false;
#else
        name = normalize_shm_name(shm_name);
        if (name.empty()) { err = "rhelper: empty shared memory name"; return false; }
        size_t o_jobs = 0, o_lmask = 0, o_hmask = 0, o_ord = 0;
        bytes = compute_layout(n_layer, n_exp, L, k, max_T, o_jobs, o_lmask, o_hmask, o_ord,
                               off_lat, off_ids, off_wts, off_out);
        ::shm_unlink(name.c_str());
        const int fd = ::shm_open(name.c_str(), O_CREAT | O_EXCL | O_RDWR, 0600);
        if (fd < 0) {
            err = "rhelper: shm_open(" + name + ") failed: errno " + std::to_string(errno);
            return false;
        }
        if (::ftruncate(fd, (off_t) bytes) != 0) {
            const int e = errno;
            ::close(fd);
            ::shm_unlink(name.c_str());
            err = "rhelper: ftruncate(" + std::to_string(bytes >> 20) + " MiB) failed: errno " + std::to_string(e);
            return false;
        }
        void * p = ::mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE, fd, 0);
        ::close(fd);
        if (p == MAP_FAILED) {
            const int e = errno;
            ::shm_unlink(name.c_str());
            err = "rhelper: mmap failed: errno " + std::to_string(e);
            return false;
        }
        base       = reinterpret_cast<uint8_t *>(p);
        is_creator = true;
        std::memset(base, 0, off_lat[0]);
        bind_ptrs(n_layer, n_exp, L, k, max_T);
        hdr->version = kNcRhVersion;
        hdr->n_layer = n_layer;
        hdr->n_exp   = n_exp;
        hdr->L       = L;
        hdr->k       = k;
        hdr->max_T   = max_T;
        hdr->has_mtp = has_mtp ? 1u : 0u;
        hdr->mode    = mode;
        hdr->bits_ready.store(0u, std::memory_order_relaxed);
        hdr->helper_ready.store(0u, std::memory_order_relaxed);
        hdr->lead_ready.store(0u, std::memory_order_relaxed);
        hdr->quit.store(0u, std::memory_order_relaxed);
        hdr->dead.store(0u, std::memory_order_relaxed);
        hdr->job_seq.store(0ull, std::memory_order_relaxed);
        hdr->done_seq.store(0ull, std::memory_order_relaxed);
        hdr->pack_seq32.store(0u, std::memory_order_relaxed);
        hdr->gpu_timeout.store(0u, std::memory_order_relaxed);
        hdr->helper_vram_total = 0ull;
        hdr->helper_vram_free = 0ull;
        hdr->helper_ws_bytes = 0ull;
        hdr->helper_trunk_vram_bytes = 0ull;
        hdr->helper_mtp_vram_bytes = 0ull;
        hdr->helper_trunk_slots = 0ull;
        hdr->helper_pcie_exps = 0ull;
        hdr->helper_integrated = 0u;
        hdr->helper_pci[0] = '\0';
        std::atomic_thread_fence(std::memory_order_release);
        hdr->magic = kNcRhMagic;
        return true;
#endif
    }

    bool open_helper(const std::string & shm_name, uint32_t exp_n_layer, uint32_t exp_n_exp,
                     uint32_t exp_L, uint32_t exp_k, int timeout_s, std::string & err) {
#if defined(_WIN32)
        (void) shm_name; (void) exp_n_layer; (void) exp_n_exp; (void) exp_L; (void) exp_k; (void) timeout_s;
        err = "cross-vendor remote helper (--rhelper-serve) is currently Linux-only";
        return false;
#else
        name = normalize_shm_name(shm_name);
        if (name.empty()) { err = "rhelper-serve: empty shared memory name"; return false; }
        const auto t0 = std::chrono::steady_clock::now();
        int fd = -1;
        while ((fd = ::shm_open(name.c_str(), O_RDWR, 0600)) < 0) {
            if (std::chrono::duration_cast<std::chrono::seconds>(std::chrono::steady_clock::now() - t0).count() >= timeout_s) {
                err = "rhelper-serve: timed out waiting for lead shared memory " + name;
                return false;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(50));
        }
        struct stat st{};
        while (::fstat(fd, &st) != 0 || (size_t) st.st_size < align_page(sizeof(NcRhHdr))) {
            if (std::chrono::duration_cast<std::chrono::seconds>(std::chrono::steady_clock::now() - t0).count() >= timeout_s) {
                ::close(fd);
                err = "rhelper-serve: timed out waiting for lead to size " + name;
                return false;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(50));
        }
        const size_t mapped_sz = (size_t) st.st_size;
        void * p = ::mmap(nullptr, mapped_sz, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE, fd, 0);
        ::close(fd);
        if (p == MAP_FAILED) {
            err = "rhelper-serve: mmap failed: errno " + std::to_string(errno);
            return false;
        }
        base       = reinterpret_cast<uint8_t *>(p);
        bytes      = mapped_sz;
        is_creator = false;
        hdr        = reinterpret_cast<NcRhHdr *>(base);
        while (*(volatile uint32_t *) &hdr->magic != kNcRhMagic) {
            if (std::chrono::duration_cast<std::chrono::seconds>(std::chrono::steady_clock::now() - t0).count() >= timeout_s) {
                ::munmap(base, bytes);
                base = nullptr;
                err = "rhelper-serve: timed out waiting for lead magic";
                return false;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(20));
        }
        std::atomic_thread_fence(std::memory_order_acquire);
        if (hdr->version != kNcRhVersion || hdr->n_layer != exp_n_layer || hdr->n_exp != exp_n_exp ||
            hdr->L != exp_L || hdr->k != exp_k || hdr->max_T == 0u) {
            ::munmap(base, bytes);
            base = nullptr;
            err = "rhelper-serve: model mismatch with lead process";
            return false;
        }
        size_t o_jobs = 0, o_lmask = 0, o_hmask = 0, o_ord = 0;
        const size_t need = compute_layout(hdr->n_layer, hdr->n_exp, hdr->L, hdr->k, hdr->max_T,
                                           o_jobs, o_lmask, o_hmask, o_ord, off_lat, off_ids, off_wts, off_out);
        if (mapped_sz < need) {
            ::munmap(base, bytes);
            base = nullptr;
            err = "rhelper-serve: shared memory too small";
            return false;
        }
        bind_ptrs(hdr->n_layer, hdr->n_exp, hdr->L, hdr->k, hdr->max_T);
        return true;
#endif
    }

    void close() {
#if !defined(_WIN32)
        if (base) {
            ::munmap(base, bytes);
            base = nullptr;
        }
        if (is_creator && !name.empty()) {
            ::shm_unlink(name.c_str());
        }
#endif
        hdr = nullptr;
        jobs = nullptr;
        lead_vram_mask = nullptr;
        helper_mask = nullptr;
        expert_order = nullptr;
        bytes = 0;
        is_creator = false;
        pinned_gpu = false;
        bind_dev_ptrs(nullptr);
    }
};

}  // namespace nc
