// Project Maya - qwen4moe
//
// q4_dev_tiers.h - the memory side of the GPU backend (docs/qwen4moe/GPU_DESIGN.md 2.5, 3.2, 3.6, 6.2, with the
// owner's decisions of 4 Dec 2026):
//   - the device budget: a discrete GPU gives its free memory less the reserve; an integrated one (APU) gives
//     min(GPU free - reserve, MemAvailable - max(8 GiB, 8 % of RAM)), since its memory is the host's;
//   - the routed experts in hot order (a measured expert profile; by index when there is none) over three tiers: VRAM
//     (q4w_upload's slots), RAM (pinned host memory the GPU reads in place, zero-copy) and the drive (the mapped
//     model file: an expert is read on demand into a pinned ring; slower, never refused). Every expert tensor with
//     experts outside VRAM has a device table of per-expert device addresses (q4_wdesc::experts); a tier change is a
//     write of that table, so the kernels and a captured graph keep their arguments (the table's address is fixed);
//   - the KV pages in RAM (pinned, zero-copy) only from a 64K context up, when VRAM is short of the experts.
// Host code only (q4_core): the device work goes through q4_dev_ops. The device address of mapped host memory is its
// host address (CUDA and HIP with unified addressing, the emulation).
//
// Knobs (environment; tests and benchmarks):
//   MAYA_Q4_GPU_VRAM_MIB=N         the backend takes at most N MiB of device memory (a forced small VRAM budget)
//   MAYA_Q4_GPU_EXPERTS_VRAM=P     at most P percent of the routed experts' bytes in VRAM
//   MAYA_Q4_GPU_EXPERTS_RAM=P      at most P percent of the others in RAM (the rest: the drive tier)
//   MAYA_Q4_GPU_KV_RAM=0|1         the KV pages in RAM: 1 always, 0 never (default: from 64K, when VRAM is short)
//   MAYA_Q4_KV_MORE=1              KV streaming also where the pages fit but the experts do not (q4_mem_knobs)
//   MAYA_Q4_GPU_EXPERT_TABLES=1    every routed expert read through its table, even with all of them in VRAM
//   MAYA_Q4_EXPERT_PROFILE=FILE    the hot order from a profile (see q4_expert_profile_write)
//   MAYA_Q4_EXPERT_PROFILE_OUT=FILE  the routing counts of the run are written there when the backend closes
#pragma once

#include "q4_dev.h"
#include "q4_dev_weights.h"
#include "q4_os.h"

#include <cstdint>
#include <memory>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace q4 {
class thread_pool;
}

struct q4_mem_knobs {
    uint64_t    vram_cap         = 0;   // device bytes at most (0: no cap)
    int         experts_vram_pct = -1;  // -1: as the budget allows
    int         experts_ram_pct  = -1;  // -1: as the pin budget allows
    int         kv_ram           = -1;  // -1: auto; 0 never; 1 always
    int         kv_stream        = -1;  // the KV pages in RAM keep a VRAM window (need.kv_window): -1 auto (when
                                        // kv_ram), 0 never (every page in RAM), 1 always (the pages go to RAM)
    // with kv_stream auto: stream also where every page would fit VRAM but not every routed expert does, the VRAM the
    // pages leave going to experts (MAYA_Q4_KV_MORE=1, --kv-streaming more; Hy4's HY4_KV_MORE)
    bool        kv_more          = false;
    bool        expert_tables    = false;  // q4w_options::expert_tables
    std::string profile, profile_out;
};
q4_mem_knobs q4_mem_knobs_env();

// What the backend needs on the device besides the weights.
struct q4_mem_need {
    uint64_t fixed = 0;  // state slots, record, scratch, logits, tables (alignment included)
    uint64_t kv    = 0;  // the KV pages of every sequence at the full context
    int64_t  n_ctx = 0;
    int64_t  t_cap = 0;  // inputs of one step (the drive ring holds at most t_cap * k experts of a layer; 0: no bound)
    // KV streaming: the VRAM window's pages (every sequence's newest pages; 0: no streaming). When the KV pages go to
    // RAM (kv_ram) with a window, the window stays in VRAM and the plan counts it there
    uint64_t kv_window = 0;
    // QSA raw indexer keys: live in VRAM unless KV streaming moves them to zero-copy pinned host RAM
    uint64_t kraw      = 0;
};

// Device bytes the backend may take: discrete: free - reserve; integrated: min(free, MemAvailable - max(8 GiB, 8 %
// of RAM)) (no further reserve). Then the knobs' cap.
uint64_t q4_dev_usable(const q4_dev_info & di, uint64_t vram_reserve, const q4::os::memory_info & mi,
                       uint64_t vram_cap = 0);

// The memory plan of one device: where the KV pages live and the weight plan over VRAM, RAM and the drive.
struct q4_mem_split {
    uint64_t                 usable      = 0;  // q4_dev_usable
    uint64_t                 budget      = UINT64_MAX;  // the weights' device budget given to the plan
    uint64_t                 ram_experts = 0;  // the RAM tier's budget given to the plan
    uint64_t                 pin_budget  = 0;  // pinned host memory the engine may hold (q4_os.h pin_budget; an
                                               // integrated GPU: less what the device side takes of the same RAM)
    uint64_t                 ring        = 0;  // of it, kept for the drive tier's ring (before the RAM tier)
    bool                     kv_ram      = false;
    bool                     kv_stream   = false;  // with kv_ram: a window of every sequence's newest pages in VRAM
    bool                     kraw_host   = false;  // with kv_stream: QSA raw indexer keys in zero-copy pinned RAM
    std::vector<uint32_t>    hot;              // the hot order the plan took (q4w_options::hot)
    std::vector<std::string> notes;            // INFO lines
};

// Plans the weights of a one-device backend into `plan` (wo: the caller's options; budget, ram_experts and hot are
// set here). Throws q4::error when even the weights besides the routed experts do not fit.
q4_mem_split q4_mem_plan(const q4::model & m, q4w_options wo, const q4_dev_info & di, uint64_t vram_reserve,
                         uint64_t ram_experts_opt, const q4_mem_need & need, const q4_mem_knobs & k, q4w_plan & plan);

// The hot order of a profile file (q4w_options::hot); empty when path is empty. A profile is text: a first line
// "q4-expert-profile <planned layers> <experts>", then "<layer> <expert> <count>" lines (any order; missing: 0). The
// order: count descending, ties by index order (expert-major). Throws q4::error for a file that does not fit.
std::vector<uint32_t> q4_expert_hot_order(const std::string & path, uint32_t n_planned, uint32_t n_expert);
void q4_expert_profile_write(const std::string & path, uint32_t n_planned, uint32_t n_expert,
                             const std::vector<uint64_t> & counts);

// The RAM and drive tiers of an uploaded plan (one device), and the routing counts.
class q4_expert_tiers {
  public:
    // After q4w_upload: the plan's RAM-tier experts are copied from the mapped file into pinned mapped host memory
    // (in hot order, chunks of at most 1 GiB; when pinning fails the rest go to the drive tier), the drive tier gets
    // a ring of max(1, min(experts of a layer on the drive, T_cap * k)) slots (when the ring cannot be pinned, the
    // RAM tier's coldest chunks are given back to the drive tier until it can), and the device tables are written.
    // hot: the plan's order (q4w_options::hot, empty: by index). pin_cap: the most bytes the tiers pin (an allocation
    // past it fails as a refused pin does; tests). direct_io: -1 auto (O_DIRECT / NO_BUFFERING when drive-tier exists),
    // 0 off (mapped memory memcpy only), 1 on (also use direct I/O when loading RAM-tier experts).
    q4_expert_tiers(q4_dev_ops & ops, q4w_plan & plan, int32_t T_cap, const std::vector<uint32_t> & hot,
                    int n_threads = 0, uint64_t pin_cap = UINT64_MAX, int direct_io = -1);
    ~q4_expert_tiers();
    q4_expert_tiers(const q4_expert_tiers &)             = delete;
    q4_expert_tiers & operator=(const q4_expert_tiers &) = delete;

    // The routing of planned layer il for one step (sel: n expert ids): counted; every drive-tier expert among them
    // is put into the ring (after the queue l is drained: the ring's slots are reused) and its table entries written.
    // Then every selected expert of the layer has a device address until the next prepare.
    void prepare(const q4_launch & l, int il, const int32_t * sel, int64_t n);

    // Fold per-expert routing counts accumulated on the GPU ([n_planned * n_expert]) into counts_ and live tier hit
    // counters (vram_hits / ram_fetches) for GPU-routed layers so adapt() and telemetry stay exact without host sync.
    void ingest_counts(const int32_t * gpu_counts, size_t n);

    // The hot cache: experts move between the tiers as the routing shows them hot. Each call ranks every layer's
    // experts by their heat (the routing since the last call, plus half the heat before it) and makes up to max_swaps
    // swaps over all layers, the largest heat gain first, each between two experts of one layer whose heats differ
    // by more than one routed input:
    //   - a RAM-tier expert hotter than a VRAM-tier one takes its VRAM slot: their bytes exchange through a pinned
    //     scratch, three copies queued on l (the work queued before reads the old places, the work after the new);
    //   - a drive-tier expert hotter than a RAM-tier one takes its pinned place (after l is drained, read from the
    //     mapped file), the other goes back to the drive.
    // The kernels read the same bytes from another address: the results do not change. Returns the swaps made.
    int adapt(const q4_launch & l, int max_swaps, int max_layer = -1, bool cpu_lane_hint = false);
    uint64_t promotions() const { return promotions_; }  // experts moved up a tier by adapt, in all

    // The device address of expert e of an expert table (q4_wdesc::experts of the device views); throws for a table
    // these tiers do not hold or an expert with no address.
    const uint8_t * expert(const void * table, int64_t e) const;

    // Current residency tier of expert e in planned layer il (reflects live adapt() promotions).
    q4w_tier expert_tier(int il, int64_t e) const {
        if (il < 0 || (uint32_t) il >= n_planned_ || e < 0 || (uint64_t) e >= n_expert_) {
            return q4w_tier::vram;
        }
        return tier_[(size_t) il * n_expert_ + (size_t) e];
    }

    // pinned mapped host memory the device reads in place (the KV pages in RAM); freed with the tiers
    void * map_alloc(uint64_t bytes);

    bool     has_drive() const { return ring_slots_ > 0; }
    uint32_t n_vram() const { return n_[0]; }
    uint32_t n_ram() const { return n_[1]; }
    uint32_t n_file() const { return n_[2]; }
    uint64_t ram_bytes() const { return ram_bytes_; }    // the RAM tier's pinned bytes
    uint64_t ring_bytes() const { return ring_bytes_; }  // the drive tier's ring
    uint64_t map_bytes() const { return map_bytes_; }    // map_alloc's
    uint64_t pinned() const { return pinned_; }          // every pinned byte of the tiers
    uint64_t lookups() const { return lookups_; }        // drive-tier experts asked for
    uint64_t hits() const { return hits_; }              // of those, already in the ring
    uint64_t vram_hits() const { return routed_[0]; }    // routed selections served from VRAM
    uint64_t ram_fetches() const { return routed_[1]; }  // routed selections served from pinned RAM
    uint64_t file_picks() const { return routed_[2]; }   // routed selections whose home is the model file
    uint64_t file_reads() const { return file_reads_; }  // actual mapped-file / Direct I/O reads (drive ring misses)
    bool     direct_io_active() const { return direct_active_; }
    uint64_t direct_reads() const { return direct_reads_; }
    uint64_t direct_bytes() const { return direct_bytes_; }
    const std::string & direct_io_note() const { return direct_note_; }
    const std::vector<uint64_t> & counts() const { return counts_; }  // [n_planned * n_expert] routing counts
    std::string profile_out;  // when set, the routing counts are written there as a profile when the tiers close

  private:
    struct table {
        const q4w_tensor *          t = nullptr;
        int                         dev = 0;
        int                         layer = 0;
        uint64_t                    eb = 0;  // bytes of one expert
        uint64_t                    off = 0;  // offset in a RAM block / ring slot of one expert
        void *                      dtable = nullptr;
        std::vector<const uint8_t *> addr;  // per expert: its device address (nullptr: none)
        // per expert: the bytes its place holds (a VRAM slot is carved at its first expert's size - a FITQ tensor's
        // experts are records of their own sizes; a RAM place or a ring slot holds any expert of the tensor)
        std::vector<uint64_t>        cap;
    };
    struct read_job {
        uint8_t *       dst      = nullptr;
        const uint8_t * src      = nullptr;
        uint64_t        n        = 0;
        uint32_t        part     = 0;
        uint64_t        file_off = UINT64_MAX;
    };
    void   write_table(const q4_launch & l, table & t);
    void   build(int32_t T_cap, const std::vector<uint32_t> & hot, int n_threads, int direct_io);
    void   open_direct_files(bool open_for_ram);
    void   run_reads(const std::vector<read_job> & jobs);
    read_job make_read_job(uint8_t * dst, const table & tb, size_t e) const;
    void * pin(uint64_t bytes);  // pinned mapped host memory, within pin_cap_
    void   unpin(void * p);
    void   release_all() noexcept;

    q4_dev_ops &                          ops_;
    q4w_plan &                            plan_;
    uint32_t                              n_expert_ = 0, n_planned_ = 0;
    std::vector<table>                    tabs_;
    std::unordered_map<const void *, size_t> by_table_;
    std::vector<std::vector<size_t>>      layer_tabs_;  // per planned layer: its tables
    std::vector<uint64_t>                 layer_bytes_;  // per planned layer: one expert's bytes (all its tables)
    std::vector<q4w_tier>                 tier_;         // [n_planned * n_expert]
    std::vector<std::pair<void *, uint64_t>> mapped_;    // host_mapped allocations and their bytes
    uint64_t                              pin_cap_ = UINT64_MAX, pinned_ = 0;
    uint32_t                              n_[3] = {0, 0, 0};
    uint64_t                              ram_bytes_ = 0, ring_bytes_ = 0, map_bytes_ = 0;
    // the drive ring
    int32_t                               ring_slots_ = 0;
    uint64_t                              slot_bytes_ = 0;
    std::vector<uint8_t *>                slot_;        // [ring_slots_]
    std::vector<int64_t>                  slot_owner_;  // il * n_expert + e, -1: free
    std::vector<uint64_t>                 slot_used_;   // the prepare call that last used it
    std::vector<int32_t>                  where_;       // [n_planned * n_expert]: its slot, -1: none
    uint64_t                              calls_ = 0, lookups_ = 0, hits_ = 0;
    uint64_t                              routed_[3] = {0, 0, 0};  // routed selections in prepare(): [vram, ram, file]
    uint64_t                              file_reads_ = 0;         // actual file reads into the drive ring
    int                                   threads_ = 1;
    int                                   direct_io_mode_ = -1;
    bool                                  direct_active_  = false;
    std::string                           direct_note_;
    std::vector<std::unique_ptr<q4::os::direct_file>> dfiles_;
    std::unique_ptr<q4::thread_pool>      io_pool_;
    std::vector<q4::os::host_buffer>      io_bounce_;  // per-worker page-aligned O_DIRECT bounce buffers
    uint64_t                              direct_reads_ = 0, direct_bytes_ = 0;
    std::vector<uint64_t>                 counts_;
    // the hot cache (adapt)
    std::vector<uint64_t>                 counts_seen_;  // counts_ at the last adapt
    std::vector<float>                    heat_;
    uint64_t                              adapt_routed0_[3] = {0, 0, 0};
    std::vector<uint8_t *>                scratch_;  // per-device scratch, one expert of the largest layer
    uint64_t                              promotions_ = 0;
    void                                  sync_tiers_to_plan();
};
