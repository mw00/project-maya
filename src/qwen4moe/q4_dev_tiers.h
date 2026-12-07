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
//   MAYA_Q4_GPU_EXPERT_TABLES=1    every routed expert read through its table, even with all of them in VRAM
//   MAYA_Q4_EXPERT_PROFILE=FILE    the hot order from a profile (see q4_expert_profile_write)
//   MAYA_Q4_EXPERT_PROFILE_OUT=FILE  the routing counts of the run are written there when the backend closes
#pragma once

#include "q4_dev.h"
#include "q4_dev_weights.h"
#include "q4_os.h"

#include <cstdint>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

struct q4_mem_knobs {
    uint64_t    vram_cap         = 0;   // device bytes at most (0: no cap)
    int         experts_vram_pct = -1;  // -1: as the budget allows
    int         experts_ram_pct  = -1;  // -1: as the pin budget allows
    int         kv_ram           = -1;  // -1: auto; 0 never; 1 always
    bool        expert_tables    = false;  // q4w_options::expert_tables
    bool        direct_io        = false;  // MAYA_Q4_DIRECT_IO=1: O_DIRECT / unbuffered drive-tier reads
    std::string profile, profile_out;
};
q4_mem_knobs q4_mem_knobs_env();

// What the backend needs on the device besides the weights.
struct q4_mem_need {
    uint64_t fixed = 0;  // state slots, record, scratch, logits, tables (alignment included)
    uint64_t kv    = 0;  // the KV pages of every sequence at the full context
    int64_t  n_ctx = 0;
    int64_t  t_cap = 0;  // inputs of one step (the drive ring holds at most t_cap * k experts of a layer; 0: no bound)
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
    std::vector<uint32_t>    hot;              // the hot order the plan took (q4w_options::hot)
    std::vector<uint64_t>    profile_counts;   // loaded profile routing counts (empty when no profile was read)
    std::vector<std::string> notes;            // INFO lines
};

// Plans the weights of a one-device backend into `plan` (wo: the caller's options; budget, ram_experts and hot are
// set here). Throws q4::error when even the weights besides the routed experts do not fit.
q4_mem_split q4_mem_plan(const q4::model & m, q4w_options wo, const q4_dev_info & di, uint64_t vram_reserve,
                         uint64_t ram_experts_opt, const q4_mem_need & need, const q4_mem_knobs & k, q4w_plan & plan);

// Reads a profile file into [n_planned * n_expert] routing counts; empty when path is empty.
std::vector<uint64_t> q4_expert_profile_read(const std::string & path, uint32_t n_planned, uint32_t n_expert);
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
    // past it fails as a refused pin does; tests).
    q4_expert_tiers(q4_dev_ops & ops, q4w_plan & plan, int32_t T_cap, const std::vector<uint32_t> & hot,
                    int n_threads = 0, uint64_t pin_cap = UINT64_MAX, bool direct_io = false);
    ~q4_expert_tiers();
    q4_expert_tiers(const q4_expert_tiers &)             = delete;
    q4_expert_tiers & operator=(const q4_expert_tiers &) = delete;

    // The routing of planned layer il for one step (sel: n expert ids): counted; every drive-tier expert among them
    // is put into the ring (after the queue l is drained: the ring's slots are reused) and its table entries written.
    // Then every selected expert of the layer has a device address until the next prepare.
    void prepare(const q4_launch & l, int il, const int32_t * sel, int64_t n);

    // The device address of expert e of an expert table (q4_wdesc::experts of the device views); throws for a table
    // these tiers do not hold or an expert with no address.
    const uint8_t * expert(const void * table, int64_t e) const;

    // pinned mapped host memory the device reads in place (the KV pages in RAM); freed with the tiers
    void * map_alloc(uint64_t bytes);

    bool     has_drive() const { return ring_slots_ > 0; }
    bool     direct_io() const { return direct_active_; }
    uint64_t direct_reads() const { return direct_reads_; }
    uint64_t direct_bytes() const { return direct_bytes_; }
    bool     can_promote() const;

    struct swap_record {
        int32_t  layer        = 0;
        int32_t  promoted     = 0;
        int32_t  demoted      = 0;
        q4w_tier demoted_tier = q4w_tier::ram;
    };
    // Dynamic hot-cache runtime promotion: updates EWMA expert heat from host counts + optional device router count
    // deltas, swaps up to max_swaps hot RAM/drive experts into cold VRAM slots of the same layer, and updates dtable.
    // Returns number of experts promoted into VRAM.
    size_t promote(const q4_launch & l, const std::vector<uint32_t> * dev_delta, int32_t max_swaps,
                   const std::vector<std::vector<int8_t>> * helper_of = nullptr,
                   std::vector<swap_record> * out_swaps = nullptr);

    uint32_t n_vram() const { return n_[0]; }
    uint32_t n_ram() const { return n_[1]; }
    uint32_t n_file() const { return n_[2]; }
    q4w_tier tier_of(int il, int e) const {
        const size_t idx = (size_t) il * (size_t) n_expert_ + (size_t) e;
        return (il >= 0 && e >= 0 && (uint32_t) e < n_expert_ && idx < tier_.size()) ? tier_[idx] : q4w_tier::vram;
    }
    uint64_t ram_bytes() const { return ram_bytes_; }    // the RAM tier's pinned bytes
    uint64_t ring_bytes() const { return ring_bytes_; }  // the drive tier's ring
    uint64_t map_bytes() const { return map_bytes_; }    // map_alloc's
    uint64_t pinned() const { return pinned_; }          // every pinned byte of the tiers
    uint64_t lookups() const { return lookups_; }        // drive-tier experts asked for
    uint64_t hits() const { return hits_; }              // of those, already in the ring
    const std::vector<uint64_t> & counts() const { return counts_; }  // [n_planned * n_expert] routing counts
    // routing counts kept elsewhere (the device router's), added to these ([n_planned * n_expert] at most)
    void add_counts(const std::vector<uint32_t> & c) {
        for (size_t i = 0; i < c.size() && i < counts_.size(); ++i) {
            counts_[i] += c[i];
        }
    }
    std::string profile_in;   // loaded profile path (when matching profile_out, prior counts are merged on close)
    std::string profile_out;  // when set, the routing counts are written there as a profile when the tiers close
    // Records prior profile counts (for non-destructive accumulation on close) and gently seeds hot-cache heat_.
    void set_profile_prior(const std::string & in_path, const std::vector<uint64_t> & prior);

  private:
    struct table {
        const q4w_tensor *          t = nullptr;
        int                         layer = 0;
        uint64_t                    eb = 0;  // bytes of one expert
        uint64_t                    off = 0;  // offset in a RAM block / ring slot of one expert
        void *                      dtable = nullptr;
        std::vector<const uint8_t *> addr;  // per expert: its device address (nullptr: none)
    };
    void   write_table(const q4_launch & l, table & t);
    void   build(int32_t T_cap, const std::vector<uint32_t> & hot, int n_threads);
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
    int                                   threads_ = 1;
    std::vector<uint64_t>                 counts_;
    std::vector<uint64_t>                 prior_counts_;
    bool                                  direct_req_    = false;
    bool                                  direct_active_ = false;
    uint64_t                              direct_reads_  = 0;
    uint64_t                              direct_bytes_  = 0;
    std::vector<std::unique_ptr<q4::os::direct_file>> direct_files_;
    // dynamic hot-cache runtime promotion state
    std::vector<float>                    heat_;
    std::vector<uint64_t>                 prev_host_counts_;
    uint8_t *                             promo_stage_       = nullptr;
    uint64_t                              promo_stage_bytes_ = 0;
};
