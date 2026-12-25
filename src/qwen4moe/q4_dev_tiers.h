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

namespace q4 {
class thread_pool;
}

struct q4_mem_knobs {
    uint64_t              vram_cap = 0;   // device bytes at most (0: no cap)
    std::vector<uint64_t> vram_caps;      // per-device caps when MAYA_Q4_GPU_VRAM_MIB is comma-separated
    int                   experts_vram_pct = -1;  // -1: as the budget allows
    int                   experts_ram_pct  = -1;  // -1: as the pin budget allows
    int                   kv_ram           = -1;  // -1: auto; 0 never; 1 always
    int                   kv_vram_ctx      = -1;  // -1: unset; >= 0: positions whose KV pages stay in VRAM (rest in RAM)
    int                   mtp_vram         = -1;  // -1: auto (Pascal only); 0 off; 1 pin MTP layer experts in VRAM
    int                   drop_mmap        = -1;  // -1: auto (Pascal only); 0 off; 1 drop clean mmap cache after copy
    bool                  expert_tables    = false;  // q4w_options::expert_tables
    int                   cpu_ram_experts  = -1;   // -1: auto on discrete GPUs; 0: GPU zero-copy; 1: AVX2/AVX512 CPU lane
    std::string           profile, profile_out;

    bool streaming = false;

    uint64_t cap_for(int dev) const {
        if (!vram_caps.empty()) {
            return (size_t) dev < vram_caps.size() ? vram_caps[(size_t) dev] : vram_caps.back();
        }
        return vram_cap;
    }
};
q4_mem_knobs q4_mem_knobs_env();

// What the backend needs on the device besides the weights.
struct q4_mem_need {
    uint64_t fixed         = 0;  // state slots, record, scratch, logits, tables (alignment included)
    uint64_t kv            = 0;  // the KV pages of every sequence at the full context
    uint64_t kv_page_bytes = 0;  // bytes of one KV page (0 if no attention layers)
    int32_t  kv_page_cells = 256;
    int32_t  kv_total_pages = 0; // total KV pages allocated across all slots (n_seq * max_pages)
    uint64_t kraw          = 0;  // indexer raw keys (included in fixed; moved to RAM alongside hybrid KV)
    int64_t  n_ctx = 0;
    int64_t  t_cap = 0;  // inputs of one step (the drive ring holds at most t_cap * k experts of a layer; 0: no bound)
    int64_t  n_seq = 1;  // sequences the KV pages are for (a token reads the pages of its own sequence only)
    bool     chunk_reads = false;  // a prompt chunk reads a RAM-held expert once (the batched path through tables)
};

// Whether a device's KV pages go to RAM when VRAM cannot hold them and every weight (from a 64K context; below it
// they stay in VRAM, as before). The whole KV cache used to go as soon as one expert did not fit. Now it goes only
// when it must (the weights that have to be on the device do not fit beside it), or when the plan says the experts
// it would bring back cost more bus traffic than the pages would, for a token of a prompt chunk of t_chunk inputs:
//   pages:   a chunk reads the pages of its own sequence once: (kv / n_seq) / t_chunk a token at the full context;
//   experts: of the bytes `back` that return to VRAM,
//            - read once a chunk when the forward takes experts through their tables on the batched prompt path
//              (`chunk_reads`; q4_dev_forward_tables_batched): back / t_chunk a token;
//            - read once a pick on the per-slot path: a token picks k of a layer's n_expert experts in every layer,
//              so back * k / n_expert a token (use spread evenly: the most it can be, experts being placed by use).
// `shortfall`: the weight bytes that do not fit beside the pages; `must`: the pages cannot stay whatever is moved.
// The pages' figure is the least they can cost (measured, they are read more often than once a chunk), so "the
// experts cost less than the pages" holds with room to spare where the rule says so. Measured with 24 GB of each
// of two cards, 16 sequences of 131K, a 29.5K-token prompt: FITQ (chunk reads) 42.5 s with the pages in RAM against
// 15.9 s with 384 experts there instead; UD-Q4_K_XL (per pick) 53 s with the pages in RAM against 397 s with 2,427
// experts there instead. On the per-pick path the rule therefore moves the pages as it always did in the cases
// measured; it changes with the forward (q4_dev_forward_tables_batched), not with a model name.
inline bool q4_kv_to_ram(uint64_t kv, uint64_t shortfall, bool must, int64_t n_seq, uint32_t k_used, uint32_t n_expert,
                         int64_t t_chunk, bool chunk_reads) {
    if (kv == 0) {
        return false;
    }
    if (must) {
        return true;
    }
    if (shortfall == 0 || n_expert == 0) {
        return false;
    }
    const long double t     = (long double) (t_chunk > 0 ? t_chunk : 1);
    const long double back  = (long double) (shortfall < kv ? shortfall : kv);
    const long double exp_t = chunk_reads ? back / t : back * (long double) k_used / (long double) n_expert;
    const long double kv_t  = (long double) kv / (long double) (n_seq > 0 ? n_seq : 1) / t;
    return exp_t > kv_t;
}

// Device bytes the backend may take: discrete: free - reserve; integrated: min(free, MemAvailable - max(8 GiB, 8 %
// of RAM)) (no further reserve). Then the knobs' cap.
uint64_t q4_dev_usable(const q4_dev_info & di, uint64_t vram_reserve, const q4::os::memory_info & mi,
                       uint64_t vram_cap = 0);

// The VRAM kept free on device i (--reserve-gb): one value for every device, or one per device in order (e.g. 8,0).
inline uint64_t q4_reserve_for_device(uint64_t every_device, const std::vector<uint64_t> & per_device, size_t i) {
    return per_device.empty() ? every_device : (i < per_device.size() ? per_device[i] : every_device);
}

// Estimate total VRAM bytes (trunk weights excluding PLE, KV cache, and per-card state/scratch margin) needed to keep
// a model resident in VRAM for n_ctx / n_seq_max / kv_type / mtp.
uint64_t q4_estimate_model_vram(const q4::model & m, int64_t n_ctx, int32_t n_seq_max, const q4::kv_config & cfg,
                                bool mtp, int32_t max_append, int32_t resident = 0);
uint64_t q4_estimate_model_vram(const q4::model & m, int64_t n_ctx, int32_t n_seq_max, const std::string & kv_type,
                                bool mtp, int32_t resident = 0);

// Automatic device selection when --gpus and --layer-split are omitted:
// - If device 0 alone fits `need_bytes` within its usable memory (mem_total - vram_reserve), returns {0} so single-GPU
//   paths stay unchanged.
// - Otherwise picks the smallest set of compatible devices (starting with device 0, skipping tiny display cards < 4 GiB
//   or < 25% of the largest discrete GPU, and skipping integrated GPUs beside discrete GPUs) whose combined usable
//   memory fits `need_bytes`, up to all compatible devices.
std::vector<int> q4_auto_select_devices(const std::vector<q4_dev_info> & probed, uint64_t need_bytes,
                                        uint64_t vram_reserve,
                                        const std::vector<uint64_t> * vram_reserve_each = nullptr);

// Streaming pages are allocated after expert staging, but must have first claim on pinned memory.
struct q4_stream_pins {
    uint64_t limit = UINT64_MAX;
    uint64_t mapped = 0;

    void reserve(uint64_t pages, uint64_t raw);
    uint64_t staging_limit() const { return limit - mapped; }
    static uint64_t dma_size(uint64_t slot, uint64_t ring, uint64_t available);
    static bool plain_experts(bool wsl2, bool sycl, bool force, uint64_t test_cap) {
        return wsl2 && test_cap == UINT64_MAX && (!sycl || force);
    }
};

// The memory plan of one device: where the KV pages live and the weight plan over VRAM, RAM and the drive.
struct q4_mem_split {
    q4_stream_pins streaming;
    uint64_t                 usable      = 0;  // q4_dev_usable
    uint64_t                 budget      = UINT64_MAX;  // the weights' device budget given to the plan
    uint64_t                 ram_experts = 0;  // the RAM tier's budget given to the plan
    uint64_t                 pin_budget  = 0;  // pinned host memory the engine may hold (q4_os.h pin_budget; an
                                               // integrated GPU: less what the device side takes of the same RAM)
    uint64_t                 ring        = 0;  // of it, kept for the drive tier's ring (before the RAM tier)
    bool                     kv_ram        = false;
    int32_t                  kv_vram_pages = 0;  // pages in VRAM (0..kv_vram_pages-1)
    int32_t                  kv_ram_pages  = 0;  // overflow pages in pinned RAM (kv_vram_pages..)
    bool                     kraw_ram      = false;  // indexer raw keys placed in pinned RAM
    std::vector<uint32_t>    hot;              // the hot order the plan took (q4w_options::hot)
    std::vector<std::string> notes;            // INFO lines
};

// Plans the weights of a one-device backend into `plan` (wo: the caller's options; budget, ram_experts and hot are
// set here). Throws q4::error when even the weights besides the routed experts do not fit.
q4_mem_split q4_mem_plan(const q4::model & m, q4w_options wo, const q4_dev_info & di, uint64_t vram_reserve,
                         uint64_t ram_experts_opt, const q4_mem_need & need, const q4_mem_knobs & k, q4w_plan & plan);

// The memory plan of a multi-device backend (layer counts already chosen in wo.layer_counts).
struct q4_mem_split_multi {
    q4_stream_pins streaming;
    std::vector<uint64_t>    usable;
    std::vector<uint64_t>    budget;
    uint64_t                 ram_experts = 0;
    uint64_t                 pin_budget  = 0;
    uint64_t                 ring        = 0;
    std::vector<bool>        kv_ram;
    std::vector<int32_t>     kv_vram_pages;
    std::vector<int32_t>     kv_ram_pages;
    std::vector<bool>        kraw_ram;
    std::vector<uint32_t>    hot;
    std::vector<std::string> notes;
};

q4_mem_split_multi q4_mem_plan_multi(const q4::model & m, q4w_options wo, const std::vector<q4_dev_info> & dis,
                                     uint64_t vram_reserve, uint64_t ram_experts_opt,
                                     const std::vector<q4_mem_need> & needs, const q4_mem_knobs & k, q4w_plan & plan,
                                     const std::vector<uint64_t> * vram_reserve_each = nullptr);

// The hot order of a profile file (q4w_options::hot); empty when path is empty. A profile is text: a first line
// "q4-expert-profile <planned layers> <experts>", then "<layer> <expert> <count>" lines (any order; missing: 0). The
// order: count descending, ties by index order (expert-major). Throws q4::error for a file that is not a profile
// of this model's expert count. The file's layer count need not be the planned one: a profile holds every layer of
// the model (the MTP block's too), a start reads the layers it plans. Paths are UTF-8.
struct q4_profile_row {
    uint32_t layer = 0, expert = 0;
    uint64_t count = 0;
};
std::vector<uint32_t> q4_expert_hot_order(const std::string & path, uint32_t n_planned, uint32_t n_expert);
// counts: [n_planned * n_expert]; `more`: rows of layers past the planned ones, written as they are; n_layers: the
// layer count the header names at least (the model's, MTP block included). Written beside the file and renamed.
void q4_expert_profile_write(const std::string & path, uint32_t n_planned, uint32_t n_expert,
                             const std::vector<uint64_t> & counts, const std::vector<q4_profile_row> & more = {},
                             uint32_t n_layers = 0);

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
                    int n_threads = 0, uint64_t pin_cap = UINT64_MAX, q4_stream_pins streaming = {}, bool cpu_ram_lane = false);
    ~q4_expert_tiers();
    q4_expert_tiers(const q4_expert_tiers &)             = delete;
    q4_expert_tiers & operator=(const q4_expert_tiers &) = delete;

    // The routing of planned layer il for one step (sel: n expert ids): counted; every drive-tier expert among them
    // is put into the ring (after the queue l is drained: the ring's slots are reused) and its table entries written.
    // Then every selected expert of the layer has a device address until the next prepare.
    void prepare(const q4_launch & l, int il, const int32_t * sel, int64_t n, bool count_picks = true);

    // The device address of expert e of an expert table (q4_wdesc::experts of the device views); throws for a table
    // these tiers do not hold or an expert with no address.
    const uint8_t * expert(const void * table, int64_t e) const;

    // pinned mapped host memory the device reads in place (the KV pages in RAM); freed with the tiers
    // For registered pages return the alias on register_dev, which can differ from the host address.
    void * map_alloc(uint64_t bytes, int register_dev = -1);

    // The CPU lane's view of the tables (q4_dev_lane_fitq.h): a FITQ expert tensor has a second device table in
    // the plan (q4w_tensor::lane_dtable), kept equal to the first but with the RAM tier's entries empty. A step
    // that hands that table to the kernels leaves the RAM-held experts to the host (an empty entry is "not on this
    // device": the kernels skip the slot and the down pass reads its row from the lane buffer), while a step that
    // hands them the first table has the device read those experts from host memory. lane_table() is the second
    // table of `table` (nullptr when the tensor has none, or for a table that is not of these tiers); tier() is
    // where expert e of planned layer il lives; for a RAM-tier expert, expert() is also its host address.
    const void * lane_table(const void * table) const;
    q4w_tier     tier(int il, int64_t e) const;

    // PLACEMENT BY USE WHILE RUNNING. The most used experts belong in VRAM, and use shifts with what is being
    // written, so the tiers keep a count of the picks and move experts as it changes:
    //   note_picks  counts the picks of planned layer il in one step (sel: n expert ids; an id out of range, such
    //               as the filler of an unwritten log row, is skipped) for the profile and for the recent use;
    //   rebalance   for the RAM-held experts among those picks, swaps one with the least recently used VRAM-held
    //               expert of the same byte sizes, of its own layer or, when that layer has none cold enough, of
    //               any layer on the same device, when its recent use is ahead by more than a swap costs in picks
    //               (the measured time of a swap over the measured time the bus takes for one expert). The two
    //               experts trade places exactly: the VRAM slot takes the hot one, its RAM slot the other, the
    //               tables are rewritten. A layer that is used more thus ends up with more of its experts in VRAM.
    //               No weight changes, so no answer does. The queue must be idle (after a step). Stops when
    //               budget_s seconds are used; returns the swaps done;
    //   cool        halves the recent use (the caller's rhythm), so that old use fades.
    // The device reads an expert's bytes wherever they are, so a swap is invisible to the kernels and to a captured
    // graph (their argument is the table, whose address stays).
    void     note_picks(int il, const int32_t * sel, int64_t n);
    void     note_counts(int il, const int32_t * per_expert, int64_t n_expert);  // a prompt chunk's picks, by expert
    int      rebalance(const q4_launch & l, int il, const int32_t * sel, int64_t n, double budget_s);
    void     cool();
    // judge       whether the last swaps paid: the picks that hit VRAM because an expert was moved in, less the picks
    //             that missed because its partner was moved out, against what the swaps cost in picks. When they did
    //             not pay, the lead a swap needs is doubled; when they paid several times over, it is halved (never
    //             below the plain cost). The caller's rhythm; a model whose VRAM is too small for its conversation
    //             would otherwise keep trading experts that are about equally used.
    void     judge();
    double   lead_factor() const { return lead_mult_; }
    uint64_t picks_vram() const { return picks_[0]; }               // picks served from VRAM since the tiers were made
    uint64_t picks_other() const { return picks_[1] + picks_[2]; }  // ... from RAM or the drive
    uint64_t ram_fetches() const { return picks_[1]; }              // picks served from RAM
    uint64_t file_picks() const { return picks_[2]; }               // picks whose home is the model file
    uint64_t file_reads() const { return file_reads_; }             // actual file reads into the drive ring
    uint64_t swaps() const { return swaps_; }
    double   swap_seconds() const { return swap_s_; }
    double   swap_bus_seconds() const { return upload_s_; }  // of those, the experts crossing the bus
    // SPARE VRAM LENT TO EXPERTS. Device memory the backend holds for something else and is not using now (pages of
    // the attention cache the context has not reached, the prompt chunks' scratch while single tokens are decoded)
    // can hold copies of RAM-held experts meanwhile. The backend names such memory in blocks:
    //   spare_add    a block (its device, address and bytes; `group` is the caller's own tag); it starts out of use;
    //   spare_in     the block may hold experts from now on;
    //   spare_out    the block is needed back: every expert staged in it goes back to its RAM copy (which never
    //                moved), the tables are rewritten, and the block holds nothing. spare_out_group does it for
    //                every block of a group on a device with one rewrite of the tables;
    //   spare_fill   stages the hottest RAM-held experts of the device's layers into the free room of its blocks
    //                (one plain copy an expert over the bus), within budget_s seconds; rebalance() also stages a
    //                hot expert there before it looks for a swap partner.
    // A staged expert counts as held in VRAM. Its bytes are the same wherever they are read from, so staging and
    // taking back change no answer. Blocks are filled front to back and emptied whole.
    int      spare_add(int dev, uint8_t * ptr, uint64_t bytes, int group);
    void     spare_in(int id);
    void     spare_out(const q4_launch & l, int id);
    void     spare_in_group(int dev, int group);
    void     spare_out_group(const q4_launch & l, int dev, int group);
    void     spare_out_ids(const q4_launch & l, const std::vector<int> & ids);  // several blocks, one table write
    // reads every staged expert of the device back and compares it with its RAM copy: the number that differ (tests)
    uint64_t spare_check(const q4_launch & l, int dev);
    uint64_t spare_stagings() const { return n_stagings_; }       // experts staged since the start
    bool     spare_live(int id) const { return id >= 0 && (size_t) id < spare_.size() && spare_[(size_t) id].live; }
    int      spare_fill(const q4_launch & l, int dev, double budget_s);
    uint64_t spare_staged() const { return n_staged_; }           // experts staged now
    uint64_t spare_staged_bytes() const { return staged_bytes_; } // their bytes
    uint64_t spare_live_bytes() const;                            // bytes of the blocks in use
    // the most bytes one expert of a layer on `dev` takes in a block (every tensor of it, aligned)
    uint64_t expert_footprint_max(int dev) const;

    // the profile's counts of `path` added to the routing counts at half weight (a start that goes on from what
    // earlier sessions learned); a file that does not fit these tiers is ignored
    void     seed_counts(const std::string & path);

    bool     has_drive() const { return n_[2] > 0; }
    bool     has_unpinned() const { return n_unpinned_ > 0; }
    bool     needs_prepare() const { return ring_slots_ > 0; }
    bool     ring_in_vram() const { return ring_in_vram_; }
    bool     has_cpu_ram() const { return cpu_ram_lane_ && n_[1] > 0; }
    bool     compute_cpu_ram(int il, const q4w_layer & L, const int32_t * sel, int64_t T, int64_t k0, int64_t k_il,
                             const float * cur_h, int64_t E, int64_t nff, float * lane_h,
                             q4::thread_pool * pool = nullptr) const;
    uint32_t n_vram() const { return n_[0]; }
    uint32_t n_ram() const { return n_[1]; }
    uint32_t n_file() const { return n_[2]; }
    uint32_t n_unpinned() const { return n_unpinned_; }
    uint64_t ram_bytes() const { return ram_bytes_; }    // the RAM tier's pinned bytes
    uint64_t ring_bytes() const { return ring_bytes_; }  // the drive tier's ring
    uint64_t map_bytes() const { return map_bytes_; }    // map_alloc's
    uint64_t pinned() const { return pinned_; }          // every pinned byte of the tiers
    uint64_t lookups() const { return lookups_; }        // drive-tier experts asked for
    uint64_t hits() const { return hits_; }              // of those, already in the ring
    const std::vector<uint64_t> & counts() const { return counts_; }  // [n_planned * n_expert] routing counts
    std::string profile_out;  // when set, the routing counts are written there as a profile when the tiers close
    uint32_t    profile_layers = 0;  // ... naming this many layers at least (the model's, with the MTP block)
    // writes the profile now (the caller decides how often); false and why when it cannot be written
    bool        profile_save(std::string * why) const;

  private:
    struct table {
        const q4w_tensor *          t = nullptr;
        int                         dev = 0;
        int                         layer = 0;
        uint64_t                    eb = 0;  // bytes of one expert
        uint64_t                    off = 0;  // offset in a RAM block / ring slot of one expert
        void *                      dtable = nullptr;
        void *                      lane_dtable = nullptr;  // the same with the RAM tier's entries empty (FITQ)
        std::vector<const uint8_t *> addr;       // per expert: its device address (nullptr: CPU lane or absent)
        std::vector<const uint8_t *> host_addr;  // host RAM address (WSL2 unpinned or CPU RAM-expert lane)
    };
    const uint8_t * host_ptr(const table & t, size_t e) const {
        return (!t.host_addr.empty() && t.host_addr[e] != nullptr) ? t.host_addr[e] : t.addr[e];
    }
    void   evict_ring(size_t x);
    void * alloc_host_plain(uint64_t bytes);
    void   write_table(const q4_launch & l, table & t);
    void   build(int32_t T_cap, const std::vector<uint32_t> & hot, int n_threads, uint64_t test_cap);
    void * pin(uint64_t bytes, int register_dev = -1);  // pinned mapped host memory, within pin_cap_
    void   unpin(void * p);
    void   release_all() noexcept;

    q4_dev_ops &                          ops_;
    q4w_plan &                            plan_;
    bool                                  cpu_ram_lane_ = false;
    uint32_t                              n_expert_ = 0, n_planned_ = 0;
    std::vector<table>                    tabs_;
    std::unordered_map<const void *, size_t> by_table_;
    std::vector<std::vector<size_t>>      layer_tabs_;  // per planned layer: its tables
    std::vector<uint64_t>                 layer_bytes_;  // per planned layer: one expert's bytes (all its tables)
    std::vector<q4w_tier>                 tier_;         // [n_planned * n_expert]
    std::vector<uint8_t>                  unpinned_;     // WSL2: 1 iff expert lives in plain unpinned host RAM
    struct mapping {
        void *   ptr;
        uint64_t bytes;
        int      dev;
        q4_mem   kind;
    };
    std::vector<mapping> mapped_;
    std::vector<std::pair<void *, uint64_t>> host_mem_;  // WSL2: plain unpinned host RAM chunks
    uint64_t                              pin_cap_ = UINT64_MAX, pinned_ = 0;
    uint32_t                              n_[3] = {0, 0, 0};
    uint32_t                              n_unpinned_ = 0;
    uint64_t                              ram_bytes_ = 0, ring_bytes_ = 0, map_bytes_ = 0;
    // the staging ring (pinned host memory on native OSes; device VRAM + pinned DMA buffer on WSL2)
    bool                                  ring_in_vram_    = false;
    int                                   ring_dev_        = 0;
    uint8_t *                             vram_ring_       = nullptr;
    uint64_t                              vram_ring_bytes_ = 0;
    uint8_t *                             dma_buf_         = nullptr;
    uint64_t                              dma_bytes_       = 0;
    int32_t                               ring_slots_ = 0;
    uint64_t                              slot_bytes_ = 0;
    std::vector<uint8_t *>                slot_;        // [ring_slots_]
    std::vector<int64_t>                  slot_owner_;  // il * n_expert + e, -1: free
    std::vector<uint64_t>                 slot_used_;   // the prepare call that last used it
    std::vector<int32_t>                  where_;       // [n_planned * n_expert]: its slot, -1: none
    uint64_t                              calls_ = 0, lookups_ = 0, hits_ = 0;
    int                                   threads_ = 1;
    std::vector<uint64_t>                 counts_;
    // spare VRAM
    struct spare_block {
        int                   dev = 0, group = 0;
        uint8_t *             ptr = nullptr;
        uint64_t              bytes = 0, used = 0;
        bool                  live = false;
        std::vector<uint32_t> held;  // il * n_expert + e of the experts staged in it
    };
    bool     stage_one(const q4_launch & l, uint32_t x, std::vector<uint8_t> & dirty);
    void     unstage_block(spare_block & b, std::vector<uint8_t> & dirty);
    bool     stage_over(const q4_launch & l, uint32_t x, std::vector<uint8_t> & dirty,
                        std::vector<std::pair<float, uint32_t>> & cold, bool & cold_made);
    std::vector<uint64_t> spare_full_for_;  // [device]: no block has room for this many bytes (stage_one)
    void     write_dirty(const q4_launch & l, const std::vector<uint8_t> & dirty);
    uint64_t footprint(uint32_t x) const;
    std::vector<spare_block>              spare_;
    std::vector<int32_t>                  staged_in_;   // [n_planned * n_expert] its block, -1: not staged
    std::unordered_map<uint32_t, std::vector<const uint8_t *>> home_;  // a staged expert's RAM addresses, per table
    uint64_t                              n_staged_ = 0, staged_bytes_ = 0, n_stagings_ = 0;
    std::vector<q4_profile_row>           carried_;  // the profile's rows of layers this start does not plan
    // placement by use
    bool     same_sizes(int ia, uint32_t a, int ib, uint32_t b) const;
    bool     swap_pair(const q4_launch & l, int ia, uint32_t a_ram, int ib, uint32_t b_vram);
    std::vector<float>                    heat_;        // [n_planned * n_expert] recent use
    std::vector<uint8_t>                  moved_;       // [same] 0; 1, 2: moved in, out since the last judge; 3, 4:
                                                        // the same, in the period before
    int64_t                               gain_ = 0;    // picks won less picks lost by the moves marked
    uint64_t                              moves_[2] = {0, 0};  // swaps of this period, of the one before
    double                                lead_mult_ = 1.0;
    std::vector<uint8_t>                  swap_tmp_;
    uint8_t *                             swap_pin_       = nullptr;
    size_t                                swap_pin_bytes_ = 0;
    bool                                  use_swap_pin_   = false;
    uint64_t                              picks_[3] = {0, 0, 0}, file_reads_ = 0, swaps_ = 0;
    double                                swap_s_ = 0.0, upload_s_ = 0.0;  // measured: all swaps, their bus part
};
