// Project Maya - qwen4moe
//
// q4_dev_step.h - the host side of a GPU step (docs/qwen4moe/GPU_DESIGN.md, sections 3.6 to 3.8, 4.5, 4.10, 4.14):
//   - q4_step, the per-step record the host builds and copies to the device once per step, and its fixed layout;
//   - the RoPE cos/sin rows, computed on the host with the CPU reference's arithmetic (q4_ref.cpp rope_cache), and
//     the input positions they are taken at (tokens, embedding rows, "zyxt" files, pools);
//   - the cell bookkeeping of a sequence (tokens and M-RoPE positions), the PLE n-gram hash over it (q4_ref.cpp
//     ple_rows), and q4_step_builder, which writes a whole record (PLE rows gathered through q4_dev_ple.h's cache);
//   - the layouts the kernels address through gpu/q4a_common.h: the per-sequence state block (q4a_state offsets) and
//     the KV pages (q4a_kv offsets), and the page bookkeeping (q4a_kv::page_tab).
// The record struct is plain and is read on the device; everything else is host code (q4_core).

#pragma once

// The Metal compiler (src/qwen4moe/metal/) reads the step record's header only: q4_step, its flags, q4_none.
#if !defined(__METAL_VERSION__)
#include "q4_kv_clock.h"
#include "q4_kv_config.h"
#include "q4_dev_ple.h"  // q4_ple_table

#include <array>
#include <cstddef>
#include <cstdint>
#include <utility>
#include <vector>

namespace q4 {
class model;
struct hparams;
class thread_pool;
}  // namespace q4

class q4_ple_cache;
#endif  // !__METAL_VERSION__

// ================================================================================================================
// the step record (design 3.8)

enum : int32_t {
    q4_step_embd       = 1,  // the inputs are embedding rows (in off_embd); else tokens
    q4_step_mtp        = 2,  // the MTP block runs alongside (6.4)
    q4_step_repeatable = 4,   // canonical paths only (5.3)
    q4_step_tok_rows   = 8,   // (G1) off_embd holds the token rows, decoded on the host (the table stays there, 3.3)
    q4_step_window     = 16,  // record intermediate state snapshots after inputs 0 .. T-2 on the device
    q4_step_win_rows   = 32,  // a window's norms run one token at a time (devices whose fast norm changes with the row count)
    q4_step_argmax     = 64,  // device-side greedy argmax over output head (skips full logit D2H)
    q4_step_tok_raw    = 128, // off_embd holds raw quantised tok_embd rows [T][row_bytes] for GPU decode
};

// Built by the host, copied to the device once per step at the start of the record; the arrays follow it, 16-byte
// aligned, at the off_* byte offsets from the record's base (q4a_seq::rec).
struct q4_step {
    int32_t  T             = 0;  // inputs in this step
    int32_t  n0            = 0;  // the sequence length before it
    int32_t  slot          = 0;  // the sequence's state slot (and its row of the KV page table)
    int32_t  n_out         = 0;  // logits rows wanted (0, 1 or T)
    int32_t  flags         = 0;  // q4_step_*
    int32_t  n_pools       = 0;  // complete pools after the step (QSA; 0 without QSA layers)
    int32_t  pool0         = 0;  // the first pool completed by the step (the step completes pool0 .. n_pools - 1)
    uint32_t off_tok       = 0;  // int32 [T]: token ids (the PLE stand-in token for embedding rows)
    uint32_t off_pin       = 0;  // int32 [T][4]: input positions (t, y, x, z): cells, masks
    uint32_t off_rope      = 0;  // float [T][n_rot]: (cos, sin) pairs at the rotary position (4.5)
    uint32_t off_rope_pool = 0;  // float [n_pools - pool0][n_rot]: at {t, y, x, t} of each new pool's first cell
    uint32_t off_embd      = 0;  // float [T][E]: embedding rows, or host-decoded token rows (3.3), or unused
    uint32_t off_ple       = 0;  // float [T][E]: PLE rows (4.10), or unused
    uint32_t off_out       = 0;  // int32 [n_out]: rows whose logits are wanted
    uint32_t off_mtp_h     = 0;  // float [D]: the MTP input of the step's first token (the previous step's last_h)
};

static_assert(sizeof(q4_step) == 60, "q4_step: the record header is 15 four-byte fields");

constexpr uint32_t q4_step_header_bytes = 64;  // the header's room at the start of a record

#if !defined(__METAL_VERSION__)

// What a record has room for.
struct q4_step_dims {
    int32_t T_cap  = 0;      // inputs per step at most (n_ubatch; 1 for a decode graph)
    int32_t n_rot  = 0;      // floats per RoPE row
    int32_t n_embd = 0;      // E
    int32_t hc_dim = 0;      // D
    int32_t kpool  = 0;      // QSA pool size (0: no QSA layers, no pool rows)
    bool    embd     = true;   // room for embedding rows / host token rows
    bool    ple      = false;  // room for PLE rows
    bool    mtp      = false;  // room for the MTP input
    bool    mtp_embd = false;  // room for separate MTP token embedding rows (when mtp_tok_embd != tok_embd)
};

// The fixed layout of a record of capacity T_cap: the same offsets for every step of that capacity (a captured graph
// replays with only the record's bytes changed). An area the dims leave out has its offset and no bytes.
struct q4_step_layout {
    q4_step_dims dims;
    int32_t      pools_cap     = 0;  // new pools one step can complete at most
    uint32_t     off_tok       = 0;
    uint32_t     off_pin       = 0;
    uint32_t     off_rope      = 0;
    uint32_t     off_rope_pool = 0;
    uint32_t     off_embd      = 0;
    uint32_t     off_ple       = 0;
    uint32_t     off_out       = 0;
    uint32_t     off_mtp_h     = 0;
    uint32_t     off_mtp_embd  = 0;
    uint32_t     bytes         = 0;  // the whole record (a multiple of 16)
};

// Throws q4::error when a dimension is out of range or the record would not fit 32-bit offsets.
q4_step_layout q4_step_plan(const q4_step_dims & d);

// ================================================================================================================
// RoPE rows (design 4.5)

// The rotary parameters as the CPU reference resolves them (q4_ref.cpp, the rope block of its constructor).
struct q4_rope_params {
    int32_t n_rot        = 0;             // rotated dimensions (pairs (i, i + n_rot/2))
    int32_t sec[4]       = {0, 0, 0, 0};  // IMRoPE sections (t, h, w, e)
    int32_t sect_dims    = 0;             // their sum
    float   freq_scale   = 1.0f;
    float   ext_factor   = 0.0f;
    float   attn_factor  = 1.0f;
    float   theta_scale  = 1.0f;
    float   corr_dims[2] = {0.0f, 0.0f};
    bool    zyxt         = false;  // rope.section_order "zyxt": embedding rows feed the sections as [z, y, x, t]
};

// Throws q4::error for a rotary geometry the reference refuses.
q4_rope_params q4_rope_params_of(const q4::model & m);

// The (cos, sin) row of one rotary position p = (p0, p1, p2, p3) per section: n_rot floats, pair i0/2 at row[i0],
// row[i0 + 1], with the reference's arithmetic, so the same libm gives the same bits (q4_ref.cpp:692).
void q4_rope_row(const q4_rope_params & rp, const int32_t p[4], float * row);

// The rotation the device applies (NeoX halves, no FMA: x0' = x0*c - x1*s, x1' = x0*s + x1*c on pairs (i, i+n_rot/2),
// q4_ref.cpp:733), on the CPU: the twin the tests and the CPU lane use.
void q4_rope_rotate(const float * row, int32_t n_rot, float * x);

// The positions of one input: pin is what it carries (t, y, x, z; a token at p carries [p, p, p, 0]), prope the
// position its rotary sections read: pin, or [z, y, x, t] for an embedding row of a "zyxt" file (q4_ref.cpp:2215-2224).
void q4_input_pos(const q4_rope_params & rp, bool embd_row, const int32_t pin[4], int32_t prope[4]);

// The rotary position of pool k's row: [t, y, x, t] of its first cell (q4_ref.cpp:1219-1223).

// ================================================================================================================
// cells: one sequence's inputs, as the host keeps them

struct q4_cell {
    int32_t tok = -1;  // the token, or the PLE stand-in token of an embedding row (-1: none)
    int32_t t   = 0;   // M-RoPE position (t, y, x) of the cell
    int32_t y   = 0;
    int32_t x   = 0;
};

class q4_cells {
  public:
    int64_t         size() const { return (int64_t) c_.size(); }
    bool            empty() const { return c_.empty(); }
    const q4_cell & operator[](int64_t i) const { return c_[(size_t) i]; }
    const q4_cell * data() const { return c_.data(); }
    int32_t         pos_max() const { return c_.empty() ? -1 : c_.back().t; }  // -1 when empty

    // the token of the latest cell at a position <= p, or -1 (llama.cpp's get_prev_tokens; q4_ref.cpp:853)
    int32_t tok_le(int64_t p) const;

    void push(const q4_cell & c);  // positions must not decrease (throws q4::error)
    void truncate(int64_t n);      // keeps the first n cells
    void clear() { c_.clear(); }

  private:
    std::vector<q4_cell> c_;
};

// ================================================================================================================
// PLE rows (design 4.10): the n-gram hash of every input

struct q4_ple_params {
    int32_t               ngram    = 0;   // n-gram size n
    int32_t               per_gram = 0;   // heads per n-gram
    int32_t               n_heads  = 0;   // (n - 1) * per_gram; 0: the model has no PLE
    int32_t               head_dim = 0;   // values per table row; n_heads * head_dim = E
    int32_t               eos      = 0;   // the EOS id that cuts the window
    int32_t               embd_tok = -1;  // the stand-in token of an embedding row: the image token, else EOS
    std::vector<uint64_t> mult;           // [ngram]
    std::vector<uint32_t> offset, vocab;  // [n_heads]
    uint64_t              n_rows = 0;     // rows of the table
};

q4_ple_params q4_ple_params_of(const q4::model & m);

// The n-gram context of one input: ctx[0] = its token, ctx[s] its s-th predecessor, EOS from the first missing or EOS
// predecessor on (q4_ref.cpp:863-883). pred(s) gives the token of predecessor s (-1: missing).
template <class Pred>
inline void q4_ple_window(const q4_ple_params & pp, int32_t tok, Pred pred, int64_t * ctx) {
    ctx[0]   = tok;
    bool cut = false;
    for (int32_t s = 1; s < pp.ngram; ++s) {
        const int32_t t = cut ? -1 : pred(s);
        cut             = cut || t < 0 || t == pp.eos;
        ctx[s]          = cut ? pp.eos : t;
    }
}

// The table rows of one n-gram context: rows[h] for h < n_heads (q4_ref.cpp:884-895). Throws q4::error when a row
// falls outside the table.
void q4_ple_hash(const q4_ple_params & pp, const int64_t * ctx, uint32_t * rows);

// The rows of the last T cells of `cells` (one step's inputs, already appended): [T][n_heads]. by_order: the step's
// inputs are embedding rows, whose predecessors are found by input order (q4_ref.cpp:870-873).
void q4_ple_rows(const q4_ple_params & pp, const q4_cells & cells, int64_t T, bool by_order, uint32_t * rows);

// The rows a token `tok` would take as the next input of `cells` (at position pos_max() + 1), without appending it:
// what the decode-path prefetch fetches for the sampling candidates (4.10).
void q4_ple_rows_next(const q4_ple_params & pp, const q4_cells & cells, int32_t tok, uint32_t * rows);

// ================================================================================================================
// the step builder

struct q4_step_input {
    int64_t         T      = 0;
    const int32_t * tokens = nullptr;  // T token ids, or
    const float *   embd   = nullptr;  // T embedding rows of n_embd floats
    const int32_t * pos    = nullptr;  // embd: T x 4 (t, y, x, z), required; tokens: T positions, or nullptr: each
                                       // after the last cell
    int32_t         n_out  = 0;        // logits rows wanted
    const int32_t * out    = nullptr;  // their inputs, ascending; nullptr: the last n_out inputs
    const float *   mtp_h  = nullptr;  // hc_dim floats for off_mtp_h (nullptr: zeros)
    int32_t         slot   = 0;
    int32_t         flags  = 0;        // q4_step_mtp, q4_step_repeatable; the builder sets embd and tok_rows
};

struct q4_step_options {
    bool              tok_rows     = false;    // decode token rows on the host into off_embd (3.3)
    bool              tok_raw_ok   = false;    // allow compact raw tok_embd rows in off_embd for GPU decode (T >= 32)
    bool              mtp_tok_rows = false;    // decode separate MTP token rows into off_mtp_embd when mtp_tok_embd != tok_embd
    bool              zero_tail    = true;     // zero trailing padding past T (false for GPU decode hot path)
    bool              ple_prefetch = true;     // fetch and pin a step's PLE rows through the cache before the gather
    q4::thread_pool * pool         = nullptr;  // threads that read missed PLE rows (nullptr: the calling thread)
    int32_t           n_slots      = 0;        // sequence slots of the state block; > 0: build refuses slot >= it
};

class q4_step_builder {
  public:
    // ple: the PLE row cache, or nullptr: every row is decoded straight from the mapped table. The model and the cache
    // must outlive the builder. Throws q4::error for a geometry it cannot plan.
    q4_step_builder(const q4::model & m, int32_t T_cap, bool mtp, const q4_step_options & opt, q4_ple_cache * ple);

    const q4_step_layout & layout() const { return lay_; }
    const q4_rope_params & rope() const { return rp_; }
    const q4_ple_params &  ple() const { return pp_; }

    // Appends the step's inputs to `cells` and writes its record into rec (layout().bytes bytes, 16-byte aligned).
    // With zero_tail=false, compact can pack short steps: use the returned header's offsets for active fields.
    // Throws q4::error, before changing anything, for inputs it cannot place (T out of range, positions out of
    // order, a token outside the vocabulary, a negative slot or one past q4_step_options::n_slots, q4_step_mtp on a
    // builder made without MTP); a later failure (a PLE row outside the table, a cache error) truncates `cells`
    // back before it is rethrown. The PLE cache must have been made over the model's own table (the constructor
    // checks it).
    q4_step build(q4_cells & cells, const q4_step_input & in, uint8_t * rec, bool defer_ple = false,
                  bool compact = false);

    // Decodes the PLE rows computed by build(..., /*defer_ple=*/true) into rec + off_ple.
    // start_ple_async runs the decode on opt_.pool without blocking when possible (returns true if wait_ple_async must
    // be called before reading rec + off_ple; otherwise decodes synchronously and returns false).
    void finish_ple(int64_t T, uint8_t * rec);
    bool start_ple_async(int64_t T, uint8_t * rec);
    void wait_ple_async(int64_t T, uint8_t * rec);
    // Pre-decodes the PLE rows computed by the last build(..., /*defer_ple=*/true) into the builder's
    // small decoded-row cache (e.g. overlapped on CPU while the GPU executes a draft step).
    void predecode_last_ple();

    // One iteration of the MTP draft loop (design 6.4): the record of the draft token `tok` decided at position `pos`
    // by the MTP block, whose memory holds the cells of `mtp_cells` (its size is the record's n0, its positions are
    // where the RoPE rows of the pools the token completes are taken). Writes the header, the token, its position,
    // its RoPE row at (pos, pos, pos, 0), the RoPE rows of the pools it completes at [t, y, x, t] of their first cell,
    // and its logits row (n_out = 1, out = {0}); the areas the record does not use are zeroed. `tok`'s cell is
    // appended to mtp_cells, which the next iteration's pool rows need; a throw before the append leaves it unchanged.
    // With q4_step_options::tok_rows the token's row is decoded from the MTP block's embedding on the host into
    // off_embd and q4_step_tok_rows is set (a table kept on the host, 3.3), as build does for the trunk.
    // The MTP input (off_mtp_h) is not written: a draft step's h is the MTP block's own output hidden state, which
    // stays on the device. flags is masked to q4_step_mtp | q4_step_repeatable, as build does. Throws q4::error for a
    // builder made without MTP (or without room for one input), a token outside the vocabulary, a position that does
    // not come after the memory's last cell, a slot out of range or a misaligned record.
    q4_step build_draft(q4_cells & mtp_cells, int32_t tok, int32_t pos, int32_t slot, int32_t flags, uint8_t * rec);

    // Fetches into the cache the PLE rows of each candidate token as the next input of `cells` (the decode-path
    // prefetch of 4.10: the top candidates, before sampling). Nothing without PLE or without a cache.
    void prefetch_next(const q4_cells & cells, const int32_t * cand, int n_cand);

  private:
    const q4::model &       m_;
    q4_step_options         opt_;
    q4_ple_cache *          ple_ = nullptr;
    q4_step_layout          lay_;
    q4_rope_params          rp_;
    q4_ple_params           pp_;
    q4_ple_table            tab_;    // the model's PLE table (resolved once; data nullptr without PLE)
    q4_ple_prefault         prefault_;  // reads tab_ into the page cache when there is no row cache
    int32_t                 kpool_ = 0;
    std::vector<int32_t>    pin_;    // input positions of the step being built (reused across steps)
    std::vector<uint32_t>   rows_;   // PLE rows of the step being built
    uint32_t                ple_offset_ = 0;  // destination of rows_, including deferred compact steps
    static constexpr size_t k_ple_pre_cap = 1024;
    std::vector<uint32_t>   pre_row_ids_;
    std::vector<float>      pre_row_vals_;
};

// ================================================================================================================
// the per-sequence state block and the KV pages (design 3.6, 3.7, 4.14)

#endif  // !__METAL_VERSION__

constexpr uint64_t q4_none = ~(uint64_t) 0;  // "not on this device"

#if !defined(__METAL_VERSION__)

// One slot of the per-sequence state block on one device (a sequence or a restore point), every part 256-byte
// aligned: per GDN layer the conv window [cd][dc - 1] then the state [Hv][S][S] (row j value dim, column i key dim),
// FP32; the PLE history [D][ple_hist], FP32; per QSA layer the raw indexer keys of the unfinished pool, [kp] rows of
// idim values of the KV type (rounded when written, as llama.cpp's indexer cache holds them: design 3.6, 3.7);
// last_h [D], FP32.
struct q4_state_layout {
    uint64_t              slot_bytes = 0;
    std::vector<uint64_t> conv, ssm;  // per layer (n_layer_all entries; q4_none where not a GDN layer of the device)
    std::vector<uint64_t> pool;       // per layer: the unfinished pool (q4_none where not a QSA layer of the device)
    uint64_t              ple_hist = q4_none;
    uint64_t              last_h   = q4_none;
};

// The layers [il0, il1) of the trunk on a device; last: the device holds the trunk's end (last_h); mtp: and the MTP
// layer (its unfinished pool); kv_type: the KV type (F16, Q8_0 or F32) of the raw keys. Throws q4::error for another
// KV type or an indexer head size Q8_0 cannot hold.
q4_state_layout q4_plan_state(const q4::hparams & hp, int32_t il0, int32_t il1, bool last, bool mtp,
                              uint32_t kv_type);

// One KV page: page_cells cells of every attention layer of the device (and the MTP layer when it is there): K and V
// in separate spans. KVarN packs [group][head][slice] tiles, other formats store [cell][head] rows.
// The QSA indexer uses kv_type independently of the K/V encoding.
struct q4_kv_layout {
    int32_t               page_cells = 0;  // lcm(256, kp)
    uint64_t              page_bytes = 0;
    uint32_t              kv_type    = 1;  // T_F16, T_Q8_0 or T_F32
    std::vector<uint64_t> k_off, v_off;    // per layer (n_layer_all entries; q4_none elsewhere)
    std::vector<uint64_t> kp_off;          // per QSA layer
    std::vector<q4::kv_config> formats;    // effective K/V formats and tail per attention layer
    uint64_t clock_slot_bytes = 0;
    std::vector<uint64_t> clock_off;
    std::vector<q4::kv_clock::layout> clocks;
    uint32_t ring_cells = 0;
    uint64_t ring_slot_bytes = 0;          // separate from page memory, one contiguous region per slot
    std::vector<uint64_t> ring_k_off, ring_v_off;

    uint64_t vram_per_slot(uint64_t pages) const {
        return ring_slot_bytes + (clock_slot_bytes ? clock_slot_bytes : pages * page_bytes);
    }
};

// Throws q4::error for a KV type other than F16, Q8_0 or F32, or a head (or indexer head) size Q8_0 cannot hold.
q4_kv_layout q4_plan_kv(const q4::hparams & hp, int32_t il0, int32_t il1, bool mtp, uint32_t kv_type);

q4_kv_layout q4_plan_kv(const q4::hparams & hp, int32_t il0, int32_t il1, bool mtp, const q4::kv_config & cfg,
                        int64_t n_ctx, int32_t max_append, int32_t resident = 0);

// Bytes of one K or V row of hd values (F16, Q8_0 or F32).
uint64_t q4_kv_row_bytes(uint32_t kv_type, int32_t hd);

// The pages of every sequence slot (3.6): a pool of n_pages pages, and per slot the pages that hold its cells in
// order (page k holds cells [k*page_cells, (k+1)*page_cells)). The table is what q4a_kv::page_tab mirrors on the
// device: [n_slots][max_pages], -1 for no page.
class q4_kv_pages {
  public:
    q4_kv_pages(int32_t n_pages, int32_t page_cells, int32_t n_slots, int32_t max_pages);
    void set_ordered(bool on);  // keep lowest page ids first (Pascal hybrid VRAM+RAM KV only)

    // Pages for cells [0, n_cells) of the slot; false, changing nothing, when the pool or the table is short.
    bool reserve(int32_t slot, int64_t n_cells);
    // Returns the pages past the first n_cells cells to the pool.
    void truncate(int32_t slot, int64_t n_cells);
    // dst gets as many pages as src has (its old ones are returned first); the (src page, dst page) pairs are what the
    // device copies. Throws q4::error when the pool is short.
    std::vector<std::pair<int32_t, int32_t>> copy(int32_t src, int32_t dst);

    const std::vector<int32_t> & table() const { return tab_; }
    int32_t                      page(int32_t slot, int64_t cell) const;  // -1: none
    int32_t                      n_pages(int32_t slot) const;
    int32_t                      n_free() const { return (int32_t) free_.size(); }
    const std::vector<int32_t> & free_list() const { return free_; }  // the pages no slot holds
    int32_t                      page_cells() const { return page_cells_; }
    uint64_t                     version() const { return version_; }  // changes whenever the table does
    // Lend `n_pages` consecutive free pages below `limit` to a borrower: they leave the free list so no slot takes
    // them while it holds them, and `first` receives the run's first page id. False, changing nothing, when no such
    // run exists. The vision tower borrows KV pages this way for its encode room; release_lent hands them back.
    bool lend(int32_t limit, int32_t n_pages, int32_t & first);
    void release_lent(int32_t first, int32_t n_pages);

  private:
    int32_t              page_cells_, n_slots_, max_pages_;
    bool                 ordered_ = false;
    std::vector<int32_t> tab_, count_, free_;
    uint64_t             version_ = 0;
};
#endif  // !__METAL_VERSION__
