// Project Maya - Maya-Core
//
// The compute backend: what the engine process (q4_serve, q4_main) asks of whatever holds the model and runs its
// forward pass. The FP32 CPU reference implements it now (q4_backend_cpu.cpp, over q4_ref); the CUDA, HIP and SYCL
// backends implement the same calls. The engine process never sees tensors, kernels or devices: ids in, logits out.
//
// SEQUENCES. A sequence is one conversation's state, named by a small non-negative id. Its LENGTH is the number of
// inputs it holds (tokens and embedding rows). Its state has two parts:
//   - the part that can be cut back to any length: the full-attention layers' K/V and the indexer's raw keys, one
//     entry per input;
//   - the part that cannot: the Gated DeltaNet convolution and recurrent states, the PLE convolution history and the
//     k-pool block still being filled (its pooled key is a mean over inputs that a cut would remove).
// A token takes the position after the last stored one; an embedding row (a picture's) carries its own four M-RoPE
// components (t, y, x, z) and may repeat the last position (rows of one picture share t).
//
// RESTORE POINTS. Going back to an earlier length needs the uncuttable part as it was at that length: a restore
// point holds it. rp_take() takes one at a sequence's current length; seq_restore() cuts a sequence back to the
// point's length and puts that part back. A restore point is a copy: it does not change when its sequence moves on,
// and it can be restored any number of times, onto its own sequence or onto another one (a seq_copy of it), as long
// as the target still holds the same first `pos` inputs as the sequence the point was taken from. The backend checks
// what it can (the target holds at least `pos` inputs; a backend may check more), the caller guarantees the rest: the
// engine keeps the token history of what it put in each sequence and frees a point once the inputs it was taken over
// are cut away. A point costs the uncuttable part only (fixed in size, whatever the length), on every backend.
// An append that throws has freed the points it took on the way.
//
// BATCHED STEPS. step_batch() appends one input to each of several sequences in one call and gives each its row: what
// several conversations' decode wants (3.4). A backend that runs them in one pass is faster; one that does not keeps
// the bits append() gives, and a conversation's tokens never depend on what runs beside it.
//
// STATE AS BYTES (optional: state_io()). seq_write / seq_read turn a whole sequence state into bytes and back,
// rp_write / rp_read a restore point: what kept conversations on disk are made of (q4_convo). The layout is
// docs/maya-core/STATE.md's, the same for every backend that stores the same K/V type, so a file written on one
// start loads on the next. A read checks everything it can before it changes anything, and throws on bytes that are
// damaged, cut short or another model's: it never trusts a length it has not checked against the bytes it has.
//
// THREADS. One thread at a time drives a backend (the engine's worker); no call is safe against another call. A
// backend may use its own threads inside a call, and calls its progress callback on the calling thread.
//
// ERRORS. A call throws q4::error (q4_gguf.h) with a message for the user. A call that throws on its input checks
// (an unknown sequence, an id outside the vocabulary, no room) has changed nothing. A call that fails part way (out
// of memory, a device fault) leaves the sequences it was working on in an unknown state: the caller clears them.
// Non-finite logits are not an error here: the caller checks the rows it reads (the protocol's `non-finite`).

#pragma once

#include "q4_gguf.h"  // q4::error
#include "q4_sampler.h"  // q4::top_logit

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

class q4_dev_ops;

namespace q4 {

class model;
struct rgb_image;
struct vision_output;

// Per-GPU VRAM breakdown after load, for stdout VRAM lines (serve/gpu_map.py: "What fills the GPU").
struct backend_vram {
    int32_t     dev        = 0;
    std::string pci;              // "0000:01:00.0", or empty ("-")
    bool        integrated = false;
    uint64_t    total      = 0;
    uint64_t    free       = 0;
    uint64_t    weights    = 0;   // dense trunk weights
    uint64_t    kv         = 0;   // KV cache + state slots + raw indexer keys in VRAM
    uint64_t    kv_ram     = 0;   // KV pages / raw indexer keys in pinned RAM
    uint64_t    act        = 0;   // working buffers / scratch / record / logits
    uint64_t    drafter    = 0;   // MTP block weights
    uint64_t    pool       = 0;   // routed expert pool on this device
    uint64_t    slots      = 0;   // routed expert slots on this device
    int32_t     layer_a    = 0;   // first layer (inclusive)
    int32_t     layer_b    = 0;   // end layer (exclusive: [layer_a, layer_b))
    int64_t     ctx        = 0;
};

// What a backend is and holds, for the engine's start lines and INFO keys (docs/maya-core/PROTOCOL.md section 2).
struct backend_info {
    std::string name;                // "cpu", "cuda", "hip", "sycl"
    std::string description;         // one line for the log: the device(s) and the precision
    uint32_t    n_vocab   = 0;       // logits per row
    uint32_t    n_embd    = 0;       // floats per embedding row (seq_input::embd)
    int64_t     n_ctx     = 0;       // inputs one sequence can hold
    int32_t     n_seq_max = 1;       // sequences that can exist at once
    int32_t     n_threads = 0;       // CPU threads it computes with (INFO cpu_threads)
    std::string kv_type;             // what its attention cache stores: "f32", "f16", "q8"
    int32_t     gpus          = 0;   // GPU device count (>0 on GPU backends)
    uint64_t    experts_total = 0;   // routed experts over every trunk MoE layer (INFO experts)
    uint64_t    experts_vram  = 0;   // of those, held in VRAM (INFO expert_slots)
    uint64_t    experts_ram   = 0;   // held in RAM (INFO ram_slots); the rest are read from the SSD
    uint64_t    experts_disk  = 0;   // held only on drive/file (confirmed disk offload)
    uint64_t    experts_vram_bytes = 0;  // total trunk expert bytes resident in VRAM
    uint64_t    experts_ram_bytes  = 0;  // total trunk expert bytes resident in RAM
    uint64_t    experts_draft_ram_bytes = 0;  // draft/MTP expert bytes resident in RAM (separate from trunk)
    uint64_t    experts_file_bytes = 0;  // total trunk expert bytes kept only on drive/file
    uint64_t    experts_tp_sharded = 0;  // distinct logical experts sharded across TP ranks in VRAM
    uint64_t    experts_tp_shard_bytes = 0;   // total GPU shard bytes across TP ranks (disjoint shards)
    uint64_t    experts_tp_replica_bytes = 0; // any replicated expert bytes across TP ranks
    std::vector<backend_vram> vram;      // per-GPU VRAM map emitted before READY
    bool        embd_input         = false;  // append() takes embedding rows (pictures)
    bool        mtp                = false;  // draft() works
    int32_t     verify_window        = 0;      // max inputs of one on-device verify-window append (0: none)
    bool        fast_greedy_argmax   = false;  // append() can return exact greedy argmax IDs without copying full logits
    bool        tree_verify          = false;  // append() supports tree_topo8 causal masks + window_keep_tree()
    int32_t     parallel_draft_block = 0;      // parallel block drafter max drafts (e.g. DFly2.1=7; 0: autoregressive)
};

// Compact up-to-8-node tree topology for Zero-Draft-Tax speculative tree verification.
// Node 0 is always the pending root token (parent[0] = -1, depth[0] = 0).
struct tree_topo8 {
    uint8_t  n          = 0;
    int8_t   parent[8]  = {-1, -1, -1, -1, -1, -1, -1, -1};
    uint8_t  depth[8]   = {};
    uint8_t  anc_mask[8]= {};  // bit j set iff node j is an ancestor of (or equal to) node i
    uint32_t par_packed = 0u;  // 4-bit parent index per node (root encoded as 0xf)

    bool active() const { return n >= 3 && n <= 8; }
};

inline tree_topo8 make_tree_topo8(const int8_t * parent, int n) {
    tree_topo8 t{};
    if (parent == nullptr || n < 3 || n > 8) {
        return t;
    }
    t.n = static_cast<uint8_t>(n);
    for (int i = 0; i < n; ++i) {
        const int p = (i == 0) ? -1 : static_cast<int>(parent[i]);
        t.parent[i] = static_cast<int8_t>(p);
        t.par_packed |= static_cast<uint32_t>(p < 0 ? 0xf : (p & 0xf)) << (i * 4);
        if (i == 0 || p < 0 || p >= i) {
            t.depth[i]    = 0;
            t.anc_mask[i] = static_cast<uint8_t>(1u << i);
        } else {
            t.depth[i]    = static_cast<uint8_t>(t.depth[p] + 1);
            t.anc_mask[i] = static_cast<uint8_t>(t.anc_mask[p] | (1u << i));
        }
    }
    return t;
}

// Top-3 draft candidates and probabilities from a single MTP/DSpark draft step.
struct mtp_step_top3 {
    int32_t id[3] = {-1, -1, -1};
    float   p[3]  = {0.0f, 0.0f, 0.0f};
};

// Memory in use, for the start lines and the STAT tier keys. Byte counts; 0 where it does not apply.
struct backend_memory {
    uint64_t weights       = 0;  // model weights it reads (mapped file pages included)
    uint64_t state_per_seq = 0;  // the uncuttable part of one sequence (fixed)
    uint64_t kv_per_input  = 0;  // what one more input adds to a sequence (K/V, indexer keys, cells)
    uint64_t sequences     = 0;  // every sequence's state as it is now
    uint64_t restore_points = 0; // every restore point held
    uint64_t vram_used     = 0;
    uint64_t ram_used      = 0;
};

// Counters since the backend was made, for the DONE line (fields 9-10) and STAT. Read before and after a request.
struct backend_counters {
    uint64_t expert_hits    = 0;  // expert-cache hits (0 without an expert cache)
    uint64_t expert_lookups = 0;  // expert-cache lookups
    uint64_t inputs         = 0;  // inputs run through the trunk
    uint64_t vram_hits      = 0;  // routed expert selections served from VRAM
    uint64_t vram_lookups   = 0;  // total routed expert selections (VRAM + RAM + file)
    uint64_t ram_fetches    = 0;  // routed expert selections served from RAM
    uint64_t disk_fetches   = 0;  // actual drive-tier expert reads (ring misses)
    uint64_t promotions     = 0;  // experts promoted into VRAM
};

enum class logits_mode : uint8_t {
    none,  // no logits (a prompt chunk before the last)
    last,  // the row of the last input of the call
    all,   // a row for every input of the call (verifying drafts)
};

// One call's input: n tokens, or n embedding rows.
struct seq_input {
    int64_t         n      = 0;
    const int32_t * tokens = nullptr;  // n ids in [0, n_vocab); they take the next positions
    const float *   embd   = nullptr;  // or n rows of n_embd floats (needs backend_info::embd_input)
    // Positions, when the next one is not the answer: after a picture the text continues at a position the picture
    // moved to (M-RoPE), and a prompt read from a prefix that holds a picture needs every later token put where the
    // whole prompt has it. tokens: n positions (t; the other sections are t); embd: n x 4 (t, y, x, z). nullptr for
    // both: tokens continue one after the sequence's last position, embd needs them.
    const int32_t * pos    = nullptr;
};

struct restore_point {
    int32_t  id    = -1;  // the backend's handle: rp_free / seq_restore
    int64_t  pos   = 0;   // the sequence length it was taken at
    uint64_t bytes = 0;   // the memory it holds (0: the backend does not say; the engine counts state_per_seq)
};

// Called after every step of an append (on the calling thread): the inputs of this call appended so far, and n.
// Returning false stops the append there, after a whole step.
using progress_fn = std::function<bool(int64_t done, int64_t n)>;

// --- STEERING (optional: a control vector or a refusal direction) --------------------------------------------
// A direction on the residual stream that a call runs with (docs/maya-core/PARITY.md, rows control-vectors and
// ablation). The engine loads one from a GGUF file (q4_steer.h) once and hands it to the backend with set_steer();
// a request switches it on with append_options::cvec / ::ablate. The table is the same for every backend, so the
// GPU backends apply the same arithmetic in their own kernels:
//   control_vector  after the layer's FFN write, every residual stream h of the token becomes
//                   h += scale * dir  (add), or h -= scale * (h . dir) * dir  (project; dir is unit, scale |d|),
//                   for the layers whose scale is not 0;
//   ablation        each of the layer's two writes y (the attention's output, the FFN's output) becomes
//                   y -= scale * (y . dir) * dir  (dir is unit) before it joins the residual streams, in every layer:
//                   the trunk's first layer's writes too (docs/SETTINGS.md, DeepSeek's --ablate).
// A control vector steers the layers whose `direction.<l>` the file holds, 1 .. n_layer-1 (llama.cpp's format has no
// direction.0). The caller guarantees that a sequence's earlier inputs were read with the same
// setting: the engine's conversation cache is keyed on it (q4_convo).
enum class steer_kind : uint8_t {
    control_vector,
    ablation,
};

struct steer_table {
    steer_kind         kind   = steer_kind::control_vector;
    int32_t            n_embd = 0;      // floats in one direction row
    bool               add    = false;  // control vectors: add the row (h += scale * dir) instead of projecting it
    std::vector<float> dir;             // one row per layer, n_embd floats each: the unit direction or the value
    std::vector<float> scale;           // one per layer: 0 = the layer is not steered
};

struct request_cancelled : public error {
    request_cancelled() : error("request cancelled") {}
};

// Additive lifecycle release outcome for sequence cleanup, separate from ordinary-use seq_len().
enum class seq_release_status : uint8_t {
    freed = 0,         // Sequence handle was freed cleanly with no error.
    freed_with_error,  // Sequence handle was definitely consumed/freed, then teardown reported an error.
    retained_live,     // Sequence handle was NOT freed and remains the same live instance (safe to retry).
    unknown,           // Backend threw without proving whether the handle was consumed (do not blindly retry).
};

struct append_options {
    logits_mode            logits     = logits_mode::last;
    std::vector<float> *   logits_out = nullptr;  // resized to the rows asked for (n_vocab floats each)
    std::vector<int32_t> * argmax_out = nullptr;  // optional greedy argmax per requested row (-1 = non-finite)
    // The verify step's top lists: with top_k in 1 .. 32 and top_out, a backend may give each requested row's top_k
    // best logits (logit descending, id ascending; top_k entries a row) in top_out and leave logits_out empty. It
    // does so only when every logit of those rows is finite. Otherwise logits_out gets the rows and top_out is
    // emptied. A backend without the lists always does the latter.
    int32_t                     top_k   = 0;
    std::vector<q4::top_logit> * top_out = nullptr;
    int64_t              chunk      = 0;        // inputs per step at most (0: the backend's own); a backend may take
                                                // smaller steps, never larger ones
    bool                 cvec          = false; // this call's inputs run with the loaded control vector
    bool                 ablate              = false; // ... with the refusal direction projected out of the writes
    bool                 verify_window       = false; // keep intermediate device state for window_keep()
    tree_topo8           tree;                        // optional tree topology for Zero-Draft-Tax tree verification
    bool                 allow_prefix_attach = true;  // false for cold=1 / no_reuse requests (P2.4)
    // Sequence lengths at which a restore point is wanted, ascending, each above the sequence's length when the call
    // starts and at most its length after it. Steps end at each of them; a point that is not reached (a stop) is
    // not taken.
    std::vector<int64_t> snap_at;
    progress_fn          progress;  // empty: never stops
    // Optional per-request cancel atomic (checked between steps and inside GPU/CPU block loops, H41b).
    const std::atomic<bool> * cancel = nullptr;
};

struct append_result {
    int64_t                    n_done = 0;  // inputs appended: n, or fewer when progress stopped the call
    std::vector<restore_point> snaps;       // the restore points taken (in snap_at order)
};

// One decode plan per distinct sequence. Inputs and output vectors live through append_batch().
struct append_entry {
    int32_t        seq = -1;
    seq_input      in;
    append_options opt;
};

// One entry of a batched step: the next input of one sequence, and the logits it wants back.
struct step_input {
    int32_t              seq        = -1;      // an existing sequence
    int32_t              token      = 0;       // one input appended to it (a decode step: one token)
    std::vector<float> * logits_out = nullptr; // resized to n_vocab floats: the row of that input
    bool                 cvec       = false;   // this entry's input runs with the loaded control vector
    bool                 ablate     = false;   // ... with the refusal direction projected out (append_options::ablate):
                                               // each entry is its own conversation, so a batch may mix the settings
};

class backend {
  public:
    virtual ~backend() = default;

    virtual const backend_info & info() const = 0;
    virtual std::vector<std::string> device_info() const { return {}; }
    virtual std::string capture_stat() const { return {}; }
    virtual backend_memory       memory() const = 0;
    virtual backend_counters     counters() const = 0;
    // Optional GPU device ops + head device index for GPU-resident co-located drafters (e.g. DFlash2).
    virtual ::q4_dev_ops *       dev_ops(int & dev_out) {
        dev_out = 0;
        return nullptr;
    }

    // --- sequences ----------------------------------------------------------------------------------------------
    // A new empty sequence, its id. Throws when n_seq_max sequences exist.
    virtual int32_t seq_new() = 0;
    // Frees a sequence; its id may be given out again. Restore points taken from it stay valid as copies.
    virtual void    seq_free(int32_t seq) = 0;
    // Empties a sequence (length 0), keeping its id.
    virtual void    seq_clear(int32_t seq) = 0;
    // dst (an existing sequence) becomes a copy of src: the same inputs and state. src == dst does nothing.
    virtual void    seq_copy(int32_t src, int32_t dst) = 0;
    // The inputs the sequence holds.
    virtual int64_t seq_len(int32_t seq) const = 0;

    // --- cross-slot shared prefix pool (optional; Unified Cache Phase 3) ----------------------------------------
    // True when this backend shares immutable prefix blocks + Q4RF checkpoints across concurrent slots.
    virtual bool prefix_sharing_enabled() const { return false; }
    // Attempts to attach a shared immutable prefix of `tokens[0 .. count)` (strictly shorter than `count`)
    // plus its matching Q4RF recurrent checkpoint onto an empty sequence `seq`.
    // Returns the number of shared prefix tokens attached (0 on miss or unsupported).
    virtual int64_t seq_attach_shared_prefix(int32_t seq, const int32_t * tokens, int64_t count,
                                             bool cvec = false, bool ablate = false) {
        (void) seq;
        (void) tokens;
        (void) count;
        (void) cvec;
        (void) ablate;
        return 0;
    }

    // --- input --------------------------------------------------------------------------------------------------
    // Appends in.n inputs to seq in steps, calling opt.progress after each, taking the restore points of
    // opt.snap_at on the way, and writes the logits asked for into opt.logits_out (when the call completes: after a
    // stop the rows are not written). Throws (changing nothing) when seq + in.n would hold more than n_ctx inputs, an
    // id is outside the vocabulary, or the input is malformed. On a stop the sequence holds exactly the inputs of the
    // completed steps: n_done of them.
    virtual append_result append(int32_t seq, const seq_input & in, const append_options & opt) = 0;

    // Whether several sequences can keep their verification windows open across appends.
    virtual bool grouped_verify() const { return false; }

    // Each entry owns its outputs. On failure clear the affected sequences as for step_batch().
    virtual void append_batch(const std::vector<append_entry> & entries) {
        for (const auto & e : entries) {
            if (e.opt.progress || !e.opt.snap_at.empty() ||
                (entries.size() > 1 && e.opt.verify_window && !grouped_verify())) {
                throw error("append_batch: unsupported progress, restore points or shared verify window");
            }
        }
        for (const auto & e : entries) {
            append(e.seq, e.in, e.opt);
        }
    }

    // --- a batched step ------------------------------------------------------------------------------------------
    // One input (a token) appended to each of several sequences and each one's last row of logits, in one call: what
    // the engine's several conversations (--parallel) step with. The default appends them one after another through
    // append() (with each entry's own steering setting), so a backend that does not batch gives exactly the rows
    // append() gives. A backend that runs them in one
    // pass must give every sequence the same logits: a conversation's tokens do not depend on the others it runs
    // beside (the engine's promise to the server). Throws as append() does; the sequences already appended stay
    // appended (the caller clears the ones it cannot trust). An entry with seq < 0 or a logits_out that is null is
    // skipped.
    virtual void step_batch(const std::vector<step_input> & in) {
        for (const step_input & s : in) {
            if (s.seq < 0 || s.logits_out == nullptr) {
                continue;
            }
            seq_input one;
            one.n      = 1;
            one.tokens = &s.token;
            append_options ao;
            ao.logits     = logits_mode::last;
            ao.logits_out = s.logits_out;
            ao.cvec       = s.cvec;
            ao.ablate     = s.ablate;
            append(s.seq, one, ao);
        }
    }

    // --- restore points -----------------------------------------------------------------------------------------
    // A restore point at seq's current length (> 0).
    virtual restore_point rp_take(int32_t seq) = 0;
    // Frees a restore point. An unknown id is ignored.
    virtual void          rp_free(int32_t rp) = 0;
    // Cuts seq back to the point's length and puts back the state the point holds. seq must hold at least that
    // many inputs, the first of them the same as when the point was taken (the caller's part of the contract).
    virtual void          seq_restore(int32_t seq, int32_t rp) = 0;

    // Cuts seq back to `len` inside the active verify window of its last append(..., verify_window=true),
    // restoring the uncuttable state on the device without a host restore point or re-reading kept inputs.
    virtual void          window_keep(int32_t seq, int64_t len) {
        (void) seq;
        (void) len;
        throw error("this backend does not support a verify window");
    }

    // Compacts the active verify window along the accepted tree path `kept_nodes[0..n_kept-1]`
    // (root-to-leaf node indices) and sets the sequence length to `len`.
    virtual void          window_keep_tree(int32_t seq, const int32_t * kept_nodes, int32_t n_kept, int64_t len) {
        (void) kept_nodes;
        (void) n_kept;
        window_keep(seq, len);
    }

    // --- steering (optional) ------------------------------------------------------------------------------------
    // True when this backend applies a steer_table of that kind (set_steer and append_options).
    virtual bool steering(steer_kind kind) const {
        (void) kind;
        return false;
    }
    // Holds the table for the calls whose append_options ask for it; replaces the one of its kind. Throws q4::error
    // (changing nothing) on a table the backend cannot use: a size that is not the model's, a row count that is not
    // the layer count.
    virtual void set_steer(const steer_table & table) {
        (void) table;
        throw error("this backend does not steer the residual stream");
    }
    // Forgets the table of that kind (a later call that asks for it appends without it).
    virtual void clear_steer(steer_kind kind) { (void) kind; }

    // --- drafting (optional) ------------------------------------------------------------------------------------
    // The model's own MTP head (backend_info::mtp): up to n_max greedy draft tokens that follow `last` (the token
    // written after seq's inputs, not yet appended), stopping early when the top token's probability is below p_min.
    // Leaves seq as it was. Returns the number of drafts written to out. Without MTP: 0.
    virtual int32_t draft(int32_t seq, int32_t last, int32_t n_max, float p_min, std::vector<int32_t> & out) {
        (void) seq;
        (void) last;
        (void) n_max;
        (void) p_min;
        out.clear();
        return 0;
    }

    // True when the backend supports a native GPU speculative greedy loop (e.g. Inkling-2 GGUF DSpark)
    // independent of backend_info::mtp.
    virtual bool has_native_spec() const { return false; }

    // Optional native GPU speculative greedy loop (e.g. Inkling-2 DSpark) that runs propose+verify
    // end-to-end on device. Default returns false so standard spec_decoder / plain decode runs.
    virtual bool run_native_spec_greedy(int32_t seq, int32_t first_tok, int64_t max_new,
                                        const uint8_t * end_mask, std::vector<int32_t> & out,
                                        std::string & stats_line) {
        (void) seq;
        (void) first_tok;
        (void) max_new;
        (void) end_mask;
        (void) out;
        (void) stats_line;
        return false;
    }

    // --- state as bytes (optional; docs/maya-core/STATE.md) ------------------------------------------------------
    // True when the four calls below work.
    virtual bool state_io() const { return false; }
    // Appends seq's whole state (both parts) to out.
    virtual void seq_write(int32_t seq, std::vector<uint8_t> & out) const {
        (void) seq;
        (void) out;
        throw error("this backend does not write a sequence's state to bytes");
    }
    // seq (an existing sequence) becomes the state the bytes hold. Throws, leaving seq as it was, on bytes that are
    // damaged, cut short, another model's or another K/V type's, or that hold more than n_ctx inputs.
    virtual void seq_read(int32_t seq, const uint8_t * data, size_t n) {
        (void) seq;
        (void) data;
        (void) n;
        throw error("this backend does not read a sequence's state from bytes");
    }
    // Appends a restore point to out.
    virtual void rp_write(int32_t rp, std::vector<uint8_t> & out) const {
        (void) rp;
        (void) out;
        throw error("this backend does not write a restore point to bytes");
    }
    // A new restore point from bytes (rp_free it as any other). Throws on bytes that are damaged or another model's.
    // It belongs to the sequence it was written from: the caller restores it only onto a sequence that holds that
    // sequence's first `pos` inputs (one loaded with seq_read from the same file).
    virtual restore_point rp_read(const uint8_t * data, size_t n) {
        (void) data;
        (void) n;
        throw error("this backend does not read a restore point from bytes");
    }

    // What a restore point taken at length `pos` will hold, for a caller that makes room before it asks for one
    // (append_options::snap_at takes the points inside the call). Default: the uncuttable part.
    virtual uint64_t rp_bytes_at(int64_t pos) const {
        (void) pos;
        return memory().state_per_seq;
    }

    // draft(), and each draft's confidence: p_out[i] is the probability the head gave its top token at draft i (as
    // it measures it for p_min). A backend that does not say leaves p_out empty; the engine then applies p_min
    // through this call alone and no cumulative cut.
    virtual int32_t draft_p(int32_t seq, int32_t last, int32_t n_max, float p_min, std::vector<int32_t> & out,
                            std::vector<float> & p_out) {
        p_out.clear();
        return draft(seq, last, n_max, p_min, out);
    }

    // Like draft_p(), plus per-step top-3 candidates/probabilities for Zero-Draft-Tax tree
    // speculative decoding without extra draft forward passes. Default falls back to draft_p().
    virtual int32_t draft_p_tree(int32_t seq, int32_t last, int32_t n_max, float p_min,
                                 std::vector<int32_t> & out, std::vector<float> & p_out,
                                 std::vector<mtp_step_top3> & top3) {
        top3.clear();
        const int32_t n = draft_p(seq, last, n_max, p_min, out, p_out);
        top3.resize(out.size());
        for (size_t i = 0; i < out.size(); ++i) {
            top3[i].id[0] = out[i];
            top3[i].p[0]  = (i < p_out.size()) ? p_out[i] : 1.0f;
        }
        return n;
    }

    // The row a sampled drafter draws from, one head step at a time: the MTP block's logits for `last` (n_vocab
    // values) and the head's confidence in the row's top token (the measure draft() applies p_min to). `first`:
    // `last` is the pending token and the row follows the trunk's last hidden state; else `last` is the draft drawn
    // before it and the row follows that step's hidden state. False when the backend has no head or does not give
    // the row. A request with a sample (temperature above 0) turns each row into the draft's distribution q with the
    // request's own sampler, so that its verify step can accept with min(1, p / q) and, on a reject, resample from
    // max(0, p - q) (q4_draft.h). Without the rows such a request drafts a point mass, as a greedy one does.
    virtual bool draft_row(int32_t seq, int32_t last, bool first, std::vector<float> & row, float & p_top) {
        (void) seq;
        (void) last;
        (void) first;
        row.clear();
        p_top = 0.0f;
        return false;
    }

    // --- taps (optional): what a trained drafter reads --------------------------------------------------------------
    // The inputs of trunk layers, each as the mean of its HC streams (n_embd floats an input: llama.cpp's
    // t_layer_inp). tap_layers() names the layers to keep them for (empty: none) and returns false when the backend
    // has no tap; from then on every append keeps the rows of its inputs, and tap_read() gives those of seq's last
    // append: for each tapped layer in the order given, one row per input of that call. No drafter that reads them
    // ships yet; the calls keep the place for one.
    virtual bool tap_layers(const std::vector<int32_t> & layers) {
        (void) layers;
        return false;
    }
    virtual bool tap_read(int32_t seq, std::vector<float> & out) {
        (void) seq;
        out.clear();
        return false;
    }

    // Enable mixed HC taps on an empty, single-slot target. Replaces tap_layers().
    // Read [first, seq_len) in token, layer (20,24,28,32,36), embedding order.
    // Only the last 2048 inputs are available. External prefix loads and deep
    // rewinds can leave gaps; false means the drafter must skip that prefix.
    virtual bool dflash_taps() { return false; }
    virtual bool dflash_read(int32_t, int64_t, std::vector<float> & out) {
        out.clear();
        return false;
    }

    // --- vision VRAM lending & live GPU mmproj encoder (optional: VLEND / VRECLAIM / #2215) ----------------------
    // Non-zero when the backend supports on-demand VRAM lending for a vision encoder (INFO vision_lend=<cap>).
    virtual uint64_t vision_lend_cap() const { return 0; }
    virtual uint64_t vision_lend(uint64_t requested_bytes) {
        (void) requested_bytes;
        return 0;
    }
    virtual uint64_t vision_reclaim(uint64_t requested_bytes) {
        (void) requested_bytes;
        return 0;
    }
    // Optional GPU mmproj vision encoder wired through q4_dev_ops + VisionLender (0 idle VRAM).
    // Returns true when encoded into `out` (check vision_last_encode_used_gpu() for actual GPU vs CPU path);
    // false falls back to caller's CPU vision_tower.
    virtual bool vision_encode_image(const rgb_image & picture, int32_t p0, vision_output & out,
                                     const std::atomic<bool> * cancel = nullptr) {
        (void) picture;
        (void) p0;
        (void) out;
        (void) cancel;
        return false;
    }
    // --- additive sequence lifecycle virtuals (appended at end to preserve prior vtable slots) ------------------
    // Additive generation/lifetime token for a live sequence handle (0 = untracked).
    // Remains queryable during cleanup even when ordinary use (seq_len/append) is blocked on a marked handle.
    virtual uint64_t seq_lifetime_id(int32_t seq) const noexcept {
        (void) seq;
        return 0u;
    }
    // Additive lifecycle release reporting explicit consumption status without relying on ordinary-use seq_len().
    // When expected_lifetime != 0 and tracked, a reused numeric ID with a different lifetime is never double-freed.
    virtual seq_release_status seq_free_checked(int32_t seq, uint64_t expected_lifetime = 0u,
                                                std::string * err_out = nullptr) noexcept {
        if (err_out) err_out->clear();
        try {
            if (expected_lifetime != 0u) {
                const uint64_t cur_gen = seq_lifetime_id(seq);
                if (cur_gen != 0u && cur_gen != expected_lifetime) {
                    return seq_release_status::freed;
                }
            }
            seq_free(seq);
            return seq_release_status::freed;
        } catch (const std::exception & e) {
            if (err_out) {
                try {
                    *err_out = (e.what() && *e.what()) ? std::string(e.what()) : std::string("seq_free failed");
                } catch (...) {
                }
            }
            const uint64_t cur_gen = seq_lifetime_id(seq);
            if (expected_lifetime != 0u && cur_gen != 0u) {
                return (cur_gen == expected_lifetime) ? seq_release_status::retained_live
                                                      : seq_release_status::freed_with_error;
            }
            try {
                (void) seq_len(seq);
                return seq_release_status::retained_live;
            } catch (...) {
                return seq_release_status::unknown;
            }
        } catch (...) {
            if (err_out) {
                try {
                    *err_out = "unknown exception during seq_free";
                } catch (...) {
                }
            }
            const uint64_t cur_gen = seq_lifetime_id(seq);
            if (expected_lifetime != 0u && cur_gen != 0u) {
                return (cur_gen == expected_lifetime) ? seq_release_status::retained_live
                                                      : seq_release_status::freed_with_error;
            }
            try {
                (void) seq_len(seq);
                return seq_release_status::retained_live;
            } catch (...) {
                return seq_release_status::unknown;
            }
        }
    }
    virtual bool vision_last_encode_used_gpu() const { return false; }
};

// --- the backends ----------------------------------------------------------------------------------------------

struct cpu_backend_options {
    int      n_threads       = 0;     // 0: std::thread::hardware_concurrency()
    int64_t  n_ctx           = 4096;  // inputs a sequence may hold
    int32_t  n_seq_max       = 4;     // sequences at once
    uint32_t n_ubatch        = 512;   // inputs per forward micro-batch
    bool     mtp             = false; // run the MTP block alongside (needed for draft(); costs a block per input)
    int32_t  verify_window   = 0;     // opt-in per-slot verify window size (>=2 enables window_keep)
    bool     per_slot_verify = false; // opt-in grouped_verify() for multi-conv batched MTP verify (#2238/#2240)
};

// The FP32 CPU reference (q4_ref) as a backend: the correctness baseline, slow on a big model. Its restore points
// hold the uncuttable part (q4_ref's seq_save_fixed); seq_restore cuts the K/V back and puts that part in. It writes
// its state to bytes (state_io). The model must outlive the backend. Throws q4::error when the model cannot run on it.
std::unique_ptr<backend> make_cpu_backend(const model & m, const cpu_backend_options & opt);

}  // namespace q4
