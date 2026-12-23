// Project Maya - qwen4moe
//
// The compute backend: what the engine process (nc_serve, nc_main) asks of whatever holds the model and runs its
// forward pass. The FP32 CPU reference implements it now (nc_backend_cpu.cpp, over nc_ref); the CUDA, HIP and SYCL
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
// rp_write / rp_read a restore point: what kept conversations on disk are made of (nc_convo). The layout is
// docs/qwen4moe/STATE.md's, the same for every backend that stores the same K/V type, so a file written on one
// start loads on the next. A read checks everything it can before it changes anything, and throws on bytes that are
// damaged, cut short or another model's: it never trusts a length it has not checked against the bytes it has.
//
// THREADS. One thread at a time drives a backend (the engine's worker); no call is safe against another call. A
// backend may use its own threads inside a call, and calls its progress callback on the calling thread.
//
// ERRORS. A call throws nc::error (nc_gguf.h) with a message for the user. A call that throws on its input checks
// (an unknown sequence, an id outside the vocabulary, no room) has changed nothing. A call that fails part way (out
// of memory, a device fault) leaves the sequences it was working on in an unknown state: the caller clears them.
// Non-finite logits are not an error here: the caller checks the rows it reads (the protocol's `non-finite`).

#pragma once

#include "nc_gguf.h"  // nc::error
#include "nc_sampler.h"  // nc::top_logit

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace nc {

class model;

// What a backend is and holds, for the engine's start lines and INFO keys (docs/qwen4moe/PROTOCOL.md section 2).
struct backend_info {
    std::string name;                // "cpu", "cuda", "hip", "sycl"
    std::string description;         // one line for the log: the device(s) and the precision
    uint32_t    n_vocab   = 0;       // logits per row
    uint32_t    n_embd    = 0;       // floats per embedding row (seq_input::embd)
    int64_t     n_ctx     = 0;       // inputs one sequence can hold
    int32_t     n_seq_max = 1;       // sequences that can exist at once
    int32_t     n_threads = 0;       // CPU threads it computes with (INFO cpu_threads)
    std::string kv_type;             // what its attention cache stores: "f32", "f16", "q8"
    uint64_t    experts_total = 0;   // routed experts over every trunk MoE layer (INFO experts)
    uint64_t    experts_vram  = 0;   // of those, held in VRAM (INFO expert_slots)
    uint64_t    experts_ram   = 0;   // held in RAM (INFO ram_slots); the rest are read from the SSD
    bool        embd_input         = false;  // append() takes embedding rows (pictures)
    bool        mtp                = false;  // draft() works
    int32_t     verify_window      = 0;      // max inputs of one on-device verify-window append (0: none)
    int32_t     step_rows          = 0;      // max inputs of one step_batch() that has drafts (step_input::more; 0: none)
    bool        fast_greedy_argmax = false;  // append() can return exact greedy argmax IDs without copying full logits
    int64_t     preferred_prefill_chunk = 0; // optional larger prefill chunk requested by backend (0: use default)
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
    uint64_t experts_vram_bytes = 0;  // routed-expert bytes in VRAM (for STAT vram_gb)
    uint64_t experts_ram_bytes  = 0;  // routed-expert bytes in RAM (for STAT ram_gb)
    uint64_t experts_ssd_bytes  = 0;  // routed-expert bytes on SSD only (for STAT disk_gb)
};

// Counters since the backend was made, for the DONE line (fields 9-10) and STAT. Read before and after a request.
struct backend_counters {
    uint64_t expert_hits     = 0;  // routed-expert VRAM hits
    uint64_t expert_lookups  = 0;  // total routed-expert lookups
    uint64_t expert_ram_hits = 0;  // routed experts served from RAM (CPU lane or PCIe)
    uint64_t expert_ssd_hits = 0;  // routed experts staged from SSD/file
    uint64_t expert_promos   = 0;  // routed experts promoted into VRAM
    uint64_t inputs          = 0;  // inputs run through the trunk

    // Accumulate only the intervals during which this sequence ran.
    void add_delta(const backend_counters & before, const backend_counters & after) {
        expert_hits     += after.expert_hits     - before.expert_hits;
        expert_lookups  += after.expert_lookups  - before.expert_lookups;
        expert_ram_hits += after.expert_ram_hits - before.expert_ram_hits;
        expert_ssd_hits += after.expert_ssd_hits - before.expert_ssd_hits;
        expert_promos   += after.expert_promos   - before.expert_promos;
        inputs          += after.inputs          - before.inputs;
    }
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
// A direction on the residual stream that a call runs with (docs/qwen4moe/PARITY.md, rows control-vectors and
// ablation). The engine loads one from a GGUF file (nc_steer.h) once and hands it to the backend with set_steer();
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
// setting: the engine's conversation cache is keyed on it (nc_convo).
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

struct append_options {
    logits_mode            logits     = logits_mode::last;
    std::vector<float> *   logits_out = nullptr;  // resized to the rows asked for (n_vocab floats each)
    std::vector<int32_t> * argmax_out = nullptr;  // optional greedy argmax per requested row (-1 = non-finite)
    // The verify step's top lists: with top_k in 1 .. 32 and top_out, a backend may give each requested row's top_k
    // best logits (logit descending, id ascending; top_k entries a row) in top_out and leave logits_out empty. It
    // does so only when every logit of those rows is finite. Otherwise logits_out gets the rows and top_out is
    // emptied. A backend without the lists always does the latter.
    int32_t                     top_k   = 0;
    std::vector<nc::top_logit> * top_out = nullptr;
    // Compact GPU nucleus summary per requested row (exact for top_k <= 64, top_p, min_p when covered).
    // When covered and finite, backend fills nucleus_out and leaves logits_out empty; otherwise logits_out gets the rows.
    bool                          want_nucleus  = false;
    int32_t                       nucleus_top_k = 0;
    float                         nucleus_top_p = 1.0f;
    float                         nucleus_min_p = 0.0f;
    std::vector<nc::top_nucleus> * nucleus_out  = nullptr;
    int64_t              chunk      = 0;        // inputs per step at most (0: the backend's own); a backend may take
                                                // smaller steps, never larger ones
    bool                 cvec          = false; // this call's inputs run with the loaded control vector
    bool                 ablate        = false; // ... with the refusal direction projected out of the writes
    bool                 verify_window = false; // keep intermediate device state for window_keep()
    // Sequence lengths at which a restore point is wanted, ascending, each above the sequence's length when the call
    // starts and at most its length after it. Steps end at each of them; a point that is not reached (a stop) is
    // not taken.
    std::vector<int64_t> snap_at;
    progress_fn          progress;  // empty: never stops
};

struct append_result {
    int64_t                    n_done = 0;  // inputs appended: n, or fewer when progress stopped the call
    std::vector<restore_point> snaps;       // the restore points taken (in snap_at order)
};

// One entry of a batched prefill: a contiguous span of one sequence's next inputs, packed with the other
// entries into a single forward pass (the weights are read once for the whole packed batch, not once per
// span). Each span updates only its own sequence: its cuttable K/V entries land at its own positions and
// its uncuttable recurrent state advances over exactly its span, in order. pos, when given, is the spans'
// explicit positions (as seq_input::pos); nullptr continues each sequence at its current length. A backend
// that cannot pack spans returns prefill_batch_rows() == 0 and the engine keeps the serial append() loop.
struct prefill_span_input {
    int32_t              seq         = -1;      // an existing sequence
    const int32_t *      tokens      = nullptr; // n ids in [0, n_vocab)
    int64_t              n           = 0;       // the span's length (> 0)
    const int32_t *      pos         = nullptr; // n explicit positions, or nullptr to continue the sequence
    std::vector<float> * logits_out  = nullptr; // when want_logits: resized to n_vocab (or n*n_vocab if all_logits)
    bool                 want_logits = false;   // the caller wants the row of the span's last input
    bool                 all_logits  = false;   // when want_logits: return all n rows (for batched speculative verify)
    bool                 cvec        = false;   // this span's inputs run with the loaded control vector
    bool                 ablate      = false;   // ... with the refusal direction projected out
};

// One entry of a batched step: the next input of one sequence, and the logits it wants back.
struct step_input {
    int32_t              seq        = -1;      // an existing sequence
    int32_t              token      = 0;       // one input appended to it (a decode step: one token)
    std::vector<float> * logits_out = nullptr; // resized to n_vocab floats: the row of that input
    // Optional: the row's most likely tokens (append_options::nucleus_out). ok = true when the backend filled it for
    // the cut below; logits_out is then left empty. Otherwise logits_out has the row. Set ok = false before the call.
    top_nucleus *        nucleus_out   = nullptr;
    int32_t              nucleus_top_k = 0;
    float                nucleus_top_p = 1.0f;
    float                nucleus_min_p = 0.0f;
    // Optional: n_more drafts that follow `token` in the same step, a row each (with backend_info::step_rows > 0).
    // *n_done says how many inputs ran: all 1 + n_more, or only `token`. nucleus_out and argmax_out then point to an
    // entry per row, and logits_out gets all the rows or none. After more than one: window_keep() before the next call.
    const int32_t *      more       = nullptr;
    int32_t              n_more     = 0;
    int32_t *            n_done     = nullptr;
    int32_t *            argmax_out = nullptr; // optional: if set for all slots in a TP step_batch, GPU argmax skips logits D2H (-2 on non-finite)
    bool                 cvec       = false;   // this entry's input runs with the loaded control vector
    bool                 ablate     = false;   // ... with the refusal direction projected out (append_options::ablate):
                                               // each entry is its own conversation, so a batch may mix the settings
    backend_counters *   usage      = nullptr; // optional: add the counters of this entry alone
};

class backend {
  public:
    virtual ~backend() = default;

    virtual const backend_info & info() const = 0;
    virtual backend_memory       memory() const = 0;
    virtual backend_counters     counters() const = 0;
    // True while the backend may still read mapped GGUF pages from the nc::model it was created with.
    // Backends that copied every weight they need out of the file mappings return false so the caller
    // can safely call model::release_file_mappings() to drop mapped pages from the working set / RSS.
    virtual bool                 needs_file_mappings() const { return true; }
    // Per-GPU VRAM breakdown lines ("VRAM dev=... pci=... total=... free=... weights=... kv=... pool=...")
    // for the Monitor's "What fills the GPU" map (serve/gpu_map.py). Empty on CPU backends.
    virtual std::vector<std::string> vram_report(int64_t /*ctx*/) const { return {}; }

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

    // --- input --------------------------------------------------------------------------------------------------
    // Appends in.n inputs to seq in steps, calling opt.progress after each, taking the restore points of
    // opt.snap_at on the way, and writes the logits asked for into opt.logits_out (when the call completes: after a
    // stop the rows are not written). Throws (changing nothing) when seq + in.n would hold more than n_ctx inputs, an
    // id is outside the vocabulary, or the input is malformed. On a stop the sequence holds exactly the inputs of the
    // completed steps: n_done of them.
    virtual append_result append(int32_t seq, const seq_input & in, const append_options & opt) = 0;

    // --- a batched prefill --------------------------------------------------------------------------------------
    // The most packed rows (all spans' tokens together) one step_prefill_batch call may hold, 0 when this
    // backend cannot pack spans into one pass. The engine caps its packing budget at this and otherwise
    // prefills serially through append(), one span at a time.
    virtual int64_t prefill_batch_rows() const { return 0; }
    // Appends every span to its own sequence in one packed forward pass: the spans' tokens form one batch
    // of rows (weights read once), each span's rows update only its own sequence's state at its own
    // positions, and a span that asked for logits gets the row of its last input. The default appends the
    // spans one after another through append() (each entry's own steering), so a backend that does not pack
    // gives exactly the rows append() gives. Throws as append() does; spans already appended stay appended
    // (the caller clears the ones it cannot trust). An entry with seq < 0, no tokens or n <= 0 is skipped
    // by the default; a packing backend validates up front and falls back to the default on anything it
    // cannot reproduce exactly.
    virtual void step_prefill_batch(const std::vector<prefill_span_input> & in) {
        for (const prefill_span_input & s : in) {
            if (s.seq < 0 || s.tokens == nullptr || s.n <= 0) {
                continue;
            }
            seq_input one;
            one.n      = s.n;
            one.tokens = s.tokens;
            one.pos    = s.pos;
            append_options ao;
            ao.logits     = s.want_logits ? (s.all_logits ? logits_mode::all : logits_mode::last) : logits_mode::none;
            ao.logits_out = s.want_logits ? s.logits_out : nullptr;
            ao.cvec       = s.cvec;
            ao.ablate     = s.ablate;
            ao.chunk      = s.n;
            append(s.seq, one, ao);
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
            if (s.n_done != nullptr) {
                *s.n_done = 1;
            }
            std::vector<top_nucleus> nuc;
            if (s.nucleus_out != nullptr) {
                ao.want_nucleus  = true;
                ao.nucleus_out   = &nuc;
                ao.nucleus_top_k = s.nucleus_top_k;
                ao.nucleus_top_p = s.nucleus_top_p;
                ao.nucleus_min_p = s.nucleus_min_p;
                s.logits_out->clear();
            }
            const backend_counters before = s.usage ? counters() : backend_counters();
            append(s.seq, one, ao);
            if (nuc.size() == 1u) {
                *s.nucleus_out = nuc[0];
            }
            if (s.usage) {
                s.usage->add_delta(before, counters());
            }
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

    // dst (an existing sequence) becomes the first inputs of src that the restore point covers, in the state the point
    // holds; src keeps going as it was. The point must be one of src's, src's length at least the point's.
    virtual void          seq_fork(int32_t src, int32_t dst, int32_t rp) {
        seq_copy(src, dst);
        seq_restore(dst, rp);
    }

    // Cuts seq back to `len` inside the active verify window of its last append(..., verify_window=true),
    // restoring the uncuttable state on the device without a host restore point or re-reading kept inputs.
    virtual void          window_keep(int32_t seq, int64_t len) {
        (void) seq;
        (void) len;
        throw error("this backend does not support a verify window");
    }

    // --- steering (optional) ------------------------------------------------------------------------------------
    // True when this backend applies a steer_table of that kind (set_steer and append_options).
    virtual bool steering(steer_kind kind) const {
        (void) kind;
        return false;
    }
    // Holds the table for the calls whose append_options ask for it; replaces the one of its kind. Throws nc::error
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

    // --- state as bytes (optional; docs/qwen4moe/STATE.md) ------------------------------------------------------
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

    // The row a sampled drafter draws from, one head step at a time: the MTP block's logits for `last` (n_vocab
    // values) and the head's confidence in the row's top token (the measure draft() applies p_min to). `first`:
    // `last` is the pending token and the row follows the trunk's last hidden state; else `last` is the draft drawn
    // before it and the row follows that step's hidden state. False when the backend has no head or does not give
    // the row. A request with a sample (temperature above 0) turns each row into the draft's distribution q with the
    // request's own sampler, so that its verify step can accept with min(1, p / q) and, on a reject, resample from
    // max(0, p - q) (nc_draft.h). Without the rows such a request drafts a point mass, as a greedy one does.
    virtual bool draft_row(int32_t seq, int32_t last, bool first, std::vector<float> & row, float & p_top) {
        (void) seq;
        (void) last;
        (void) first;
        row.clear();
        p_top = 0.0f;
        return false;
    }
    // Compact GPU nucleus summary of one MTP draft row (same contract as draft_row, without copying n_vocab logits).
    virtual bool draft_nucleus(int32_t seq, int32_t last, bool first, top_nucleus & out, float & p_top) {
        (void) seq;
        (void) last;
        (void) first;
        out.ok = false;
        out.n  = 0;
        p_top  = 0.0f;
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

    // True when the last seq_append paid a one-time warmup cost (e.g. CUDA/HIP graph capture & instantiation)
    // so adaptive draft timing skips recording that spike as steady-state verify latency.
    virtual bool last_step_warmup() const { return false; }
};

// --- the backends ----------------------------------------------------------------------------------------------

struct cpu_backend_options {
    int         n_threads = 0;     // 0: physical cores
    int64_t     n_ctx     = 4096;  // inputs a sequence may hold
    int32_t     n_seq_max = 4;     // sequences at once
    uint32_t    n_ubatch  = 512;   // inputs per forward micro-batch
    bool        mtp       = false; // enable MTP drafter when the model has one
    std::string kv        = "f32"; // "auto", "f32", "f16" or "q8"
};

// The FP32 CPU reference (nc_ref) as a backend: the correctness baseline, slow on a big model. Its restore points
// hold the uncuttable part (nc_ref's seq_save_fixed); seq_restore cuts the K/V back and puts that part in. It writes
// its state to bytes (state_io). The model must outlive the backend. Throws nc::error when the model cannot run on it.
std::unique_ptr<backend> make_cpu_backend(const model & m, const cpu_backend_options & opt);

}  // namespace nc
