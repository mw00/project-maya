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
#include <map>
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

// One entry of a batched step: the next input of one sequence, and the logits it wants back.
struct step_input {
    int32_t              seq        = -1;      // an existing sequence
    int32_t              token      = 0;       // one input appended to it (a decode step: one token)
    std::vector<float> * logits_out = nullptr; // resized to n_vocab floats: the row of that input
    bool                 cvec       = false;   // this entry's input runs with the loaded control vector
    bool                 ablate     = false;   // ... with the refusal direction projected out (append_options::ablate):
                                               // each entry is its own conversation, so a batch may mix the settings
    backend_counters *   usage      = nullptr; // optional: add the counters of this entry alone
    // the compact nucleus summary instead of the row, with append_options' contract: when the summary
    // covers the entry's top_k / top_p / min_p and the row is finite, nucleus_out gets one summary and logits_out is
    // left empty; otherwise logits_out gets the row (and nucleus_out stays empty).
    bool                           want_nucleus  = false;
    int32_t                        nucleus_top_k = 0;
    float                          nucleus_top_p = 1.0f;
    float                          nucleus_min_p = 0.0f;
    std::vector<nc::top_nucleus> * nucleus_out   = nullptr;
    // batched drafting (MAYA_NC_BATCH_DRAFT): the entry appends `token` and then the n_more tokens at `more` (the
    // drafts proposed to follow it) and wants a row for each: append(..., logits_mode::all) of those 1 + n_more
    // inputs. logits_out then gets 1 + n_more rows (nucleus_out 1 + n_more summaries: all of the entry's rows or
    // none). With verify_window (append_options::verify_window: 2 .. backend_info::verify_window inputs),
    // window_keep(seq, len) cuts the sequence back inside the entry's inputs afterwards; the caller makes every
    // entry's window_keep before the next call that appends. Without it the caller holds a restore point.
    const int32_t *                more          = nullptr;
    int32_t                        n_more        = 0;
    bool                           verify_window = false;
    // The caller drafts for this sequence: a backend whose MTP head catches up on appended inputs may leave that
    // for the sequence's next draft (one pass with it) or its next append, as it does after a verify window's
    // append. A hint: nothing the caller reads changes.
    bool                           mtp_later     = false;
};

// One conversation's chain of MTP drafts in a batched draft (backend::draft_batch): what draft_p() takes and gives,
// or - with `pick` - the steps of draft_nucleus().
struct draft_chain {
    int32_t seq   = -1;    // an existing sequence that holds inputs (seq < 0 or n_max <= 0: the entry is skipped)
    int32_t last  = 0;     // the token written after its inputs, not yet appended: the drafts follow it
    int32_t n_max = 0;     // drafts wanted at most
    float   p_min = 0.0f;  // without pick: the chain ends before the first draft whose confidence is below it
    // Without pick, the head's top token at every step (draft_p): the drafts and their confidences.
    std::vector<int32_t> tokens;
    std::vector<float>   p;
    // With pick (a request with a sample): after step i the backend hands the head's row as a nucleus summary
    // (draft_nucleus's; nullptr when it has none for this step) and the head's confidence in the row's top token;
    // pick returns the token the next step follows, or a negative value to end the chain. The caller keeps what
    // it drew; tokens and p stay empty.
    std::function<int32_t(int32_t step, const top_nucleus * row, float p_top)> pick;
    int32_t steps = 0;     // out: head steps the backend ran for this chain (0: it does not say)
};

// Batch graph compositions (MAYA_NC_BATCH_GRAPH_WIN): a backend that replays a batched step as a captured graph
// keeps one graph for each composition of a step - its conversations in row order and each one's rows. The host
// bookkeeping of that is here, so that it is tested without a GPU (tests/nemochonk/test_batch_draft.cpp).
//
// A composition's key: two words a conversation, in row order - the conversation (any id that names it for as long
// as its graphs live) and bd_comp_word() of its rows.
inline uint64_t bd_comp_word(int rows, bool window) {
    return (uint64_t) (uint32_t) rows | ((uint64_t) (window ? 1 : 0) << 32);
}
inline bool bd_comp_holds(const std::vector<uint64_t> & key, uint64_t conv) {
    for (size_t i = 0; i + 1 < key.size(); i += 2) {
        if (key[i] == conv) { return true; }
    }
    return false;
}
// The canonical row order of a step's entries: ascending sequence id (entries of one sequence keep their order).
// The callers' order moves on every round (the turn that plans first), which would make a composition of every
// rotation; a row's result does not depend on its place in the step, so the step may run in this order.
// order[i]: the entry that takes place i.
inline void bd_canon_order(const int32_t * seq, size_t n, std::vector<uint32_t> & order) {
    order.resize(n);
    for (size_t i = 0; i < n; ++i) { order[i] = (uint32_t) i; }
    for (size_t i = 1; i < n; ++i) {   // (insertion sort: a handful of entries, stable)
        const uint32_t x = order[i];
        size_t         j = i;
        for (; j > 0 && seq[order[j - 1]] > seq[x]; --j) { order[j] = order[j - 1]; }
        order[j] = x;
    }
}
// The compositions `convs` conversations in a fixed order can make with 1 .. rows_max rows each and at most `cap`
// rows in all (4 conversations, 3 rows, a cap of 8: 50; with the callers' four turn orders: four times that).
inline int bd_comp_sets(int convs, int cap, int rows_max) {
    if (convs <= 0) { return cap >= 0 ? 1 : 0; }
    int n = 0;
    for (int r = 1; r <= rows_max && r <= cap; ++r) { n += bd_comp_sets(convs - 1, cap - r, rows_max); }
    return n;
}
// A capture costs some steps' worth of what a replay saves, so a composition is captured when it comes back:
// note() counts a sighting of a composition that has no graph and says whether it has now been seen `after` times
// (after <= 1: at once). Bounded: past kMax compositions the counts start again.
struct bd_comp_seen {
    static constexpr size_t kMax = 2048;
    std::map<std::vector<uint64_t>, uint32_t> n;
    bool note(const std::vector<uint64_t> & key, int after) {
        if (after <= 1) { return true; }
        auto it = n.find(key);
        if (it == n.end()) {
            if (n.size() >= kMax) { n.clear(); }
            it = n.emplace(key, 0u).first;
        }
        if (it->second < (uint32_t) after) { ++it->second; }
        return it->second >= (uint32_t) after;
    }
    void drop(uint64_t conv) {   // a conversation is gone (or its caches moved): its compositions start again
        for (auto it = n.begin(); it != n.end(); ) {
            if (bd_comp_holds(it->first, conv)) { it = n.erase(it); } else { ++it; }
        }
    }
    void clear() { n.clear(); }
};

// The sequence offsets a tensor-parallel pass sets aside for an attention layer's selection broadcasts, rounded up to an
// even count. The P2P all-reduce picks its buffer slot by its offset's parity, and two all-reduces in a row must not
// share a slot: a GPU still summing the first would read the second's rows.
inline uint32_t ar_bc_reserve(uint32_t n) { return n + (n & 1u); }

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
    // prefix share: dst becomes a copy of src's first `len` inputs (src holds at least len), its
    // uncuttable part left as it is until the caller's seq_restore(dst, rp) with a point at `len` taken over src's
    // first len inputs. The default copies all of src (the seq_restore then cuts it back); a backend that can copy
    // fewer rows does.
    virtual void    seq_copy_prefix(int32_t src, int32_t dst, int64_t len) {
        (void) len;
        seq_copy(src, dst);
    }
    // The inputs the sequence holds.
    virtual int64_t seq_len(int32_t seq) const = 0;

    // --- input --------------------------------------------------------------------------------------------------
    // Appends in.n inputs to seq in steps, calling opt.progress after each, taking the restore points of
    // opt.snap_at on the way, and writes the logits asked for into opt.logits_out (when the call completes: after a
    // stop the rows are not written). Throws (changing nothing) when seq + in.n would hold more than n_ctx inputs, an
    // id is outside the vocabulary, or the input is malformed. On a stop the sequence holds exactly the inputs of the
    // completed steps: n_done of them.
    virtual append_result append(int32_t seq, const seq_input & in, const append_options & opt) = 0;

    // --- a batched step ------------------------------------------------------------------------------------------
    // One input (a token) appended to each of several sequences and each one's last row of logits, in one call: what
    // the engine's several conversations (--parallel) step with. The default appends them one after another through
    // append() (with each entry's own steering setting), so a backend that does not batch gives exactly the rows
    // append() gives. A backend that runs them in one
    // pass must give every sequence the same logits: a conversation's tokens do not depend on the others it runs
    // beside (the engine's promise to the server). Throws as append() does; the sequences already appended stay
    // appended (the caller clears the ones it cannot trust). An entry with seq < 0 or a logits_out that is null is
    // skipped. An entry with n_more > 0 appends its token and the drafts after it (step_input::more); the verify
    // windows of one call hold at most info().verify_window rows together, and all of them stay open until the
    // caller's window_keep calls.
    virtual void step_batch(const std::vector<step_input> & in) {
        for (const step_input & s : in) {
            if (s.seq < 0 || s.logits_out == nullptr) {
                continue;
            }
            seq_input            one;
            std::vector<int32_t> win;
            one.n      = 1;
            one.tokens = &s.token;
            append_options ao;
            ao.logits     = logits_mode::last;
            if (s.n_more > 0 && s.more != nullptr) {   // a token and its drafts: the single path's append
                win.reserve((size_t) s.n_more + 1);
                win.push_back(s.token);
                win.insert(win.end(), s.more, s.more + s.n_more);
                one.n            = (int64_t) win.size();
                one.tokens       = win.data();
                ao.logits        = logits_mode::all;
                ao.verify_window = s.verify_window;
            }
            ao.logits_out = s.logits_out;
            ao.cvec       = s.cvec;
            ao.ablate     = s.ablate;
            const backend_counters before = s.usage ? counters() : backend_counters();
            if (s.want_nucleus && s.nucleus_out) {   // what the single path asks for
                ao.want_nucleus  = true;
                ao.nucleus_top_k = s.nucleus_top_k;
                ao.nucleus_top_p = s.nucleus_top_p;
                ao.nucleus_min_p = s.nucleus_min_p;
                ao.nucleus_out   = s.nucleus_out;
            }
            append(s.seq, one, ao);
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

    // --- index pool (optional; this change) ------------------------------------------------------------------
    // A backend that pages a sequence's indexer cache between VRAM and host RAM. These only move rows between tiers:
    // a sequence's tokens never depend on where its rows are, and none of them refuses or fails for lack of room.
    // Moves seq's index rows to the host tier (a conversation that will sit idle).
    virtual void seq_idx_evict(int32_t seq) { (void) seq; }
    // Brings seq's index rows back to VRAM, taking blocks from idle sequences when the pool is full (admission).
    virtual void seq_idx_restore(int32_t seq) { (void) seq; }
    // The share of seq's index rows in VRAM (1 without a pool).
    virtual double seq_idx_resident(int32_t seq) const { (void) seq; return 1.0; }
    // One line about the pool for logs, empty without one.
    virtual std::string idx_pool_info() const { return {}; }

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

    // --- batched MTP drafting (MAYA_NC_BATCH_DRAFT=mtp) ----------------------------------------------------------------
    // Several conversations' draft chains in one call: every entry gets what draft_p() (without pick) or a loop
    // of draft_nucleus() steps (with pick) gives it alone, and every sequence is left as those calls leave it. The
    // default runs them one after another through those calls, so a backend that does not batch gives exactly their
    // drafts. A backend that runs the chains' steps together (one pass of the head a depth for all of them) must
    // give each chain the drafts it gets alone, up to the rounding of a batched pass: a draft is only ever a
    // proposal, the verify step decides every token. It may run a chain without pick to n_max steps and cut it at
    // p_min afterwards. Throws as draft_p() does; the sequences are then left without drafts' rows.
    virtual void draft_batch(std::vector<draft_chain> & chains) {
        for (draft_chain & c : chains) {
            c.tokens.clear();
            c.p.clear();
            c.steps = 0;
            if (c.seq < 0 || c.n_max <= 0) {
                continue;
            }
            if (!c.pick) {
                draft_p(c.seq, c.last, c.n_max, c.p_min, c.tokens, c.p);
                continue;
            }
            int32_t tok = c.last;
            for (int32_t i = 0; i < c.n_max && tok >= 0; ++i) {
                top_nucleus tn;
                float       p_top = 0.0f;
                const bool  ok    = draft_nucleus(c.seq, tok, i == 0, tn, p_top);
                tok               = c.pick(i, ok ? &tn : nullptr, p_top);
            }
        }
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
