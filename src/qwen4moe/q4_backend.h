// Project Maya - qwen4moe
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
// docs/qwen4moe/STATE.md's, the same for every backend that stores the same K/V type, so a file written on one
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

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace q4 {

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
    bool        embd_input    = false;  // append() takes embedding rows (pictures)
    bool        mtp           = false;  // draft() works
    bool        kv_streaming  = false;  // sliding VRAM window + pinned RAM backing for older KV pages
    int64_t     kv_resident   = 0;      // positions kept in VRAM per sequence when kv_streaming is true
    uint64_t    kv_host_bytes = 0;      // pinned host RAM bytes backing streamed KV pages
    bool        direct_io     = false;  // O_DIRECT / unbuffered SSD reads active for drive-tier experts
    bool        hot_cache     = false;  // dynamic hot-cache runtime expert promotion active
    bool        fast_offload  = false;  // zero-copy CPU RPC hides RAM-expert miss latency during decode
    std::string host_gpu;               // GPU identity for calibration host key (empty on CPU)
    std::string host_driver;            // GPU driver version for calibration host key (empty on CPU)
    float       pcie_share    = 1.0f;   // fraction of non-VRAM experts fetched via PCIe (rest on CPU lane)
    int         tp            = 1;      // tensor parallel world size (1: off, >1: sharded across tp GPUs)
    int32_t     verify_window = 0;      // max inputs of one on-device verify-window append (0: none)
};

// Memory in use, for the start lines and the STAT tier keys. Byte counts; 0 where it does not apply.
struct backend_memory {
    uint64_t weights            = 0;  // model weights it reads (mapped file pages included)
    uint64_t state_per_seq      = 0;  // the uncuttable part of one sequence (fixed)
    uint64_t kv_per_input       = 0;  // what one more input adds to a sequence (K/V, indexer keys, cells)
    uint64_t sequences          = 0;  // every sequence's state as it is now
    uint64_t restore_points     = 0;  // every restore point held
    uint64_t vram_used          = 0;
    uint64_t ram_used           = 0;
    uint64_t experts_vram_bytes = 0;  // routed trunk experts in VRAM (including helper GPUs)
    uint64_t experts_ram_bytes  = 0;  // routed trunk experts in pinned RAM
    uint64_t experts_disk_bytes = 0;  // routed trunk experts on the SSD only
};

// Per-GPU memory breakdown at startup, for the Monitor's "What fills the GPU" map (serve/gpu_map.py: VRAM lines).
struct backend_vram {
    int         dev     = 0;
    std::string pci;
    uint64_t    total   = 0;
    uint64_t    free    = 0;
    uint64_t    weights = 0;  // dense trunk weights + head
    uint64_t    kv      = 0;  // KV cache pages + recurrent state + restore points + indexer keys on device
    uint64_t    kv_ram  = 0;  // KV cache pages pinned in host RAM
    uint64_t    act     = 0;  // working activation buffers, step record, logits, scratch
    uint64_t    drafter = 0;  // MTP block weights on device
    uint64_t    pool    = 0;  // primary routed trunk expert pool in VRAM
    uint64_t    helper  = 0;  // helper GPU routed expert pool
    int64_t     slots   = 0;  // routed trunk experts held on this device
    int64_t     ctx     = 0;  // max context length
    int         l0      = -1; // first trunk layer on this device (half-open [l0, l1); -1: helper-only)
    int         l1      = -1;
    int         tp_n    = 0;  // tensor parallel world size (>1: this GPU is a TP rank)
};

// Counters since the backend was made, for the DONE line (fields 9-10) and STAT. Read before and after a request.
struct backend_counters {
    uint64_t expert_hits    = 0;  // drive-ring hits (0 without a drive tier)
    uint64_t expert_lookups = 0;  // drive-ring lookups
    uint64_t inputs         = 0;  // inputs run through the trunk
    uint64_t routed_vram    = 0;  // routed trunk expert selections served from VRAM / helper GPU
    uint64_t routed_ram     = 0;  // routed trunk expert selections served from pinned RAM
    uint64_t routed_disk    = 0;  // routed trunk expert selections served from the model file (drive tier)
    uint64_t routed_promo   = 0;  // routed expert promotions into VRAM
    uint64_t routed_cpu     = 0;  // routed trunk expert selections computed on the CPU lane (hybrid split)
    uint64_t routed_total() const { return routed_vram + routed_ram + routed_disk; }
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

struct append_options {
    logits_mode            logits     = logits_mode::last;
    std::vector<float> *   logits_out = nullptr;  // resized to the rows asked for (n_vocab floats each)
    std::vector<int32_t> * greedy_out = nullptr;  // optional GPU argmax ids (one per out row, -1 if non-finite)
    int64_t              chunk      = 0;        // inputs per step at most (0: the backend's own); a backend may take
                                                // smaller steps, never larger ones
    bool                 cvec          = false; // this call's inputs run with the loaded control vector
    bool                 ablate        = false; // ... with the refusal direction projected out of the writes
    float                pcie_frac     = -1.0f; // >= 0: override PCIe share for non-VRAM experts (0..1; < 0: default)
    bool                 spec_verify   = false; // speculative verify call: backend saves per-token state for verify_commit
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
};

class backend {
  public:
    virtual ~backend() = default;

    virtual const backend_info &      info() const     = 0;
    virtual backend_memory            memory() const   = 0;
    virtual backend_counters          counters() const = 0;
    virtual std::vector<backend_vram> vram_report() const { return {}; }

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
    // Updates the default PCIe/CPU expert split fraction at runtime (used by startup GPU calibration).
    virtual void set_pcie_share(float frac) { (void) frac; }

    // A restore point at seq's current length (> 0).
    virtual restore_point rp_take(int32_t seq) = 0;
    // Frees a restore point. An unknown id is ignored.
    virtual void          rp_free(int32_t rp) = 0;
    // Cuts seq back to the point's length and puts back the state the point holds. seq must hold at least that
    // many inputs, the first of them the same as when the point was taken (the caller's part of the contract).
    virtual void          seq_restore(int32_t seq, int32_t rp) = 0;
    // Fast speculative verify: when true, append(..., spec_verify=true) saves recurrent snapshots so
    // verify_commit(seq, keep) settles seq to len0 + keep without full-model rollback replay.
    virtual bool          supports_fast_verify() const { return false; }
    virtual void          verify_commit(int32_t seq, int32_t keep) {
        (void) seq;
        (void) keep;
    }
    // GPU argmax + finite check (append_options::greedy_out): avoids copying full n_vocab logits rows on pure greedy.
    virtual bool          supports_greedy_out() const { return false; }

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

    // Same as draft_p(), except the first n_free drafts are kept regardless of p_min and later steps stop early on
    // p < p_min (avoiding wasted MTP steps once confidence drops below p_min). When p_min_first >= 0, step 0 uses
    // p_min_first as its keep floor while still stopping before step 1 if p < p_min.
    virtual int32_t draft_p_free(int32_t seq, int32_t last, int32_t n_max, int32_t n_free, float p_min,
                                 std::vector<int32_t> & out, std::vector<float> & p_out,
                                 float p_min_first = -1.0f) {
        const bool    soft0 = n_free == 0 && p_min_first >= 0.0f && p_min_first < p_min;
        const float   ask   = n_free > 0 ? 0.0f : (soft0 ? p_min_first : p_min);
        const int32_t n     = draft_p(seq, last, n_max, ask, out, p_out);
        if ((n_free > 0 || soft0) && p_out.size() >= out.size()) {
            const size_t start = n_free > 0 ? (size_t) n_free : 1u;
            for (size_t i = start; i < out.size(); ++i) {
                if (p_out[i] < p_min) {
                    out.resize(i);
                    p_out.resize(i);
                    return (int32_t) i;
                }
            }
            if (soft0 && out.size() > 1 && p_out[0] < p_min) {
                out.resize(1);
                p_out.resize(1);
                return 1;
            }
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
};

// --- the backends ----------------------------------------------------------------------------------------------

struct cpu_backend_options {
    int      n_threads = 0;     // 0: std::thread::hardware_concurrency()
    int64_t  n_ctx     = 4096;  // inputs a sequence may hold
    int32_t  n_seq_max = 4;     // sequences at once
    uint32_t n_ubatch  = 512;   // inputs per forward micro-batch
    bool     mtp       = false; // run the MTP block alongside (needed for draft(); costs a block per input)
};

// The FP32 CPU reference (q4_ref) as a backend: the correctness baseline, slow on a big model. Its restore points
// hold the uncuttable part (q4_ref's seq_save_fixed); seq_restore cuts the K/V back and puts that part in. It writes
// its state to bytes (state_io). The model must outlive the backend. Throws q4::error when the model cannot run on it.
std::unique_ptr<backend> make_cpu_backend(const model & m, const cpu_backend_options & opt);

}  // namespace q4
