// Project Maya - qwen4moe
//
// The FP32 CPU reference forward pass of the Qwen4 MoE model (architecture "qwen4exp"): the correctness baseline of
// the engine (docs/QWEN4MOE_PLAN.md, step 3) and the parity reference of the GPU kernels.
//
// Specification: llama.cpp PR #33626 (commit c1ba741d), MIT - src/models/qwen4exp.cpp (graph, graph_mtp),
// src/llama-memory-hybrid-idx.cpp (QSA k-pools), src/llama-kv-cache.cpp (n-gram predecessors, M-RoPE cells),
// src/llama-graph.cpp (attention, MoE), common/speculative.cpp (draft-mtp) and the ggml CPU operators they use.
// The code is written for this engine; the arithmetic follows the specification operation by operation:
//   - every activation is FP32; weights of any GGUF type are decoded to FP32 rows (q4_quant) and dotted in FP32.
//     ggml converts the activations of a non-F32 weight to its vec_dot type (F16, BF16, Q8_0, Q8_K), so llama.cpp
//     and this engine agree to about 1e-5 only on F32 weights; on other types they differ by that rounding.
//   - RMS norms, softmax normalisers and row sums accumulate in double, as the ggml CPU operators do.
//   - the K/V cache is FP32 by default (ref_options.kv_type = T_F32). T_F16 and T_Q8_0 round K, V and the QSA
//     indexer keys (raw and pooled) through that type when they are written, as llama.cpp stores them; the
//     attention itself stays FP32 (llama.cpp's flash-attention and non-flash-attention paths do not).
//   - expert selection (std::sort) and QSA block selection (std::partial_sort, then the swap of the first two) use
//     the comparators of ggml on index arrays laid out as llama.cpp lays them out for one sequence, so exact ties
//     resolve the same way with the same standard library.
//
// Model in one paragraph: hc parallel residual streams (hyper-connections) replace the layer norms; each block mixes
// the streams down to one input (hc_mix), runs a gated DeltaNet (linear attention) or a QSA full-attention layer,
// scatters the output back (hc_combine), then does the same around a MoE FFN with a gated shared expert. One linear
// layer adds a PLE n-gram hash embedding with a gated, dilated causal convolution. QSA attends to the top-k blocks
// of compress_ratio cells, scored by a ReLU indexer against mean-pooled keys, plus the incomplete tail. The output
// norm is a final stream mixer. The MTP block predicts one token further from (embedding, previous hidden state).
//
// Sequences: each one keeps its own cells (token, M-RoPE position), the K/V and indexer keys of every QSA layer,
// the convolution and DeltaNet states of every linear layer, the PLE convolution history, the last hc-wide hidden
// state, and, when MTP is on, the MTP block's own cells and caches. A sequence is processed in micro-batches of
// at most n_ubatch tokens, as llama.cpp processes a batch of one sequence.
//
// Positions: a token at position p is placed at the M-RoPE position [p, p, p, 0] (t, y, x, z), as llama.cpp
// expands a text position. Embedding rows (pictures) carry their four components explicitly, in that same input
// order; a file whose rope.section_order is "zyxt" feeds them to the rotary sections as [z, y, x, t], as llama.cpp
// does. Positions must not decrease within a sequence; a token must come after the last stored position, an
// embedding row may repeat it (as llama.cpp allows for M-RoPE). Text after a picture needs explicit positions: mtmd
// advances the next text position by max(nx, ny) after an image chunk, not by one; a token span without positions
// (and mtp_draft) continue at the last stored t + 1. Rows that share a position are ranked by arrival, which is
// llama.cpp's (pos, cell index) order for a fresh single-sequence cache (the oracle runs use fresh contexts).
//
// Threads: matrix products are split over output rows, attention over heads, the experts over their rows; every
// output element is computed by one thread in a fixed order, so the results do not depend on the thread count.

#pragma once

#include "q4_backend.h"  // steer_table
#include "q4_model.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace q4 {

struct ref_options {
    int      n_threads = 0;    // 0: std::thread::hardware_concurrency()
    uint32_t n_ubatch  = 512;  // tokens per micro-batch of a sequence
    bool     mtp       = false;  // run the MTP block over every forwarded token, so that mtp_draft can be used
    // round the activations of every weight's dot product as llama.cpp's CPU backend does (its vec_dot_type):
    // BF16 -> BF16; Q8_0, Q4_0, Q5_0, IQ4_NL, MXFP4, NVFP4 -> Q8_0; Q4_1, Q5_1 -> Q8_1; K-quants, IQ1-IQ4 -> Q8_K;
    // F32, F16 and F8_E4M3 keep FP32 activations. Off: the plain FP32 reference.
    bool     act_round = false;
    // [cpu lane] matrix products and routed experts through the CPU kernel lane (cpu/q4_cpu.h): weights read in their
    // block formats, activations rounded to 8 bits for quantized weights (F32/F16/BF16 weights: the same bits as
    // without it). Off here, so that the reference stays the plain FP32 path; the CPU backend turns it on.
    // MAYA_Q4_CPU_LANE=off turns it off everywhere, MAYA_Q4_REF_LANE=1 on everywhere.
    bool     cpu_lane  = false;
    // The K/V cache type: T_F32 (the plain reference), T_F16 or T_Q8_0. K, V and the QSA indexer keys (raw and
    // pooled) are rounded through it when they are written, as llama.cpp stores them (docs/qwen4moe/GPU_DESIGN.md
    // 3.6 and 4.0); with T_F32 the stored values stay FP32. Any other type throws.
    uint32_t kv_type   = T_F32;
};

// One named activation, reported as llama.cpp's eval callback (llama_context_params.cb_eval) sees it: the name
// is "name-il" for a block (il = layer index, the MTP block is il = n_layer) or "name" for the model input and
// head; the data is in ggml order (ne[0] contiguous) and holds every row of one micro-batch of one sequence.
// When a llama.cpp tensor is given two names, the later one is used (the head mixer's hc_mixed is "result_norm",
// the second hc_combine of a block is "l_last-il", attention's kqv_out is "attn_pregate-il"), as in its dumps.
// Names that llama.cpp gives to several tensors (norm-il, hc_norm-il, Kcur-il, ...) are reported once per tensor,
// in the order of the specification's graph. Index tensors (ffn_moe_topk, indexer_top_k, ...) are reported as
// floats. Tensors laid out over cache cells (kq_soft_max, indexer_sel, indexer_k, indexer_score) cover the cells
// of the sequence only; llama.cpp pads them to its cache size.
struct ref_tensor {
    const char *  name = nullptr;
    const float * data = nullptr;
    int64_t       ne[4] = {1, 1, 1, 1};
    int32_t       seq  = -1;  // the sequence of the micro-batch
};
using ref_dump_fn = std::function<void(const ref_tensor &)>;
// The wide residual entering trunk layer il (before its PLE), T rows of hc streams of n_embd floats, for the
// sequence seq: what llama.cpp's t_layer_inp is the stream mean of (set_layer_tap).
using ref_layer_fn = std::function<void(int32_t seq, int32_t il, const float * res, int64_t T)>;

enum class ref_logits { none, last, all };

// One span of input for one sequence: n tokens, or n embedding rows of n_embd floats.
struct ref_span {
    int32_t         seq    = 0;
    int64_t         n      = 0;
    const int32_t * tokens = nullptr;  // n token ids, or
    const float *   embd   = nullptr;  // n x n_embd floats (a picture's patch embeddings, ...)
    // tokens: n positions, or nullptr to continue one after the last stored position
    // embd:   n x 4 positions (t, y, x, z per row), required
    const int32_t * pos    = nullptr;
    ref_logits      logits = ref_logits::last;
};

struct ref_output {
    // per span, in call order: the logits of its output rows (n_out x n_vocab): every row for ref_logits::all,
    // the last row for ref_logits::last, none for ref_logits::none
    std::vector<std::vector<float>> logits;
};

// One QSA block selection: a token of seq (rank = its index in the sequence) in QSA layer il sees the complete pools
// 0 .. n_visible-1 with the scores `score`; `picked` holds the engine's top n_top in ggml_top_k's order (entries
// >= n_visible are not visible and not kept). See ref_engine::set_qsa_select.
struct ref_qsa_step {
    int             il        = 0;
    int32_t         seq       = -1;
    int64_t         rank      = 0;
    int32_t         pos       = 0;  // the token's position (t)
    int64_t         n_visible = 0;
    int64_t         n_top     = 0;
    const float *   score     = nullptr;  // n_visible scores
    const int32_t * picked    = nullptr;  // n_top pool indices
};
// Return true with `pools` filled (each < n_visible) to keep those pools instead of the engine's picks.
using ref_qsa_fn = std::function<bool(const ref_qsa_step & step, std::vector<int32_t> & pools)>;

// One MoE expert selection: a token of seq at position pos in layer il (the MTP block is il = n_layer); `probs` holds
// its n_expert selection probabilities (the router softmax, with the group mask when the file has groups), `picked`
// the engine's n_used experts in ggml_argsort's order. See ref_engine::set_moe_select.
struct ref_moe_step {
    int             il       = 0;
    int32_t         seq      = -1;
    int32_t         pos      = 0;
    int64_t         n_expert = 0;
    int64_t         n_used   = 0;
    const float *   probs    = nullptr;  // n_expert values
    const int32_t * picked   = nullptr;  // n_used expert ids
};
// Return true with `experts` filled (n_used distinct ids, each < n_expert) to use those experts instead.
using ref_moe_fn = std::function<bool(const ref_moe_step & step, std::vector<int32_t> & experts)>;

// Result of an MTP draft: up to n_max greedy tokens after id_last.
struct ref_draft {
    std::vector<int32_t>            tokens;
    std::vector<float>              p_top;   // probability of each drafted token among the top 10 (as draft-mtp)
    std::vector<std::vector<float>> logits;  // the MTP logits of each step, when asked for
};

class ref_engine {
public:
    // The model must outlive the engine. Throws q4::error when the model or the options cannot be run.
    explicit ref_engine(const model & m, const ref_options & opt = {});
    ~ref_engine();

    ref_engine(const ref_engine &) = delete;
    ref_engine & operator=(const ref_engine &) = delete;

    const model &   mdl() const;
    const hparams & hp() const;
    uint32_t        n_vocab() const;
    uint32_t        n_embd() const;
    uint32_t        hc_dim() const;  // width of the hidden state the MTP block reads
    bool            mtp_enabled() const;
    int             n_threads() const;

    // --- sequences ---------------------------------------------------------------------------------------------
    // ids are small non-negative integers; a new sequence takes the lowest free id (0, 1, ... on a fresh engine)
    int32_t seq_new();
    void    seq_free(int32_t seq);
    void    seq_clear(int32_t seq);                // forget every token, keep the id
    void    seq_copy(int32_t src, int32_t dst);    // dst (an existing sequence) becomes a copy of src
    bool    seq_exists(int32_t seq) const;
    int64_t seq_n_tokens(int32_t seq) const;
    int32_t seq_pos_max(int32_t seq) const;        // -1 for an empty sequence

    // The whole state of a sequence as bytes (format of this engine, tied to the model's geometry), and back.
    std::vector<uint8_t> seq_save(int32_t seq) const;
    void                 seq_load(int32_t seq, const void * data, size_t n_bytes);

    // The part of that state that cannot be cut back to a shorter length, as bytes: every linear layer's convolution
    // window and DeltaNet state, the PLE convolution window and the last hidden state (the MTP block's pending row),
    // with the number of inputs they were saved at. Fixed in size, whatever the length.
    std::vector<uint8_t> seq_save_fixed(int32_t seq) const;
    // The number of inputs such bytes were saved at, after checking them whole. Throws q4::error on bytes that are
    // damaged, cut short or another model's.
    int64_t              fixed_n_tokens(const void * data, size_t n_bytes) const;
    // Cuts seq back to that number of inputs (cells, K/V, raw indexer keys, the pooled keys of the blocks still
    // complete; the MTP block's too) and puts the saved part back. seq must hold at least that many inputs, the first
    // of them the ones the bytes were saved over (not checked: the caller's part). Throws, changing nothing, on bytes
    // that are damaged or another model's, or when seq is shorter.
    void                 seq_cut_load(int32_t seq, const void * data, size_t n_bytes);

    // --- forward -----------------------------------------------------------------------------------------------
    // Runs the spans in order (spans of one sequence in their order; sequences do not interact). Throws q4::error
    // on bad input, before any state changes when the error is found in the input checks. With `cvec` / `ablate`
    // the call's own inputs are steered (set_steer's tables; see q4_backend.h and q4_steer.h): the caller
    // guarantees that the sequence's earlier inputs were read with the same setting.
    void forward(const std::vector<ref_span> & spans, ref_output * out = nullptr, bool cvec = false,
                 bool ablate = false);

    // convenience: tokens of one sequence, returns the logits of the requested rows
    std::vector<float> forward_tokens(int32_t seq, const std::vector<int32_t> & tokens,
                                      ref_logits logits = ref_logits::last, bool cvec = false,
                                      bool ablate = false);

    // --- residual steering (q4_backend.h's steer_table, q4_steer.h) --------------------------------------------
    // Holds the table of its kind for the forwards that ask for it (forward's cvec / ablate); replaces the one
    // held. Throws q4::error (changing nothing) on a table that does not fit the model. The MTP block is never
    // steered: it proposes tokens and the main layers check them.
    void set_steer(const steer_table & t);
    void clear_steer(steer_kind kind);
    bool has_steer(steer_kind kind) const;

    // The hc-wide hidden state (h_nextn, hc_dim floats) of the last forwarded token of seq: the h the MTP block
    // pairs with the next token. Zeros for an empty sequence, as draft-mtp starts.
    std::vector<float> last_hidden(int32_t seq) const;

    // --- MTP (options.mtp) -------------------------------------------------------------------------------------
    // One MTP decode of `token` at `pos` with hidden state h (hc_dim floats), appended to the sequence's MTP block:
    // writes the n_vocab logits and the block's own output hidden state (hc_dim floats, the next step's h).
    // The next forward of the sequence drops these cells again (the MTP block keeps one cell per target token).
    void mtp_step(int32_t seq, int32_t token, int32_t pos, const float * h, float * logits, float * h_out);
    // Removes the MTP cells at positions >= pos (draft-mtp keeps the MTP cache at the target's length).
    void mtp_rollback(int32_t seq, int32_t pos);
    // Greedy draft as llama.cpp's draft-mtp: step 0 decodes id_last at seq_pos_max(seq) + 1 with last_hidden(seq),
    // step i the token of step i-1 at the next position with the h of step i-1; it stops after n_max tokens or when
    // the top token's probability among the top 10 is below p_min. The MTP cache is rolled back afterwards.
    ref_draft mtp_draft(int32_t seq, int32_t id_last, int n_max, float p_min = 0.0f, bool keep_logits = false);

    // --- dumps -------------------------------------------------------------------------------------------------
    // While set, every named activation is reported (see ref_tensor). Pass nullptr to stop.
    void set_dump(ref_dump_fn fn);

    // While set, fn sees the residual entering every trunk layer (ref_layer_fn). Unlike set_dump it leaves the
    // compute path as it is: the results stay bit-equal. Pass nullptr to stop.
    void set_layer_tap(ref_layer_fn fn);

    // --- forced QSA selection (docs/QWEN4MOE_PLAN.md section 5) -----------------------------------------------
    // While set, fn sees every QSA block selection after the engine has picked (token order, calling thread). When
    // it returns true, the token keeps the pools it returned plus its incomplete tail, as if picked; indexer_top_k
    // still reports the engine's own picks, indexer_sel the cells kept. A pool that is not visible throws q4::error
    // (the forward is then incomplete). A test uses it to continue with the oracle's selection after a near-tie
    // at the cut. Pass nullptr to stop.
    void set_qsa_select(ref_qsa_fn fn);

    // --- forced expert selection -------------------------------------------------------------------------------
    // While set, fn sees every MoE expert selection after the engine has picked (token order, calling thread). When
    // it returns true, the token uses the experts it returned, in that order, weighted by their router
    // probabilities and renormalised as for its own picks; ffn_moe_topk reports the experts used. A list that is not
    // n_used distinct valid ids throws q4::error (the forward is then incomplete). A trace uses it to continue with
    // the oracle's routing after a near-tie in the router (tests/qwen4moe/real_oracle). Pass nullptr to stop.
    void set_moe_select(ref_moe_fn fn);

private:
    struct impl;
    std::unique_ptr<impl> p_;
};

}  // namespace q4
