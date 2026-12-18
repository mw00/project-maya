// src/metal/q4_metal.hpp - Qwen4-35B-A3B on Apple Silicon: a qwen4exp GGUF (unsloth's quants, read in place)
// through ggml's Metal backend, beside the GLM engine (glm_metal.hpp) and the MiniMax one (mm3_metal.hpp).
//
// The forward follows llama.cpp's Qwen4 graph (PR #33626 at c1ba741d, vendored under ref/llama.cpp-qwen4:
// src/models/qwen4exp.cpp and delta-net-base.cpp) op for op: four hyper-connection residual streams with a
// low-rank mixer in place of layer norms, Gated DeltaNet layers (a short convolution over the merged q/k/v, the
// delta rule, a sigmoid-gated RMSNorm), full-attention layers behind the QSA indexer (keys mean-pooled in groups,
// the best pools kept plus the incomplete tail), a softmax router over the experts beside one shared expert, and
// the PLE n-gram table read as a few rows a token on one layer.  No MTP drafting.  Pictures enter as embedding rows
// (forward_rows) with their own M-RoPE positions; the vision tower that makes them is the CPU one of src/qwen4moe,
// called by q4_serve.cpp, the serve protocol on top (maya-metal-q4 --serve).
//
// Cells and positions.  A cell is one input (a token or an embedding row) in the order read; the K, V and indexer
// caches, the QSA pools and the causal order go by cell.  The rotary position of a text token is the one after the
// last input's (t, t, t, 0); a picture's rows carry their own (t, y, x, z), and the text after it continues at the
// position the caller gives (mtmd's p0 + max(nx, ny)).  Without pictures the two counts are equal.
//
// One slice of T tokens is one graph: every routed expert is resident, so nothing is cut at the routers.  The
// n-gram table is not loaded: its file is memory-mapped and the rows a token reads are converted on the host.
#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace maya::metal {

struct Q4Options {
    bool use_gpu = true;      // false: ggml-cpu (the oracle backend)
    int cpu_threads = 0;      // 0: the performance cores
    int io_threads = 16;      // parallel reads while loading
    int n_ubatch = 256;       // prompt tokens per slice
    int attn_chunk = 16;      // query rows per gathered attention product inside a layer
    bool kv_f16 = false;      // K and V caches in F16 (default F32: the CUDA engine's goldens pass only with F32)
    std::string ple_path;     // the n-gram table as a file of its own (empty: the table inside the model's parts)
    bool keep_routes = false; // read back the routers' expert choice of each slice (Q4Stats::last_routes; tests)
    // debug: read back the QSA pool picks of each slice (Q4Stats::last_qsa_*).  Off: the graph is the same as without
    // the switch.  qsa_log (implies keep_qsa_picks): append one line a token to that file (see q4_metal.cpp,
    // qsa_log_line); maya-metal-q4 and metal_q4_test set it from MAYA_Q4_QSA_PICKS
    bool keep_qsa_picks = false;
    std::string qsa_log;
};

struct Q4Geometry {
    int n_layer = 0;          // trunk layers
    int n_layer_all = 0;      // trunk + MTP blocks (block_count)
    bool mtp = false;         // the file carries the MTP block (not run yet)
    int n_embd = 0, n_vocab = 0;
    int n_head = 0, n_head_kv = 0, head_dim = 0, n_rot = 0;
    int rope_sections[4] = {0, 0, 0, 0};
    float rope_theta = 10000.0f, rms_eps = 1e-6f;
    int hc = 0, hc_rank = 0;
    int n_expert = 0, n_expert_used = 0, n_ff_exp = 0, n_ff_shexp = 0;
    int d_conv = 0, d_state = 0, n_k_heads = 0, n_v_heads = 0;   // Gated DeltaNet
    int idx_heads = 0, idx_dim = 0, idx_top_k = 0, idx_kpool = 0;   // QSA
    std::vector<uint8_t> recurrent;   // per trunk layer: 1 Gated DeltaNet, 0 full attention
    int ple_layer = -1;       // -1: no PLE
    int ple_ngram = 0, ple_heads_per_ngram = 0, ple_n_heads = 0, ple_head_dim = 0, ple_conv_kernel = 0;
    int32_t ple_eos = 0;
    // ple.image_token_id: the id an embedding row hashes as in the n-gram window (0: absent, ple_eos stands in)
    int32_t ple_image = 0;
    bool rope_zyxt = false;     // rope.section_order "zyxt": an embedding row's rotary sections read (z, y, x, t)
    std::vector<uint64_t> ple_mult, ple_off, ple_vocab;
    int64_t ctx_train = 0;
    std::vector<int32_t> eos;   // tokenizer.ggml.eos_token_id
    // the ids an answer ends at, ascending: eos, tokenizer.ggml.eot_token_id and the tokens whose text is one of
    // llama.cpp's end texts that a Qwen vocabulary holds (<|endoftext|>, <|im_end|>, <|fim_pad|>, <|repo_name|>,
    // <|file_sep|>)
    std::vector<int32_t> eog;
    int32_t im_start = -1;      // the id of <|im_start|>, the token every turn of the chat template opens with
    // the picture tokens of the chat template (-1: not in the vocabulary): <|image_pad|> is a picture's row in the ids
    int32_t image_pad = -1, vision_start = -1, vision_end = -1;
};

// The part of the state that cannot be rewound: the Gated DeltaNet layers' conv windows and delta states and the
// PLE conv window, as they are after `pos` tokens.  The K, V and indexer caches are positional and are not copied:
// a snapshot stays valid while the cells below `pos` hold the tokens they held when it was taken.
struct Q4Snapshot {
    int64_t pos = -1;
    int64_t next_t = -1;   // the rotary position the next text token takes (-1: pos)
    std::vector<uint8_t> data;
};

struct Q4Stats {
    size_t weight_bytes = 0, state_bytes = 0, table_bytes = 0;
    size_t token_weight_bytes = 0;   // weight bytes one decode token reads (dense + the used experts + the head)
    size_t token_state_bytes = 0;    // state bytes one more context token adds
    uint64_t graphs = 0, tokens = 0;
    int last_nodes = 0;              // nodes of the last graph
    int last_cpu_nodes = 0;          // of those, the ones the scheduler gave to the CPU backend (Metal runs only)
    double gpu_seconds = 0, host_seconds = 0;
    // with Q4Options::keep_routes: the expert ids of the last slice, [layer][token][n_expert_used], best first
    std::vector<int32_t> last_routes;
    // with Q4Options::keep_qsa_picks, of the last slice (T tokens, A QSA layers, n_top picks a token):
    //   last_qsa_top        n_top (0: no completed pool yet, nothing picked)
    //   last_qsa_picks      the picked pools, [layer][token][n_top], best first; -1 for a pick of a pool the token
    //                       cannot see yet (masked out of its attention)
    //   last_qsa_row_pools  [token]: the pools the token can see that hold an embedding row (a picture's)
    //   last_qsa_row_picks  [token][layer]: of the token's visible picks, the pools that hold an embedding row
    int last_qsa_top = 0;
    std::vector<int32_t> last_qsa_picks, last_qsa_row_pools, last_qsa_row_picks;
};

class Q4Metal {
  public:
    Q4Metal();
    ~Q4Metal();
    Q4Metal(const Q4Metal&) = delete;
    Q4Metal& operator=(const Q4Metal&) = delete;

    void set_options(const Q4Options& o);
    // path: the model's GGUF (part 1 of a split set names every part)
    bool load(const std::string& path, int64_t max_ctx, std::string& err);
    void reset();
    // appends ids at the current position; logits (n_vocab) of the last token
    bool forward(const std::vector<int32_t>& ids, std::vector<float>& logits, std::string& err);
    // the same with the logits of every token, row after row (n_vocab each): the parity tests read them
    bool forward_all(const std::vector<int32_t>& ids, std::vector<float>& logits, std::string& err);
    // appends n embedding rows (n x n_embd floats, a picture's rows from the vision tower) at the current position,
    // row i at the rotary position pos4[4*i .. 4*i+3] = (t, y, x, z); ids[i] is what tokens() records for the row
    // (the prompt's <|image_pad|> id; nullptr records image_pad).  The text after them continues at next_t.  t must
    // not go below the last input's.  logits: the last row's (all_rows: every row's)
    bool forward_rows(const float* rows, int64_t n, const int32_t* pos4, const int32_t* ids, int64_t next_t,
                      std::vector<float>& logits, std::string& err, bool all_rows = false);
    int64_t position() const;
    // the rotary position the next text token takes (position() when no picture was read)
    int64_t next_position() const;
    // the tokens at positions 0 .. position()-1
    const std::vector<int32_t>& tokens() const;
    size_t snapshot_bytes() const;                  // the size of one Q4Snapshot's data
    void snapshot_save(Q4Snapshot& s) const;
    // back to s.pos with the recurrent states of s (false: s is empty or of another size); the caller answers for
    // the cells below s.pos (see Q4Snapshot)
    bool snapshot_restore(const Q4Snapshot& s);
    int64_t max_context() const;
    int ubatch() const;
    bool kv_f16() const;
    const Q4Geometry& geometry() const;
    const Q4Stats& stats() const;
    std::string describe() const;
    // the ops of the last graph that did not run on the GPU, "OP type [shape] xN" a line (empty: none, or a CPU run)
    std::string cpu_fallbacks() const;

    struct Impl;

  private:
    std::unique_ptr<Impl> p_;
};

}  // namespace maya::metal
