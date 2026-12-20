// include/strata/kernels/tree_verify_kernels.hpp - Spec S2 UBTree + Bole/TreeWY CUDA kernels.
#pragma once

#include "strata/kernels/kv_stream.hpp"
#include "strata/kernels/ple.hpp"
#include "strata/kernels/qsa.hpp"

#include <cstdint>

namespace strata::kernels {

constexpr int kTreeMaxT = 8;

/// Zero-retrain DFlash2 UBTree best-first selector (T <= 8, 0 extra transformer passes).
/// Writes fixed-capacity tree arrays of length (rows + 1) and optional flat drafts[0..rows-1]/probs[0..rows-1].
/// Exact unigram log-partition tail-mass sink (MFD Lemma 1 / TreeFlash / Spancast):
/// computes log_z_tail[row] = log(sum_{v not in top16} exp(logits[row, v])) so secondary-fork
/// chimeras whose true depth>=2 child fell outside top-16 are crushed instead of normalized to 1.0.
void df2_logits_tail_sink(const float* logits, int n_vocab, const float* topval, int rows,
                          float* out_log_z_tail, void* stream, float* part_scratch = nullptr);

void df2_select_tree(const float* hp, const float* unary, const int32_t* tok,
                     const uint16_t* pred_cb, const uint16_t* succ_cb, int rank, int rows,
                     const int32_t* anchor_tok, int32_t* out_tok, int32_t* out_parent,
                     int32_t* out_depth, uint32_t* out_anc, float* out_reach,
                     int32_t* flat_tok, float* flat_prob, void* stream, bool cb_q4 = false,
                     const float* log_z_tail = nullptr);

/// Tree-aware GDN Conv1D (d_conv=4) + SiLU + per-128-dim Q/K L2-norm without mutating `hist`.
void gdn_conv_l2_tree(const float* hist, const float* qkv, const float* w, float* h,
                      int C, int qk_heads, float eps, int T, const int32_t* d_parent, void* stream);

/// Exact Bole/TreeWY nilpotent GDN tree verify + RMSNorm + gamma * sigmoid(z) (+ optional Q8_1 QFUSE).
/// Reads S_init ONCE, never mutates `state`, exact for any tree topology with T in [1, 8].
void gdn_tree_wy_norm(const float* state, const float* hbuf, int C, const float* gate,
                      const float* beta, const float* z, const float* gamma, float eps,
                      float* y, int h_k, int h_v, int T, const int32_t* d_parent,
                      const uint32_t* d_anc_mask, void* stream, void* xq_q8_1 = nullptr,
                      const int32_t* d_dfs_ops = nullptr);

/// Append inclusive tree-ancestor staging cell IDs `{pos0 + a : a in inc_mask[u]}` onto each node's
/// top-K committed history selection, writing the updated per-node widths to `step_attn` (leaving `step_in` immutable).
/// Populate logical per-node selection step records (`pos_u = pos0 + depth`, `n_kv = pos_u + 1`,
/// `n_bid = n_kv / idx_block`, `width = qsa_selection_width(n_kv, s)`) into `step_attn` for exact
/// intra-window QSA block scoring & top-k selection (leaving `step_in` immutable).
void qsa_tree_fill_sel_steps(const int32_t* step_in, int32_t* step_attn,
                             const uint32_t* d_anc_mask, int T, const QsaShapes& s, void* stream);

/// Remap selected logical cell IDs `c >= pos0` in `sel` to their physical tree staging cells
/// `pos0 + anc[u][c - pos0]` using inclusive ancestor bitmask `d_anc_mask[u] | (1u << u)`.
void qsa_tree_remap_sel_ids(int32_t* sel, const int32_t* step_in, const int32_t* step_attn,
                            const uint32_t* d_anc_mask, int T, int64_t cap, void* stream);

void qsa_tree_append_ancestors(int32_t* sel, const int32_t* step_in, int32_t* step_attn,
                               const uint32_t* d_anc_mask, int T, int64_t cap, void* stream);

/// Batched GDN conv + state commit across all `n_layers` along accepted tree path in `d_tree_commit`:
/// `d_tree_commit[0] = n_keep`, `d_tree_commit[1] = pos0`, `d_tree_commit[2..2+n_keep-1] = path[0..n_keep-1]`.
void gdn_tree_commit_layers(float* state_base, int64_t state_layer_stride, int64_t conv_offset,
                            const float* qkv_base, int64_t qkv_layer_stride,
                            const float* h_base, int64_t h_layer_stride,
                            const float* gate_base, const float* beta_base, int64_t gb_layer_stride,
                            int C, int h_k, int h_v, int n_layers, const int32_t* d_tree_commit,
                            void* stream);

/// Per-layer descriptor for QSA tree KV cell compaction (supports FP16, INT8/FP8, Q4_0, Hybrid K8V4 + host mirror).
struct QsaTreeKvLayers {
    static constexpr int kMax = 16;
    uint16_t* k_pool[kMax] = {};
    uint16_t* v_pool[kMax] = {};
    int8_t* k_q[kMax] = {};
    int8_t* v_q[kMax] = {};
    uint16_t* k_scale[kMax] = {};
    uint16_t* v_scale[kMax] = {};
    uint8_t* k_q4[kMax] = {};
    uint8_t* v_q4[kMax] = {};
    const int32_t* page_table[kMax] = {};
    KvHostPools host[kMax] = {};
    int mode[kMax] = {};   ///< 0=FP16, 1=INT8/FP8, 2=Q4_0, 3=Hybrid K8V4
};

/// In-place compact QSA KV staging cells `pos0 + path[k]` -> `pos0 + k` for `k = 1..n_keep-1` across all QSA layers.
/// Safe in-place because topological order guarantees `path[k] >= k` for all `k`.
void qsa_tree_compact_kv_layers(const QsaTreeKvLayers& layers, int n_layers, const QsaShapes& s,
                                const int32_t* d_tree_commit, void* stream);

/// In-place compact `idx_raw_L_[qi, path[k]]` -> `idx_raw_L_[qi, k]` across all QSA layers before indexer append.
void qsa_tree_compact_idx_raw_layers(float* idx_raw_base, int64_t layer_stride, int id_dim,
                                     int n_layers, const int32_t* d_tree_commit, void* stream);

/// In-place compact DFlash2 context taps `tap[path[k]]` -> `tap[k]` for `k = 1..n_keep-1`.
void tap_tree_compact(float* tap_dev, int64_t row_floats, const int32_t* d_tree_commit, void* stream);

/// Tree-aware PLE post-projections + dilated conv1d (taps 9,6,3,0 along ancestor chain) +
/// per-node 9-row history snapshot `snap[u]` without mutating `history`.
void native_ple_postops_tree_snap(float* key, float* hidden, const float* value,
                                  const float* history, const PleWeights& w,
                                  float* query_norm, float* gated, float* gate,
                                  int T, const int32_t* d_parent, float* snap, void* stream);


/// Fast 1-CTA 2-pass exact top-4 token + softmax probability extractor for R9700 Hybrid MTP+DFlash2 Tree32.
static constexpr size_t kMtpTop4ScratchBytes = 64 * 48;
void mtp_top4_prob(const float* logits, int n_vocab, const int32_t* dvocab,
                   int32_t* out_tok4, float* out_prob4, void* stream, void* scratch = nullptr);

}  // namespace strata::kernels
