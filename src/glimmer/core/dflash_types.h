/* SPDX-License-Identifier: MIT */
#ifndef GLIMMER_Q4X_DFLASH_H
#define GLIMMER_Q4X_DFLASH_H

#include "err.h"
#include <stdbool.h>
#include <stdint.h>

#include "gl_gguf.h"
#ifndef Q4X_MAX_TAPS
#define Q4X_MAX_TAPS 8
#endif

/* the drafter's kernels' fixed shapes: a file past them refused at load, by name (as geo.c's Q4X_* for the model) */
#define Q4X_DFLASH_MAX_LAYERS 8    /* its layers at most */
#define Q4X_DFLASH_HEAD_DIM 128    /* its attention's head dim: the kernel's */
#define Q4X_DFLASH_CONV 2          /* its dynamic convolutions' taps: the kernel's (the token and the one before) */
#define Q4X_DFLASH_BLOCK_MAX 16    /* a block's tokens at most: the anchor and its drafts */
#define Q4X_DFLASH_TOPK_MAX 16     /* the selector's candidates a position at most */
#define Q4X_DFLASH_WINDOW_MAX 8192 /* its sliding window at most: a sequence's context ring */

typedef struct Q4xDflashGeometry
{
  int n_layers, n_embd, n_heads, n_kv_heads, head_dim, ff, n_vocab;
  int valid_vocab; /* logits & candidate vocabulary (<= n_vocab; Ink2: 200058 vs padded 201024) */
  int window;      /* the attention's sliding window, both ways (its layers are not causal) */
  int block;       /* a round's block: the anchor and block - 1 drafts */
  int mask_token;  /* the drafts' input token */
  int n_taps;      /* the target's layers its features are (Q4xOptions' tap_layers) */
  int32_t taps[Q4X_MAX_TAPS];
  int conv_group;  /* the dynamic convolutions' channels a group (a group's own kernel per token); 0: none (DSpark) */
  int sel_rank, sel_top_k;
  bool sel_hidden;  /* the selector's pairwise term through the drafter's hidden (DFlash2's sel_proj); false: the
                       previous token's and the candidate's rows alone (DSpark's markov head) */
  bool from_anchor; /* every block place a draft, the anchor's the first (DSpark's sample_from_anchor: block drafts
                       a round); false: the places after the anchor (block - 1) */
  bool confidence;  /* a confidence head (DSpark's): a draft's confidence sigmoid(conf [h ; pred[prev]] + b), not the
                       head's probability */
  float eps, rope_base;
  float softcap;      /* final_logit_softcapping (0: none; Ink2: 30.0) */
  bool softcap_after; /* true: softcap applied after selector edge correction; false: before */
  bool final_tap;     /* true: last tap is target_block_count (post-final-norm hidden; Ink2) */
#define Q4X_DF_FEATURE_MEAN 0     /* layer taps[i]'s output residual, its hc streams' mean (today's) */
#define Q4X_DF_FEATURE_HC_MIXED 1 /* the hc-mixed attention input of layer taps[i] + 1 (after its hc_attn mix) */
  bool causal; /* inside a round's block, place i attends the block's places <= i; the context in the window stays
                  visible to every place. false: both ways (Qwen3.8's, Inkling-2's) */
  int feature; /* what a tap is: Q4X_DF_FEATURE_* */
} Q4xDflashGeometry;

typedef struct Q4xDflashLayer
{
  const GgufTensor *attn_norm, *q, *k, *v, *out, *q_norm, *k_norm, *ffn_norm, *gate, *up, *down;
  const GgufTensor *attn_conv, *attn_conv_proj, *ffn_conv, *ffn_conv_proj;
} Q4xDflashLayer;

/* a block-diffusion drafter of the target's own tokens - the target's embedding and output borrowed - fed the
   target's taps: DFlash2 (incoai's Qwen3.8-Flash-Next-DFlash2, tools/convert/dflash2_gguf.py's GGUF, architecture
   dflash2) or DSpark (OpenBMB's MiniCPM5 drafter, llama.cpp's GGUF, architecture dflash) */
typedef struct Q4xDflash
{
  const Gguf *model;
  Q4xDflashGeometry geo;
  const GgufTensor *fc, *hidden_norm, *output_norm, *sel_proj, *sel_pred, *sel_succ;
  const GgufTensor *conf_proj, *conf_bias; /* the confidence head (geo.confidence), else NULL */
  Q4xDflashLayer layer[Q4X_DFLASH_MAX_LAYERS];
} Q4xDflash;

/* a target's shape the drafter is checked against (q4x_dflash_create_for: another family's) */
typedef struct Q4xDflashTarget
{
  int n_embd, n_vocab, n_layers;
  int valid_vocab; /* 0: n_vocab; else real unpadded vocab <= n_vocab (Ink2: 200058 vs padded 201024) */
  bool final_tap;  /* true: last tap must equal n_layers (post-final-norm); false: every tap < n_layers */
  bool hc_mixed;   /* the target captures hc_mixed taps (q4x's q4x_tap_mixed); false: a drafter stating them refused */
} Q4xDflashTarget;

Q4xDflash *q4x_dflash_create_for(const Gguf *g, const Q4xDflashTarget *target, char err[GL_ERR_CAP]);
void q4x_dflash_destroy(Q4xDflash *d);

/* DFlash2 KV-ring cursor state (ring rows, position p at p % ring): [lo, pos) are contiguous valid seeded positions;
   hi is the highest position (exclusive) written into the ring under lineage gen, so any position < hi - ring was
   overwritten by wrap-around. */
typedef struct DfCursor
{
  int32_t lo, pos, hi;
  uint64_t gen;
  uint64_t seed_gen; /* generation of this sequence's latest async seed (0 when verified or reset) */
} DfCursor;

/* Clamp a seed range [from, to) to the drafter's ring capacity: older positions would wrap and be overwritten */
static inline int32_t df_seed_clamp_from(int32_t from, int32_t to, uint32_t ring)
{
  return ring && (int64_t)to - (int64_t)from > (int64_t)ring ? to - (int32_t)ring : from;
}

/* Tracks asynchronous F16 seed overflow windows across concurrent sequences with zero fast-path GPU syncs.
   Any sequence whose seed_gen falls inside a recorded overflow window (clean_gen, next_gen] has its ring
   invalidated before use, while already-verified sequences remain intact. */
#define DF_OVF_BAD_MAX 16
typedef struct DfOvfTracker
{
  uint64_t next_gen;
  uint64_t clean_gen;
  uint64_t bad_all_below;
  uint64_t bad_lo[DF_OVF_BAD_MAX];
  uint64_t bad_hi[DF_OVF_BAD_MAX];
  uint32_t n_bad;
} DfOvfTracker;

static inline bool df_ovf_is_poisoned(const DfOvfTracker *t, uint64_t seed_gen)
{
  if (!t || !seed_gen)
    return false;
  if (seed_gen <= t->bad_all_below)
    return true;
  for (uint32_t i = 0; i < t->n_bad; i++)
    if (seed_gen > t->bad_lo[i] && seed_gen <= t->bad_hi[i])
      return true;
  return false;
}

static inline bool df_ovf_has_unverified(const DfOvfTracker *t) { return t && t->next_gen > t->clean_gen; }

static inline void df_ovf_mark_seeded(DfOvfTracker *t, uint64_t *seq_seed_gen)
{
  if (!t || !seq_seed_gen)
    return;
  *seq_seed_gen = ++t->next_gen;
}

static inline void df_ovf_mark_clean(DfOvfTracker *t)
{
  if (t)
    t->clean_gen = t->next_gen;
}

static inline void df_ovf_record_overflow(DfOvfTracker *t)
{
  if (!t || t->next_gen <= t->clean_gen)
    return;
  if (t->n_bad < DF_OVF_BAD_MAX)
  {
    t->bad_lo[t->n_bad] = t->clean_gen;
    t->bad_hi[t->n_bad] = t->next_gen;
    t->n_bad++;
  }
  else
  {
    t->bad_all_below = t->next_gen;
    t->n_bad = 0;
  }
  t->clean_gen = t->next_gen;
}

static inline void df_cursor_reset(DfCursor *c, int32_t pos, uint64_t next_gen)
{
  c->lo = c->pos = c->hi = pos;
  c->gen = next_gen;
  c->seed_gen = 0;
}

static inline void df_cursor_seed(DfCursor *c, uint32_t ring, int32_t from, int32_t to)
{
  c->lo = from > c->pos ? from : (from < c->lo ? from : c->lo);
  c->pos = to;
  if (to > c->hi)
    c->hi = to;
  if (ring > 0)
  {
    const int64_t wrap = (int64_t)c->hi - (int64_t)ring;
    if (wrap > (int64_t)c->lo)
      c->lo = wrap < (int64_t)c->pos ? (int32_t)wrap : c->pos;
  }
}

/* Rewind cursor after rolling back sequence to pos. Returns true iff seeded positions were discarded (gen bumped). */
static inline bool df_cursor_rewind(DfCursor *c, uint32_t ring, int32_t pos, uint64_t next_gen)
{
  if (c->pos <= pos)
    return false;
  c->pos = pos;
  if (c->lo > pos)
    c->lo = pos;
  if (ring > 0)
  {
    const int64_t wrap = (int64_t)c->hi - (int64_t)ring;
    if (wrap > (int64_t)c->lo)
      c->lo = wrap < (int64_t)c->pos ? (int32_t)wrap : c->pos;
  }
  c->hi = pos;
  if (c->lo == c->pos)
    c->seed_gen = 0;
  c->gen = next_gen;
  return true;
}

/* Restore cursor on mark load at pos with lineage mark_gen. Preserves all unoverwritten ring positions
   [max(lo, hi - ring), pos) when the mark matches the current lineage, then advances gen so stale marks from the
   abandoned tail cannot match a diverged branch. Returns true if any ring context was preserved. */
/* the lineage a mark saved at the target's pos names: none (0; generations start at 1) while the drafter lags - its
   rows [c->pos, pos) are unseeded, and a rollback into them discards no seeded row (no new gen) */
static inline uint64_t df_cursor_mark_gen(const DfCursor *c, int32_t pos) { return c->pos == pos ? c->gen : 0u; }

static inline bool df_cursor_mark_restore(DfCursor *c, uint32_t ring, int32_t pos, uint64_t mark_gen, uint64_t next_gen)
{
  if (!ring || mark_gen != c->gen || pos < c->lo || pos > c->pos)
  {
    df_cursor_reset(c, pos, next_gen);
    return false;
  }
  int64_t lo = (int64_t)c->lo;
  const int64_t wrap = (int64_t)c->hi - (int64_t)ring;
  if (wrap > lo)
    lo = wrap;
  if (lo > (int64_t)pos)
    lo = (int64_t)pos;
  c->lo = (int32_t)lo;
  c->pos = pos;
  c->hi = pos;
  if (c->lo == c->pos)
    c->seed_gen = 0;
  c->gen = next_gen;
  return c->lo < c->pos;
}

#endif

/*
q4x_dflash_create
  the drafter in g for the target w: its geometry from its metadata (dflash2.*) - its width and vocabulary w's, its
  target's layer count w's, its taps w's layers ascending (Q4X_MAX_TAPS at most), its mask token in the vocabulary -
  within its kernels' (Q4X_DFLASH_*: the head dim, the convolutions' taps, a block, the selector's candidates, the
  window; the conv group dividing the width, the heads a multiple of the KV heads; dflash2.attention.causal a bool,
  absent false; dflash2.target_feature mean or hc_mixed, absent mean, another value refused by name), then every
  tensor given its role,
  checked as q4x_weights_create checks the model's: its name, dims, a type its reader takes (a matrix the matvec's
  and the matmul's, the codebooks a row gather's, the norms and the conv kernels F32), its bytes; a tensor no role
  takes refused. NULL with why, the key or the tensor named. the drafter points into g's tensors: g outlives it.

q4x_dflash_create_for
  the same against a target's width, vocabulary and layer count alone - and the other file, DSpark's (architecture
  dflash, llama.cpp's keys: dflash.*, its mask token tokenizer.ggml.mask_token_id): no convolutions (conv_group 0),
  no sliding window in the file (window the caller's: Q4X_DFLASH_WINDOW_MAX here, a forward's option narrows it), its
  target_layers each a layer's input (llama.cpp's: the residual after the layer before - taps[i] one less, the
  convention DFlash2's), sample_from_anchor and has_confidence_head as from_anchor and confidence (both required:
  the drafter's file this build reads), its markov head the selector's rows (markov_w1 the previous token's: sel_pred;
  markov_w2 the candidate's: sel_succ; no sel_proj: sel_hidden false), sel_top_k Q4X_DFLASH_TOPK_MAX, its hidden norm
  enc.output_norm, conf_proj (n_embd + rank wide, one row) and its F32 bias. a DSpark block of
  Q4X_DFLASH_BLOCK_MAX places at most, as DFlash2's.

q4x_dflash_destroy
  frees it. NULL is nothing to do.
*/
