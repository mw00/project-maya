/* SPDX-License-Identifier: MIT */
#ifndef GLIMMER_MG_WEIGHTS_H
#define GLIMMER_MG_WEIGHTS_H

#include "err.h"
#include <stdbool.h>
#include <stdint.h>

#include "gl_gguf.h"

#define MG_MAX_LAYERS 64
#define MG_POST_NORM_EPS 1e-8f /* llama.cpp muse-glimmer.cpp: post-attention / post-FFN RMSNorm epsilon */

/* Meta Muse-Glimmer-1.5 (general.architecture "muse-glimmer"): dense hybrid SWA-2048/Global-NoPE GQA-16 transformer */
typedef struct MgGeometry
{
  int n_layers, n_embd, n_vocab, n_ff;
  uint32_t native_ctx;
  float rms_eps;       /* embedding, pre-attn, Q/K, pre-FFN, final output RMSNorm epsilon */
  float post_norm_eps; /* post-attention and post-FFN RMSNorm epsilon (MG_POST_NORM_EPS) */
  int n_heads, n_kv_heads, head_dim, rope_dim;
  int window;          /* sliding window size for SWA layers (2048) */
  int n_swa, n_global; /* counts of SWA-RoPE and Global-NoPE layers (n_swa + n_global == n_layers) */
  float rope_base;     /* RoPE base frequency for SWA layers (rope.freq_base_swa, fallback rope.freq_base) */
  float logit_scale;   /* output_multiplier (1 / sqrt(n_embd / 256) = 0.196116135) */
  float softcap;       /* final_logit_softcapping (0: disabled; 20.0 for Muse-Glimmer-1.5) */
  bool is_swa[MG_MAX_LAYERS];
} MgGeometry;

typedef struct MgLayer
{
  const GgufTensor *attn_norm, *attn_post_norm;
  const GgufTensor *q, *k, *v, *gate, *out;
  const GgufTensor *q_norm, *k_norm;
  const GgufTensor *ffn_norm, *ffn_post_norm;
  const GgufTensor *ffn_gate, *ffn_up, *ffn_down;
} MgLayer;

typedef struct MgWeights
{
  MgGeometry geo;
  const Gguf *model; /* borrowed: outlives MgWeights */
  const GgufTensor *embed, *output_norm, *output;
  MgLayer layer[MG_MAX_LAYERS];
} MgWeights;

bool mg_geometry(const Gguf *model, MgGeometry *g, char err[GL_ERR_CAP]);
MgWeights *mg_weights_create(const Gguf *model, char err[GL_ERR_CAP]);
void mg_weights_destroy(MgWeights *w);

#endif

/*
mg_geometry
  reads and validates general.architecture "muse-glimmer" metadata: block_count in [1, MG_MAX_LAYERS],
  embedding_length a multiple of 256 (Q4_K / FQ4 block alignment) up to OPS_RMS_ADD_MAX_DIM, feed_forward_length a
  multiple of 256, context_length in [1, OPS_ATTN_MAX_KEYS], head_count / head_count_kv GQA <= Q4X_GQA_MAX,
  key_length == value_length == Q4X_QK_HEAD_NARROW (128), rope.dimension_count == head_dim, positive finite
  rope_base / logit_scale / rms_eps, non-negative finite final_logit_softcapping, sliding_window >= 1, and
  sliding_window_pattern (boolean array of length block_count, with at least one SWA or global layer). Refuses
  unknown/invalid metadata with the offending key named in err.

mg_weights_create
  validates mg_geometry, claims every required top-level and per-layer tensor at its exact shape and reader-supported
  quant type (norms F32; embedding QTYPE_EMBED; linear projections QTYPE_MV), and refuses any unclaimed tensor.
  Returns NULL with cause in err on failure; the returned MgWeights borrows model.

mg_weights_destroy
  frees w; NULL is a no-op.
*/
