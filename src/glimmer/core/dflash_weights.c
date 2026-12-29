/* SPDX-License-Identifier: MIT */
#include <math.h>
#include <stdlib.h>
#include <string.h>

#include "dflash_weights_impl.h"

/* DFlash2's GGUF (tools/convert/dflash2_gguf.py) read and checked: its keys against the target and its kernels' fixed
   shapes, its tensors each a role (q4x_weights_create's checks), none left over */

#define KEY(s) "dflash2." s

static const DfRole tops[] = {
    {"fc.weight", DF_TOP(fc), DF_MAT, {DF_D_TAPS, DF_D_EMBD}},
    {"hidden_norm.weight", DF_TOP(hidden_norm), DF_F32, {DF_D_EMBD}},
    {"output_norm.weight", DF_TOP(output_norm), DF_F32, {DF_D_EMBD}},
    {"sel_proj.weight", DF_TOP(sel_proj), DF_MAT, {DF_D_EMBD, DF_D_RANK}},
    {"sel_pred.weight", DF_TOP(sel_pred), DF_ROWS, {DF_D_RANK, DF_D_VOCAB}},
    {"sel_succ.weight", DF_TOP(sel_succ), DF_ROWS, {DF_D_RANK, DF_D_VOCAB}},
};

static const DfRole layers[] = {
    {"attn_norm.weight", DF_LAY(attn_norm), DF_F32, {DF_D_EMBD}},
    {"attn_q.weight", DF_LAY(q), DF_MAT, {DF_D_EMBD, DF_D_Q}},
    {"attn_k.weight", DF_LAY(k), DF_MAT, {DF_D_EMBD, DF_D_KV}},
    {"attn_v.weight", DF_LAY(v), DF_MAT, {DF_D_EMBD, DF_D_KV}},
    {"attn_output.weight", DF_LAY(out), DF_MAT, {DF_D_Q, DF_D_EMBD}},
    {"attn_q_norm.weight", DF_LAY(q_norm), DF_F32, {DF_D_HEAD}},
    {"attn_k_norm.weight", DF_LAY(k_norm), DF_F32, {DF_D_HEAD}},
    {"ffn_norm.weight", DF_LAY(ffn_norm), DF_F32, {DF_D_EMBD}},
    {"ffn_gate.weight", DF_LAY(gate), DF_MAT, {DF_D_EMBD, DF_D_FF}},
    {"ffn_up.weight", DF_LAY(up), DF_MAT, {DF_D_EMBD, DF_D_FF}},
    {"ffn_down.weight", DF_LAY(down), DF_MAT, {DF_D_FF, DF_D_EMBD}},
    {"attn_conv.weight", DF_LAY(attn_conv), DF_F32, {DF_D_EMBD, DF_D_CONV, DF_D_TWO}},
    {"attn_conv_proj.weight", DF_LAY(attn_conv_proj), DF_MAT, {DF_D_EMBD, DF_D_CONV_PROJ}},
    {"ffn_conv.weight", DF_LAY(ffn_conv), DF_F32, {DF_D_EMBD, DF_D_CONV, DF_D_TWO}},
    {"ffn_conv_proj.weight", DF_LAY(ffn_conv_proj), DF_MAT, {DF_D_EMBD, DF_D_CONV_PROJ}},
};

/* DSpark's (llama.cpp's architecture dflash): its matrices BF16 - any type the GPU decodes (the family holds them in
   its own format), its markov head's rows a row gather's, no convolutions */
static const DfRole sp_tops[] = {
    {"fc.weight", DF_TOP(fc), DF_DECODED, {DF_D_TAPS, DF_D_EMBD}},
    {"enc.output_norm.weight", DF_TOP(hidden_norm), DF_F32, {DF_D_EMBD}},
    {"output_norm.weight", DF_TOP(output_norm), DF_F32, {DF_D_EMBD}},
    {"markov_w1.weight", DF_TOP(sel_pred), DF_ROWS, {DF_D_RANK, DF_D_VOCAB}},
    {"markov_w2.weight", DF_TOP(sel_succ), DF_ROWS, {DF_D_RANK, DF_D_VOCAB}},
    {"conf_proj.weight", DF_TOP(conf_proj), DF_DECODED, {DF_D_CONF, DF_D_ONE}},
    {"conf_proj.bias", DF_TOP(conf_bias), DF_F32, {DF_D_ONE}},
};

static const DfRole sp_layers[] = {
    {"attn_norm.weight", DF_LAY(attn_norm), DF_F32, {DF_D_EMBD}},
    {"attn_q.weight", DF_LAY(q), DF_DECODED, {DF_D_EMBD, DF_D_Q}},
    {"attn_k.weight", DF_LAY(k), DF_DECODED, {DF_D_EMBD, DF_D_KV}},
    {"attn_v.weight", DF_LAY(v), DF_DECODED, {DF_D_EMBD, DF_D_KV}},
    {"attn_output.weight", DF_LAY(out), DF_DECODED, {DF_D_Q, DF_D_EMBD}},
    {"attn_q_norm.weight", DF_LAY(q_norm), DF_F32, {DF_D_HEAD}},
    {"attn_k_norm.weight", DF_LAY(k_norm), DF_F32, {DF_D_HEAD}},
    {"ffn_norm.weight", DF_LAY(ffn_norm), DF_F32, {DF_D_EMBD}},
    {"ffn_gate.weight", DF_LAY(gate), DF_DECODED, {DF_D_EMBD, DF_D_FF}},
    {"ffn_up.weight", DF_LAY(up), DF_DECODED, {DF_D_EMBD, DF_D_FF}},
    {"ffn_down.weight", DF_LAY(down), DF_DECODED, {DF_D_FF, DF_D_EMBD}},
};

#define in df_meta_in

#define SP(s) "dflash." s

/* DSpark's keys (llama.cpp's dflash.*): its taps the layers' inputs (one past the house's outputs), no window in the
   file (the forward's), its markov rank its rows', a block drafted from the anchor, a confidence head - both required */
static bool dspark_geometry(const Gguf *gg, const Q4xDflashTarget *t, int valid, Q4xDflashGeometry *g, char *err)
{
  GgufMeta m = {gg, err, NULL, 0};
  int embd = 0;
  if (!in(&m, SP("block_count"), 1, Q4X_DFLASH_MAX_LAYERS, "its layers past Q4X_DFLASH_MAX_LAYERS", &g->n_layers) ||
      !in(&m, SP("embedding_length"), t->n_embd, t->n_embd, "not the target's width", &embd) ||
      !in(&m, SP("feed_forward_length"), 1, INT_MAX, "no width", &g->ff) ||
      !in(&m, SP("attention.head_count"), 1, INT_MAX, "no heads", &g->n_heads) ||
      !in(&m, SP("attention.head_count_kv"), 1, INT_MAX, "no heads", &g->n_kv_heads) ||
      !in(&m, SP("attention.key_length"), Q4X_DFLASH_HEAD_DIM, Q4X_DFLASH_HEAD_DIM, "not the kernel's head dim (128)",
          &g->head_dim) ||
      !meta_uint_is(&m, SP("attention.value_length"), Q4X_DFLASH_HEAD_DIM) ||
      !in(&m, SP("block_size"), 2, Q4X_DFLASH_BLOCK_MAX, "a block past Q4X_DFLASH_BLOCK_MAX", &g->block) ||
      !in(&m, "tokenizer.ggml.mask_token_id", 0, valid - 1, "not a token of the vocabulary", &g->mask_token) ||
      !meta_real(&m, SP("attention.layer_norm_rms_epsilon"), &g->eps) ||
      !meta_rope_base_for(&m, SP("rope.freq_base"), Q4X_DFLASH_HEAD_DIM, &g->rope_base))
    return false;
  if (!meta_flag_set(&m, SP("sample_from_anchor")))
    return meta_fail(&m, SP("sample_from_anchor"), "false or missing: this build drafts from the anchor alone");
  if (!meta_flag_set(&m, SP("has_confidence_head")))
    return meta_fail(&m, SP("has_confidence_head"), "false or missing: this build reads DSpark's confidence head");
  if (!df_check_heads(&m, g, SP("attention.head_count"), SP("attention.head_count_kv")))
    return false;
  const GgufTensor *w1 = gguf_tensor(gg, "markov_w1.weight");
  if (w1 && w1->n_dims == 2 && w1->dims[1] != (uint64_t)t->n_vocab)
    return gl_fail(err, "%s: %s", "markov_w1.weight", "its markov head not the target's vocabulary");
  g->sel_rank = w1 && w1->n_dims == 2 && w1->dims[0] <= INT_MAX ? (int)w1->dims[0] : 0;
  if (!g->sel_rank || g->sel_rank % QTYPE_Q8_0_VALUES) /* (q4x_df_select's: its rows Q8_0, 32 a block) */
    return gl_fail(err, "%s: %s", "markov_w1.weight", "missing, or its rank not a multiple of 32");
  int64_t taps[Q4X_MAX_TAPS];
  size_t n = 0;
  if (!meta_ints(&m, SP("target_layers"), 1, Q4X_MAX_TAPS, taps, &n))
    return false;
  for (size_t i = 0; i < n; i++)
  {
    const int64_t out = taps[i] - 1; /* the layer before's output: the house's tap */
    if (out < 0 || out >= t->n_layers || (i && out <= g->taps[i - 1]))
      return meta_fail(&m, SP("target_layers"), "a tap at the embedding or past the target's layers, or out of order");
    g->taps[i] = (int32_t)out;
  }
  g->n_taps = (int)n, g->n_embd = embd, g->n_vocab = t->n_vocab, g->valid_vocab = valid, g->final_tap = false;
  g->window = Q4X_DFLASH_WINDOW_MAX, g->conv_group = 0, g->sel_top_k = Q4X_DFLASH_TOPK_MAX;
  g->sel_hidden = false, g->from_anchor = true, g->confidence = true, g->softcap = 0.0f, g->softcap_after = false;
  g->causal = false, g->feature = Q4X_DF_FEATURE_MEAN;
  return true;
}

static bool geometry(const Gguf *gg, const Q4xDflashTarget *t, Q4xDflashGeometry *g, char *err)
{
  GgufMeta m = {gg, err, NULL, 0};
  int embd = 0, vocab = 0, target_layers = 0, kernel = 0, valid = 0;
  if (!df_validate_target(t, "q4x_dflash_create", &valid, err))
    return false;
  const GgufKv *arch = gguf_kv(gg, "general.architecture");
  if (arch && arch->type == GGUF_STRING && !strcmp(arch->v.s, "dflash"))
    return dspark_geometry(gg, t, valid, g, err);
  if (!meta_text_is(&m, "general.architecture", "dflash2"))
    return false;
  if (!in(&m, KEY("block_count"), 1, Q4X_DFLASH_MAX_LAYERS, "its layers past Q4X_DFLASH_MAX_LAYERS", &g->n_layers) ||
      !in(&m, KEY("embedding_length"), t->n_embd, t->n_embd, "not the target's width", &embd) ||
      !in(&m, KEY("vocab_size"), t->n_vocab, t->n_vocab, "not the target's vocabulary", &vocab) ||
      !in(&m, KEY("target_block_count"), t->n_layers, t->n_layers, "not the target's layers", &target_layers) ||
      !in(&m, KEY("feed_forward_length"), 1, INT_MAX, "no width", &g->ff) ||
      !in(&m, KEY("attention.head_count"), 1, INT_MAX, "no heads", &g->n_heads) ||
      !in(&m, KEY("attention.head_count_kv"), 1, INT_MAX, "no heads", &g->n_kv_heads) ||
      !in(&m, KEY("attention.key_length"), Q4X_DFLASH_HEAD_DIM, Q4X_DFLASH_HEAD_DIM, "not the kernel's head dim (128)",
          &g->head_dim) ||
      !meta_uint_is(&m, KEY("attention.value_length"), Q4X_DFLASH_HEAD_DIM) ||
      !in(&m, KEY("attention.sliding_window"), 1, Q4X_DFLASH_WINDOW_MAX, "a window past Q4X_DFLASH_WINDOW_MAX",
          &g->window) ||
      !in(&m, KEY("block_size"), 2, Q4X_DFLASH_BLOCK_MAX, "a block past Q4X_DFLASH_BLOCK_MAX", &g->block) ||
      !in(&m, KEY("mask_token_id"), 0, valid - 1, "not a token of the vocabulary", &g->mask_token) ||
      !in(&m, KEY("conv.kernel"), Q4X_DFLASH_CONV, Q4X_DFLASH_CONV, "not the kernel's taps (2)", &kernel) ||
      !in(&m, KEY("conv.group"), 1, t->n_embd, "no group", &g->conv_group) ||
      !in(&m, KEY("selector.rank"), 1, INT_MAX, "no rank", &g->sel_rank) ||
      !in(&m, KEY("selector.top_k"), 1, Q4X_DFLASH_TOPK_MAX, "more candidates than Q4X_DFLASH_TOPK_MAX", &g->sel_top_k) ||
      !meta_real(&m, KEY("attention.layer_norm_rms_epsilon"), &g->eps) ||
      !meta_rope_base_for(&m, KEY("rope.freq_base"), Q4X_DFLASH_HEAD_DIM, &g->rope_base))
    return false;
  if (!df_check_heads(&m, g, KEY("attention.head_count"), KEY("attention.head_count_kv")) ||
      !df_check_conv_sel_win(&m, g, embd, KEY("conv.group"), KEY("selector.rank"), KEY("attention.sliding_window")))
    return false;
  int64_t taps[Q4X_MAX_TAPS];
  size_t n = 0;
  if (!meta_ints(&m, KEY("target_layers"), 1, Q4X_MAX_TAPS, taps, &n))
    return false;
  for (size_t i = 0; i < n; i++)
  {
    const bool last_final = t->final_tap && i + 1 == n;
    const bool bad = last_final ? taps[i] != t->n_layers : (taps[i] < 0 || taps[i] >= t->n_layers);
    if (bad || (i && taps[i] <= taps[i - 1]))
      return meta_fail(&m, KEY("target_layers"), "a tap past the target's layers, or out of order");
    g->taps[i] = (int32_t)taps[i];
  }
  g->softcap = 0.0f, g->softcap_after = false;
  if (gguf_kv(gg, KEY("final_logit_softcapping")))
  {
    if (!meta_real(&m, KEY("final_logit_softcapping"), &g->softcap))
      return false;
  }
  const GgufKv *mode = gguf_kv(gg, KEY("selector_softcap_mode"));
  if (mode)
  {
    if (mode->type != GGUF_STRING || !mode->v.s)
      return meta_fail(&m, KEY("selector_softcap_mode"), "not a string");
    if (!strcmp(mode->v.s, "after_correction"))
      g->softcap_after = true;
    else if (strcmp(mode->v.s, "before_correction") != 0)
      return meta_fail(&m, KEY("selector_softcap_mode"), "must be after_correction or before_correction");
    if (!(g->softcap > 0.0f))
      return meta_fail(&m, KEY("selector_softcap_mode"), "set without final_logit_softcapping");
  }
  g->causal = false, g->feature = Q4X_DF_FEATURE_MEAN; /* absent: both ways, the streams' mean (today's) */
  if (meta_present(&m, KEY("attention.causal")))
  {
    const GgufKv *c = meta_find(&m, KEY("attention.causal"), GGUF_BOOL);
    if (!c)
      return false;
    g->causal = c->v.u != 0;
  }
  if (meta_present(&m, KEY("target_feature")))
  {
    const GgufKv *f = meta_find(&m, KEY("target_feature"), GGUF_STRING);
    if (!f)
      return false;
    if (!strcmp(f->v.s, "hc_mixed"))
      g->feature = Q4X_DF_FEATURE_HC_MIXED;
    else if (strcmp(f->v.s, "mean") != 0)
      return meta_fail(&m, KEY("target_feature"), "must be mean or hc_mixed");
  }
  if (!df_check_hc_mixed(&m, g, t, n ? g->taps[n - 1] : -1, KEY("target_feature")))
    return false;
  g->n_taps = (int)n, g->n_embd = embd, g->n_vocab = vocab, g->valid_vocab = valid, g->final_tap = t->final_tap;
  g->sel_hidden = true, g->from_anchor = false, g->confidence = false;
  return true;
}


Q4xDflash *q4x_dflash_create_for(const Gguf *g, const Q4xDflashTarget *target, char err[GL_ERR_CAP])
{
  gl_clear(err);
  if (!g || !target)
    return gl_fail(err, "%s: %s", "q4x_dflash_create", "no drafter or no target"), NULL;
  Q4xDflash *d = calloc(1, sizeof *d);
  if (!d)
    return gl_fail(err, "%s: %s", "q4x_dflash_create", "out of memory"), NULL;
  d->model = g;
  if (!geometry(g, target, &d->geo, err))
    return free(d), NULL;
  const bool sp = d->geo.confidence; /* DSpark's tables, else DFlash2's */
  const DfRole *top = sp ? sp_tops : tops, *lay = sp ? sp_layers : layers;
  const size_t n_top = sp ? sizeof sp_tops / sizeof *sp_tops : sizeof tops / sizeof *tops;
  const size_t n_lay = sp ? sizeof sp_layers / sizeof *sp_layers : sizeof layers / sizeof *layers;
  if (!df_claim_all(g, d, top, n_top, lay, n_lay, err))
    return free(d), NULL;
  return d;
}

void q4x_dflash_destroy(Q4xDflash *d) { free(d); }
