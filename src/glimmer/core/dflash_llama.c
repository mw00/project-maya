/* SPDX-License-Identifier: MIT */
#include <math.h>
#include <stdlib.h>
#include <string.h>

#include "dflash_llama.h"
#include "dflash_weights_impl.h"

/* llama.cpp's DFlash2 GGUF (architecture dflash, its candidate selector: unsloth's and gufo-org's Qwen4-35B-A3B
   drafters) read into Q4xDflash: llama.cpp's keys and names mapped to the roles dflash.c gives
   tools/convert/dflash2_gguf.py's (the names: llama.cpp's gguf-py tensor_mapping and conversion/qwen.py's
   DFlash2DraftModel, MIT; the target_feature key: gufo-org's tools/models/qwen4_35b_a3b/convert_dflash2.py, MIT) */

#define SP(s) "dflash." s
#define in df_meta_in
#define DF_LLAMA_MAT (QTYPE_MV | QTYPE_DECODE) /* every quantized matrix type + BF16 (excludes F32/F16) */

/* llama.cpp's name -> the role (dflash2_gguf.py's name) */
static const DfRole tops[] = {
    {"fc.weight", DF_TOP(fc), DF_LLAMA_MAT, {DF_D_TAPS, DF_D_EMBD}},
    {"enc.output_norm.weight", DF_TOP(hidden_norm), DF_F32, {DF_D_EMBD}},
    {"output_norm.weight", DF_TOP(output_norm), DF_F32, {DF_D_EMBD}},
    {"selector_hidden.weight", DF_TOP(sel_proj), DF_LLAMA_MAT, {DF_D_EMBD, DF_D_RANK}},
    {"selector_predecessor.weight", DF_TOP(sel_pred), DF_ROWS, {DF_D_RANK, DF_D_VOCAB}},
    {"selector_successor.weight", DF_TOP(sel_succ), DF_ROWS, {DF_D_RANK, DF_D_VOCAB}},
};

static const DfRole layers[] = {
    {"attn_norm.weight", DF_LAY(attn_norm), DF_F32, {DF_D_EMBD}},
    {"attn_q.weight", DF_LAY(q), DF_LLAMA_MAT, {DF_D_EMBD, DF_D_Q}},
    {"attn_k.weight", DF_LAY(k), DF_LLAMA_MAT, {DF_D_EMBD, DF_D_KV}},
    {"attn_v.weight", DF_LAY(v), DF_LLAMA_MAT, {DF_D_EMBD, DF_D_KV}},
    {"attn_output.weight", DF_LAY(out), DF_LLAMA_MAT, {DF_D_Q, DF_D_EMBD}},
    {"attn_q_norm.weight", DF_LAY(q_norm), DF_F32, {DF_D_HEAD}},
    {"attn_k_norm.weight", DF_LAY(k_norm), DF_F32, {DF_D_HEAD}},
    {"ffn_norm.weight", DF_LAY(ffn_norm), DF_F32, {DF_D_EMBD}},
    {"ffn_gate.weight", DF_LAY(gate), DF_LLAMA_MAT, {DF_D_EMBD, DF_D_FF}},
    {"ffn_up.weight", DF_LAY(up), DF_LLAMA_MAT, {DF_D_EMBD, DF_D_FF}},
    {"ffn_down.weight", DF_LAY(down), DF_LLAMA_MAT, {DF_D_FF, DF_D_EMBD}},
    {"attn_conv_base", DF_LAY(attn_conv), DF_F32, {DF_D_EMBD, DF_D_CONV, DF_D_TWO}},
    {"attn_conv_proj.weight", DF_LAY(attn_conv_proj), DF_LLAMA_MAT, {DF_D_EMBD, DF_D_CONV_PROJ}},
    {"ffn_conv_base", DF_LAY(ffn_conv), DF_F32, {DF_D_EMBD, DF_D_CONV, DF_D_TWO}},
    {"ffn_conv_proj.weight", DF_LAY(ffn_conv_proj), DF_LLAMA_MAT, {DF_D_EMBD, DF_D_CONV_PROJ}},
};

/* a float key, if present, equal to want (a scale the kernels do not apply) */
static bool unit(GgufMeta *m, const char *key, float want, const char *why)
{
  if (!meta_present(m, key))
    return true;
  const GgufKv *kv = meta_find(m, key, GGUF_FLOAT32);
  return kv && (kv->v.f == want || meta_fail(m, key, why));
}

/* a bool key, absent false */
static bool flag(GgufMeta *m, const char *key, bool *out)
{
  *out = false;
  if (!meta_present(m, key))
    return true;
  const GgufKv *kv = meta_find(m, key, GGUF_BOOL);
  return kv && ((*out = kv->v.u != 0), true);
}

bool q4x_dflash_llama_is(const Gguf *g)
{
  const char *arch = g ? gguf_arch(g) : NULL;
  return arch && !strcmp(arch, "dflash") && gguf_tensor(g, "selector_hidden.weight");
}

static bool geometry(const Gguf *gg, const Q4xDflashTarget *t, int feature, Q4xDflashGeometry *g, char *err)
{
  GgufMeta m = {gg, err, NULL, 0};
  int embd = 0, kernel = 0, rot = 0, valid = 0;
  if (!df_validate_target(t, "q4x_dflash_llama_create", &valid, err))
    return false;
  if (!meta_text_is(&m, "general.architecture", "dflash"))
    return false;
  if (!gguf_tensor(gg, "selector_hidden.weight"))
    return gl_fail(err, "%s: %s", "selector_hidden.weight", "missing: not llama.cpp's DFlash2 (DSpark's file?)");
  if (!in(&m, SP("block_count"), 1, Q4X_DFLASH_MAX_LAYERS, "its layers past Q4X_DFLASH_MAX_LAYERS", &g->n_layers) ||
      !in(&m, SP("embedding_length"), t->n_embd, t->n_embd, "not the target's width", &embd) ||
      !in(&m, SP("feed_forward_length"), 1, INT_MAX, "no width", &g->ff) ||
      !in(&m, SP("attention.head_count"), 1, INT_MAX, "no heads", &g->n_heads) ||
      !in(&m, SP("attention.head_count_kv"), 1, INT_MAX, "no heads", &g->n_kv_heads) ||
      !in(&m, SP("attention.key_length"), Q4X_DFLASH_HEAD_DIM, Q4X_DFLASH_HEAD_DIM, "not the kernel's head dim (128)",
          &g->head_dim) ||
      !meta_uint_is(&m, SP("attention.value_length"), Q4X_DFLASH_HEAD_DIM) ||
      (meta_present(&m, SP("rope.dimension_count")) &&
       !in(&m, SP("rope.dimension_count"), Q4X_DFLASH_HEAD_DIM, Q4X_DFLASH_HEAD_DIM,
           "not the head dim (the kernel ropes the whole head)", &rot)) ||
      !in(&m, SP("attention.sliding_window"), 1, Q4X_DFLASH_WINDOW_MAX, "a window past Q4X_DFLASH_WINDOW_MAX",
          &g->window) ||
      !in(&m, SP("block_size"), 2, Q4X_DFLASH_BLOCK_MAX, "a block past Q4X_DFLASH_BLOCK_MAX", &g->block) ||
      !in(&m, "tokenizer.ggml.mask_token_id", 0, valid - 1, "not a token of the vocabulary", &g->mask_token) ||
      !in(&m, SP("conv_kernel_size"), Q4X_DFLASH_CONV, Q4X_DFLASH_CONV, "not the kernel's taps (2)", &kernel) ||
      !in(&m, SP("conv_group_size"), 1, t->n_embd, "no group", &g->conv_group) ||
      !in(&m, SP("selector_rank"), 1, INT_MAX, "no rank", &g->sel_rank) ||
      !in(&m, SP("selector_top_k"), 1, Q4X_DFLASH_TOPK_MAX, "more candidates than Q4X_DFLASH_TOPK_MAX", &g->sel_top_k) ||
      !meta_real(&m, SP("attention.layer_norm_rms_epsilon"), &g->eps) ||
      !meta_rope_base_for(&m, SP("rope.freq_base"), Q4X_DFLASH_HEAD_DIM, &g->rope_base))
    return false;
  if (!df_check_heads(&m, g, SP("attention.head_count"), SP("attention.head_count_kv")) ||
      !df_check_conv_sel_win(&m, g, embd, SP("conv_group_size"), SP("selector_rank"),
                             SP("attention.sliding_window")))
    return false;
  if (meta_present(&m, SP("attention.sliding_window_pattern")))
  {
    bool swa[Q4X_DFLASH_MAX_LAYERS];
    if (!meta_flags(&m, SP("attention.sliding_window_pattern"), (size_t)g->n_layers, swa))
      return false;
    for (int l = 0; l < g->n_layers; l++)
      if (!swa[l])
        return meta_fail(&m, SP("attention.sliding_window_pattern"), "a layer not sliding: the kernel windows every one");
  }
  /* scales the kernels do not apply: absent or 1 (llama.cpp writes logit_scale 1 from output_multiplier) */
  if (!unit(&m, SP("logit_scale"), 1.0f, "not 1: the head's logits are not scaled here") ||
      !unit(&m, SP("embedding_scale"), 1.0f, "not 1: the borrowed embedding is not scaled here") ||
      !unit(&m, SP("attention.value_scale"), 1.0f, "not 1: the attention's values are not scaled here"))
    return false;
  int64_t taps[Q4X_MAX_TAPS];
  size_t n = 0;
  if (!meta_ints(&m, SP("target_layers"), 1, Q4X_MAX_TAPS, taps, &n))
    return false;
  for (size_t i = 0; i < n; i++)
  {
    if (taps[i] < 1 || taps[i] > t->n_layers)
      return meta_fail(&m, SP("target_layers"), "a tap at the embedding or past the target's layers, or out of order");
    const int64_t out = taps[i] - 1; /* the layer before's output: the house's tap, the checkpoint's id */
    if (i && out <= g->taps[i - 1])
      return meta_fail(&m, SP("target_layers"), "a tap at the embedding or past the target's layers, or out of order");
    g->taps[i] = (int32_t)out;
  }
  g->softcap = 0.0f;
  if (meta_present(&m, SP("final_logit_softcapping")) && !meta_real(&m, SP("final_logit_softcapping"), &g->softcap))
    return false;
  if (!flag(&m, SP("selector_softcap_after_correction"), &g->softcap_after) || !flag(&m, SP("attention.causal"), &g->causal))
    return false;
  if (g->softcap_after && !(g->softcap > 0.0f))
    return meta_fail(&m, SP("selector_softcap_after_correction"), "set without final_logit_softcapping");
  if (feature != Q4X_DF_FEATURE_FILE && feature != Q4X_DF_FEATURE_MEAN && feature != Q4X_DF_FEATURE_HC_MIXED)
    return gl_fail(err, "q4x_dflash_llama_create: a feature neither mean nor hc_mixed (%d)", feature);
  g->feature = Q4X_DF_FEATURE_MEAN; /* absent: the streams' mean (llama.cpp's Qwen4 target's, gufo's reading) */
  if (meta_present(&m, SP("target_feature")))
  {
    const GgufKv *f = meta_find(&m, SP("target_feature"), GGUF_STRING);
    if (!f)
      return false;
    if (!strcmp(f->v.s, "hc_mixed"))
      g->feature = Q4X_DF_FEATURE_HC_MIXED;
    else if (strcmp(f->v.s, "stream_mean") != 0)
      return meta_fail(&m, SP("target_feature"), "must be stream_mean or hc_mixed");
    if (feature != Q4X_DF_FEATURE_FILE && feature != g->feature) /* (a pack's setting against the file's own) */
      return meta_fail(&m, SP("target_feature"), feature == Q4X_DF_FEATURE_HC_MIXED
                                                      ? "stream_mean, but the drafter's feature given is hc_mixed"
                                                      : "hc_mixed, but the drafter's feature given is mean");
  }
  else if (feature != Q4X_DF_FEATURE_FILE) /* (none recorded: the pack's) */
    g->feature = feature;
  if (!df_check_hc_mixed(&m, g, t, n ? g->taps[n - 1] : -1, SP("target_feature")))
    return false;
  g->n_taps = (int)n, g->n_embd = embd, g->n_vocab = t->n_vocab, g->valid_vocab = valid, g->final_tap = false;
  g->sel_hidden = true, g->from_anchor = false, g->confidence = false;
  return true;
}


Q4xDflash *q4x_dflash_llama_create_for(const Gguf *g, const Q4xDflashTarget *target, int feature, char err[GL_ERR_CAP])
{
  gl_clear(err);
  if (!g || !target)
    return gl_fail(err, "%s: %s", "q4x_dflash_llama_create", "no drafter or no target"), NULL;
  if (target->final_tap)
    return gl_fail(err, "%s: %s", "q4x_dflash_llama_create", "a final-norm tap: llama.cpp's layout records none"),
           NULL;
  Q4xDflash *d = calloc(1, sizeof *d);
  if (!d)
    return gl_fail(err, "%s: %s", "q4x_dflash_llama_create", "out of memory"), NULL;
  d->model = g;
  if (!geometry(g, target, feature, &d->geo, err) ||
      !df_claim_all(g, d, tops, sizeof tops / sizeof *tops, layers, sizeof layers / sizeof *layers, err))
    return free(d), NULL;
  return d;
}
