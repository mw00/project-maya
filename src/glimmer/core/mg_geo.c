/* SPDX-License-Identifier: MIT */
#include <limits.h>
#include <math.h>
#include <string.h>

#include "gguf_meta.h"
#include "err.h"
#include "fq4.h"
#include "ops.h"
#include "q4x_ops.h"
#include "mg_weights.h"

#define ARCH "muse-glimmer"

static bool attention(GgufMeta *m, MgGeometry *g)
{
  const char *rkey = meta_present(m, ARCH ".rope.freq_base_swa") ? ARCH ".rope.freq_base_swa" : ARCH ".rope.freq_base";
  const bool ok =
      meta_uint_in(m, ARCH ".attention.head_count", 1, INT_MAX / Q4X_QK_HEAD_NARROW, &g->n_heads) &&
      meta_uint_in(m, ARCH ".attention.head_count_kv", 1, g->n_heads, &g->n_kv_heads) &&
      (g->n_heads % g->n_kv_heads == 0 || meta_fail(m, ARCH ".attention.head_count_kv", "not a heads' divisor")) &&
      (g->n_heads / g->n_kv_heads <= Q4X_GQA_MAX ||
       meta_fail(m, ARCH ".attention.head_count_kv", "more query heads a key head than the attention's tile")) &&
      meta_uint_is(m, ARCH ".attention.key_length", Q4X_QK_HEAD_NARROW) && (g->head_dim = Q4X_QK_HEAD_NARROW) &&
      meta_uint_is(m, ARCH ".attention.value_length", (uint64_t)g->head_dim) &&
      (!meta_present(m, ARCH ".rope.dimension_count") ||
       meta_uint_is(m, ARCH ".rope.dimension_count", (uint64_t)g->head_dim)) &&
      (g->rope_dim = g->head_dim) &&
      meta_rope_base_for(m, rkey, g->rope_dim, &g->rope_base) &&
      meta_uint_in(m, ARCH ".attention.sliding_window", 1, OPS_ATTN_MAX_KEYS, &g->window) &&
      meta_flags(m, ARCH ".attention.sliding_window_pattern", (size_t)g->n_layers, g->is_swa);
  if (!ok)
    return false;
  g->n_swa = 0, g->n_global = 0;
  for (int l = 0; l < g->n_layers; l++)
    if (g->is_swa[l])
      g->n_swa++;
    else
      g->n_global++;
  return true;
}

bool mg_geometry(const Gguf *model, MgGeometry *g, char err[GL_ERR_CAP])
{
  gl_clear(err);
  if (!model || !g)
    return gl_fail(err, "mg_geometry: no model or geometry output");
  GgufMeta m = {model, err, NULL, 0};
  memset(g, 0, sizeof *g);
  int ctx = 0;
  const bool ok =
      meta_text_is(&m, "general.architecture", ARCH) &&
      meta_uint_in(&m, ARCH ".block_count", 1, MG_MAX_LAYERS, &g->n_layers) &&
      meta_uint_in(&m, ARCH ".embedding_length", FQ4_GROUP, OPS_RMS_ADD_MAX_DIM, &g->n_embd) &&
      (g->n_embd % FQ4_GROUP == 0 ||
       meta_fail(&m, ARCH ".embedding_length", "not a multiple of 256 (Q4_K / FQ4 block alignment)")) &&
      meta_uint_in(&m, ARCH ".feed_forward_length", FQ4_GROUP, GGUF_DIM_MAX, &g->n_ff) &&
      (g->n_ff % FQ4_GROUP == 0 ||
       meta_fail(&m, ARCH ".feed_forward_length", "not a multiple of 256 (Q4_K / FQ4 block alignment)")) &&
      meta_uint_in(&m, ARCH ".context_length", 1, OPS_ATTN_MAX_KEYS, &ctx) &&
      meta_real(&m, ARCH ".attention.layer_norm_rms_epsilon", &g->rms_eps) &&
      (g->rms_eps > 0.0f && isfinite(g->rms_eps) ? true
                                                 : meta_fail(&m, ARCH ".attention.layer_norm_rms_epsilon", "not > 0")) &&
      meta_real(&m, ARCH ".logit_scale", &g->logit_scale) &&
      (g->logit_scale > 0.0f && isfinite(g->logit_scale) ? true : meta_fail(&m, ARCH ".logit_scale", "not > 0")) &&
      attention(&m, g);
  if (!ok)
    return false;
  if (meta_present(&m, ARCH ".final_logit_softcapping") &&
      !meta_real_nonneg(&m, ARCH ".final_logit_softcapping", &g->softcap))
    return false;
  const GgufTensor *e = gguf_tensor(model, "token_embd.weight");
  if (!e || e->n_dims != 2 || e->dims[0] != (uint64_t)g->n_embd || e->dims[1] < 1 || e->dims[1] > GGUF_DIM_MAX)
    return gl_fail(err, "token_embd.weight: missing, or not n_embd x the vocabulary");
  if (meta_present(&m, ARCH ".vocab_size") && !meta_uint_is(&m, ARCH ".vocab_size", e->dims[1]))
    return false;
  g->n_vocab = (int)e->dims[1];
  g->native_ctx = (uint32_t)ctx;
  g->post_norm_eps = MG_POST_NORM_EPS;
  return true;
}
