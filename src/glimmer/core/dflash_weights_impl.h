/* SPDX-License-Identifier: MIT */
/* Shared internal GGUF schema & tensor-claiming helpers for DFlash2/DSpark loaders (dflash.c, dflash_llama.c). */
#ifndef GLIMMER_Q4X_DFLASH_IMPL_H
#define GLIMMER_Q4X_DFLASH_IMPL_H

#include <limits.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

#include "err.h"
#include "ops.h"
#include "qtype.h"
#include "dflash_types.h"
#include "gguf_meta.h"

#define DF_MAT (QTYPE_MV | QTYPE_MM)
#define DF_ROWS QTYPE_EMBED
#define DF_F32 0
#define DF_DECODED QTYPE_DECODE
#define DF_T_F32 0
#define DF_NAME_MAX 64

#define DF_TOP(f) offsetof(Q4xDflash, f)
#define DF_LAY(f) offsetof(Q4xDflashLayer, f)

typedef enum DfDim
{
  DF_D_NONE,
  DF_D_EMBD,
  DF_D_TAPS,
  DF_D_Q,
  DF_D_KV,
  DF_D_HEAD,
  DF_D_FF,
  DF_D_CONV,
  DF_D_CONV_PROJ,
  DF_D_RANK,
  DF_D_VOCAB,
  DF_D_TWO,
  DF_D_ONE,
  DF_D_CONF
} DfDim;

typedef struct DfRole
{
  const char *name;
  size_t field;
  uint32_t path;
  DfDim dims[3];
} DfRole;

static inline uint64_t df_role_dim(const Q4xDflashGeometry *g, DfDim d)
{
  switch (d)
  {
  case DF_D_EMBD: return (uint64_t)g->n_embd;
  case DF_D_TAPS: return (uint64_t)g->n_taps * (uint64_t)g->n_embd;
  case DF_D_Q: return (uint64_t)g->n_heads * (uint64_t)g->head_dim;
  case DF_D_KV: return (uint64_t)g->n_kv_heads * (uint64_t)g->head_dim;
  case DF_D_HEAD: return (uint64_t)g->head_dim;
  case DF_D_FF: return (uint64_t)g->ff;
  case DF_D_CONV: return Q4X_DFLASH_CONV;
  case DF_D_CONV_PROJ: return 2ull * Q4X_DFLASH_CONV * (uint64_t)(g->n_embd / g->conv_group);
  case DF_D_RANK: return (uint64_t)g->sel_rank;
  case DF_D_VOCAB: return (uint64_t)g->n_vocab;
  case DF_D_TWO: return 2;
  case DF_D_ONE: return 1;
  case DF_D_CONF: return (uint64_t)g->n_embd + (uint64_t)g->sel_rank;
  default: return 0;
  }
}

static inline const GgufTensor *df_claim_one(const Gguf *g, bool *taken, const Q4xDflashGeometry *geo, const DfRole *r,
                                             const char *name, char err[GL_ERR_CAP])
{
  uint64_t want[3];
  int n = 0;
  for (; n < 3 && r->dims[n] != DF_D_NONE; n++)
    want[n] = df_role_dim(geo, r->dims[n]);
  return gguf_claim_tensor(g, taken, name, want, n, r->path, 1ull << DF_T_F32, err);
}

static inline bool df_meta_in(GgufMeta *m, const char *key, int lo, int hi, const char *why, int *out)
{
  int v;
  if (!meta_uint_in(m, key, 0, INT_MAX, &v))
    return false;
  if (v < lo || v > hi)
    return meta_fail(m, key, why);
  *out = v;
  return true;
}

static inline bool df_validate_target(const Q4xDflashTarget *t, const char *fn, int *valid_out, char err[GL_ERR_CAP])
{
  if (t->n_embd < 1 || t->n_layers < 1 || t->n_vocab < 1)
    return gl_fail(err, "%s: invalid target geometry", fn);
  const int valid = t->valid_vocab ? t->valid_vocab : t->n_vocab;
  if (valid < 1 || valid > t->n_vocab)
    return gl_fail(err, "%s: target valid_vocab past n_vocab", fn);
  *valid_out = valid;
  return true;
}

static inline bool df_check_heads(GgufMeta *m, const Q4xDflashGeometry *g, const char *k_heads, const char *k_kv)
{
  if (g->n_heads % g->n_kv_heads)
    return meta_fail(m, k_kv, "the heads not a multiple of it");
  if ((uint64_t)g->n_heads * (uint64_t)g->head_dim > INT_MAX)
    return meta_fail(m, k_heads, "heads * head_dim out of range");
  return true;
}

static inline bool df_check_conv_sel_win(GgufMeta *m, const Q4xDflashGeometry *g, int embd, const char *k_conv,
                                         const char *k_rank, const char *k_win)
{
  if (embd % g->conv_group)
    return meta_fail(m, k_conv, "does not divide the width");
  if (g->sel_rank % QTYPE_Q8_0_VALUES) /* (q4x_df_select's: its codebooks' rows Q8_0, 32 a block) */
    return meta_fail(m, k_rank, "not a multiple of 32 (its codebooks' Q8_0 blocks)");
  if (g->window < g->block) /* (q4x_df_attn's: a block's queries within its window) */
    return meta_fail(m, k_win, "below the block size");
  return true;
}

static inline bool df_check_hc_mixed(GgufMeta *m, const Q4xDflashGeometry *g, const Q4xDflashTarget *t, int last_tap,
                                     const char *k_feat)
{
  if (g->feature != Q4X_DF_FEATURE_HC_MIXED)
    return true;
  if (!t->hc_mixed)
    return meta_fail(m, k_feat, "hc_mixed, but this target captures no mixed taps (q4x's alone)");
  if (last_tap + 1 >= t->n_layers) /* (read in layer taps[i] + 1) */
    return meta_fail(m, k_feat, "hc_mixed with a tap at the last layer: no layer after it to mix");
  return true;
}

static inline bool df_claim_all(const Gguf *g, Q4xDflash *d, const DfRole *top, size_t n_top, const DfRole *lay,
                                size_t n_lay, char err[GL_ERR_CAP])
{
  bool *taken = calloc(g->n_tensors ? g->n_tensors : 1, sizeof *taken);
  if (!taken)
    return gl_fail(err, "dflash: out of memory");
  bool ok = true;
  for (size_t i = 0; ok && i < n_top; i++)
    ok = (*(const GgufTensor **)((char *)d + top[i].field) = df_claim_one(g, taken, &d->geo, &top[i], top[i].name, err)) != NULL;
  char name[DF_NAME_MAX];
  for (int l = 0; ok && l < d->geo.n_layers; l++)
    for (size_t i = 0; ok && i < n_lay; i++)
    {
      snprintf(name, sizeof name, "blk.%d.%s", l, lay[i].name);
      ok = (*(const GgufTensor **)((char *)&d->layer[l] + lay[i].field) =
                df_claim_one(g, taken, &d->geo, &lay[i], name, err)) != NULL;
    }
  const bool sp = d->geo.confidence;
  if (ok && !sp)
  {
    const uint32_t pt = d->sel_pred->type, st = d->sel_succ->type;
    const bool q4k_ok = (d->geo.sel_rank % QTYPE_Q4_K_VALUES) == 0;
    const bool pt_ok = pt == QTYPE_Q8_0 || pt == QTYPE_BF16 || (pt == QTYPE_Q4_K && q4k_ok);
    const bool cb_ok = pt == st && pt_ok;
    if (!cb_ok)
      ok = gl_fail(err,
                      "%s: not matching Q8_0, BF16, or Q4_K (DFlash2 selector codebooks require matching Q8_0, BF16, "
                      "or Q4_K with rank %% 256 == 0)",
                      !pt_ok ? d->sel_pred->name : d->sel_succ->name);
  }
  if (ok && sp && d->conf_proj->type != QTYPE_BF16 && d->conf_proj->type != QTYPE_F32)
    ok = gl_fail(err, "conf_proj.weight: not BF16 or F32 (the confidence head's dots read it by value)");
  if (ok && !d->geo.conv_group && d->geo.n_embd > OPS_RMS_ADD_MAX_DIM)
    ok = gl_fail(err, "embedding_length: past OPS_RMS_ADD_MAX_DIM");
  ok = ok && gguf_check_unclaimed(g, taken, NULL, NULL, "a tensor no role of the drafter takes", err);
  free(taken);
  return ok;
}

#endif
