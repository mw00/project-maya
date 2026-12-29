/* SPDX-License-Identifier: MIT */
#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>

#include "err.h"
#include "mg_weights.h"
#include "qtype.h"
#include "gguf_meta.h"

#define TY(name) (1ull << QTYPE_##name)
#define MAT QTYPE_MV
#define EMBED QTYPE_EMBED
#define RAW 0
#define F32 TY(F32)
#define NAME_MAX_LEN 64

typedef enum Dim { D_NONE, D_EMBD, D_VOCAB, D_FF, D_Q, D_KV, D_HEAD } Dim;

typedef struct Role
{
  const char *name;
  size_t field;
  uint32_t path;
  uint64_t types;
  Dim dims[GGUF_MAX_DIMS];
} Role;

#define TOP(f) offsetof(MgWeights, f)
#define LAY(f) offsetof(MgLayer, f)

static const Role tops[] = {
    {"token_embd.weight", TOP(embed), EMBED, 0, {D_EMBD, D_VOCAB}},
    {"output_norm.weight", TOP(output_norm), RAW, F32, {D_EMBD}},
    {"output.weight", TOP(output), MAT, 0, {D_EMBD, D_VOCAB}},
};

static const Role roles[] = {
    {"attn_norm.weight", LAY(attn_norm), RAW, F32, {D_EMBD}},
    {"post_attention_norm.weight", LAY(attn_post_norm), RAW, F32, {D_EMBD}},
    {"attn_q.weight", LAY(q), MAT, 0, {D_EMBD, D_Q}},
    {"attn_k.weight", LAY(k), MAT, 0, {D_EMBD, D_KV}},
    {"attn_v.weight", LAY(v), MAT, 0, {D_EMBD, D_KV}},
    {"attn_gate.weight", LAY(gate), MAT, 0, {D_EMBD, D_Q}},
    {"attn_output.weight", LAY(out), MAT, 0, {D_Q, D_EMBD}},
    {"attn_q_norm.weight", LAY(q_norm), RAW, F32, {D_HEAD}},
    {"attn_k_norm.weight", LAY(k_norm), RAW, F32, {D_HEAD}},
    {"ffn_norm.weight", LAY(ffn_norm), RAW, F32, {D_EMBD}},
    {"post_ffw_norm.weight", LAY(ffn_post_norm), RAW, F32, {D_EMBD}},
    {"ffn_gate.weight", LAY(ffn_gate), MAT, 0, {D_EMBD, D_FF}},
    {"ffn_up.weight", LAY(ffn_up), MAT, 0, {D_EMBD, D_FF}},
    {"ffn_down.weight", LAY(ffn_down), MAT, 0, {D_FF, D_EMBD}},
};

static uint64_t dim_of(const MgGeometry *g, Dim d)
{
  switch (d)
  {
  case D_EMBD: return (uint64_t)g->n_embd;
  case D_VOCAB: return (uint64_t)g->n_vocab;
  case D_FF: return (uint64_t)g->n_ff;
  case D_Q: return (uint64_t)g->n_heads * (uint64_t)g->head_dim;
  case D_KV: return (uint64_t)g->n_kv_heads * (uint64_t)g->head_dim;
  case D_HEAD: return (uint64_t)g->head_dim;
  default: return 0;
  }
}

static const GgufTensor *claim(const Gguf *model, const MgGeometry *g, bool *taken, const Role *r, const char *name,
                               char *err)
{
  uint64_t want[GGUF_MAX_DIMS];
  int n = 0;
  for (; n < GGUF_MAX_DIMS && r->dims[n] != D_NONE; n++)
    want[n] = dim_of(g, r->dims[n]);
  const GgufTensor *t = gguf_claim_tensor(model, taken, name, want, n, r->path, r->types, err);
  if (t && t->type == QTYPE_NVFP4)
    return gl_fail(err, "%s: NVFP4 requires companion tensor scales not supported by muse-glimmer", name), NULL;
  return t;
}

void mg_weights_destroy(MgWeights *w) { free(w); }

MgWeights *mg_weights_create(const Gguf *model, char err[GL_ERR_CAP])
{
  gl_clear(err);
  if (!model)
    return gl_fail(err, "mg_weights_create: no model"), NULL;
  MgWeights *w = calloc(1, sizeof *w);
  bool *taken = calloc(model->n_tensors ? model->n_tensors : 1, sizeof *taken);
  if (!w || !taken)
    return free(w), free(taken), gl_fail(err, "mg_weights_create: out of memory"), NULL;
  w->model = model;
  const MgGeometry *g = &w->geo;
  bool ok = mg_geometry(model, &w->geo, err);
  for (size_t i = 0; ok && i < sizeof tops / sizeof *tops; i++)
    ok = (*(const GgufTensor **)((char *)w + tops[i].field) = claim(model, g, taken, &tops[i], tops[i].name, err)) !=
         NULL;
  char name[NAME_MAX_LEN];
  for (int l = 0; ok && l < g->n_layers; l++)
    for (size_t i = 0; ok && i < sizeof roles / sizeof *roles; i++)
    {
      snprintf(name, sizeof name, "blk.%d.%s", l, roles[i].name);
      ok = (*(const GgufTensor **)((char *)&w->layer[l] + roles[i].field) =
                claim(model, g, taken, &roles[i], name, err)) != NULL;
    }
  ok = ok && gguf_check_unclaimed(model, taken, NULL, NULL, "a tensor no role of muse-glimmer takes", err);
  free(taken);
  if (!ok)
    return free(w), NULL;
  return w;
}
