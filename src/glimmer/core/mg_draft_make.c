/* SPDX-License-Identifier: MIT */
/* Muse-Glimmer-1.5 DFlash-2 (B=16) drafter setup: tap/geometry validation, GPU upload, uniform-Q4_K -> FQ4 repack,
   K+V/gate+up joint concat for non-repacked tensors, coherent mapped overflow control, and DfBuf borrowing f->scratch */
#include <stdlib.h>

#include "mg_impl.h"
#include "err.h"
#include "mm.h"
#include "upload.h"
#include "qtype.h"

bool mg_df_validate(MgForward *f, const Q4xDflash *df, uint32_t window, Q4xDflashGeometry *gw_out,
                    uint64_t *scratch_out, char *err)
{
  *scratch_out = 0;
  const MgGeometry *g = &f->w->geo;
  if (!df_validate_taps(df ? &df->geo : NULL, g->n_layers, false, f->tap_of, MG_MAX_LAYERS, err))
    return false;
  if (!df)
    return true;
  const Q4xDflashGeometry *dg = &df->geo;
  if (dg->n_embd != g->n_embd || dg->n_vocab != g->n_vocab || dg->confidence || !dg->conv_group)
    return gl_fail(err, "mg: drafter does not match model geometry or is not DFlash2");
  if (window && (window < (uint32_t)dg->block || window > Q4X_DFLASH_WINDOW_MAX))
    return gl_fail(err, "mg: dflash_window below block size or past Q4X_DFLASH_WINDOW_MAX");
  Q4xDflashGeometry gw = *dg;
  gw.window = window ? (int)window : dg->window;
  gw.block = dg->block * MG_DRAFT_LANES;
  f->df_window = (uint32_t)gw.window < f->max_ctx ? (uint32_t)gw.window : f->max_ctx;
  f->df_ring = df_ring_size((uint32_t)gw.window, MG_MAX_BACK + 1u, f->max_ctx);
  *gw_out = gw;
  *scratch_out = df_buffers_scratch_bytes(&gw, f->max_tokens, f->max_ctx, f->df_ring);
  return *scratch_out > 0 || gl_fail(err, "mg: invalid drafter buffer geometry");
}

static bool df_mm_takes_init(void *ctx, uint32_t type, uint32_t rows, uint32_t cols)
{
  (void)ctx;
  return (type == QTYPE_BF16 || mm_known(type)) && mm_fits(type, rows, cols);
}

enum { DF_LAYER_MATS = 7 }; /* q, k, v, out, gate, up, down */

static MgFq4Want df_want(const MgForward *f, const GgufTensor *t, uint32_t rows, uint32_t cols, bool with_next)
{
  const void *src = t ? f->df_dev[t - f->df->model->tensors] : NULL;
  return (MgFq4Want){.t = t, .src = src, .rows = rows, .cols = cols, .with_next = with_next};
}

static uint32_t df_wants(const MgForward *f, MgFq4Want *out)
{
  const Q4xDflash *df = f->df;
  const Q4xDflashGeometry *dg = &df->geo;
  const uint32_t D = (uint32_t)dg->n_embd, T = (uint32_t)dg->n_taps * D, ff = (uint32_t)dg->ff;
  const uint32_t qdim = (uint32_t)(dg->n_heads * dg->head_dim), kvdim = (uint32_t)(dg->n_kv_heads * dg->head_dim);
  uint32_t n = 0;
  out[n++] = df_want(f, df->fc, D, T, false);
  for (int l = 0; l < dg->n_layers; l++)
  {
    const Q4xDflashLayer *L = &df->layer[l];
    out[n++] = df_want(f, L->q, qdim, D, false), out[n++] = df_want(f, L->k, kvdim, D, false);
    out[n++] = df_want(f, L->v, kvdim, D, false), out[n++] = df_want(f, L->out, D, qdim, false);
    out[n++] = df_want(f, L->gate, ff, D, true), out[n++] = df_want(f, L->up, ff, D, false);
    out[n++] = df_want(f, L->down, D, ff, false);
  }
  return n;
}

/* every fc / q / k / v / out / gate / up / down a uniform Q4_K repacks to FQ4, or none does: the drafter's host
   (hip_mg_draft.c) runs one path for all of them */
static bool repack_df_weights(MgForward *f, const Q4xDflash *df, char *err)
{
  MgFq4Want want[1 + DF_LAYER_MATS * Q4X_DFLASH_MAX_LAYERS];
  const uint32_t n = df_wants(f, want);
  if (!mg_fq4_scan(f, want, n, err))
    return false;
  for (uint32_t i = 0; i < n; i++)
    if (!want[i].uniform)
      return true;
  if (!(f->df_fq4 = calloc(df->model->n_tensors, sizeof *f->df_fq4)))
    return gl_fail(err, "out of memory (drafter FQ4 table)");
  for (uint32_t i = 0; i < n; i++)
  {
    const size_t idx = (size_t)(want[i].t - df->model->tensors);
    if (!mg_fq4_repack(f, &want[i], &f->df_fq4[idx], err))
      return false;
    ledger_free(f->ledger, f->df_dev[idx]);
    f->df_dev[idx] = NULL;
    f->df_in_joint[idx] = true;
  }
  f->df_w4a8 = true;
  return true;
}

bool mg_df_make(MgForward *f, const Q4xDflash *df, const Q4xDflashGeometry *gw, bool want_w4a8, char *err)
{
  if (!df)
    return true;
  f->df = df;
  if (!(f->df_in_joint = calloc(df->model->n_tensors ? df->model->n_tensors : 1, sizeof *f->df_in_joint)))
    return gl_fail(err, "out of memory");
  if (!gpu_upload_table(f->ledger, df->model, GPU_READ_PIECE, NULL, NULL, &f->df_dev, err))
    return false;
  if (want_w4a8 && !repack_df_weights(f, df, err))
    return false;
  f->df_all_mm = df_all_mm_ok(df, NULL, df_mm_takes_init, NULL);
  if (!df_join_kv(&f->bufs, f->ledger, df, f->df_dev, NULL, f->df_in_joint, f->df_joints, 2 * Q4X_DFLASH_MAX_LAYERS,
                  err))
    return false;
  f->df_bytes = gpu_table_bytes(df->model, f->df_dev, f->df_in_joint);
  return df_common_bufs_init(&f->bufs, f->ledger, gw, f->max_tokens, f->max_ctx, f->df_ring, f->scratch,
                             f->scratch_bytes, &f->taps, &f->df_pin_overflow, &f->df_overflow, &f->df_ovf, &f->d, err);
}

DraftWidths mg_draft_widths(const MgForward *f)
{
#ifndef MAYA_USE_HIP
  (void)f;
  return (DraftWidths){0};
#else
  if (!f || !f->df || f->int4 || !f->w4a8 || !f->all_ffn_fq4 || ledger_is_discrete(f->ledger))
    return (DraftWidths){0};
  /* Strix Halo, 2K of context (12K: 2-6% more, the same steps): 16 rows a token's time, 32 and 64 a tile of the matrix
     kernels, then a tile of 32 more */
  return (DraftWidths){.n = 3,
                       .w = {{16, 69000}, {32, 80000}, {64, 120000}},
                       .step = 32,
                       .step_us = 53000,
                       .base_us = 4000,
                       .lane_us = 4900};
#endif
}
