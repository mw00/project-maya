/* SPDX-License-Identifier: MIT */
/* Muse-Glimmer-1.5 DFlash-2 (B=16) seeding and batched drafting adapter over shared DfStdHost + df_*_exec.
   Borrows target raw tok_embd (no embd_norm) and target raw output head (no logit_scale or softcap).
   Repacked uniform-Q4_K drafter tensors run native FQ4 W4A8 (fused gate+up+SwiGLU, 3-way Q+K+V, 2-way K+V,
   reusing persistent f->act_d and f->x16 for temporary activations with zero extra VRAM) with async batched seeding. */
#include "mg_impl.h"
#include "gpu_util.h"
#include "err.h"
#include "mm.h"
#include "mv.h"
#include "ops.h"
#include "qtype.h"
#include "gpu_util.h"

typedef struct MgDfAdapter
{
  MgForward *f;
  DfStdBridge br;
  uint32_t th_quant_n; /* cached f->act_d row count for df_seed_lanes' d->th across layers 0..n_layers-1 */
} MgDfAdapter;

static uint64_t align256(uint64_t x) { return (x + 255ull) & ~255ull; }

static bool df_carve_act(uint8_t *base, uint64_t avail, uint32_t n, uint32_t cols, bool need_part, Fq4Act *out,
                         uint64_t *used_out)
{
  if (!base || !n || !cols || (cols % FQ4_GROUP))
    return false;
  const uint64_t q_b = align256((uint64_t)n * cols);
  const uint64_t sx_b = align256((uint64_t)n * (cols / FQ4_ACT_GROUP) * MG_F);
  const uint64_t xs_b = align256((uint64_t)n * (cols / FQ4_GROUP) * MG_F);
  const uint64_t pt_b = need_part ? sx_b : 0ull;
  const uint64_t tot = q_b + sx_b + xs_b + pt_b;
  if (tot > avail)
    return false;
  *out = (Fq4Act){.q = (int8_t *)base,
                  .sx = (float *)(base + q_b),
                  .xsum = (float *)(base + q_b + sx_b),
                  .cols = cols,
                  .cap_rows = n,
                  .part = need_part ? (float *)(base + q_b + sx_b + xs_b) : NULL};
  if (used_out)
    *used_out = tot;
  return true;
}

static uint32_t df_act_max_rows(uint64_t avail, uint32_t cols, bool need_part)
{
  if (!avail || !cols || (cols % FQ4_GROUP))
    return 0u;
  const uint64_t per_row = (uint64_t)cols + (need_part ? 2ull : 1ull) * (cols / FQ4_ACT_GROUP) * MG_F +
                           (cols / FQ4_GROUP) * MG_F;
  const uint64_t pad = (need_part ? 4ull : 3ull) * GPU_ARENA_ALIGN;
  return avail > pad ? (uint32_t)((avail - pad) / per_row) : 0u;
}

/* Quantize F32 x [n, cols] into f->act_d (when cols == D and n fits) or temporary slice in f->x16, and run k FQ4 mats.
   Supports chunking over n if total rows ever exceed temporary capacity. */
static bool df_fq4_run_k(MgDfAdapter *a, const GgufTensor *const *ts, const uint32_t *rows, float *const *ys,
                         const uint32_t *yss, uint32_t k, uint32_t cols, const float *x, uint32_t xs, uint32_t n)
{
  MgForward *f = a->f;
  if (!k || k > FQ4_JOINT_MAX)
    return false;
  const uint32_t D = (uint32_t)f->w->geo.n_embd;
  const bool use_act_d = f->act_d.q && cols == D && n <= f->act_d.cap_rows;
  if (use_act_d)
  {
    const bool reuse_th = (x == f->d.th && xs == D && a->th_quant_n == n);
    if (!reuse_th)
    {
      if (!fq4_quant_x(x, xs, n, cols, &f->act_d, f->st))
        return false;
      a->th_quant_n = (x == f->d.th && xs == D) ? n : 0u;
    }
    if (k == 1u)
      return fq4_mat(mg_df_fq4(f, ts[0]), rows[0], cols, &f->act_d, n, ys[0], yss[0], f->st);
    Fq4Out outs[FQ4_JOINT_MAX];
    for (uint32_t i = 0; i < k; i++)
      outs[i] = (Fq4Out){mg_df_fq4(f, ts[i]), rows[i], ys[i], yss[i]};
    return fq4_mat_multi(outs, k, cols, &f->act_d, n, f->st);
  }
  const uint32_t chunk_cap = df_act_max_rows(f->x16_bytes, cols, false);
  if (!chunk_cap)
    return false;
  for (uint32_t off = 0; off < n; off += chunk_cap)
  {
    const uint32_t m = n - off < chunk_cap ? n - off : chunk_cap;
    Fq4Act act;
    if (!df_carve_act((uint8_t *)f->x16, f->x16_bytes, m, cols, false, &act, NULL) ||
        !fq4_quant_x(x + (uint64_t)off * xs, xs, m, cols, &act, f->st))
      return false;
    if (k == 1u)
    {
      if (!fq4_mat(mg_df_fq4(f, ts[0]), rows[0], cols, &act, m, ys[0] + (uint64_t)off * yss[0], yss[0], f->st))
        return false;
    }
    else
    {
      Fq4Out outs[FQ4_JOINT_MAX];
      for (uint32_t i = 0; i < k; i++)
        outs[i] = (Fq4Out){mg_df_fq4(f, ts[i]), rows[i], ys[i] + (uint64_t)off * yss[i], yss[i]};
      if (!fq4_mat_multi(outs, k, cols, &act, m, f->st))
        return false;
    }
  }
  return true;
}

static bool h_df_mat(void *c, const GgufTensor *t, uint32_t rows, uint32_t cols, const float *x, uint32_t xs,
                     uint32_t n, float *y, uint32_t ys)
{
  MgDfAdapter *a = c;
  if (mg_df_fq4(a->f, t))
    return df_fq4_run_k(a, &t, &rows, &y, &ys, 1u, cols, x, xs, n);
  return a->br.std.host.mat(&a->br.std, t, rows, cols, x, xs, n, y, ys);
}

static bool h_df_mat2(void *c, const GgufTensor *t0, uint32_t rows0, float *y0, uint32_t ys0, const GgufTensor *t1,
                      uint32_t rows1, float *y1, uint32_t ys1, uint32_t cols, const float *x, uint32_t xs, uint32_t n)
{
  MgDfAdapter *a = c;
  if (!mg_df_fq4(a->f, t0))
    return a->br.std.host.mat2(&a->br.std, t0, rows0, y0, ys0, t1, rows1, y1, ys1, cols, x, xs, n);
  const GgufTensor *ts[2] = {t0, t1};
  const uint32_t rs[2] = {rows0, rows1}, yss[2] = {ys0, ys1};
  float *ys[2] = {y0, y1};
  return df_fq4_run_k(a, ts, rs, ys, yss, 2u, cols, x, xs, n);
}

static bool h_df_mat_n(void *c, const GgufTensor *const *t, const uint32_t *rows, float *const *y, const uint32_t *ys,
                       uint32_t k, uint32_t cols, const float *x, uint32_t xs, uint32_t n, bool ready)
{
  MgDfAdapter *a = c;
  if (!k || !mg_df_fq4(a->f, t[0]))
    return a->br.std.host.mat_n(&a->br.std, t, rows, y, ys, k, cols, x, xs, n, ready);
  return df_fq4_run_k(a, t, rows, y, ys, k, cols, x, xs, n);
}

static bool h_df_ffn(void *c, const Q4xDflashLayer *L, uint32_t D, uint32_t ff, uint32_t n, const float *x, float *out)
{
  MgDfAdapter *a = c;
  MgForward *f = a->f;
  const Fq4Mat *wg = mg_df_fq4(f, L->gate), *wu = mg_df_fq4(f, L->up), *wd = mg_df_fq4(f, L->down);
  if (!wg || !wu || !wd)
    return false;
  if (f->act_d.q && D == f->act_d.cols && n <= f->act_d.cap_rows)
  {
    Fq4Act act_ff;
    if (df_carve_act((uint8_t *)f->x16, f->x16_bytes, n, ff, true, &act_ff, NULL))
    {
      a->th_quant_n = 0u;
      return fq4_quant_x(x, D, n, D, &f->act_d, f->st) &&
             fq4_gate_up_swiglu(wg, wu, ff, D, &f->act_d, n, &act_ff, f->st) &&
             fq4_mat(wd, D, ff, &act_ff, n, out, D, f->st);
    }
  }
  /* General chunked path (e.g. n > f->act_d.cap_rows): carve both act_in and act_ff disjointly inside f->x16 */
  const uint64_t per_row = (uint64_t)D + (D / FQ4_ACT_GROUP) * MG_F + (D / FQ4_GROUP) * MG_F +
                           (uint64_t)ff + 2ull * (ff / FQ4_ACT_GROUP) * MG_F + (ff / FQ4_GROUP) * MG_F;
  const uint64_t pad = 8ull * GPU_ARENA_ALIGN;
  const uint32_t cap = f->x16_bytes > pad ? (uint32_t)((f->x16_bytes - pad) / per_row) : 0u;
  if (!cap)
    return false;
  for (uint32_t off = 0; off < n; off += cap)
  {
    const uint32_t m = n - off < cap ? n - off : cap;
    Fq4Act act_in, act_ff;
    uint64_t used = 0;
    if (!df_carve_act((uint8_t *)f->x16, f->x16_bytes, m, D, false, &act_in, &used) ||
        !df_carve_act((uint8_t *)f->x16 + used, f->x16_bytes - used, m, ff, true, &act_ff, NULL) ||
        !fq4_quant_x(x + (uint64_t)off * D, D, m, D, &act_in, f->st) ||
        !fq4_gate_up_swiglu(wg, wu, ff, D, &act_in, m, &act_ff, f->st) ||
        !fq4_mat(wd, D, ff, &act_ff, m, out + (uint64_t)off * D, D, f->st))
      return false;
  }
  return true;
}

/* Raw token embedding lookup (llama.cpp dflash2: no embd_norm applied to drafter tokens) */
static bool h_embed(void *c, const int32_t *tok, uint32_t n, float *h)
{
  const MgForward *f = ((MgDfAdapter *)c)->f;
  return ops_embed(f->w->embed->type, mg_dev(f, f->w->embed), (uint32_t)f->w->geo.n_embd, tok, n, 1u, h, f->st);
}

/* Raw target output head (no logit_scale, no softcap: drafter trained on unscaled logits) */
static bool h_head_ready(void *c, const float *x, uint32_t xs, uint32_t n, float *logits, bool ready)
{
  const MgDfAdapter *a = c;
  MgForward *f = a->f;
  const GgufTensor *t = f->w->output;
  const uint32_t V = (uint32_t)f->w->geo.n_vocab, D = (uint32_t)f->w->geo.n_embd;
  const Fq4Mat *fw = mg_fq4(f, t);
  if (fw)
  {
    if (f->act_d.q && n <= f->act_d.cap_rows)
      return fq4_quant_x(x, xs, n, D, &f->act_d, f->st) && fq4_mat(fw, V, D, &f->act_d, n, logits, V, f->st);
    const uint32_t cap = df_act_max_rows(f->x16_bytes, D, false);
    if (!cap)
      return false;
    for (uint32_t off = 0; off < n; off += cap)
    {
      const uint32_t m = n - off < cap ? n - off : cap;
      Fq4Act act;
      if (!df_carve_act((uint8_t *)f->x16, f->x16_bytes, m, D, false, &act, NULL) ||
          !fq4_quant_x(x + (uint64_t)off * xs, xs, m, D, &act, f->st) ||
          !fq4_mat(fw, V, D, &act, m, logits + (uint64_t)off * V, V, f->st))
        return false;
    }
    return true;
  }
  const uint32_t out_type = mg_type(f, t);
  const uint32_t v16 = V & ~15u, rem = V - v16;
  const bool mm = a->br.std.mm && (out_type == QTYPE_BF16 || mm_known(out_type)) && mm_fits(out_type, v16, D);
  if (v16 && (!rem || !(V % 8)) && mm)
  {
    const uint8_t *w = mg_dev(f, t);
    if (!mm_tokens(out_type, w, v16, logits, V, NULL, 0, NULL, 0, D, x, xs, n, f->x16, f->df_overflow, ready, f->st))
      return false;
    return !rem || mv_strided(out_type, w + (uint64_t)v16 * (t->bytes / V), rem, D, x, xs, n,
                              logits + v16, V, f->st);
  }
  return mv_strided(out_type, mg_dev(f, t), V, D, x, xs, n, logits, V, f->st);
}

static bool h_head(void *c, const float *x, uint32_t xs, uint32_t n, float *logits)
{
  return h_head_ready(c, x, xs, n, logits, false);
}

static const void *h_df_dev(void *c, const GgufTensor *t)
{
  MgDfAdapter *a = c;
  return a->br.std.host.dev(&a->br.std, t);
}

static bool h_df_after_sync(void *c, char *err)
{
  MgDfAdapter *a = c;
  return a->br.std.host.after_sync(&a->br.std, err);
}

static void a_customize_host(void *c, DfHost *out)
{
  MgDfAdapter *a = c;
  a->th_quant_n = 0u;
  if (!a->f->df_w4a8)
    return;
  out->ctx = a;
  out->dev = h_df_dev;
  out->mat = h_df_mat;
  out->mat2 = h_df_mat2;
  out->embed = h_embed;
  out->head = h_head;
  out->after_sync = h_df_after_sync;
  if (out->mat_n)
    out->mat_n = h_df_mat_n;
  if (out->head_ready)
    out->head_ready = h_head_ready;
  out->f32_layer_in = true;
  out->ffn = h_df_ffn;
}

static DfBatchCtx batch_ctx(MgForward *f, MgDfAdapter *a)
{
  const uint32_t tok_cap = f->max_tokens > 1u ? f->max_tokens - 1u : 0u;
  const uint32_t back_cap = MG_MAX_BACK - 1u;
  a->f = f;
  a->th_quant_n = 0u;
  a->br = (DfStdBridge){.proto = {.df = f->df,
                                  .df_dev = f->df_dev,
                                  .df_type = NULL,
                                  .stream = f->st,
                                  .x16 = f->x16,
                                  .x16_rows = f->x16_rows,
                                  .df_overflow = f->df_overflow,
                                  .df_pin_overflow = f->df_pin_overflow,
                                  .all_mm = f->df_all_mm,
                                  .fam_ctx = a,
                                  .embed = h_embed,
                                  .head = h_head,
                                  .head_ready = h_head_ready},
                        .df_ovf = &f->df_ovf,
                        .st_busy = &f->st_busy,
                        .df_gen = &f->df_gen,
                        .customize_host = a_customize_host};
  DfBatchCtx b = {.df = f->df,
                  .d = &f->d,
                  .df_ring = f->df_ring,
                  .window_override = f->df_window,
                  .max_ctx = f->max_ctx,
                  .max_draft_cap = tok_cap < back_cap ? tok_cap : back_cap,
                  .seed_mm_min = 0u,
                  .seed_mm_retry = false,
                  .draft_mm_retry = true,
                  .require_seeded = true,
                  .f_steps = f->steps,
                  .taps_base = f->taps,
                  .stage_buf = f->h, /* idle between target steps; holds max_tokens/n_taps non-contig tap rows */
                  .stage_floats = (uint64_t)f->max_tokens * (uint64_t)f->w->geo.n_embd,
                  .stream = f->st,
                  .st_busy = &f->st_busy,
                  .df_pin_overflow = f->df_pin_overflow,
                  .ovf = &f->df_ovf_trk};
  df_std_batch_bind(&b, &a->br);
  return b;
}

static DfSeqView seq_view(const MgForward *f, MgSeq *s)
{
  return (DfSeqView){.id = s,
                     .broken = s->broken,
                     .step_id = s->step_id,
                     .step_n = s->step_n,
                     .step_t0 = s->step_t0,
                     .step_pos0 = s->step_pos0,
                     .pos = s->pos,
                     .cursor = &s->df,
                     .rings = {s->dk, s->dv, f->df_ring}};
}

bool mg_dflash_seed_all(MgForward *f, MgSeq *const *s, const int32_t *from, const int32_t *to, uint32_t lanes,
                        char err[GL_ERR_CAP])
{
  gl_clear(err);
  if (!f || !f->df || !s || !from || !to || !lanes || lanes > MG_MAX_RUNS)
    return gl_fail(err, "mg: no drafter, invalid seed arguments, or past MG_MAX_RUNS");
  DfSeqView views[MG_MAX_RUNS];
  for (uint32_t i = 0; i < lanes; i++)
  {
    if (!s[i] || s[i]->f != f)
      return gl_fail(err, "mg: invalid sequence for drafter seed");
    views[i] = seq_view(f, s[i]);
  }
  const double t0 = f->pf.on > 0 ? gl_now_s() : 0.0;
  MgDfAdapter a = {0};
  const DfBatchCtx b = batch_ctx(f, &a);
  if (!df_seed_all_exec(&b, views, from, to, lanes, err))
    return false;
  if (f->pf.on > 0)
  {
    if (f->pf.on > 1 && f->st_busy && gpu_stream_drain(f->st))
      f->st_busy = false;
    f->pf.seed_calls++, f->pf.seed_wall_s += gl_now_s() - t0;
  }
  return true;
}

bool mg_dflash_seed(MgForward *f, MgSeq *s, int32_t from, int32_t to, char err[GL_ERR_CAP])
{
  return mg_dflash_seed_all(f, &s, &from, &to, 1, err);
}

bool mg_dflash_draft_all(MgForward *f, MgSeq *const *s, const int32_t *y, uint32_t lanes, uint32_t max, float conf_min,
                         float cum_min, int32_t *drafts, float *conf, uint32_t stride, int *counts, char err[GL_ERR_CAP])
{
  gl_clear(err);
  if (f)
    f->kv_full = false;
  if (!f || !f->df || !s || !y || !counts || !lanes || lanes > MG_DRAFT_LANES ||
      (max && (!drafts || !conf || stride < max)))
    return gl_fail(err, "mg: no drafter, invalid draft arguments, or past MG_DRAFT_LANES");
  DfSeqView views[MG_DRAFT_LANES];
  for (uint32_t i = 0; i < lanes; i++)
  {
    if (!s[i] || s[i]->f != f)
      return gl_fail(err, "mg: invalid sequence for drafting");
    views[i] = seq_view(f, s[i]);
  }
  const double t0 = f->pf.on > 0 ? gl_now_s() : 0.0;
  MgDfAdapter a = {0};
  const DfBatchCtx b = batch_ctx(f, &a);
  if (!df_draft_all_exec(&b, views, y, lanes, max, conf_min, cum_min, drafts, conf, stride, counts, err))
    return false;
  if (f->pf.on > 0)
    f->pf.draft_calls++, f->pf.draft_wall_s += gl_now_s() - t0;
  return true;
}

int mg_dflash_draft(MgForward *f, MgSeq *s, int32_t y, uint32_t max, float conf_min, float cum_min, int32_t *drafts,
                    float *conf, char err[GL_ERR_CAP])
{
  gl_clear(err);
  if (f)
    f->kv_full = false;
  if (max && (!drafts || !conf))
    return gl_fail(err, "mg: no room for drafts"), -1;
  int count = 0;
  return mg_dflash_draft_all(f, &s, &y, 1, max, conf_min, cum_min, drafts, conf, max, &count, err) ? count : -1;
}
