/* SPDX-License-Identifier: MIT */
#include "gl_rt_c.h"
/* Shared DFlash2/DSpark host adapters, joint K+V/gate+up upload concat, and batch seed/draft orchestration
   (glimmer/dflash/dflash_core.h) — eliminates 4x duplicated family glue while enforcing batch-invariant mm thresholds,
   prompt ring clamping, and async-seed F16 overflow isolation across concurrent sequences. */
#include <string.h>


#include "dflash_core.h"
#include "err.h"
#include "mm.h"
#include "mv.h"
#include "ops.h"
#include "upload.h"
#include "qtype.h"
#include "gpu_util.h"

#define DF_BATCH_MAX 64

static uint32_t tensor_type(const Q4xDflash *df, const uint32_t *types, const GgufTensor *t)
{
  return types ? types[t - df->model->tensors] : t->type;
}

static uint64_t tensor_bytes(const Q4xDflash *df, const uint32_t *types, const GgufTensor *t)
{
  const uint32_t ty = tensor_type(df, types, t);
  if (ty == t->type)
    return t->bytes;
  return gguf_bytes(ty, gguf_values(t));
}

bool df_join_kv(GpuBufs *bufs, GlLedger *l, const Q4xDflash *df, void **dev, const uint32_t *types, bool *in_joint,
                void **slots, uint32_t slots_cap, char err[GL_ERR_CAP])
{
  if (!bufs || !df || !dev || !in_joint || !slots)
    return gl_fail(err, "df_join_kv: invalid argument");
  const Q4xDflashGeometry *g = &df->geo;
  uint32_t used = 0;
  for (int i = 0; i < g->n_layers; i++)
  {
    const Q4xDflashLayer *L = &df->layer[i];
    const GgufTensor *pairs[2][2] = {{L->k, L->v}, {L->gate, L->up}};
    for (int p = 0; p < 2; p++)
    {
      const GgufTensor *t0 = pairs[p][0], *t1 = pairs[p][1];
      if (!t0 || !t1)
        continue;
      const size_t i0 = (size_t)(t0 - df->model->tensors), i1 = (size_t)(t1 - df->model->tensors);
      if (i0 == i1 || in_joint[i0] || in_joint[i1] || !dev[i0] || !dev[i1])
        continue;
      const uint32_t ty0 = tensor_type(df, types, t0), ty1 = tensor_type(df, types, t1);
      if (ty0 != ty1 || ty0 == QTYPE_F32)
        continue;
      const uint64_t b0 = tensor_bytes(df, types, t0), b1 = tensor_bytes(df, types, t1);
      if (!b0 || !b1 || b0 % 32u || b0 > UINT64_MAX - b1)
        continue;
      if (used >= slots_cap)
        return gl_fail(err, "df_join_kv: joint slot capacity exceeded");
      if (!types)
      {
        if (!gpu_joint_concat(bufs, l, df->model, dev, in_joint, pairs[p], 2, &slots[used]))
          return gpu_fail_alloc(l, err, "GPU memory refused (drafter joint matrices)");
        used++;
        continue;
      }
      /* custom uploaded types (e.g. MC5 Q8_0 repacks): copy into one contiguous buffer sized by uploaded types */
      if (!gpu_bufs_one(bufs, l, &slots[used], b0 + b1))
        return gpu_fail_alloc(l, err, "GPU memory refused (drafter joint matrices)");
      void *dst = slots[used++];
      if (!gl_rt_memcpy(dst, dev[i0], b0, GL_MEMCPY_D2D) ||
          !gl_rt_memcpy((uint8_t *)dst + b0, dev[i1], b1, GL_MEMCPY_D2D) || !gpu_stream_drain(NULL))
        return gl_fail(err, "a GPU copy failed (drafter joint matrices)");
      ledger_free(l, dev[i0]), ledger_free(l, dev[i1]);
      dev[i0] = dst, dev[i1] = (uint8_t *)dst + b0;
      in_joint[i0] = in_joint[i1] = true;
    }
  }
  return true;
}

bool df_all_mm_ok(const Q4xDflash *df, const uint32_t *types,
                  bool (*takes)(void *ctx, uint32_t type, uint32_t rows, uint32_t cols), void *ctx)
{
  if (!df || !takes || df->geo.n_layers <= 0)
    return false;
  const Q4xDflashGeometry *g = &df->geo;
  const uint32_t D = (uint32_t)g->n_embd, q = (uint32_t)(g->n_heads * g->head_dim), ff = (uint32_t)g->ff;
  const uint32_t kv = (uint32_t)(g->n_kv_heads * g->head_dim);
  const uint32_t dyn = g->conv_group ? 2u * Q4X_DFLASH_CONV * (D / (uint32_t)g->conv_group) : 0u;
  for (int l = 0; l < g->n_layers; l++)
  {
    const Q4xDflashLayer *L = &df->layer[l];
    if (!takes(ctx, tensor_type(df, types, L->q), q, D) || !takes(ctx, tensor_type(df, types, L->k), kv, D) ||
        !takes(ctx, tensor_type(df, types, L->v), kv, D) || !takes(ctx, tensor_type(df, types, L->out), D, q) ||
        !takes(ctx, tensor_type(df, types, L->gate), ff, D) || !takes(ctx, tensor_type(df, types, L->up), ff, D) ||
        !takes(ctx, tensor_type(df, types, L->down), D, ff))
      return false;
    if (dyn && (!takes(ctx, tensor_type(df, types, L->attn_conv_proj), dyn, D) ||
                !takes(ctx, tensor_type(df, types, L->ffn_conv_proj), dyn, D)))
      return false;
  }
  return true;
}

static const void *std_dev(void *c, const GgufTensor *t)
{
  const DfStdHost *s = c;
  return s->df_dev[t - s->df->model->tensors];
}

static uint32_t std_type(void *c, const GgufTensor *t)
{
  const DfStdHost *s = c;
  return tensor_type(s->df, s->df_type, t);
}

static bool std_mm_takes(const DfStdHost *s, uint32_t type, uint32_t rows, uint32_t cols)
{
  return s->mm && (mm_known(type) || (type == QTYPE_BF16 && !s->bf16_mv)) && mm_fits(type, rows, cols);
}

static uint32_t std_x16_cap(const DfStdHost *s) { return s->x16_rows ? s->x16_rows : MM_MAX_TOKENS; }

static bool std_mat(void *c, const GgufTensor *t, uint32_t rows, uint32_t cols, const float *x, uint32_t xs, uint32_t n,
                    float *y, uint32_t ys)
{
  const DfStdHost *s = c;
  const uint32_t ty = std_type(c, t);
  const void *w = std_dev(c, t);
  if (std_mm_takes(s, ty, rows, cols))
    return mm_tokens(ty, w, rows, y, ys, NULL, 0, NULL, 0, cols, x, xs, n, s->x16, s->df_overflow, false, s->stream);
  return mv_strided(ty, w, rows, cols, x, xs, n, y, ys, s->stream);
}

static bool std_mat2(void *c, const GgufTensor *t0, uint32_t rows0, float *y0, uint32_t ys0, const GgufTensor *t1,
                     uint32_t rows1, float *y1, uint32_t ys1, uint32_t cols, const float *x, uint32_t xs, uint32_t n)
{
  const DfStdHost *s = c;
  const uint32_t ty0 = std_type(c, t0), ty1 = std_type(c, t1);
  if (ty1 == ty0 && std_mm_takes(s, ty0, rows0, cols) && std_mm_takes(s, ty0, rows1, cols))
    return mm_tokens(ty0, std_dev(c, t0), rows0, y0, ys0, std_dev(c, t1), rows1, y1, ys1, cols, x, xs, n, s->x16,
                     s->df_overflow, false, s->stream);
  const uint64_t b0 = tensor_bytes(s->df, s->df_type, t0);
  if (ty1 == ty0 && ys0 >= rows0 && ys1 >= rows1 && rows0 == t0->dims[1] && cols == t0->dims[0] &&
      (const uint8_t *)std_dev(c, t1) == (const uint8_t *)std_dev(c, t0) + b0)
  {
    const MvOut out[2] = {{y0, rows0, ys0}, {y1, rows1, ys1}};
    return mv_joint(ty0, std_dev(c, t0), cols, x, xs, n, out, 2, s->stream);
  }
  return std_mat(c, t0, rows0, cols, x, xs, n, y0, ys0) && std_mat(c, t1, rows1, cols, x, xs, n, y1, ys1);
}

static bool std_mat_n(void *c, const GgufTensor *const *t, const uint32_t *rows, float *const *y, const uint32_t *ys,
                      uint32_t k, uint32_t cols, const float *x, uint32_t xs, uint32_t n, bool ready)
{
  const DfStdHost *s = c;
  const uint32_t cap = std_x16_cap(s);
  if (k == 1)
  {
    const uint32_t ty = std_type(c, t[0]);
    if (std_mm_takes(s, ty, rows[0], cols))
      return ready && n <= cap
                 ? mm_tokens_x16(ty, std_dev(c, t[0]), rows[0], y[0], ys[0], NULL, 0, NULL, 0, cols, s->x16, n,
                                 s->stream)
                 : mm_tokens(ty, std_dev(c, t[0]), rows[0], y[0], ys[0], NULL, 0, NULL, 0, cols, x, xs, n, s->x16,
                             s->df_overflow, false, s->stream);
    return mv_strided(ty, std_dev(c, t[0]), rows[0], cols, x, xs, n, y[0], ys[0], s->stream);
  }
  if (k == 2)
  {
    const uint32_t ty = std_type(c, t[0]);
    if (std_type(c, t[1]) == ty && std_mm_takes(s, ty, rows[0], cols) && std_mm_takes(s, ty, rows[1], cols))
      return ready && n <= cap
                 ? mm_tokens_x16(ty, std_dev(c, t[0]), rows[0], y[0], ys[0], std_dev(c, t[1]), rows[1], y[1], ys[1],
                                 cols, s->x16, n, s->stream)
                 : mm_tokens(ty, std_dev(c, t[0]), rows[0], y[0], ys[0], std_dev(c, t[1]), rows[1], y[1], ys[1], cols,
                             x, xs, n, s->x16, s->df_overflow, false, s->stream);
  }
  else
  {
    const uint32_t ty = std_type(c, t[0]);
    bool all_mm = k <= MM_BATCH_MAX && n <= MM_BATCH_TOKENS && n <= cap && std_mm_takes(s, ty, rows[0], cols);
    for (uint32_t i = 1; all_mm && i < k; i++)
      all_mm = std_type(c, t[i]) == ty && std_mm_takes(s, ty, rows[i], cols);
    if (all_mm)
    {
      MmPart parts[MM_BATCH_MAX];
      for (uint32_t i = 0; i < k; i++)
        parts[i] = (MmPart){std_dev(c, t[i]), rows[i], s->x16, y[i], ys[i]};
      return (ready || mm_x16(x, xs, n, cols, s->x16, s->df_overflow, s->stream)) &&
             mm_batch(ty, cols, parts, k, n, s->stream);
    }
  }
  for (uint32_t i = 0; i < k; i++)
  {
    const uint32_t ti = std_type(c, t[i]);
    if (ready && n <= cap && std_mm_takes(s, ti, rows[i], cols))
    {
      if (!mm_tokens_x16(ti, std_dev(c, t[i]), rows[i], y[i], ys[i], NULL, 0, NULL, 0, cols, s->x16, n, s->stream))
        return false;
    }
    else if (!std_mat(c, t[i], rows[i], cols, x, xs, n, y[i], ys[i]))
      return false;
  }
  return true;
}

static bool std_embed(void *c, const int32_t *tok, uint32_t n, float *h)
{
  const DfStdHost *s = c;
  return s->embed(s->fam_ctx, tok, n, h);
}

static bool std_head(void *c, const float *x, uint32_t xs, uint32_t n, float *logits)
{
  const DfStdHost *s = c;
  return s->head(s->fam_ctx, x, xs, n, logits);
}

static bool std_head_ready(void *c, const float *x, uint32_t xs, uint32_t n, float *logits, bool ready)
{
  const DfStdHost *s = c;
  return s->head_ready(s->fam_ctx, x, xs, n, logits, ready);
}

static void std_seen(void *c, const float *hn, uint64_t n)
{
  const DfStdHost *s = c;
  s->seen(s->fam_ctx, hn, n);
}

static bool std_after_sync(void *c, char *err)
{
  DfStdHost *s = c;
  if (s->df_pin_overflow && *s->df_pin_overflow)
  {
    s->ovf_hit = true;
    return false;
  }
  (void)err;
  return true;
}

void df_std_host_init(DfStdHost *s)
{
  s->ovf_hit = false;
  const bool use_mm = s->mm && s->all_mm;
  s->host = (DfHost){s,
                     s->stream,
                     std_dev,
                     std_mat,
                     std_mat2,
                     std_embed,
                     std_head,
                     s->seen ? std_seen : NULL,
                     NULL,
                     std_after_sync,
                     s->df_type ? std_type : NULL,
                     use_mm ? s->x16 : NULL,
                     s->df_overflow,
                     use_mm ? std_mat_n : NULL,
                     use_mm && s->head_ready ? std_head_ready : NULL,
                     use_mm ? s->x16_rows : 0u,
                     s->head_vocab,
                     false,
                     NULL};
}

static void invalidate_cursor(const DfBatchCtx *b, DfCursor *c, int32_t pos)
{
  df_cursor_reset(c, pos, b->next_gen ? b->next_gen(b->host_ctx) : c->gen + 1u);
}

static void invalidate_group(const DfBatchCtx *b, const DfSeqView *lanes, uint32_t n_lanes)
{
  for (uint32_t i = 0; i < n_lanes; i++)
    invalidate_cursor(b, lanes[i].cursor, lanes[i].pos);
}

static bool sweep_async_overflow(const DfBatchCtx *b, char err[GL_ERR_CAP])
{
  if (!b->df_pin_overflow || !*b->df_pin_overflow)
    return true;
  if (!gpu_stream_drain(b->stream))
    return b->cleanup_err(b->host_ctx), gl_fail(err, "a GPU call failed (the drafter's overflow check)");
  if (b->st_busy)
    *b->st_busy = false;
  if (!b->reset_ovf(b->host_ctx, err))
    return false;
  df_ovf_record_overflow(b->ovf);
  return true;
}

static bool seed_group(const DfBatchCtx *b, const DfSeqView *lanes, const int32_t *ef, const int32_t *to,
                       const uint32_t *ns, uint32_t n_lanes, bool contig, bool use_mm, char err[GL_ERR_CAP])
{
  const uint32_t T = (uint32_t)b->df->geo.n_taps * (uint32_t)b->df->geo.n_embd;
  DfRings r[DF_BATCH_MAX];
  const float *src0 = b->taps_base + (uint64_t)(lanes[0].step_t0 + (uint32_t)(ef[0] - lanes[0].step_pos0)) * T;
  uint64_t total = 0;
  for (uint32_t i = 0; i < n_lanes; i++)
    r[i] = lanes[i].rings, total += ns[i];
  const float *taps = src0;
  if (!contig)
  {
    if (!b->stage_buf || total * (uint64_t)T > b->stage_floats)
      return gl_fail(err, "df_seed_all_exec: non-contiguous taps exceed staging buffer");
    for (uint32_t i = 0, off = 0; i < n_lanes; i++)
    {
      const float *srci = b->taps_base + (uint64_t)(lanes[i].step_t0 + (uint32_t)(ef[i] - lanes[i].step_pos0)) * T;
      if (!ops_copy(b->stage_buf + (uint64_t)off * T, srci, (uint64_t)ns[i] * T * sizeof(float), b->stream))
        return b->cleanup_err(b->host_ctx), gl_fail(err, "a GPU copy failed (the drafter's context)");
      off += ns[i];
    }
    taps = b->stage_buf;
  }
  DfHost h;
  if (!b->make_host(b->host_ctx, use_mm, &h) || !df_seed_lanes(&h, b->df, b->d, r, n_lanes, taps, ef, ns))
  {
    invalidate_group(b, lanes, n_lanes);
    return b->cleanup_err(b->host_ctx), gl_fail(err, "a GPU call failed (the drafter's context)");
  }
  if (b->st_busy)
    *b->st_busy = true;
  if (use_mm && b->seed_mm_retry)
  {
    if (!gpu_stream_wait(b->d->wait_ev, b->stream, false))
    {
      invalidate_group(b, lanes, n_lanes);
      return b->cleanup_err(b->host_ctx), gl_fail(err, "a GPU call failed (the drafter's context)");
    }
    if (b->st_busy)
      *b->st_busy = false;
    if (b->df_pin_overflow && *b->df_pin_overflow)
    {
      if (!b->reset_ovf(b->host_ctx, err))
      {
        invalidate_group(b, lanes, n_lanes);
        return false;
      }
      df_ovf_record_overflow(b->ovf);
      if (!b->make_host(b->host_ctx, false, &h) || !df_seed_lanes(&h, b->df, b->d, r, n_lanes, taps, ef, ns) ||
          !gpu_stream_wait(b->d->wait_ev, b->stream, false))
      {
        invalidate_group(b, lanes, n_lanes);
        return b->cleanup_err(b->host_ctx), gl_fail(err, "a GPU call failed (the drafter's context)");
      }
      if (b->df_pin_overflow && *b->df_pin_overflow)
      {
        char rerr[GL_ERR_CAP] = "";
        b->reset_ovf(b->host_ctx, rerr);
        invalidate_group(b, lanes, n_lanes);
        return gl_fail(err, "the drafter's context past f16's range");
      }
    }
    df_ovf_mark_clean(b->ovf);
    for (uint32_t i = 0; i < n_lanes; i++)
    {
      if (df_ovf_is_poisoned(b->ovf, lanes[i].cursor->seed_gen))
        invalidate_cursor(b, lanes[i].cursor, ef[i]);
      df_cursor_seed(lanes[i].cursor, b->df_ring, ef[i], to[i]);
      lanes[i].cursor->seed_gen = 0;
    }
    return true;
  }
  for (uint32_t i = 0; i < n_lanes; i++)
  {
    if (df_ovf_is_poisoned(b->ovf, lanes[i].cursor->seed_gen))
      invalidate_cursor(b, lanes[i].cursor, ef[i]);
    df_cursor_seed(lanes[i].cursor, b->df_ring, ef[i], to[i]);
    df_ovf_mark_seeded(b->ovf, &lanes[i].cursor->seed_gen);
  }
  return true;
}

bool df_seed_all_exec(const DfBatchCtx *b, const DfSeqView *lanes, const int32_t *from, const int32_t *to,
                      uint32_t n_lanes, char err[GL_ERR_CAP])
{
  gl_clear(err);
  if (!b || !b->df || !b->d || !lanes || !from || !to || !n_lanes || n_lanes > DF_BATCH_MAX)
    return gl_fail(err, "no forward with a drafter, no sequences or bounds, or past max lanes");
  int32_t ef[DF_BATCH_MAX];
  uint32_t ns[DF_BATCH_MAX];
  uint64_t total = 0;
  bool any_mm = false, any_mv = false;
  for (uint32_t i = 0; i < n_lanes; i++)
  {
    if (!lanes[i].id || !lanes[i].cursor)
      return gl_fail(err, "no sequence");
    if (lanes[i].broken)
      return gl_fail(err, "a sequence after a failed step: load it, or make another");
    for (uint32_t j = 0; j < i; j++)
      if (lanes[j].id == lanes[i].id)
        return gl_fail(err, "a sequence twice");
    if (!df_seed_bounds_ok(lanes[i].step_id, b->f_steps, lanes[i].step_n, lanes[i].step_pos0, lanes[i].pos, from[i],
                           to[i], err))
      return false;
    ef[i] = df_seed_clamp_from(from[i], to[i], b->df_ring);
    ns[i] = (uint32_t)(to[i] - ef[i]);
    total += ns[i];
    const bool lane_mm = !b->seed_mm_min || ns[i] > b->seed_mm_min;
    any_mm |= lane_mm;
    any_mv |= !lane_mm;
  }
  if (!b->settle_ovf(b->host_ctx, err) || !sweep_async_overflow(b, err))
    return false;
  const uint32_t T = (uint32_t)b->df->geo.n_taps * (uint32_t)b->df->geo.n_embd;
  const float *src0 = b->taps_base + (uint64_t)(lanes[0].step_t0 + (uint32_t)(ef[0] - lanes[0].step_pos0)) * T;
  bool contig = true;
  for (uint32_t i = 0, off = 0; i < n_lanes; i++)
  {
    const float *srci = b->taps_base + (uint64_t)(lanes[i].step_t0 + (uint32_t)(ef[i] - lanes[i].step_pos0)) * T;
    if (srci != src0 + (uint64_t)off * T)
      contig = false;
    off += ns[i];
  }
  const bool can_batch = n_lanes > 1 && !(any_mm && any_mv) && total <= b->d->seed_cap &&
                         (contig || (b->stage_buf && total * (uint64_t)T <= b->stage_floats));
  if (can_batch)
    return seed_group(b, lanes, ef, to, ns, n_lanes, contig, any_mm, err);
  for (uint32_t i = 0; i < n_lanes; i++)
    if (!seed_group(b, &lanes[i], &ef[i], &to[i], &ns[i], 1, true, !b->seed_mm_min || ns[i] > b->seed_mm_min, err))
      return false;
  return true;
}

static void copy_draft_chunk(const DfBatchCtx *b, const DfSeqView *lanes, const uint32_t *idx, uint32_t m, uint32_t B,
                             uint32_t stride, const int32_t *ldrafts, const float *lconf, const int *lcounts,
                             int32_t *drafts, float *conf, int *counts)
{
  if (b->st_busy)
    *b->st_busy = false;
  for (uint32_t j = 0; j < m; j++)
  {
    const uint32_t i = idx[j];
    lanes[i].cursor->seed_gen = 0;
    counts[i] = lcounts[j];
    if (lcounts[j] > 0)
    {
      memcpy(drafts + (uint64_t)i * stride, ldrafts + (uint64_t)j * B, (size_t)lcounts[j] * sizeof(int32_t));
      memcpy(conf + (uint64_t)i * stride, lconf + (uint64_t)j * B, (size_t)lcounts[j] * sizeof(float));
    }
  }
}

/* Consume a draft overflow hit (resetting the device flag); returns false on fatal non-overflow or reset error. */
static bool consume_draft_ovf(const DfBatchCtx *b, char err[GL_ERR_CAP])
{
  if (!b->ovf_hit(b->host_ctx))
    return b->cleanup_err(b->host_ctx), false;
  if (b->st_busy)
    *b->st_busy = false;
  gl_clear(err);
  return b->reset_ovf(b->host_ctx, err);
}

bool df_draft_all_exec(const DfBatchCtx *b, const DfSeqView *lanes, const int32_t *y, uint32_t n_lanes,
                       uint32_t max_drafts, float conf_min, float cum_min, int32_t *drafts, float *conf,
                       uint32_t stride, int *counts, char err[GL_ERR_CAP])
{
  gl_clear(err);
  if (!b || !b->df || !b->d || !lanes || !y || !counts || !n_lanes || n_lanes > DF_BATCH_MAX)
    return gl_fail(err, "no forward with a drafter, no sequences, or past max lanes");
  if (max_drafts && (!drafts || !conf || stride < max_drafts))
    return gl_fail(err, "no draft output buffers or stride under max_drafts");
  const Q4xDflashGeometry *g = &b->df->geo;
  const int32_t valid_v = g->valid_vocab ? g->valid_vocab : g->n_vocab;
  for (uint32_t i = 0; i < n_lanes; i++)
  {
    if (!lanes[i].id || !lanes[i].cursor)
      return gl_fail(err, "no sequence");
    if (lanes[i].broken)
      return gl_fail(err, "a sequence after a failed step: load it, or make another");
    if (y[i] < 0 || y[i] >= valid_v)
      return gl_fail(err, "a token not of the vocabulary");
    if (b->require_seeded && lanes[i].cursor->pos != lanes[i].pos)
      return gl_fail(err, "the drafter's context not seeded to the sequence's position");
    for (uint32_t j = 0; j < i; j++)
      if (lanes[j].id == lanes[i].id)
        return gl_fail(err, "a sequence twice");
  }
  if (!b->settle_ovf(b->host_ctx, err) || !sweep_async_overflow(b, err))
    return false;
  memset(counts, 0, (size_t)n_lanes * sizeof *counts);
  const uint32_t B = (uint32_t)g->block;
  const uint32_t eff_block = g->confidence ? B + 1u : B; /* df_draft_count subtracts 1 */
  uint32_t idx[DF_BATCH_MAX], ns[DF_BATCH_MAX], active = 0;
  DfRings rs[DF_BATCH_MAX];
  int32_t ys[DF_BATCH_MAX], pos0[DF_BATCH_MAX], cfrom[DF_BATCH_MAX];
  const uint32_t win = b->window_override ? b->window_override : (uint32_t)g->window;
  for (uint32_t i = 0; i < n_lanes; i++)
  {
    DfCursor *c = lanes[i].cursor;
    if (df_ovf_is_poisoned(b->ovf, c->seed_gen))
    {
      invalidate_cursor(b, c, lanes[i].pos);
      continue;
    }
    const uint32_t cap = lanes[i].use_lane_cap ? lanes[i].lane_cap : b->max_draft_cap;
    const uint32_t n = df_draft_count(eff_block, b->max_ctx, lanes[i].pos, max_drafts, cap);
    if (!n || c->pos != lanes[i].pos)
      continue;
    idx[active] = i;
    rs[active] = lanes[i].rings;
    ys[active] = y[i];
    pos0[active] = lanes[i].pos;
    cfrom[active] = df_ctx_from(lanes[i].pos, win, c->lo);
    ns[active] = n;
    active++;
  }
  if (!active)
    return true;
  int32_t ldrafts[DF_BATCH_MAX * Q4X_DFLASH_BLOCK_MAX];
  float lconf[DF_BATCH_MAX * Q4X_DFLASH_BLOCK_MAX];
  int lcounts[DF_BATCH_MAX];
  const uint32_t max_l = B ? b->d->block_cap / B : 0u;
  if (!max_l)
    return gl_fail(err, "drafter block capacity below block size");
  for (uint32_t a = 0; a < active; a += max_l)
  {
    const uint32_t m = active - a < max_l ? active - a : max_l;
    const bool had_unverified = df_ovf_has_unverified(b->ovf);
    DfHost h;
    if (!b->make_host(b->host_ctx, true, &h))
      return gl_fail(err, "a GPU call failed (a draft)");
    if (df_draft_lanes(&h, b->df, b->d, rs + a, m, ys + a, pos0 + a, cfrom + a, ns + a, conf_min, cum_min, ldrafts,
                       lconf, B, lcounts, err))
    {
      df_ovf_mark_clean(b->ovf);
      copy_draft_chunk(b, lanes, idx + a, m, B, stride, ldrafts, lconf, lcounts, drafts, conf, counts);
      continue;
    }
    if (!consume_draft_ovf(b, err))
      return false;
    df_ovf_record_overflow(b->ovf);
    /* invalidate any lane in this chunk whose seed fell in the overflow window; collect clean lanes for retry */
    DfRings rrs[DF_BATCH_MAX];
    int32_t rys[DF_BATCH_MAX], rpos[DF_BATCH_MAX], rcfrom[DF_BATCH_MAX];
    uint32_t ridx[DF_BATCH_MAX], rns[DF_BATCH_MAX], rm = 0;
    for (uint32_t j = 0; j < m; j++)
    {
      const uint32_t i = idx[a + j];
      if (df_ovf_is_poisoned(b->ovf, lanes[i].cursor->seed_gen))
      {
        invalidate_cursor(b, lanes[i].cursor, lanes[i].pos);
        continue;
      }
      ridx[rm] = i, rrs[rm] = rs[a + j], rys[rm] = ys[a + j], rpos[rm] = pos0[a + j], rcfrom[rm] = cfrom[a + j],
      rns[rm] = ns[a + j];
      rm++;
    }
    /* Retry clean lanes: on mm if overflow came purely from an earlier async seed, or on F32 matvec if draft_mm_retry */
    const bool retry_mm = had_unverified && rm > 0;
    const bool retry_f32 = !retry_mm && b->draft_mm_retry && rm > 0;
    if (!retry_mm && !retry_f32)
      continue;
    for (int attempt = 0; attempt < 2; attempt++)
    {
      const bool try_mm = attempt == 0 ? retry_mm : false;
      if (attempt == 1 && !(retry_mm && b->draft_mm_retry))
        break;
      if (!b->make_host(b->host_ctx, try_mm, &h))
        return gl_fail(err, "a GPU call failed (a draft)");
      if (df_draft_lanes(&h, b->df, b->d, rrs, rm, rys, rpos, rcfrom, rns, conf_min, cum_min, ldrafts, lconf, B,
                         lcounts, err))
      {
        copy_draft_chunk(b, lanes, ridx, rm, B, stride, ldrafts, lconf, lcounts, drafts, conf, counts);
        break;
      }
      if (!consume_draft_ovf(b, err))
        return false;
    }
  }
  return true;
}

static bool bridge_make_host(void *ctx, bool use_mm, DfHost *out)
{
  DfStdBridge *br = ctx;
  br->std = br->proto;
  br->std.mm = br->mm_gate_all ? (use_mm && br->proto.all_mm) : use_mm;
  br->std.ovf_hit = false;
  df_std_host_init(&br->std);
  *out = br->std.host;
  if (br->customize_host)
    br->customize_host(br->proto.fam_ctx, out);
  return true;
}

static bool bridge_ovf_hit(void *ctx) { return ((const DfStdBridge *)ctx)->std.ovf_hit; }

static bool bridge_settle_ovf(void *ctx, char err[GL_ERR_CAP])
{
  return overflow_settle(((DfStdBridge *)ctx)->df_ovf, err);
}

static bool bridge_reset_ovf(void *ctx, char err[GL_ERR_CAP])
{
  return overflow_reset(((DfStdBridge *)ctx)->df_ovf, err);
}

static void bridge_cleanup_err(void *ctx)
{
  DfStdBridge *br = ctx;
  if (gpu_stream_drain(br->proto.stream))
  {
    if (br->st_busy)
      *br->st_busy = false;
    if (br->tok_busy)
      *br->tok_busy = false;
    char rerr[GL_ERR_CAP] = "";
    overflow_reset(br->df_ovf, rerr);
  }
  else
  {
    br->df_ovf->owed = true;
  }
}

static uint64_t bridge_next_gen(void *ctx) { return ++(*((DfStdBridge *)ctx)->df_gen); }

void df_std_batch_bind(DfBatchCtx *b, DfStdBridge *br)
{
  b->host_ctx = br;
  b->make_host = bridge_make_host;
  b->ovf_hit = bridge_ovf_hit;
  b->settle_ovf = bridge_settle_ovf;
  b->reset_ovf = bridge_reset_ovf;
  b->cleanup_err = bridge_cleanup_err;
  b->next_gen = bridge_next_gen;
}

bool df_common_bufs_init(GpuBufs *bufs, GlLedger *l, const Q4xDflashGeometry *gw, uint32_t max_tokens,
                         uint32_t max_ctx, uint32_t df_ring, void *scratch, uint64_t scratch_bytes, float **taps_out,
                         int32_t **pin_ovf_out, int32_t **dev_ovf_out, OverflowFlag *ovf_out, DfBuf *d_out,
                         char err[GL_ERR_CAP])
{
  const uint64_t T = (uint64_t)gw->n_taps * (uint64_t)gw->n_embd;
  if (!gpu_bufs_one(bufs, l, taps_out, (uint64_t)max_tokens * T * sizeof(float)) ||
      !gpu_bufs_mapped_ptr(bufs, l, pin_ovf_out, dev_ovf_out, sizeof(int32_t)) ||
      !df_buffers_on(d_out, l, gw, max_tokens, max_ctx, df_ring, scratch, scratch_bytes))
    return gpu_fail_alloc(l, err, "GPU memory refused (the drafter's buffers)");
  **pin_ovf_out = 0;
  *ovf_out = (OverflowFlag){*dev_ovf_out, sizeof(int32_t), false, NULL};
  return overflow_reset(ovf_out, err);
}
