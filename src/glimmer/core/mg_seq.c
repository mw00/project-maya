/* SPDX-License-Identifier: MIT */
/* Muse-Glimmer-1.5 sequence lifecycle: per-sequence SWA F16 rings, global KV page table, rollback & reset */
#include <stdlib.h>

#include "mg_impl.h"
#include "err.h"
#include "gpu_util.h"

bool mg_drain_if_busy(MgForward *f)
{
  if (!f || !f->st || !f->st_busy)
    return true;
  if (!gpu_stream_drain(f->st))
    return false;
  f->st_busy = false;
  return true;
}

MgSeq *mg_seq_create(MgForward *f, char err[GL_ERR_CAP])
{
  gl_clear(err);
  if (!f)
    return gl_fail(err, "mg: no forward"), NULL;
  MgSeq *s = calloc(1, sizeof *s);
  if (!s)
    return gl_fail(err, "out of memory"), NULL;
  s->f = f, s->bufs.ledger = f->ledger;
  const MgGeometry *g = &f->w->geo;

  bool ok = true;
  if (g->n_global > 0)
  {
    const uint32_t pages = kv_pages_for(f->max_ctx, KV_PAGE_TOKENS);
    ok = kv_seq_pages_alloc(&s->kv, f->ledger, pages ? pages : 1u);
  }
  if (ok && g->n_swa > 0)
  {
    const uint64_t row_b = mg_swa_row_bytes(g);
    s->swa_layer_bytes = gpu_arena_align((uint64_t)f->swa_ring * row_b);
    const uint64_t slab_b = (uint64_t)g->n_swa * s->swa_layer_bytes;
    ok = mg_alloc(&s->bufs, &s->swa_k_slab, slab_b) && mg_alloc(&s->bufs, &s->swa_v_slab, slab_b);
    if (ok)
      for (int si = 0; si < g->n_swa; si++)
      {
        s->skc[si] = s->swa_k_slab + (uint64_t)si * s->swa_layer_bytes;
        s->svc[si] = s->swa_v_slab + (uint64_t)si * s->swa_layer_bytes;
      }
  }
  if (ok && f->df)
    ok = df_rings_alloc(&s->bufs, f->ledger, &f->df->geo, f->df_ring, s->dk, s->dv);
  if (!ok)
    return mg_seq_destroy(s), gpu_fail_alloc(f->ledger, err, "GPU memory refused (sequence state)"), NULL;
  return s;
}

void mg_seq_destroy(MgSeq *s)
{
  if (!s)
    return;
  if (s->f)
  {
    (void)mg_drain_if_busy(s->f);
    if (s->f->kv_pool)
      kv_seq_pages_free(s->f->kv_pool, &s->kv, s->f->ledger);
  }
  gpu_bufs_free(&s->bufs);
  free(s);
}

int32_t mg_seq_position(const MgSeq *s) { return s ? s->pos : -1; }
uint32_t mg_seq_pages(const MgSeq *s) { return s ? s->kv.n_pages : 0; }
uint32_t mg_seq_reach(const MgSeq *s) { return s && !s->broken ? s->back : 0; }

bool mg_seq_prompt(MgSeq *s, uint32_t end)
{
  if (!s || s->broken || end > s->f->max_ctx)
    return false;
  s->prompt_end = end;
  return true;
}

bool mg_seq_draft_ready(const MgSeq *s)
{
  if (!s || !s->f || s->broken)
    return false;
  return !s->f->df || (s->df.pos == s->pos && !df_ovf_is_poisoned(&s->f->df_ovf_trk, s->df.seed_gen));
}

bool mg_seq_rollback(MgSeq *s, uint32_t n)
{
  if (!s || s->broken || n > mg_seq_reach(s))
    return false;
  if (!n)
    return true;
  if (!mg_drain_if_busy(s->f))
    return s->broken = true, false;
  s->pos -= (int32_t)n, s->back -= n;
  if (s->f->kv_pool)
    kv_pool_trim(s->f->kv_pool, &s->kv, (uint64_t)s->pos);
  if (s->f->df)
    df_cursor_rewind(&s->df, s->f->df_ring, s->pos, ++s->f->df_gen);
  return true;
}

void mg_seq_fail(MgSeq *s)
{
  if (s)
    s->broken = true;
}

bool mg_seq_reset(MgSeq *s, char err[GL_ERR_CAP])
{
  gl_clear(err);
  if (!s)
    return gl_fail(err, "mg: no sequence");
  if (!mg_drain_if_busy(s->f))
    return s->broken = true, gl_fail(err, "mg: GPU call failed before sequence reset");
  if (s->f->kv_pool)
    kv_pool_release(s->f->kv_pool, &s->kv);
  s->pos = 0, s->back = 0, s->prompt_end = 0, s->broken = false;
  s->step_n = 0;
  if (s->f->df)
    df_cursor_reset(&s->df, 0, ++s->f->df_gen);
  return true;
}
