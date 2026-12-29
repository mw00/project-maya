/* SPDX-License-Identifier: MIT */
#include "gl_rt_c.h"
/* DFlash2/DSpark buffer and ring lifecycle, tap validation, and seed bounds (glimmer/dflash/dflash_core.h) */
#include <math.h>
#include <stdlib.h>
#include <string.h>


#include "dflash_impl.h"
#include "err.h"
#include "ops.h"
#include "q4x_ops.h"
#include "gpu_util.h"

static uint64_t max_u64(uint64_t a, uint64_t b) { return a > b ? a : b; }

static AttnCoreDesc df_attn_desc(const Q4xDflashGeometry *g, uint32_t ring)
{
  const bool f16 = df_ring_f16(g, ring);
  const uint32_t ring_fmt = f16 ? ATTN_ROWS_F16 : ATTN_ROWS_F32;
  const uint64_t B = (uint64_t)g->block;
  const uint32_t step_max = (uint32_t)(B < (uint64_t)g->window ? B : (uint64_t)g->window);
  return (AttnCoreDesc){.heads = (uint32_t)g->n_heads,
                        .kv_heads = (uint32_t)g->n_kv_heads,
                        .dk = (uint32_t)g->head_dim,
                        .dv = (uint32_t)g->head_dim,
                        .k_rows = ring_fmt,
                        .v_rows = ring_fmt,
                        .window = (uint32_t)g->window,
                        .scaling = 1.0f / sqrtf((float)Q4X_DF_HEAD),
                        .term = ATTN_TERM_NONE,
                        .sink = ATTN_SINK_NONE,
                        .gate = ATTN_GATE_NONE,
                        .block = ATTN_BLOCK_DRAFT,
                        .slots = ring,
                        .max_tokens = step_max,
                        .max_keys = ring + step_max,
                        .causal = g->causal,
                        .df16 = f16};
}

/* Carve (when arena != NULL) or measure (when arena == NULL) DfBuf's phase-aliased device scratch:
   - Shared base: d->k, d->v (used by both seed [rows] and draft [B <= rows])
   - Branch 1 (seed): d->th (plus d->mlog placed after max(seed_th, draft_heads) so non-contiguous seed staging
     and !fused_mk spark_heads both avoid overlap)
   - Branch 2 (draft): persistent {h, a/hn, x} + max(layers {q, att, gate, up, xc, dyn, attn_scratch},
     heads {logits, mrow/hp, amax/top_part}) */
static uint64_t df_scratch_layout(DfBuf *d, const Q4xDflashGeometry *g, uint32_t max_tokens, uint32_t ring,
                                  uint8_t *arena)
{
  const uint64_t n = max_tokens, B = (uint64_t)g->block, D = (uint64_t)g->n_embd,
                 V = (uint64_t)(g->valid_vocab ? g->valid_vocab : g->n_vocab);
  const uint64_t kv = (uint64_t)g->n_kv_heads * (uint64_t)g->head_dim;
  const uint64_t q = (uint64_t)g->n_heads * (uint64_t)g->head_dim;
  const uint64_t rows = n > B ? n : B;
  const uint64_t dyn = g->conv_group ? 2ull * Q4X_DFLASH_CONV * (D / (uint64_t)g->conv_group) : 0;
  const uint64_t R = (uint64_t)g->sel_rank, ff = (uint64_t)g->ff;
  const uint64_t d_rows = g->confidence ? B : B - 1;
  const uint64_t amax_b = ops_argmax_scratch((uint32_t)B), mk_b = q4x_df_markov_scratch((uint32_t)B);
  const uint64_t amax_bytes = amax_b > mk_b ? amax_b : mk_b;
  const uint64_t top_b = q4x_top_scratch((uint32_t)d_rows), topk_b = q4x_df_topk_scratch((uint32_t)d_rows);
  const uint64_t top_part_bytes = top_b > topk_b ? top_b : topk_b;
  const AttnCoreDesc ad = df_attn_desc(g, ring);
  const uint64_t sb = attn_core_scratch(&ad);

  const GpuArenaSlice s_base[] = {
      {d ? (void **)&d->k : NULL, rows * kv * DF_F},
      {d ? (void **)&d->v : NULL, rows * kv * DF_F},
  };
  const GpuArenaSlice s_seed[] = {
      {d ? (void **)&d->th : NULL, rows * D * DF_F},
  };
  const GpuArenaSlice s_dp[] = {
      {d ? (void **)&d->h : NULL, B * D * DF_F},
      {d ? (void **)&d->x : NULL, B * D * DF_F},
      {d ? (void **)&d->a : NULL, B * D * DF_F},
  };
  const GpuArenaSlice s_dl[] = {
      {d ? (void **)&d->q : NULL, B * q * DF_F},
      {d ? (void **)&d->att : NULL, B * q * DF_F},
      {d ? (void **)&d->gate : NULL, B * ff * DF_F},
      {d ? (void **)&d->up : NULL, B * ff * DF_F},
      {d ? (void **)&d->xc : NULL, g->conv_group ? B * D * DF_F : 0},
      {d ? (void **)&d->dyn : NULL, g->conv_group ? B * dyn * DF_F : 0},
      {d ? (void **)&d->attn_scratch : NULL, sb},
  };
  const GpuArenaSlice s_dh[] = {
      {d ? (void **)&d->logits : NULL, d_rows * V * DF_F},
      {d ? (void **)&d->mrow : NULL, g->confidence ? B * R * DF_F : 0},
      {d ? (void **)&d->amax : NULL, g->confidence ? amax_bytes : 0},
      {d ? (void **)&d->hp : NULL, g->confidence ? 0 : d_rows * R * DF_F},
      {d ? (void **)&d->top_part : NULL, g->confidence ? 0 : top_part_bytes},
  };
  const GpuArenaSlice s_mlog[] = {
      {d ? (void **)&d->mlog : NULL, g->confidence ? B * V * DF_F : 0},
  };

  const uint64_t b0 = arena ? gpu_arena_carve(arena, 0, s_base, 2) : gpu_arena_bytes(0, s_base, 2);
  const uint64_t b_seed = arena ? gpu_arena_carve(arena, b0, s_seed, 1) : gpu_arena_bytes(b0, s_seed, 1);
  const uint64_t b_dp = arena ? gpu_arena_carve(arena, b0, s_dp, 3) : gpu_arena_bytes(b0, s_dp, 3);
  const uint64_t b_dl = arena ? gpu_arena_carve(arena, b_dp, s_dl, 7) : gpu_arena_bytes(b_dp, s_dl, 7);
  const uint64_t b_dh = arena ? gpu_arena_carve(arena, b_dp, s_dh, 5) : gpu_arena_bytes(b_dp, s_dh, 5);
  const uint64_t mlog_at = max_u64(b_seed, b_dh);
  const uint64_t b_mlog = arena ? gpu_arena_carve(arena, mlog_at, s_mlog, 1) : gpu_arena_bytes(mlog_at, s_mlog, 1);
  return gpu_arena_align(max_u64(b_dl, b_mlog));
}

uint64_t df_buffers_scratch_bytes(const Q4xDflashGeometry *g, uint32_t max_tokens, uint32_t max_ctx, uint32_t ring)
{
  if (!g || !max_tokens || !max_ctx || !ring || g->block < 2 || g->n_embd < 1 || g->n_vocab < 1 || g->n_heads < 1 ||
      g->n_kv_heads < 1 || g->head_dim < 1 || g->ff < 1)
    return 0;
  return df_scratch_layout(NULL, g, max_tokens, ring, NULL);
}

bool df_buffers_on(DfBuf *d, GlLedger *l, const Q4xDflashGeometry *g, uint32_t max_tokens, uint32_t max_ctx,
                   uint32_t ring, void *scratch, uint64_t scratch_bytes)
{
  if (!d)
    return false;
  memset(d, 0, sizeof *d);
  if (!g || !max_tokens || !max_ctx || !ring || g->block < 2 || g->n_embd < 1 || g->n_vocab < 1 || g->n_heads < 1 ||
      g->n_kv_heads < 1 || g->head_dim < 1 || g->ff < 1)
    return false;
  const uint64_t n = max_tokens, B = (uint64_t)g->block,
                 V = (uint64_t)(g->valid_vocab ? g->valid_vocab : g->n_vocab);
  const uint64_t rows = n > B ? n : B;
  const uint64_t k = (uint64_t)g->sel_top_k;
  const uint64_t d_rows = g->confidence ? B : B - 1;
  const bool f16 = df_ring_f16(g, ring);
  const uint64_t need = df_scratch_layout(NULL, g, max_tokens, ring, NULL);
  uint8_t *arena = (uint8_t *)scratch;
  if (arena)
  {
    if (scratch_bytes < need)
      return false;
  }
  else
  {
    if (!gpu_bufs_one(&d->bufs, l, &d->scratch, need))
      return df_buffers_free(d), false;
    arena = d->scratch;
  }
  df_scratch_layout(d, g, max_tokens, ring, arena);
  d->hn = d->a; /* disjoint lifetimes: d->a is dead once final output_norm writes d->hn */
  d->seed_cap = (uint32_t)rows;
  d->block_cap = (uint32_t)B;
  d->mlog_floats = g->confidence ? B * V : 0;
  /* synchronous draft control buffers use coherent mapped host memory (zero SDMA H2D/D2H copies);
     df_seed_lanes' spos/pin_spos stays device + pinned + seed_ev because seeding is asynchronous */
  bool ok = (f16 || (gpu_bufs_one(&d->bufs, l, &d->spos, rows * 4) && gpu_bufs_host(&d->bufs, l, &d->pin_spos, rows * 4))) &&
            gpu_bufs_mapped_ptr(&d->bufs, l, &d->pin_tok, &d->tok, B * 4) &&
            gpu_bufs_mapped_ptr(&d->bufs, l, &d->pin_path, &d->path, d_rows * 4) &&
            gpu_bufs_mapped_ptr(&d->bufs, l, &d->pin_lpos, &d->lpos, B * 4) &&
            gpu_bufs_mapped_ptr(&d->bufs, l, &d->pin_yl, &d->yl, B * 4) &&
            (g->confidence
                 ? gpu_bufs_mapped_ptr(&d->bufs, l, &d->pin_c1, &d->c1, B * DF_F) &&
                       gpu_bufs_mapped_ptr(&d->bufs, l, &d->pin_c2, &d->c2, B * DF_F)
                 : gpu_bufs_mapped_ptr(&d->bufs, l, &d->pin_idx, &d->idx, d_rows * k * 4) &&
                       gpu_bufs_mapped_ptr(&d->bufs, l, &d->pin_val, &d->val, d_rows * k * DF_F) &&
                       gpu_bufs_mapped_ptr(&d->bufs, l, &d->pin_p, &d->top_p, d_rows * DF_F));
  if (ok)
    for (uint64_t i = 1; i < B; i++) /* the block's tokens after its anchor: the mask */
      d->pin_tok[i] = g->mask_token;
  const AttnCoreDesc ad = df_attn_desc(g, ring);
  const uint64_t sb = attn_core_scratch(&ad);
  char err[GL_ERR_CAP];
  ok = ok && (d->attn = attn_core_create(&ad, d->attn_scratch, sb, err)) != NULL &&
       (d->wait_ev = gpu_event_create()) != NULL && (f16 || (d->seed_ev = gpu_event_create()) != NULL);
  if (!ok)
    df_buffers_free(d);
  return ok;
}

bool df_buffers(DfBuf *d, GlLedger *l, const Q4xDflashGeometry *g, uint32_t max_tokens, uint32_t max_ctx,
                uint32_t ring)
{
  return df_buffers_on(d, l, g, max_tokens, max_ctx, ring, NULL, 0);
}

void df_buffers_free(DfBuf *d)
{
  if (!d)
    return;
  gpu_event_destroy(d->seed_ev);
  gpu_event_destroy(d->wait_ev);
  attn_core_destroy(d->attn);
  gpu_bufs_free(&d->bufs); /* (its device and pinned buffers alike: the record's) */
  memset(d, 0, sizeof *d);
}

bool df_validate_taps(const Q4xDflashGeometry *dg, int n_layers, bool final_tap, int *tap_of, int tap_of_cap,
                      char *err)
{
  for (int l = 0; tap_of && l < tap_of_cap; l++)
    tap_of[l] = -1;
  if (!dg)
    return true;
  if (dg->n_taps < 1)
    return gl_fail(err, "a drafter with no taps");
  for (int i = 0; i < dg->n_taps; i++)
  {
    const bool last_final = final_tap && i + 1 == dg->n_taps;
    if (last_final ? dg->taps[i] != n_layers : (dg->taps[i] < 0 || dg->taps[i] >= n_layers))
      return gl_fail(err, "a drafter's tap past the model's layers");
    if (tap_of && !last_final && dg->taps[i] < tap_of_cap)
      tap_of[dg->taps[i]] = i;
  }
  return true;
}

uint64_t df_rings_bytes(const Q4xDflashGeometry *dg, uint32_t ring_rows)
{
  if (!dg || !ring_rows || dg->n_layers < 1 || dg->n_layers > Q4X_DFLASH_MAX_LAYERS)
    return 0;
  const uint64_t elem = df_ring_f16(dg, ring_rows) ? sizeof(uint16_t) : DF_F;
  return 2ull * (uint64_t)dg->n_layers * (uint64_t)ring_rows * (uint64_t)dg->n_kv_heads * (uint64_t)dg->head_dim * elem;
}

bool df_rings_alloc(GpuBufs *bufs, GlLedger *l, const Q4xDflashGeometry *dg, uint32_t ring_rows, float **dk,
                    float **dv)
{
  if (!dg)
    return true;
  if (!ring_rows || !dk || !dv || dg->n_layers < 1 || dg->n_layers > Q4X_DFLASH_MAX_LAYERS)
    return false;
  const uint64_t elem = df_ring_f16(dg, ring_rows) ? 2u : DF_F;
  const uint64_t bytes = (uint64_t)ring_rows * (uint64_t)dg->n_kv_heads * (uint64_t)dg->head_dim * elem;
  for (int i = 0; i < dg->n_layers; i++)
  {
    const bool ok = bufs ? gpu_bufs_one(bufs, l, &dk[i], bytes) && gpu_bufs_one(bufs, l, &dv[i], bytes)
                         : ledger_malloc(l, (void **)&dk[i], bytes) &&
                               gl_rt_memset(dk[i], 0, bytes) &&
                               ledger_malloc(l, (void **)&dv[i], bytes) &&
                               gl_rt_memset(dv[i], 0, bytes);
    if (!ok)
    {
      if (!bufs)
        for (int j = 0; j <= i; j++)
        {
          if (dk[j])
            ledger_free(l, dk[j]), dk[j] = NULL;
          if (dv[j])
            ledger_free(l, dv[j]), dv[j] = NULL;
        }
      return false;
    }
  }
  return true;
}

void df_rings_free(GlLedger *l, float **dk, float **dv)
{
  for (int i = 0; i < Q4X_DFLASH_MAX_LAYERS; i++)
  {
    if (dk[i])
      ledger_free(l, dk[i]), dk[i] = NULL;
    if (dv[i])
      ledger_free(l, dv[i]), dv[i] = NULL;
  }
}

bool df_seed_bounds_ok(uint64_t step_id, uint64_t f_steps, uint32_t step_n, int32_t step_pos0, int32_t pos,
                       int32_t from, int32_t to, char *err)
{
  if (step_n && step_id != f_steps)
    return gl_fail(err, "the drafter's taps another step's: seed right after the sequence's step");
  if (from >= to || !step_n || from < step_pos0 || to > step_pos0 + (int32_t)step_n || to > pos)
    return gl_fail(err, "positions not of the sequence's last step, or past its position");
  return true;
}
