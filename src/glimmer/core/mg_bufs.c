/* SPDX-License-Identifier: MIT */
/* Muse-Glimmer-1.5 GPU buffers, global paged KV pool, phase-aliased scratch arena, and mapped step controls */
#include <math.h>
#include <stdlib.h>

#include "mg_impl.h"
#include "err.h"
#include "mm.h"
#include "ops.h"
#include "kv_pool.h"

static uint64_t max_u64(uint64_t a, uint64_t b) { return a > b ? a : b; }

bool mg_alloc(GpuBufs *b, void *p, uint64_t bytes) { return gpu_bufs_one(b, b->ledger, p, bytes); }
bool mg_pinned(GpuBufs *b, void *p, uint64_t bytes) { return gpu_bufs_host(b, b->ledger, p, bytes); }

bool mg_mapped(GpuBufs *b, void *host_p, void *dev_p, uint64_t bytes)
{
  return gpu_bufs_mapped_ptr(b, b->ledger, host_p, dev_p, bytes);
}

AttnCoreDesc mg_swa_desc(const MgForward *f)
{
  const MgGeometry *g = &f->w->geo;
  return (AttnCoreDesc){.heads = (uint32_t)g->n_heads,
                        .kv_heads = (uint32_t)g->n_kv_heads,
                        .dk = (uint32_t)g->head_dim,
                        .dv = (uint32_t)g->head_dim,
                        .k_rows = ATTN_ROWS_F16,
                        .v_rows = ATTN_ROWS_F16,
                        .window = (uint32_t)g->window,
                        .scaling = 1.0f / sqrtf((float)g->head_dim),
                        .term = ATTN_TERM_NONE,
                        .sink = ATTN_SINK_NONE,
                        .gate = ATTN_GATE_VALUE,
                        .block = ATTN_BLOCK_HEADS,
                        .unit = ATTN_UNIT_HEADS,
                        .apart = false,
                        .slots = f->swa_ring,
                        .max_tokens = f->max_tokens,
                        .max_keys = f->max_ctx,
                        .page_size = 0};
}

AttnCoreDesc mg_glob_desc(const MgForward *f)
{
  const MgGeometry *g = &f->w->geo;
  const AttnRows fmt = mg_attn_rows(f->kv_type);
  return (AttnCoreDesc){.heads = (uint32_t)g->n_heads,
                        .kv_heads = (uint32_t)g->n_kv_heads,
                        .dk = (uint32_t)g->head_dim,
                        .dv = (uint32_t)g->head_dim,
                        .k_rows = fmt,
                        .v_rows = fmt,
                        .window = 0,
                        .scaling = 1.0f / sqrtf((float)g->head_dim),
                        .term = ATTN_TERM_NONE,
                        .sink = ATTN_SINK_NONE,
                        .gate = ATTN_GATE_VALUE,
                        .block = ATTN_BLOCK_HEADS,
                        .unit = ATTN_UNIT_HEADS,
                        .apart = false,
                        .slots = 0,
                        .max_tokens = f->max_tokens,
                        .max_keys = f->max_ctx,
                        .page_size = KV_PAGE_TOKENS};
}

uint64_t mg_kv_page_bytes(const MgGeometry *g, MgKvType kv_type)
{
  if (!g || !g->n_global)
    return 0;
  return 2ull * (uint64_t)g->n_global * KV_PAGE_TOKENS *
         mg_kv_row_bytes((uint32_t)(g->n_kv_heads * g->head_dim), kv_type);
}

bool mg_kv_make(MgForward *f, uint32_t kv_tokens, uint64_t kv_bytes, char *err)
{
  const MgGeometry *g = &f->w->geo;
  if (!g->n_global)
    return true;
  if (kv_tokens && kv_bytes)
    return gl_fail(err, "mg: both kv_tokens and kv_bytes given");
  const uint64_t row_b = mg_kv_row_bytes((uint32_t)(g->n_kv_heads * g->head_dim), f->kv_type);
  const uint64_t page_b = mg_kv_page_bytes(g, f->kv_type);
  if (kv_bytes && !kv_tokens_from_bytes(kv_bytes, page_b, &kv_tokens, err))
    return false;
  const uint32_t pages = kv_pages_for(kv_tokens ? kv_tokens : f->max_ctx, KV_PAGE_TOKENS);
  if (!(f->kv_pool = kv_pool_create(pages ? pages : 1u, KV_PAGE_TOKENS, err)))
    return false;
  const uint64_t slab = (uint64_t)kv_pool_total(f->kv_pool) * KV_PAGE_TOKENS * row_b;
  for (int gi = 0; gi < g->n_global; gi++)
    if (!mg_alloc(&f->bufs, &f->gkc[gi], slab) || !mg_alloc(&f->bufs, &f->gvc[gi], slab))
      return gpu_fail_alloc(f->ledger, err, "GPU memory refused (global KV cache pool)");
  f->kv_bytes = 2ull * (uint64_t)g->n_global * slab;
  return true;
}

static uint64_t align16(uint64_t n) { return (n + MM_TILE - 1u) / MM_TILE * MM_TILE; }

bool mg_bufs_make(MgForward *f, const Q4xDflashGeometry *df_gw, uint64_t df_scratch, char *err)
{
  const MgGeometry *g = &f->w->geo;
  const uint64_t n = f->max_tokens, lr = f->logit_rows, D = (uint64_t)g->n_embd, V = (uint64_t)g->n_vocab;
  const uint64_t qdim = (uint64_t)g->n_heads * (uint64_t)g->head_dim;
  const uint64_t kvdim = (uint64_t)g->n_kv_heads * (uint64_t)g->head_dim;
  const uint64_t ff = (uint64_t)g->n_ff;

  /* Size x16 slab tightly: in W4A4/W4A8 mode only non-repacked matrices (e.g. output head on kept rows) use x16 */
  uint64_t wide = D;
  uint64_t x16_rows = align16(lr);
  bool need_n_x16 = !f->w4a8 && !f->int4;
  for (int l = 0; l < g->n_layers; l++)
  {
    const MgLayer *L = &f->w->layer[l];
    if ((!mg_fq4(f, L->q) && !mg_w4a4(f, L->q)) || (!mg_fq4(f, L->k) && !mg_w4a4(f, L->k)) ||
        (!mg_fq4(f, L->v) && !mg_w4a4(f, L->v)) || (!mg_fq4(f, L->gate) && !mg_w4a4(f, L->gate)))
      need_n_x16 = true;
    if (!mg_fq4(f, L->out) && !mg_w4a4(f, L->out))
      need_n_x16 = true, wide = max_u64(wide, qdim);
    if ((!mg_fq4(f, L->ffn_gate) && !mg_w4a4(f, L->ffn_gate)) ||
        (!mg_fq4(f, L->ffn_up) && !mg_w4a4(f, L->ffn_up)))
      need_n_x16 = true;
    if (!mg_fq4(f, L->ffn_down) && !mg_w4a4(f, L->ffn_down))
      need_n_x16 = true, wide = max_u64(wide, ff);
  }
  if (need_n_x16)
    x16_rows = max_u64(x16_rows, align16(n));
  if (df_gw)
  {
    const uint64_t dt = (uint64_t)df_gw->n_taps * (uint64_t)df_gw->n_embd;
    const uint64_t dq = (uint64_t)df_gw->n_heads * (uint64_t)df_gw->head_dim;
    const uint64_t mm_need = n < MM_MAX_TOKENS ? align16(n) : MM_MAX_TOKENS;
    wide = max_u64(wide, max_u64(dt, max_u64(dq, (uint64_t)df_gw->ff)));
    x16_rows = max_u64(x16_rows, max_u64(align16((uint64_t)df_gw->block), mm_need));
  }
  if (x16_rows > MG_X16_ROWS_MAX)
    x16_rows = MG_X16_ROWS_MAX;
  f->x16_rows = (uint32_t)x16_rows;
  f->x16_bytes = x16_rows * wide * 2u;

  const AttnCoreDesc sd = mg_swa_desc(f);
  const AttnCoreDesc gd = mg_glob_desc(f);
  const uint64_t s_scr = g->n_swa ? attn_core_scratch(&sd) : 0;
  const uint64_t g_scr = g->n_global ? attn_core_scratch(&gd) : 0;
  f->attn_scratch_bytes = max_u64(s_scr, g_scr);

  const uint64_t nb_d = D / FQ4_GROUP, ns_d = D / FQ4_ACT_GROUP;
  const uint64_t nb_q = qdim / FQ4_GROUP, ns_q = qdim / FQ4_ACT_GROUP;
  const uint64_t nb_ff = ff / FQ4_GROUP, ns_ff = ff / FQ4_ACT_GROUP;
  const bool need_fq4_q = f->w4a8 && !(qdim % FQ4_GROUP);
  const bool need_w4_q = f->int4 && !(qdim % W4A4_GROUP);
  const bool need_w4_ff = f->int4 && !(ff % W4A4_GROUP);
  const bool all_ffn_packed = f->all_ffn_fq4 || f->all_ffn_w4a4;

  /* 1. Persistent step buffers */
  const GpuWant persist[] = {
      {&f->h, n * D * MG_F},
      {&f->xn, n * D * MG_F},
      {&f->x16, x16_rows * wide * 2u},
      {&f->logits, lr * V * MG_F},
      {&f->ids, lr * 4u},
      {&f->argmax, ops_argmax_scratch((uint32_t)lr)},
  };
  const GpuWant fq4_d[] = {
      {&f->act_d.q, n * D},
      {&f->act_d.sx, n * ns_d * MG_F},
      {&f->act_d.xsum, n * nb_d * MG_F},
  };
  const GpuWant w4_d[] = {
      {&f->w4_d.q, w4a4_act_q_bytes((uint32_t)n, (uint32_t)D)},
      {&f->w4_d.sx, w4a4_act_sx_bytes((uint32_t)n, (uint32_t)D)},
  };
  if (!gpu_bufs_alloc(&f->bufs, f->ledger, persist, sizeof persist / sizeof *persist) ||
      (f->w4a8 && !gpu_bufs_alloc(&f->bufs, f->ledger, fq4_d, sizeof fq4_d / sizeof *fq4_d)) ||
      (f->int4 && !gpu_bufs_alloc(&f->bufs, f->ledger, w4_d, sizeof w4_d / sizeof *w4_d)) ||
      !mg_pinned(&f->bufs, &f->pin_ids, lr * 4u))
    return gpu_fail_alloc(f->ledger, err, "GPU memory refused (step persistent buffers)");
  if (f->w4a8)
    f->act_d.cols = (uint32_t)D, f->act_d.cap_rows = (uint32_t)n;
  if (f->int4)
    f->w4_d.cols = (uint32_t)D, f->w4_d.cap_rows = (uint32_t)n;

  /* 2. Coherent mapped controls: tok, overflow+reserved; graph step control block */
  if (!mg_mapped(&f->bufs, &f->pin_tok, &f->tok, n * 4u) ||
      !mg_mapped(&f->bufs, &f->pin_flags, &f->overflow, 8u))
    return gpu_fail_alloc(f->ledger, err, "mapped host memory refused (step controls)");
  if (f->ledger && ledger_is_discrete(f->ledger))
  {
    if (!mg_pinned(&f->bufs, &f->pin_ctrl, sizeof(MgStepCtrl)) ||
        !mg_alloc(&f->bufs, &f->dev_ctrl, sizeof(MgStepCtrl)))
      return gpu_fail_alloc(f->ledger, err, "memory refused (graph step control block)");
  }
  else if (!mg_mapped(&f->bufs, &f->pin_ctrl, &f->dev_ctrl, sizeof(MgStepCtrl)))
    return gpu_fail_alloc(f->ledger, err, "mapped host memory refused (graph step control block)");
  f->pin_flags[0] = 0, f->pin_flags[1] = 0;
  f->ovf = (OverflowFlag){f->overflow, 8u, false, NULL};
  if (!overflow_reset(&f->ovf, err))
    return false;

  /* 3. Phase-aliased device scratch arena */
  const GpuArenaSlice s_y[] = {{(void **)&f->y, n * D * MG_F}};
  const GpuArenaSlice s_attn[] = {
      {(void **)&f->q, n * qdim * MG_F},
      {(void **)&f->gate, n * qdim * MG_F},
      {(void **)&f->k, n * kvdim * MG_F},
      {(void **)&f->v, n * kvdim * MG_F},
      {(void **)&f->att, n * qdim * MG_F},
      {(void **)&f->act_q.q, need_fq4_q ? n * qdim : 0},
      {(void **)&f->act_q.sx, need_fq4_q ? n * ns_q * MG_F : 0},
      {(void **)&f->act_q.xsum, need_fq4_q ? n * nb_q * MG_F : 0},
      {(void **)&f->w4_q.q, need_w4_q ? w4a4_act_q_bytes((uint32_t)n, (uint32_t)qdim) : 0},
      {(void **)&f->w4_q.sx, need_w4_q ? w4a4_act_sx_bytes((uint32_t)n, (uint32_t)qdim) : 0},
      {(void **)&f->attn_scratch, f->attn_scratch_bytes},
  };
  const bool need_fq4_ff = f->w4a8 && !f->all_ffn_w4a4;
  const GpuArenaSlice s_ffn[] = {
      {(void **)&f->act_ff.q, need_fq4_ff ? n * ff : 0},
      {(void **)&f->act_ff.sx, need_fq4_ff ? n * ns_ff * MG_F : 0},
      {(void **)&f->act_ff.xsum, need_fq4_ff ? n * nb_ff * MG_F : 0},
      {(void **)&f->act_ff.part, need_fq4_ff ? n * ns_ff * MG_F : 0},
      {(void **)&f->w4_ff.q, need_w4_ff ? w4a4_act_q_bytes((uint32_t)n, (uint32_t)ff) : 0},
      {(void **)&f->w4_ff.sx, need_w4_ff ? w4a4_act_sx_bytes((uint32_t)n, (uint32_t)ff) : 0},
      {(void **)&f->ga, all_ffn_packed ? 0 : n * ff * MG_F},
      {(void **)&f->up, all_ffn_packed ? 0 : n * ff * MG_F},
  };
  const GpuArenaSlice s_head[] = {
      {(void **)&f->hk, lr * D * MG_F},
      {(void **)&f->xf, lr * D * MG_F},
  };

  const uint64_t b_y = gpu_arena_bytes(0, s_y, 1);
  const uint64_t b_attn = gpu_arena_bytes(b_y, s_attn, sizeof s_attn / sizeof *s_attn);
  const uint64_t b_ffn = gpu_arena_bytes(b_y, s_ffn, sizeof s_ffn / sizeof *s_ffn);
  const uint64_t b_head = gpu_arena_bytes(b_y, s_head, sizeof s_head / sizeof *s_head);
  uint64_t peak = max_u64(max_u64(b_attn, b_ffn), b_head);
  peak = max_u64(peak, df_scratch);
  f->scratch_bytes = gpu_arena_align(peak);
  if (!mg_alloc(&f->bufs, &f->scratch, f->scratch_bytes))
    return gpu_fail_alloc(f->ledger, err, "GPU memory refused (phase-aliased scratch arena)");

  gpu_arena_carve(f->scratch, 0, s_y, 1);
  gpu_arena_carve(f->scratch, b_y, s_attn, sizeof s_attn / sizeof *s_attn);
  gpu_arena_carve(f->scratch, b_y, s_ffn, sizeof s_ffn / sizeof *s_ffn);
  gpu_arena_carve(f->scratch, b_y, s_head, sizeof s_head / sizeof *s_head);
  f->act_q.cols = (uint32_t)qdim, f->act_q.cap_rows = (uint32_t)n;
  f->act_ff.cols = (uint32_t)ff, f->act_ff.cap_rows = (uint32_t)n;
  f->w4_q.cols = (uint32_t)qdim, f->w4_q.cap_rows = (uint32_t)n;
  f->w4_ff.cols = (uint32_t)ff, f->w4_ff.cap_rows = (uint32_t)n;
  f->act = f->ga;

  if (g->n_swa && !(f->attn_swa = attn_core_create(&sd, f->attn_scratch, f->attn_scratch_bytes, err)))
    return false;
  if (g->n_global && !(f->attn_glob = attn_core_create(&gd, f->attn_scratch, f->attn_scratch_bytes, err)))
    return false;
  if (!(f->slot = malloc(n * 4u)))
    return gl_fail(err, "out of memory (kept slot table)");
  return true;
}
