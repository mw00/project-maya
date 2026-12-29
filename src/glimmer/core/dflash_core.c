/* SPDX-License-Identifier: MIT */
#include "gl_rt_c.h"
/* DFlash2's drafter execution for any target (glimmer/dflash/dflash_core.h): z-lab/dflash's DFlash2DraftModel and
   DSpark - the context's taps through fc and a norm into each layer's keys and values; a block (the anchor and masks,
   the target's embedding) through its layers, a norm, the target's output head, and the candidate selector's greedy
   path. buffer and ring lifecycle live in hip_dflash_mem.c */
#include <math.h>
#include <stdlib.h>


#include "dflash_impl.h"
#include "err.h"
#include "mm.h"
#include "mv.h"
#include "ops.h"
#include "q4x_ops.h"
#include "qtype.h"
#include "draft.h"
#include "gpu_util.h"

static const float *f32(const DfHost *h, const GgufTensor *t) { return (const float *)h->dev(h->ctx, t); }

static uint32_t ty(const DfHost *h, const GgufTensor *t) { return h->type ? h->type(h->ctx, t) : t->type; }

static uint32_t kv_of(const Q4xDflashGeometry *g)
{
  return (uint32_t)((uint64_t)g->n_kv_heads * (uint64_t)g->head_dim);
}

static uint32_t q_of(const Q4xDflashGeometry *g)
{
  return (uint32_t)((uint64_t)g->n_heads * (uint64_t)g->head_dim);
}

static uint32_t vocab_of(const Q4xDflashGeometry *g)
{
  return (uint32_t)(g->valid_vocab ? g->valid_vocab : g->n_vocab);
}

static bool mat2(const DfHost *h, const GgufTensor *t0, uint32_t rows0, float *y0, uint32_t ys0, const GgufTensor *t1,
                 uint32_t rows1, float *y1, uint32_t ys1, uint32_t cols, const float *x, uint32_t xs, uint32_t n)
{
  return h->mat2 ? h->mat2(h->ctx, t0, rows0, y0, ys0, t1, rows1, y1, ys1, cols, x, xs, n)
                 : h->mat(h->ctx, t0, rows0, cols, x, xs, n, y0, ys0) && h->mat(h->ctx, t1, rows1, cols, x, xs, n, y1, ys1);
}

/* a layer's keys (normed a head, rotated) and values of n rows of x at positions pos (or from .. from+n-1 if pos == NULL) */
static bool keys(const DfHost *h, const Q4xDflash *df, const Q4xDflashLayer *L, DfBuf *d, const float *x, uint32_t n,
                 const int32_t *pos, int32_t from, bool ready)
{
  const Q4xDflashGeometry *g = &df->geo;
  const uint32_t D = (uint32_t)g->n_embd, kv = kv_of(g), kh = (uint32_t)g->n_kv_heads;
  const GgufTensor *ts[2] = {L->k, L->v};
  const uint32_t rs[2] = {kv, kv};
  float *const ys[2] = {d->k, d->v};
  const bool kv_ok = (ready && h->mat_n) ? h->mat_n(h->ctx, ts, rs, ys, rs, 2, D, x, D, n, true)
                                         : mat2(h, L->k, kv, d->k, kv, L->v, kv, d->v, kv, D, x, D, n);
  return kv_ok &&
         ops_rms(d->k, Q4X_DF_HEAD, Q4X_DF_HEAD, f32(h, L->k_norm), g->eps, n * kh, d->k, Q4X_DF_HEAD, h->stream) &&
         (pos ? q4x_df_rope(d->k, n, kh, kv, pos, g->rope_base, h->stream)
              : q4x_df_rope_from(d->k, n, kh, kv, from, g->rope_base, h->stream));
}

bool df_seed(const DfHost *h, const Q4xDflash *df, DfBuf *d, const DfRings *r, const float *taps, int32_t from,
             uint32_t n)
{
  return df_seed_lanes(h, df, d, r, 1, taps, &from, &n);
}

bool df_seed_lanes(const DfHost *h, const Q4xDflash *df, DfBuf *d, const DfRings *r, uint32_t lanes,
                   const float *taps, const int32_t *from, const uint32_t *n)
{
  if (!lanes)
    return true;
  if (!h || !df || !d || !r || !taps || !from || !n)
    return false;
  const Q4xDflashGeometry *g = &df->geo;
  const uint32_t D = (uint32_t)g->n_embd, kv = kv_of(g), kh = (uint32_t)g->n_kv_heads, T = (uint32_t)g->n_taps * D;
  const bool f16 = df_ring_f16(g, r[0].ring);
  uint64_t total64 = 0;
  for (uint32_t i = 0; i < lanes; i++)
  {
    if (!n[i] || from[i] < 0 || (uint64_t)from[i] + n[i] > (uint64_t)INT32_MAX || !r[i].ring || !r[i].k || !r[i].v ||
        df_ring_f16(g, r[i].ring) != f16)
      return false;
    total64 += n[i];
  }
  if (!total64 || total64 > d->seed_cap)
    return false;
  const uint32_t total = (uint32_t)total64;
  GlStream s = (GlStream)h->stream;
  const uint32_t x16_cap = h->x16_rows ? h->x16_rows : MM_MAX_TOKENS;
  const bool th_x16 = !h->f32_layer_in && h->x16 && h->overflow && h->mat_n && D % MM_TILE == 0 && total <= x16_cap &&
                      total <= MM_X16_ROWS_MAX;
  bool ok = true;
  if (!f16 && lanes > 1)
  {
    if (!d->seed_ev || !d->spos || !d->pin_spos || !gpu_event_wait(d->seed_ev, false))
      return false;
    for (uint32_t i = 0, at = 0; i < lanes; i++)
      for (uint32_t j = 0; j < n[i]; j++)
        d->pin_spos[at++] = from[i] + (int32_t)j;
    ok = gl_rt_memcpy_async(d->spos, d->pin_spos, (uint64_t)total * 4, GL_MEMCPY_H2D, s) &&
         gl_rt_event_record((GlEvent)d->seed_ev, s);
  }
  ok = ok && h->mat(h->ctx, df->fc, D, T, taps, T, total, d->th, D) &&
       (th_x16 ? ops_rms_x16(d->th, D, D, f32(h, df->hidden_norm), g->eps, total, d->th, D, h->x16, h->overflow, s)
               : ops_rms(d->th, D, D, f32(h, df->hidden_norm), g->eps, total, d->th, D, s));
  for (int l = 0; ok && l < g->n_layers; l++)
  {
    const Q4xDflashLayer *L = &df->layer[l];
    if (f16)
    {
      const GgufTensor *ts[2] = {L->k, L->v};
      const uint32_t rs[2] = {kv, kv};
      float *const ys[2] = {d->k, d->v};
      ok = th_x16 ? h->mat_n(h->ctx, ts, rs, ys, rs, 2, D, d->th, D, total, true)
                  : mat2(h, L->k, kv, d->k, kv, L->v, kv, d->v, kv, D, d->th, D, total);
    }
    else
    {
      ok = keys(h, df, L, d, d->th, total, lanes > 1 ? d->spos : NULL, from[0], th_x16);
    }
    if (!ok)
      break;
    if (!f16 && lanes == 1)
    {
      ok = q4x_df_ring(r[0].k[l], r[0].ring, d->k, total, kv, from[0], s) &&
           q4x_df_ring(r[0].v[l], r[0].ring, d->v, total, kv, from[0], s);
      continue;
    }
    for (uint32_t i0 = 0, t0 = 0; ok && i0 < lanes; i0 += Q4X_DF_RING_RUNS)
    {
      Q4xDfRingRun rr[Q4X_DF_RING_RUNS];
      const uint32_t m = lanes - i0 < Q4X_DF_RING_RUNS ? lanes - i0 : Q4X_DF_RING_RUNS;
      for (uint32_t j = 0; j < m; j++)
      {
        const uint32_t i = i0 + j;
        rr[j] = (Q4xDfRingRun){r[i].k[l], r[i].v[l], r[i].ring, t0, n[i], from[i]};
        t0 += n[i];
      }
      ok = f16 ? q4x_df_k_rms_rope_ring_f16(rr, m, d->k, d->v, kh, kv, f32(h, L->k_norm), g->eps, g->rope_base,
                                               h->overflow, s)
               : q4x_df_ring_runs(rr, m, d->k, d->v, kv, s);
    }
  }
  return ok;
}

/* x convolved (its dynamic kernel's half `which`, its base kernel's) into y and/or tiled f16 side: lanes x B rows */
static bool conv_x16(const DfHost *h, const Q4xDflash *df, DfBuf *d, const GgufTensor *base, const float *x, int which,
                     float *y, const Q4xX16 *side, uint32_t lanes, uint32_t B)
{
  const Q4xDflashGeometry *g = &df->geo;
  const uint32_t D = (uint32_t)g->n_embd, groups = D / (uint32_t)g->conv_group, half = Q4X_DFLASH_CONV * groups;
  const float *bw = f32(h, base) + (uint64_t)which * Q4X_DFLASH_CONV * D;
  const float *dw = d->dyn + (uint64_t)which * half;
  if (side && side->x16)
    return q4x_df_conv_lanes_x16(x, lanes, B, D, (uint32_t)g->conv_group, bw, dw, 2 * half, y, side, h->stream);
  return lanes == 1 ? q4x_df_conv(x, B, D, (uint32_t)g->conv_group, bw, dw, 2 * half, y, h->stream)
                    : q4x_df_conv_lanes(x, lanes, B, D, (uint32_t)g->conv_group, bw, dw, 2 * half, y, h->stream);
}

/* d->h += a; if next_w, next_dst = rms_norm(d->h, next_w) (and h->x16 when use_x16) */
static bool add_and_norm(const DfHost *h, const Q4xDflashGeometry *g, float *dst_h, float *a, const GgufTensor *next_w,
                         uint32_t N, bool use_x16, float *next_dst)
{
  const uint32_t D = (uint32_t)g->n_embd;
  void *s = h->stream;
  if (D <= OPS_RMS_ADD_MAX_DIM)
    return use_x16 ? ops_rms_add_rms_x16(dst_h, a, NULL, next_w ? f32(h, next_w) : NULL, g->eps, D, N, next_dst,
                                         next_w ? h->x16 : NULL, h->overflow, s)
                   : ops_rms_add_rms(dst_h, a, NULL, next_w ? f32(h, next_w) : NULL, g->eps, D, N, next_dst, s);
  if (!ops_add(dst_h, a, (uint64_t)N * D, s))
    return false;
  if (!next_w)
    return true;
  return use_x16 ? ops_rms_x16(dst_h, D, D, f32(h, next_w), g->eps, N, next_dst, D, h->x16, h->overflow, s)
                 : ops_rms(dst_h, D, D, f32(h, next_w), g->eps, N, next_dst, D, s);
}

/* fused conv(a, which=1) + d->h += conv + optional rms_norm(d->h, next_w) -> (next_dst, h->x16) */
static bool conv_add_and_norm(const DfHost *h, const Q4xDflash *df, DfBuf *d, const GgufTensor *base, const float *a,
                              const GgufTensor *next_w, uint32_t lanes, uint32_t B, bool use_x16, float *next_dst,
                              bool skip_anchor)
{
  const Q4xDflashGeometry *g = &df->geo;
  const uint32_t D = (uint32_t)g->n_embd, groups = D / (uint32_t)g->conv_group, half = Q4X_DFLASH_CONV * groups;
  if (D <= OPS_RMS_ADD_MAX_DIM)
  {
    const float *bw = f32(h, base) + (uint64_t)Q4X_DFLASH_CONV * D;
    const float *dw = d->dyn + (uint64_t)half;
    const Q4xX16 d_side = {h->x16, h->overflow, D, 0u};
    return q4x_df_conv_add_rms_x16(a, lanes, B, D, (uint32_t)g->conv_group, bw, dw, 2 * half, d->h,
                                   next_w ? f32(h, next_w) : NULL, g->eps, next_dst, (use_x16 && next_w) ? &d_side : NULL,
                                   skip_anchor, h->stream);
  }
  return conv_x16(h, df, d, base, a, 1, d->x, NULL, lanes, B) &&
         add_and_norm(h, g, d->h, d->x, next_w, lanes * B, use_x16, next_dst);
}

/* each lane's attention over its own rings and block keys */
static bool layer_attn(const DfHost *h, const Q4xDflashGeometry *g, DfBuf *d, const DfRings *r, int l, uint32_t lanes,
                       uint32_t B, const int32_t *pos0, const int32_t *ctx_from, bool att_x16)
{
  const uint32_t q = q_of(g), kv = kv_of(g);
  void *s = h->stream;
  if (lanes == 1)
  {
    const AttnStep st = {.q = d->q, .n_tok = B, .pos0 = (uint32_t)pos0[0], .out = att_x16 ? NULL : d->att,
                         .x16 = att_x16 ? h->x16 : NULL, .overflow = att_x16 ? h->overflow : NULL,
                         .keys = {.k = r[0].k[l], .v = r[0].v[l], .key0 = (uint32_t)ctx_from[0], .own_k = d->k,
                                  .own_v = d->v}};
    return attn_core_run(d->attn, &st, s);
  }
  for (uint32_t i0 = 0; i0 < lanes; i0 += DF_ATTN_BATCH_MAX)
  {
    AttnStep st[DF_ATTN_BATCH_MAX];
    const uint32_t m = lanes - i0 < DF_ATTN_BATCH_MAX ? lanes - i0 : DF_ATTN_BATCH_MAX;
    for (uint32_t j = 0; j < m; j++)
    {
      const uint32_t i = i0 + j;
      st[j] = (AttnStep){.q = d->q + (uint64_t)i * B * q, .n_tok = B, .pos0 = (uint32_t)pos0[i],
                         .out = att_x16 ? NULL : d->att + (uint64_t)i * B * q,
                         .x16 = att_x16 ? h->x16 : NULL, .overflow = att_x16 ? h->overflow : NULL,
                         .x16_row0 = att_x16 ? i * B : 0u,
                         .keys = {.k = r[i].k[l], .v = r[i].v[l], .key0 = (uint32_t)ctx_from[i],
                                  .own_k = d->k + (uint64_t)i * B * kv, .own_v = d->v + (uint64_t)i * B * kv}};
    }
    if (!attn_core_run_many(d->attn, st, m, s))
      return false;
  }
  return true;
}

/* FFN block (gate, up, SwiGLU, down): for N > MM_BATCH_TOKENS fuses gate+up+SwiGLU directly into tiled f16 in d->gate
   (disjoint from h->x16, zero extra VRAM, 0-ULP exact with mat2 + q4x_swiglu), eliminating F32 gate/up traffic & BN=256 pad */
static bool ffn_block(const DfHost *h, const Q4xDflashLayer *L, DfBuf *d, uint32_t D, uint32_t ff, uint32_t N,
                      const float *in_f32, bool use_x16)
{
  if (h->ffn)
    return h->ffn(h->ctx, L, D, ff, N, in_f32, d->a);
  void *s = h->stream;
  const uint32_t t_g = ty(h, L->gate), t_u = ty(h, L->up), t_d = ty(h, L->down);
  const uint64_t n16 = ((uint64_t)N + MM_TILE - 1u) / MM_TILE * MM_TILE;
  if (use_x16 && N > MM_BATCH_TOKENS && t_g == t_u && mm_swiglu_x16_ok(t_g, ff, D) &&
      (mm_known(t_d) || t_d == QTYPE_BF16) && mm_fits(t_d, D, ff) && (void *)d->gate != h->x16 &&
      n16 <= (uint64_t)d->block_cap * 2u)
    return mm_tokens_swiglu_x16(t_g, h->dev(h->ctx, L->gate), h->dev(h->ctx, L->up), ff, D, h->x16, N, INFINITY,
                                d->gate, h->overflow, s) &&
           mm_tokens_x16(t_d, h->dev(h->ctx, L->down), D, d->a, D, NULL, 0, NULL, 0, ff, d->gate, N, s);
  const GgufTensor *gu_t[2] = {L->gate, L->up};
  const uint32_t gu_r[2] = {ff, ff};
  float *const gu_y[2] = {d->gate, d->up};
  const Q4xX16 sw_side = {h->x16, h->overflow, ff, 0u};
  return (h->mat_n ? h->mat_n(h->ctx, gu_t, gu_r, gu_y, gu_r, 2, D, in_f32, D, N, use_x16)
                   : mat2(h, L->gate, ff, d->gate, ff, L->up, ff, d->up, ff, D, in_f32, D, N)) &&
         q4x_swiglu(d->gate, d->up, (uint64_t)N * ff, use_x16 ? NULL : d->gate, use_x16 ? &sw_side : NULL, s) &&
         (h->mat_n ? h->mat_n(h->ctx, &L->down, &D, &d->a, &D, 1, ff, d->gate, ff, N, use_x16)
                   : h->mat(h->ctx, L->down, D, ff, d->gate, ff, N, d->a, D));
}

/* DSpark's layer (no convolutions) over 1 or more lanes' blocks (lane-major rows, B per lane): every matrix, norm and
   rotation on all N = lanes * B rows at once, each lane's attention over its own rings. d->x (and h->x16 when use_x16)
   already holds attn_norm(d->h); exits with next_w norm in next_dst (and h->x16). */
static bool plain_layer(const DfHost *h, const Q4xDflash *df, DfBuf *d, const DfRings *r, int l, uint32_t lanes,
                        uint32_t B, const int32_t *pos0, const int32_t *ctx_from, bool use_x16,
                        const GgufTensor *next_w, float *next_dst)
{
  const Q4xDflashGeometry *g = &df->geo;
  const Q4xDflashLayer *L = &df->layer[l];
  const uint32_t D = (uint32_t)g->n_embd, q = q_of(g), ff = (uint32_t)g->ff;
  const uint32_t H = (uint32_t)g->n_heads, kv = kv_of(g), kh = (uint32_t)g->n_kv_heads, N = lanes * B;
  void *s = h->stream;
  const GgufTensor *qkv_t[3] = {L->q, L->k, L->v};
  const uint32_t qkv_r[3] = {q, kv, kv};
  float *const qkv_y[3] = {d->q, d->k, d->v};
  const bool att_x16 = use_x16 && lanes <= DF_ATTN_BATCH_MAX && df_ring_f16(g, r[0].ring);
  const bool need_f32_ffn = !use_x16 || h->f32_layer_in || h->ffn != NULL;
  return (h->mat_n ? h->mat_n(h->ctx, qkv_t, qkv_r, qkv_y, qkv_r, 3, D, d->x, D, N, use_x16)
                   : h->mat(h->ctx, L->q, q, D, d->x, D, N, d->q, q) &&
                         mat2(h, L->k, kv, d->k, kv, L->v, kv, d->v, kv, D, d->x, D, N)) &&
         q4x_df_qk_rms_rope(d->q, d->k, N, H, kh, q, kv, f32(h, L->q_norm), f32(h, L->k_norm), g->eps,
                            lanes > 1 ? d->lpos : NULL, lanes > 1 ? 0 : pos0[0], g->rope_base, s) &&
         layer_attn(h, g, d, r, l, lanes, B, pos0, ctx_from, att_x16) &&
         (h->mat_n ? h->mat_n(h->ctx, &L->out, &D, &d->a, &D, 1, q, d->att, q, N, att_x16)
                   : h->mat(h->ctx, L->out, D, q, d->att, q, N, d->a, D)) &&
         add_and_norm(h, g, d->h, d->a, L->ffn_norm, N, use_x16, need_f32_ffn ? d->x : NULL) &&
         ffn_block(h, L, d, D, ff, N, d->x, use_x16) &&
         add_and_norm(h, g, d->h, d->a, next_w, N, use_x16, next_dst);
}

/* DFlash2's layer (with grouped dynamic convolutions) over 1 or more lanes' blocks (lane-major rows, B per lane):
   d->x (and h->x16 when use_x16) already holds attn_norm(d->h); exits with next_w norm in next_dst (and h->x16). */
static bool block_layer(const DfHost *h, const Q4xDflash *df, DfBuf *d, const DfRings *r, int l, uint32_t lanes,
                        uint32_t B, const int32_t *pos0, const int32_t *ctx_from, bool use_x16,
                        const GgufTensor *next_w, float *next_dst, bool skip_anchor)
{
  const Q4xDflashGeometry *g = &df->geo;
  const Q4xDflashLayer *L = &df->layer[l];
  const uint32_t D = (uint32_t)g->n_embd, q = q_of(g), ff = (uint32_t)g->ff;
  const uint32_t dyn = 2 * Q4X_DFLASH_CONV * (D / (uint32_t)g->conv_group), H = (uint32_t)g->n_heads;
  const uint32_t kv = kv_of(g), kh = (uint32_t)g->n_kv_heads, N = lanes * B;
  void *s = h->stream;
  const GgufTensor *qkv_t[3] = {L->q, L->k, L->v};
  const uint32_t qkv_r[3] = {q, kv, kv};
  float *const qkv_y[3] = {d->q, d->k, d->v};
  const Q4xX16 d_side = {h->x16, h->overflow, D, 0u};
  const bool conv_x = use_x16 && !h->f32_layer_in;
  const bool att_x16 = conv_x && lanes <= DF_ATTN_BATCH_MAX && df_ring_f16(g, r[0].ring);
  return (h->mat_n ? h->mat_n(h->ctx, &L->attn_conv_proj, &dyn, &d->dyn, &dyn, 1, D, d->x, D, N, use_x16)
                   : h->mat(h->ctx, L->attn_conv_proj, dyn, D, d->x, D, N, d->dyn, dyn)) &&
         conv_x16(h, df, d, L->attn_conv, d->x, 0, conv_x ? NULL : d->xc, conv_x ? &d_side : NULL, lanes, B) &&
         (h->mat_n ? h->mat_n(h->ctx, qkv_t, qkv_r, qkv_y, qkv_r, 3, D, d->xc, D, N, conv_x)
                   : h->mat(h->ctx, L->q, q, D, d->xc, D, N, d->q, q) &&
                         mat2(h, L->k, kv, d->k, kv, L->v, kv, d->v, kv, D, d->xc, D, N)) &&
         q4x_df_qk_rms_rope(d->q, d->k, N, H, kh, q, kv, f32(h, L->q_norm), f32(h, L->k_norm), g->eps,
                            lanes > 1 ? d->lpos : NULL, lanes > 1 ? 0 : pos0[0], g->rope_base, s) &&
         layer_attn(h, g, d, r, l, lanes, B, pos0, ctx_from, att_x16) &&
         (h->mat_n ? h->mat_n(h->ctx, &L->out, &D, &d->a, &D, 1, q, d->att, q, N, att_x16)
                   : h->mat(h->ctx, L->out, D, q, d->att, q, N, d->a, D)) &&
         conv_add_and_norm(h, df, d, L->attn_conv, d->a, L->ffn_norm, lanes, B, use_x16, d->x, false) &&
         (h->mat_n ? h->mat_n(h->ctx, &L->ffn_conv_proj, &dyn, &d->dyn, &dyn, 1, D, d->x, D, N, use_x16)
                   : h->mat(h->ctx, L->ffn_conv_proj, dyn, D, d->x, D, N, d->dyn, dyn)) &&
         conv_x16(h, df, d, L->ffn_conv, d->x, 0, conv_x ? NULL : d->xc, conv_x ? &d_side : NULL, lanes, B) &&
         ffn_block(h, L, d, D, ff, N, d->xc, conv_x) &&
         conv_add_and_norm(h, df, d, L->ffn_conv, d->a, next_w, lanes, B, use_x16, next_dst, skip_anchor);
}

/* DSpark's heads over 1 or more lanes (lane-major rows): output norm, target head, GPU markov chain (place-major),
   confidence head's two dots, one wait, and per-lane acceptance by floors */
static bool spark_heads(const DfHost *h, const Q4xDflash *df, DfBuf *d, uint32_t lanes, const uint32_t *n,
                        uint32_t most, bool hn_ready, bool x16_ready, float conf_min, float cum_min, int32_t *drafts,
                        float *conf, uint32_t stride, int *counts, char *err)
{
  const Q4xDflashGeometry *g = &df->geo;
  const uint32_t B = (uint32_t)g->block, D = (uint32_t)g->n_embd, V = vocab_of(g), R = (uint32_t)g->sel_rank;
  const bool compact = lanes > 1 && most < B && !h->seen;
  const uint32_t rows_per_lane = compact ? most : (lanes == 1 ? most : B);
  const uint32_t n_rows = lanes * rows_per_lane;
  const uint32_t lstride = lanes == 1 ? V : rows_per_lane * V;
  const uint32_t c1_stride = rows_per_lane;
  const GgufTensor *w1 = df->sel_pred, *w2 = df->sel_succ, *cp = df->conf_proj;
  const uint32_t t_cp = ty(h, cp);
  const uint64_t cp_off = gguf_bytes(t_cp, D);
  GlStream s = (GlStream)h->stream;
  const uint32_t norm_rows = compact ? lanes * B : n_rows;
  bool ok = hn_ready || ops_rms(d->h, D, D, f32(h, df->output_norm), g->eps, norm_rows, d->hn, D, s);
  const float *head_in = d->hn;
  bool head_x16 = x16_ready;
  if (ok && compact)
  {
    ok = gl_rt_memcpy2d_async(d->x, (uint64_t)most * D * DF_F, d->hn, (uint64_t)B * D * DF_F, (uint64_t)most * D * DF_F,
                          lanes, GL_MEMCPY_D2D, s);
    head_in = d->x;
    head_x16 = false;
  }
  if (ok && h->seen)
    h->seen(h->ctx, d->hn, (uint64_t)n_rows * D);
  ok = ok && (h->head_ready ? h->head_ready(h->ctx, head_in, D, n_rows, d->logits, head_x16)
                            : h->head(h->ctx, head_in, D, n_rows, d->logits));
  const bool fused_mk = q4x_df_markov_takes(ty(h, w2), R, lanes);
  const bool fused_embed = fused_mk && ty(h, w1) == ty(h, w2);
  const int32_t *prev0 = lanes == 1 ? d->tok : d->yl;
  for (uint32_t i = 0; ok && i < most; i++)
  {
    const int32_t *prev = i ? d->path + (uint64_t)(i - 1) * lanes : prev0;
    float *mrow = d->mrow + (uint64_t)i * lanes * R;
    float *lrow = d->logits + (uint64_t)i * V;
    int32_t *prow = d->path + (uint64_t)i * lanes;
    ok = fused_embed
             ? q4x_df_markov_pick_embed(ty(h, w2), h->dev(h->ctx, w2), ty(h, w1), h->dev(h->ctx, w1), prev, mrow, lrow,
                                        lstride, V, R, lanes, prow, d->amax, s)
             : ops_embed(ty(h, w1), h->dev(h->ctx, w1), R, prev, lanes, 1, mrow, s) &&
                   (fused_mk
                        ? q4x_df_markov_pick(ty(h, w2), h->dev(h->ctx, w2), mrow, lrow, lstride, V, R, lanes, prow,
                                             d->amax, s)
                        : mv_strided(ty(h, w2), h->dev(h->ctx, w2), V, R, mrow, R, lanes, d->mlog, V, s) &&
                              (lanes == 1 ? ops_add(lrow, d->mlog, V, s)
                                          : ops_add_strided(lrow, lstride, d->mlog, V, V, lanes, s)) &&
                              ops_argmax(lrow, V, lanes, lstride, prow, d->amax, s));
  }
  const uint8_t *cpw = h->dev(h->ctx, cp);
  const float *bias_dev = f32(h, df->conf_bias);
  const bool load_bias = ok && d->conf_bias_dev != bias_dev;
  if (load_bias)
    ok = gl_rt_memcpy_async(&d->conf_bias, bias_dev, DF_F, GL_MEMCPY_D2H, s);
  const bool fused_conf = (t_cp == QTYPE_BF16 || t_cp == QTYPE_F32) && D % 8 == 0 && R % 8 == 0;
  ok = ok &&
       (fused_conf ? q4x_df_conf_dots(t_cp, cpw, D, head_in, n_rows, d->c1, cpw + cp_off, R, d->mrow, most * lanes,
                                      d->c2, s)
                   : mv_strided(t_cp, cpw, 1, D, head_in, D, n_rows, d->c1, 1, s) &&
                         mv_strided(t_cp, cpw + cp_off, 1, R, d->mrow, R, most * lanes, d->c2, 1, s)) &&
       (!h->before_sync || h->before_sync(h->ctx)) && gpu_stream_wait(d->wait_ev, s, true);
  if (!ok)
  {
    gpu_stream_drain(s);
    return gl_fail(err, "a GPU call failed (a draft)");
  }
  if (load_bias)
    d->conf_bias_dev = bias_dev;
  if (h->after_sync && !h->after_sync(h->ctx, err))
    return false;
  for (uint32_t j = 0; j < lanes; j++)
  {
    float cum = 1;
    uint32_t kept = 0;
    for (; kept < n[j]; kept++) /* (a NaN row's pick -1: the drafts end there) */
    {
      const int32_t pick = d->pin_path[(uint64_t)kept * lanes + j];
      if (pick < 0)
        break;
      const float p = 1.0f / (1.0f + expf(-(d->pin_c1[(uint64_t)j * c1_stride + kept] +
                                            d->pin_c2[(uint64_t)kept * lanes + j] + d->conf_bias)));
      if (!draft_accept(p, conf_min, cum_min, &cum))
        break;
      drafts[(uint64_t)j * stride + kept] = pick, conf[(uint64_t)j * stride + kept] = p;
    }
    counts[j] = (int)kept;
  }
  return true;
}

/* DFlash2's heads over 1 or more lanes (lane-major rows): output norm on draft rows, selector projection & target head
   (sharing h->x16 when available), top-k, per-lane greedy selector, softmax probability reusing top-k's max, one wait,
   and per-lane acceptance by floors */
static bool dflash_heads(const DfHost *h, const Q4xDflash *df, DfBuf *d, uint32_t lanes, const uint32_t *n,
                         uint32_t most, bool use_x16, bool hn_ready, float conf_min, float cum_min, int32_t *drafts,
                         float *conf, uint32_t stride, int *counts, char *err)
{
  const Q4xDflashGeometry *g = &df->geo;
  const uint32_t B = (uint32_t)g->block, D = (uint32_t)g->n_embd, V = vocab_of(g), R = (uint32_t)g->sel_rank;
  const uint32_t Vh = (h->head_vocab && h->head_vocab < V) ? h->head_vocab : V;
  const uint32_t K = (uint32_t)g->sel_top_k;
  const uint32_t rows_per_lane = most;
  const uint32_t total_d = lanes * rows_per_lane;
  const bool head_x16 = use_x16 && !h->seen && h->head_ready && total_d <= MM_MAX_TOKENS;
  GlStream s = (GlStream)h->stream;
  const float *head_in = NULL;
  bool ok = true;
  if (hn_ready)
  {
    head_in = d->x;
  }
  else if (lanes == 1)
  {
    if (h->seen)
    {
      ok = ops_rms(d->h, D, D, f32(h, df->output_norm), g->eps, B, d->hn, D, s);
      if (ok)
        h->seen(h->ctx, d->hn, (uint64_t)B * D);
    }
    else
    {
      ok = head_x16 ? ops_rms_x16(d->h + D, D, D, f32(h, df->output_norm), g->eps, total_d, d->hn + D, D, h->x16,
                                  h->overflow, s)
                    : ops_rms(d->h + D, D, D, f32(h, df->output_norm), g->eps, total_d, d->hn + D, D, s);
    }
    head_in = d->hn + D;
  }
  else if (h->seen)
  {
    ok = ops_rms(d->h, D, D, f32(h, df->output_norm), g->eps, lanes * B, d->hn, D, s);
    if (ok)
      h->seen(h->ctx, d->hn, (uint64_t)lanes * B * D);
    ok = ok && gl_rt_memcpy2d_async(d->x, (uint64_t)rows_per_lane * D * DF_F, d->hn + D, (uint64_t)B * D * DF_F,
                                (uint64_t)rows_per_lane * D * DF_F, lanes, GL_MEMCPY_D2D, s);
    head_in = d->x;
  }
  else
  {
    ok = gl_rt_memcpy2d_async(d->x, (uint64_t)rows_per_lane * D * DF_F, d->h + D, (uint64_t)B * D * DF_F,
                          (uint64_t)rows_per_lane * D * DF_F, lanes, GL_MEMCPY_D2D, s) &&
         (head_x16
              ? ops_rms_x16(d->x, D, D, f32(h, df->output_norm), g->eps, total_d, d->hn, D, h->x16, h->overflow, s)
              : ops_rms(d->x, D, D, f32(h, df->output_norm), g->eps, total_d, d->hn, D, s));
    head_in = d->hn;
  }
  /* run sel_proj before head_ready so both reuse h->x16 even if head_ready chunks on large n */
  ok = ok && (h->mat_n ? h->mat_n(h->ctx, &df->sel_proj, &R, &d->hp, &R, 1, D, head_in, D, total_d, head_x16)
                       : h->mat(h->ctx, df->sel_proj, R, D, head_in, D, total_d, d->hp, R)) &&
       (h->head_ready ? h->head_ready(h->ctx, head_in, D, total_d, d->logits, head_x16)
                      : h->head(h->ctx, head_in, D, total_d, d->logits));
  if (ok && g->softcap > 0.0f && !g->softcap_after)
    ok = ops_softcap(d->logits, (uint64_t)total_d * Vh, g->softcap, s);
  const float post_cap = g->softcap_after && g->softcap > 0.0f ? g->softcap : 0.0f;
  ok = ok && q4x_df_topk_fast(d->logits, total_d, Vh, K, d->val, d->idx, d->top_part, s) &&
       q4x_df_select_lanes_typed(d->val, d->idx, lanes, rows_per_lane, K, d->hp, R, ty(h, df->sel_pred),
                                 h->dev(h->ctx, df->sel_pred), h->dev(h->ctx, df->sel_succ), (uint32_t)g->n_vocab,
                                 d->yl, post_cap, d->path, s) &&
       q4x_top_sum_given_max(d->logits, Vh, total_d, Vh, d->val, K, post_cap, d->top_p, d->top_part, s) &&
       (!h->before_sync || h->before_sync(h->ctx)) && gpu_stream_wait(d->wait_ev, s, true);
  if (!ok)
  {
    gpu_stream_drain(s);
    return gl_fail(err, "a GPU call failed (a draft)");
  }
  if (h->after_sync && !h->after_sync(h->ctx, err))
    return false;
  /* a draft's confidence: the head's probability of it at its place - the greatest's (q4x_top_sum_given_max) scaled by
     its logit below the greatest's (both the top-k's: the pick is one of its candidates, the greatest its first) */
  for (uint32_t j = 0; j < lanes; j++)
  {
    float cum = 1;
    uint32_t kept = 0;
    const uint64_t row0 = (uint64_t)j * rows_per_lane;
    for (; kept < n[j]; kept++)
    {
      const uint64_t row = row0 + kept;
      const int32_t pick = d->pin_path[row];
      if (pick < 0)
        break; /* selector saw NaN or no valid candidate: drop this suffix (0 drafts if kept == 0) */
      const int32_t *ids = d->pin_idx + row * K;
      const float *val = d->pin_val + row * K;
      uint32_t c = 0;
      while (c < K && ids[c] != pick)
        c++;
      if (c == K)
        return gl_fail(err, "the selector's pick not one of its candidates");
      const float vc = post_cap > 0.0f ? post_cap * tanhf(val[c] / post_cap) : val[c];
      const float v0 = post_cap > 0.0f ? post_cap * tanhf(val[0] / post_cap) : val[0];
      const float p = d->pin_p[row] * expf(vc - v0);
      if (!draft_accept(p, conf_min, cum_min, &cum))
        break;
      drafts[(uint64_t)j * stride + kept] = pick, conf[(uint64_t)j * stride + kept] = p;
    }
    counts[j] = (int)kept;
  }
  return true;
}

int df_draft(const DfHost *h, const Q4xDflash *df, DfBuf *d, const DfRings *r, int32_t y, int32_t pos0,
             int32_t ctx_from, uint32_t n, float conf_min, float cum_min, int32_t *drafts, float *conf, char *err)
{
  if (!n)
    return 0;
  int kept = 0;
  return df_draft_lanes(h, df, d, r, 1, &y, &pos0, &ctx_from, &n, conf_min, cum_min, drafts, conf, n, &kept, err)
             ? kept
             : -1;
}

bool df_draft_lanes(const DfHost *h, const Q4xDflash *df, DfBuf *d, const DfRings *r, uint32_t lanes, const int32_t *y,
                    const int32_t *pos0, const int32_t *ctx_from, const uint32_t *n, float conf_min, float cum_min,
                    int32_t *drafts, float *conf, uint32_t stride, int *counts, char *err)
{
  if (!h || !df || !d || !r || !y || !pos0 || !ctx_from || !n || !drafts || !conf || !counts)
    return gl_fail(err, "df_draft_lanes: invalid argument");
  const Q4xDflashGeometry *g = &df->geo;
  const uint32_t B = (uint32_t)g->block, D = (uint32_t)g->n_embd, V = vocab_of(g);
  if (!lanes)
    return gl_fail(err, "df_draft_lanes: one lane or more");
  if (lanes > 1 && g->confidence && g->conv_group)
    return gl_fail(err, "df_draft_lanes: DSpark with convolutions not supported");
  if ((uint64_t)lanes * B > d->block_cap)
    return gl_fail(err, "df_draft_lanes: lanes * block past allocated buffer capacity");
  const uint32_t max_n = g->confidence ? B : B - 1;
  const bool f16 = df_ring_f16(g, r[0].ring);
  uint32_t most = 0;
  for (uint32_t i = 0; i < lanes; i++)
  {
    if (!n[i] || n[i] > max_n || n[i] > stride || y[i] < 0 || y[i] >= (int32_t)V || pos0[i] < 0 || ctx_from[i] < 0 ||
        ctx_from[i] > pos0[i] || (uint64_t)pos0[i] + B > (uint64_t)INT32_MAX || !r[i].ring || !r[i].k || !r[i].v ||
        df_ring_f16(g, r[i].ring) != f16)
      return gl_fail(err, "df_draft_lanes: a lane's drafts, token, ring, or position out of bounds");
    most = n[i] > most ? n[i] : most;
  }
  const uint32_t N = lanes * B;
  GlStream s = (GlStream)h->stream;
  if (lanes == 1)
  {
    d->pin_tok[0] = y[0]; /* (the mapped row free: the draft before synchronized at its end) */
    d->pin_yl[0] = y[0];
  }
  else
  {
    for (uint32_t i = 0; i < lanes; i++)
    {
      d->pin_yl[i] = y[i];
      for (uint32_t j = 0; j < B; j++)
        d->pin_tok[i * B + j] = j ? g->mask_token : y[i], d->pin_lpos[i * B + j] = pos0[i] + (int32_t)j;
    }
  }
  const bool plain = !g->conv_group;
  const uint32_t x16_cap = h->x16_rows ? h->x16_rows : MM_MAX_TOKENS;
  const bool use_x16 = h->x16 && h->overflow && h->mat_n && N <= MM_MAX_TOKENS && N <= x16_cap && D % MM_TILE == 0;
  const bool fuse_out = !plain && !g->confidence && !h->seen && use_x16 && h->head_ready && D <= OPS_RMS_ADD_MAX_DIM &&
                        g->n_layers > 0 && most == B - 1 && lanes * (B - 1) <= MM_MAX_TOKENS;
  const bool need_f32_in = !use_x16 || h->f32_layer_in;
  bool ok = h->embed(h->ctx, d->tok, N, d->h);
  if (ok && g->n_layers > 0)
    ok = use_x16 ? ops_rms_x16(d->h, D, D, f32(h, df->layer[0].attn_norm), g->eps, N, (plain && !need_f32_in) ? NULL : d->x,
                               D, h->x16, h->overflow, s)
                 : ops_rms(d->h, D, D, f32(h, df->layer[0].attn_norm), g->eps, N, d->x, D, s);
  for (int l = 0; ok && l < g->n_layers; l++)
  {
    const bool last = l + 1 == g->n_layers;
    const GgufTensor *next_w = last ? ((g->confidence || fuse_out) ? df->output_norm : NULL) : df->layer[l + 1].attn_norm;
    float *next_dst = last ? (g->confidence ? d->hn : fuse_out ? d->x : NULL) : ((plain && !need_f32_in) ? NULL : d->x);
    ok = plain ? plain_layer(h, df, d, r, l, lanes, B, pos0, ctx_from, use_x16, next_w, next_dst)
               : block_layer(h, df, d, r, l, lanes, B, pos0, ctx_from, use_x16, next_w, next_dst, last && fuse_out);
  }
  if (!ok)
  {
    gpu_stream_drain(s);
    return gl_fail(err, "a GPU call failed (a draft)");
  }
  if (g->confidence)
  {
    const bool hn_ready = g->n_layers > 0;
    const bool spark_x16 = hn_ready && use_x16 && (lanes > 1 || n[0] == B);
    return spark_heads(h, df, d, lanes, n, most, hn_ready, spark_x16, conf_min, cum_min, drafts, conf, stride, counts,
                       err);
  }
  return dflash_heads(h, df, d, lanes, n, most, use_x16, fuse_out, conf_min, cum_min, drafts, conf, stride, counts,
                      err);
}
