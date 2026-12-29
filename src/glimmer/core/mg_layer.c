/* SPDX-License-Identifier: MIT */
/* Muse-Glimmer-1.5 layer execution: gated hybrid SWA-2048 / Global-NoPE GQA-16 attention + SwiGLU FFN,
   both wrapped in post-RMSNorm (eps=1e-8) + residual add + next pre-RMSNorm (eps=1e-5).
   100% 0-ULP invariant across batch sizes, stream splits, and prefill vs decode. */
#include <math.h>
#include <stddef.h>

#include "mg_impl.h"
#include "mm.h"
#include "ops.h"

static void attn_needs(const MgForward *f, int l, uint32_t n, bool *all_w4, bool *all_fq, bool *need_xn,
                       bool *need_act, bool *need_w4, bool *need_x16)
{
  const MgGeometry *g = &f->w->geo;
  const MgLayer *L = &f->w->layer[l];
  const uint32_t D = (uint32_t)g->n_embd, q = (uint32_t)(g->n_heads * g->head_dim);
  const uint32_t kv = (uint32_t)(g->n_kv_heads * g->head_dim);
  const bool w4_q = mg_w4a4(f, L->q) != NULL, w4_k = mg_w4a4(f, L->k) != NULL;
  const bool w4_v = mg_w4a4(f, L->v) != NULL, w4_g = mg_w4a4(f, L->gate) != NULL;
  const bool fq_q = mg_fq4(f, L->q) != NULL, fq_k = mg_fq4(f, L->k) != NULL;
  const bool fq_v = mg_fq4(f, L->v) != NULL, fq_g = mg_fq4(f, L->gate) != NULL;
  const bool p_q = w4_q || fq_q, p_k = w4_k || fq_k, p_v = w4_v || fq_v, p_g = w4_g || fq_g;
  *all_w4 = w4_q && w4_k && w4_v && w4_g;
  *all_fq = fq_q && fq_k && fq_v && fq_g;
  const bool mm_q = !p_q && mg_mm_takes(f, L->q, q, D), mm_k = !p_k && mg_mm_takes(f, L->k, kv, D);
  const bool mm_v = !p_v && mg_mm_takes(f, L->v, kv, D), mm_g = !p_g && mg_mm_takes(f, L->gate, q, D);
  const bool any_mm = mm_q || mm_k || mm_v || mm_g;
  *need_act = fq_q || fq_k || fq_v || fq_g;
  *need_w4 = w4_q || w4_k || w4_v || w4_g;
  *need_x16 = n <= f->x16_rows && any_mm;
  const bool all_cov = (p_q || (*need_x16 && mm_q)) && (p_k || (*need_x16 && mm_k)) &&
                       (p_v || (*need_x16 && mm_v)) && (p_g || (*need_x16 && mm_g));
  *need_xn = !all_cov || (*need_w4 && *need_act);
}

static bool attention(MgForward *f, const MgRun *run, uint32_t runs, uint32_t n, int l, const MgGraphShape *gs)
{
  const MgGeometry *g = &f->w->geo;
  const MgLayer *L = &f->w->layer[l];
  const uint32_t D = (uint32_t)g->n_embd, H = (uint32_t)g->n_heads, KV = (uint32_t)g->n_kv_heads;
  const uint32_t hd = (uint32_t)g->head_dim, qdim = H * hd, kvdim = KV * hd;
  const bool is_swa = g->is_swa[l];
  double t = f->pf.on > 1 ? gl_now_s() : 0.0;

  bool all_w4 = false, all_fq = false, need_xn = false, need_act = false, need_w4 = false, x16_ready = false;
  attn_needs(f, l, n, &all_w4, &all_fq, &need_xn, &need_act, &need_w4, &x16_ready);
  (void)need_xn;

  bool ok = true;
  if (ok && need_w4 && need_act)
    ok = fq4_quant_x(f->xn, D, n, D, &f->act_d, f->st);
  if (ok && all_w4)
  {
    const W4a4Out outs[4] = {
        {mg_w4a4(f, L->q), qdim, f->q, qdim},
        {mg_w4a4(f, L->k), kvdim, f->k, kvdim},
        {mg_w4a4(f, L->v), kvdim, f->v, kvdim},
        {mg_w4a4(f, L->gate), qdim, f->gate, qdim},
    };
    ok = w4a4_mat_multi(outs, 4, D, &f->w4_d, n, f->st);
  }
  else if (ok && all_fq)
  {
    const Fq4Out outs[4] = {
        {mg_fq4(f, L->q), qdim, f->q, qdim},
        {mg_fq4(f, L->k), kvdim, f->k, kvdim},
        {mg_fq4(f, L->v), kvdim, f->v, kvdim},
        {mg_fq4(f, L->gate), qdim, f->gate, qdim},
    };
    ok = fq4_mat_multi(outs, 4, D, &f->act_d, n, f->st);
  }
  else if (ok && mg_w4a4(f, L->q) && mg_w4a4(f, L->gate) && mg_fq4(f, L->k) && mg_fq4(f, L->v))
  {
    const W4a4Out wouts[2] = {
        {mg_w4a4(f, L->q), qdim, f->q, qdim},
        {mg_w4a4(f, L->gate), qdim, f->gate, qdim},
    };
    const Fq4Out fouts[2] = {
        {mg_fq4(f, L->k), kvdim, f->k, kvdim},
        {mg_fq4(f, L->v), kvdim, f->v, kvdim},
    };
    ok = w4a4_mat_multi(wouts, 2, D, &f->w4_d, n, f->st) && fq4_mat_multi(fouts, 2, D, &f->act_d, n, f->st);
  }
  else if (ok)
  {
    ok = mg_mat_pair_or_fb(f, L->q, qdim, f->q, L->gate, qdim, f->gate, D, f->xn, &f->act_d, &f->w4_d, n, &x16_ready) &&
         mg_mat_pair_or_fb(f, L->k, kvdim, f->k, L->v, kvdim, f->v, D, f->xn, &f->act_d, &f->w4_d, n, &x16_ready);
  }
  ok = ok && mg_part(f, 1, &t);

  const bool out_w4 = mg_w4a4(f, L->out) != NULL && f->w4_q.q != NULL;
  const bool out_fq = mg_fq4(f, L->out) != NULL && f->act_q.q != NULL;
  const bool att_x16 = !out_w4 && !out_fq && n <= f->x16_rows && mg_mm_takes(f, L->out, D, qdim);
  const AttnRows kv_fmt = is_swa ? ATTN_ROWS_F16 : mg_attn_rows(f->kv_type);
  AttnCore *core = is_swa ? f->attn_swa : f->attn_glob;

  if (ok && gs)
  {
    const MgStepCtrl *dc = f->dev_ctrl;
    const uint32_t layer_idx = is_swa ? (uint32_t)f->swa_of[l] : (uint32_t)f->glob_of[l];
    const MgKvCtrl kvc = {.q = f->q,
                          .k = f->k,
                          .v = f->v,
                          .global_kc = is_swa ? NULL : f->gkc[layer_idx],
                          .global_vc = is_swa ? NULL : f->gvc[layer_idx],
                          .pos0 = dc->pos0,
                          .off = dc->off,
                          .len = dc->len,
                          .pages = is_swa ? NULL : dc->pages,
                          .swa_k_slab = is_swa ? dc->swa_k_slab : NULL,
                          .swa_v_slab = is_swa ? dc->swa_v_slab : NULL,
                          .swa_layer_bytes = is_swa ? dc->swa_layer_bytes : NULL,
                          .layer_idx = layer_idx,
                          .n_runs = gs->runs,
                          .max_tok = gs->len_bucket};
    const AttnMg16Ctrl actrl = {.q = f->q,
                                .gate = f->gate,
                                .out = att_x16 ? NULL : f->att,
                                .x16 = att_x16 ? f->x16 : NULL,
                                .overflow = att_x16 ? f->overflow : NULL,
                                .global_kc = is_swa ? NULL : f->gkc[layer_idx],
                                .global_vc = is_swa ? NULL : f->gvc[layer_idx],
                                .pos0 = dc->pos0,
                                .off = dc->off,
                                .len = dc->len,
                                .run_of = dc->run_of,
                                .pages = is_swa ? NULL : dc->pages,
                                .swa_k_slab = is_swa ? dc->swa_k_slab : NULL,
                                .swa_v_slab = is_swa ? dc->swa_v_slab : NULL,
                                .swa_layer_bytes = is_swa ? dc->swa_layer_bytes : NULL,
                                .layer_idx = layer_idx,
                                .n_runs = gs->runs,
                                .n_tok = gs->n,
                                .max_len = gs->len_bucket,
                                .max_ch = is_swa ? gs->swa_ch : gs->glob_ch};
    ok = mg_qk_rope_kv_ctrl(&kvc, H, KV, hd, mg_fv(f, L->q_norm), mg_fv(f, L->k_norm), g->rms_eps, is_swa,
                            g->rope_base, (uint32_t)kv_fmt, is_swa ? f->swa_ring : 0u, is_swa ? 0u : KV_PAGE_TOKENS,
                            f->st) &&
         attn_core_run_mg16_ctrl(core, &actrl, f->st);
  }
  else if (ok)
  {
    MgKvRun qkr[MG_MAX_RUNS];
    AttnStep ast[MG_MAX_RUNS];
    for (uint32_t r = 0; r < runs; r++)
    {
      const uint64_t o = run[r].off;
      MgSeq *s = run[r].s;
      void *kc = is_swa ? s->skc[f->swa_of[l]] : f->gkc[f->glob_of[l]];
      void *vc = is_swa ? s->svc[f->swa_of[l]] : f->gvc[f->glob_of[l]];
      const int32_t *pages = is_swa ? NULL : s->kv.d_pages;
      qkr[r] = (MgKvRun){.q = f->q + o * qdim,
                         .k = f->k + o * kvdim,
                         .v = f->v + o * kvdim,
                         .k_cache = kc,
                         .v_cache = vc,
                         .pages = pages,
                         .n_tok = run[r].len,
                         .pos0 = s->pos};
      ast[r] = (AttnStep){.q = f->q + o * qdim,
                          .n_tok = run[r].len,
                          .pos0 = (uint32_t)s->pos,
                          .keys = {.k = kc,
                                   .v = vc,
                                   .n_keys = is_swa ? (uint32_t)(s->pos + (int32_t)run[r].len) : f->max_ctx,
                                   .block_table = pages},
                          .gate = f->gate + o * qdim,
                          .out = att_x16 ? NULL : f->att + o * qdim,
                          .read = false,
                          .x16 = att_x16 ? f->x16 : NULL,
                          .overflow = att_x16 ? f->overflow : NULL,
                          .x16_row0 = att_x16 ? (uint32_t)o : 0u};
    }
    ok = mg_qk_rope_kv_runs(qkr, runs, H, KV, hd, mg_fv(f, L->q_norm), mg_fv(f, L->k_norm), g->rms_eps, is_swa,
                            g->rope_base, (uint32_t)kv_fmt, is_swa ? f->swa_ring : 0u, is_swa ? 0u : KV_PAGE_TOKENS,
                            f->st) &&
         mg_part(f, 2, &t) && attn_core_run_many(core, ast, runs, f->st) && mg_part(f, 3, &t);
  }
  if (ok && out_w4)
    ok = w4a4_quant_x(f->att, qdim, n, qdim, &f->w4_q, f->st) &&
         w4a4_mat(mg_w4a4(f, L->out), D, qdim, &f->w4_q, n, f->y, D, f->st);
  else if (ok && out_fq)
    ok = fq4_quant_x(f->att, qdim, n, qdim, &f->act_q, f->st) &&
         fq4_mat(mg_fq4(f, L->out), D, qdim, &f->act_q, n, f->y, D, f->st);
  else if (ok)
  {
    bool ready = att_x16;
    ok = mg_mat_fq4_or_fb(f, L->out, D, qdim, f->att, NULL, NULL, n, f->y, &ready);
  }
  return ok && mg_part(f, 4, &t);
}

static bool ffn(MgForward *f, uint32_t n, int l)
{
  const MgGeometry *g = &f->w->geo;
  const MgLayer *L = &f->w->layer[l];
  const uint32_t D = (uint32_t)g->n_embd, ff = (uint32_t)g->n_ff;
  double t = f->pf.on > 1 ? gl_now_s() : 0.0;

  const void *wg = mg_w4a4(f, L->ffn_gate), *wu = mg_w4a4(f, L->ffn_up), *wd = mg_w4a4(f, L->ffn_down);
  if (wg && wu && wd && f->w4_ff.q)
    return w4a4_gate_up_swiglu(wg, wu, ff, D, &f->w4_d, n, &f->w4_ff, f->st) &&
           w4a4_mat(wd, D, ff, &f->w4_ff, n, f->y, D, f->st) && mg_part(f, 6, &t);

  const Fq4Mat *fg = mg_fq4(f, L->ffn_gate), *fu = mg_fq4(f, L->ffn_up), *fd = mg_fq4(f, L->ffn_down);
  if (fg && fu && fd && f->act_ff.q)
    return fq4_gate_up_swiglu(fg, fu, ff, D, &f->act_d, n, &f->act_ff, f->st) &&
           fq4_mat(fd, D, ff, &f->act_ff, n, f->y, D, f->st) && mg_part(f, 6, &t);

  bool x16_ready = n <= f->x16_rows &&
                   ((!(wg || fg) && mg_mm_takes(f, L->ffn_gate, ff, D)) ||
                    (!(wu || fu) && mg_mm_takes(f, L->ffn_up, ff, D)));
  bool ok = mg_mat_pair_or_fb(f, L->ffn_gate, ff, f->ga, L->ffn_up, ff, f->up, D, f->xn, &f->act_d, &f->w4_d, n,
                              &x16_ready);
  if (ok && wd && f->w4_ff.q)
    ok = w4a4_swiglu_quant(f->ga, f->up, n, ff, NULL, &f->w4_ff, f->st) &&
         w4a4_mat(wd, D, ff, &f->w4_ff, n, f->y, D, f->st);
  else if (ok && fd && f->act_ff.q)
    ok = fq4_swiglu_quant(f->ga, f->up, n, ff, NULL, &f->act_ff, f->st) &&
         fq4_mat(fd, D, ff, &f->act_ff, n, f->y, D, f->st);
  else if (ok)
  {
    const bool sw_x16 = n <= f->x16_rows && mg_mm_takes(f, L->ffn_down, D, ff);
    bool down_ready = sw_x16;
    ok = (sw_x16 ? ops_swiglu_x16(f->ga, f->up, ff, INFINITY, NULL, n, NULL, f->x16, f->overflow, f->st)
                 : ops_swiglu(f->ga, f->up, ff, INFINITY, NULL, n, f->act, f->st)) &&
         mg_mat_fq4_or_fb(f, L->ffn_down, D, ff, f->act, NULL, NULL, n, f->y, &down_ready);
  }
  return ok && mg_part(f, 6, &t);
}

bool mg_layer(MgForward *f, const MgRun *run, uint32_t runs, uint32_t n, int l, bool fuse_out, bool head_x16,
              const MgGraphShape *gs, bool *tap_done)
{
  const MgGeometry *g = &f->w->geo;
  const MgLayer *L = &f->w->layer[l];
  const uint32_t D = (uint32_t)g->n_embd, ff = (uint32_t)g->n_ff;
  if (tap_done)
    *tap_done = false;
  if (!attention(f, run, runs, n, l, gs))
    return false;

  /* Post-attention norm (1e-8) + residual add + Pre-FFN norm (1e-5) */
  double t = f->pf.on > 1 ? gl_now_s() : 0.0;
  const bool wg = mg_w4a4(f, L->ffn_gate) != NULL, wu = mg_w4a4(f, L->ffn_up) != NULL;
  const bool fg = mg_fq4(f, L->ffn_gate) != NULL, fu = mg_fq4(f, L->ffn_up) != NULL;
  const bool ffn_w4 = wg || wu;
  const bool ffn_act = fg || fu;
  const bool mm_g = !(wg || fg) && mg_mm_takes(f, L->ffn_gate, ff, D);
  const bool mm_u = !(wu || fu) && mg_mm_takes(f, L->ffn_up, ff, D);
  const bool ffn_x16 = n <= f->x16_rows && (mm_g || mm_u);
  const bool ffn_cov = ((wg || fg) || (ffn_x16 && mm_g)) && ((wu || fu) || (ffn_x16 && mm_u));
  const bool ffn_xn = !ffn_cov || (ffn_w4 && ffn_act);
  const bool pre_ok =
      ffn_w4 ? w4a4_post_add_pre(f->h, f->y, mg_fv(f, L->attn_post_norm), g->post_norm_eps, mg_fv(f, L->ffn_norm),
                                 g->rms_eps, n, D, ffn_xn ? f->xn : NULL, &f->w4_d, ffn_x16 ? f->x16 : NULL,
                                 ffn_x16 ? f->overflow : NULL, NULL, 0, f->st)
             : fq4_post_add_pre(f->h, f->y, mg_fv(f, L->attn_post_norm), g->post_norm_eps, mg_fv(f, L->ffn_norm),
                                g->rms_eps, n, D, ffn_xn ? f->xn : NULL, ffn_act ? &f->act_d : NULL,
                                ffn_x16 ? f->x16 : NULL, ffn_x16 ? f->overflow : NULL, NULL, 0, f->st);
  if (!pre_ok || !mg_part(f, 5, &t))
    return false;

  if (!ffn(f, n, l))
    return false;

  /* Post-FFN norm (1e-8) + residual add + optional DFlash-2 tap + optional next pre-norm (1e-5) */
  t = f->pf.on > 1 ? gl_now_s() : 0.0;
  const bool last = l + 1 == g->n_layers;
  const GgufTensor *next_w = !last ? f->w->layer[l + 1].attn_norm : (fuse_out ? f->w->output_norm : NULL);
  bool next_xn = false, next_act = false, next_w4 = false, next_x16 = false, dummy_w4 = false, dummy_fq = false;
  if (!last)
    attn_needs(f, l + 1, n, &dummy_w4, &dummy_fq, &next_xn, &next_act, &next_w4, &next_x16);
  else if (fuse_out)
  {
    const bool out_fq = mg_fq4(f, f->w->output) != NULL;
    next_act = out_fq;
    next_x16 = !out_fq && head_x16;
    next_xn = !out_fq && (!head_x16 || (g->n_vocab & 15) != 0);
  }
  float *tap_dst = (f->df && f->tap_of[l] >= 0) ? f->taps + (uint64_t)f->tap_of[l] * D : NULL;
  const uint32_t tap_stride = tap_dst ? (uint32_t)f->df->geo.n_taps * D : 0u;
  const bool ok =
      (next_w4 ? w4a4_post_add_pre(f->h, f->y, mg_fv(f, L->ffn_post_norm), g->post_norm_eps,
                                   next_w ? mg_fv(f, next_w) : NULL, g->rms_eps, n, D, next_xn ? f->xn : NULL,
                                   &f->w4_d, next_x16 ? f->x16 : NULL, next_x16 ? f->overflow : NULL, tap_dst,
                                   tap_stride, f->st)
               : fq4_post_add_pre(f->h, f->y, mg_fv(f, L->ffn_post_norm), g->post_norm_eps,
                                  next_w ? mg_fv(f, next_w) : NULL, g->rms_eps, n, D, next_xn ? f->xn : NULL,
                                  next_act ? &f->act_d : NULL, next_x16 ? f->x16 : NULL, next_x16 ? f->overflow : NULL,
                                  tap_dst, tap_stride, f->st)) &&
      mg_part(f, 5, &t);
  if (ok && tap_done && tap_dst)
    *tap_done = true;
  return ok;
}
