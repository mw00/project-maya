/* SPDX-License-Identifier: MIT */
#include "gl_rt_c.h"
/* Muse-Glimmer-1.5 forward step: embedding + optional vision spans + weightless embd_norm + 52 layers +
   output norm + head projection + logit_scale + tanh softcap + kept logits / greedy view */
#include <string.h>


#include "mg_impl.h"
#include "err.h"
#include "kept.h"
#include "mm.h"
#include "mv.h"
#include "ops.h"
#include "gpu_util.h"

void mg_forward_tap(MgForward *f, mg_tap_fn fn, void *arg)
{
  if (f)
    f->tap = fn, f->tap_arg = arg;
}

static bool embed_and_norm0(MgForward *f, uint32_t n, const int32_t *tok_dev, const MgSpan *spans, uint32_t n_spans)
{
  const MgGeometry *g = &f->w->geo;
  const uint32_t D = (uint32_t)g->n_embd;
  if (!ops_embed(f->w->embed->type, mg_dev(f, f->w->embed), D, tok_dev, n, 1u, f->xn, f->st))
    return false;
  for (uint32_t i = 0; i < n_spans; i++)
  {
    if (!spans[i].n)
      continue;
    if (!gl_rt_memcpy_async(f->xn + (uint64_t)spans[i].t * D, spans[i].rows, (uint64_t)spans[i].n * D * MG_F,
                       GL_MEMCPY_H2D, (GlStream)f->st))
      return false;
  }
  /* Weightless embd_norm (Muse-Glimmer: rms_norm(h, NULL, rms_eps) immediately after embed + vision injection) */
  if (!fq4_rms_quant(f->xn, D, NULL, g->rms_eps, n, D, f->h, D, NULL, f->st))
    return false;
  if (!g->n_layers)
    return true;

  const MgLayer *L0 = &f->w->layer[0];
  const uint32_t q = (uint32_t)(g->n_heads * g->head_dim), kv = (uint32_t)(g->n_kv_heads * g->head_dim);
  const bool w4_q = mg_w4a4(f, L0->q) != NULL, w4_k = mg_w4a4(f, L0->k) != NULL;
  const bool w4_v = mg_w4a4(f, L0->v) != NULL, w4_g = mg_w4a4(f, L0->gate) != NULL;
  const bool fq_q = mg_fq4(f, L0->q) != NULL, fq_k = mg_fq4(f, L0->k) != NULL;
  const bool fq_v = mg_fq4(f, L0->v) != NULL, fq_g = mg_fq4(f, L0->gate) != NULL;
  const bool any_w4 = w4_q || w4_k || w4_v || w4_g;
  const bool any_fq = fq_q || fq_k || fq_v || fq_g;
  const bool p_q = w4_q || fq_q, p_k = w4_k || fq_k, p_v = w4_v || fq_v, p_g = w4_g || fq_g;
  const bool mm_q = !p_q && mg_mm_takes(f, L0->q, q, D), mm_k = !p_k && mg_mm_takes(f, L0->k, kv, D);
  const bool mm_v = !p_v && mg_mm_takes(f, L0->v, kv, D), mm_g = !p_g && mg_mm_takes(f, L0->gate, q, D);
  const bool any_mm = mm_q || mm_k || mm_v || mm_g;
  const bool l0_x16 = n <= f->x16_rows && any_mm;
  const bool l0_cov = (p_q || (l0_x16 && mm_q)) && (p_k || (l0_x16 && mm_k)) &&
                      (p_v || (l0_x16 && mm_v)) && (p_g || (l0_x16 && mm_g));
  const bool l0_xn = !l0_cov || ((any_w4 || any_fq) && l0_x16) || (any_w4 && any_fq);
  if (any_w4)
  {
    if (!w4a4_rms_quant(f->h, D, mg_fv(f, L0->attn_norm), g->rms_eps, n, D, l0_xn ? f->xn : NULL, D, &f->w4_d, f->st))
      return false;
    return !l0_x16 || mm_x16_whole(f->xn, D, n, D, f->x16, f->overflow, f->st);
  }
  if (any_fq)
  {
    if (!fq4_rms_quant(f->h, D, mg_fv(f, L0->attn_norm), g->rms_eps, n, D, l0_xn ? f->xn : NULL, D, &f->act_d, f->st))
      return false;
    return !l0_x16 || mm_x16_whole(f->xn, D, n, D, f->x16, f->overflow, f->st);
  }
  return l0_x16
             ? ops_rms_x16(f->h, D, D, mg_fv(f, L0->attn_norm), g->rms_eps, n, l0_xn ? f->xn : NULL, D, f->x16,
                           f->overflow, f->st)
             : ops_rms(f->h, D, D, mg_fv(f, L0->attn_norm), g->rms_eps, n, f->xn, D, f->st);
}

static bool launches(MgForward *f, const MgRun *run, uint32_t runs, uint32_t n, uint32_t kept, const MgSpan *spans,
                     uint32_t n_spans, const MgGraphShape *gs)
{
  const MgGeometry *g = &f->w->geo;
  const uint32_t D = (uint32_t)g->n_embd, V = (uint32_t)g->n_vocab;
  double t = f->pf.on > 1 ? gl_now_s() : 0.0;
  bool ok = embed_and_norm0(f, n, gs ? f->dev_ctrl->tok : f->tok, spans, n_spans) && mg_part(f, 0, &t);

  const GgufTensor *ot = f->w->output;
  const uint32_t out_type = mg_type(f, ot);
  const Fq4Mat *out_fq = mg_fq4(f, ot);
  const uint32_t v16 = V & ~15u, rem = V - v16;
  const bool head_mm = !out_fq && v16 && (!rem || !(V % 8)) && mm_known(out_type) && mm_fits(out_type, v16, D);
  const bool head_x16 = head_mm && kept <= f->x16_rows;
  const bool fuse_out = kept == n && !f->tap && g->n_layers > 0;
  const uint64_t T = f->df ? (uint64_t)f->df->geo.n_taps * D : 0;

  for (int l = 0; ok && l < g->n_layers; l++)
  {
    bool tap_done = false;
    ok = mg_layer(f, run, runs, n, l, fuse_out && l + 1 == g->n_layers, head_x16, gs, &tap_done);
    if (ok && f->df && f->tap_of[l] >= 0 && !tap_done)
      ok = gl_rt_memcpy2d_async(f->taps + (uint64_t)f->tap_of[l] * D, T * MG_F, f->h, (uint64_t)D * MG_F,
                            (uint64_t)D * MG_F, n, GL_MEMCPY_D2D, (GlStream)f->st);
    if (ok && f->tap && (ok = gpu_stream_drain(f->st)))
      f->tap(f->tap_arg, l, f->h, n, D);
  }

  const float *hk = f->h;
  if (ok && kept && kept < n)
    ok = (hk = kept_gather_device(f->h, D, f->slot, n, kept, f->hk, f->st)) != NULL;

  t = f->pf.on > 1 ? gl_now_s() : 0.0;
  if (ok && kept)
  {
    const float *head_in = fuse_out ? f->xn : f->xf;
    if (!fuse_out)
    {
      if (out_fq)
        ok = fq4_rms_quant(hk, D, mg_fv(f, f->w->output_norm), g->rms_eps, kept, D, NULL, D,
                           &f->act_d, f->st);
      else
      {
        float *xf_dst = (head_x16 && !rem) ? NULL : f->xf;
        ok = head_x16 ? ops_rms_x16(hk, D, D, mg_fv(f, f->w->output_norm), g->rms_eps, kept, xf_dst, D, f->x16,
                                    f->overflow, f->st)
                      : ops_rms(hk, D, D, mg_fv(f, f->w->output_norm), g->rms_eps, kept, f->xf, D, f->st);
      }
    }
    if (ok && out_fq)
      ok = fq4_mat(out_fq, V, D, &f->act_d, kept, f->logits, V, f->st);
    else if (ok && head_mm)
    {
      const uint8_t *ow = mg_dev(f, ot);
      ok = (head_x16 ? mm_tokens_x16(out_type, ow, v16, f->logits, V, NULL, 0, NULL, 0, D, f->x16, kept, f->st)
                     : mm_tokens(out_type, ow, v16, f->logits, V, NULL, 0, NULL, 0, D, head_in, D, kept, f->x16,
                                 f->overflow, false, f->st)) &&
           (!rem || mv_strided(out_type, ow + (uint64_t)v16 * (ot->bytes / V), rem, D, head_in,
                               D, kept, f->logits + v16, V, f->st));
    }
    else if (ok)
      ok = mv_strided(out_type, mg_dev(f, ot), V, D, head_in, D, kept, f->logits, V, f->st);
    if (ok)
      ok = mg_scale_softcap(f->logits, (uint64_t)kept * V, g->logit_scale, g->softcap, f->st);
  }
  return ok && mg_part(f, 7, &t);
}

typedef struct MgSpanCheckCtx
{
  const MgSpan *spans;
  uint32_t n_spans;
} MgSpanCheckCtx;

static bool mg_step_extra(void *ctx, uint32_t n, uint32_t kept, char err[GL_ERR_CAP])
{
  (void)kept;
  const MgSpanCheckCtx *c = ctx;
  for (uint32_t i = 0; i < c->n_spans; i++)
  {
    if (c->spans[i].n && !c->spans[i].rows)
      return gl_fail(err, "mg: vision span missing rows");
    if ((uint64_t)c->spans[i].t + c->spans[i].n > n)
      return gl_fail(err, "mg: vision span exceeds step tokens");
  }
  return true;
}

#ifdef GL_HAS_GPU_GRAPHS
static inline uint32_t mg_glob_chunk(uint32_t pos)
{
  if (pos < 4096u)
    return pos / 128u;
  if (pos < 32768u)
    return 32u + (pos - 4096u) / 1024u;
  if (pos < 131072u)
    return 60u + (pos - 32768u) / 4096u;
  return 84u + (pos - 131072u) / 8192u;
}

static bool mg_ctrl_sync(const MgForward *f)
{
  if (f->dev_ctrl == f->pin_ctrl)
    return true;
  return gl_rt_memcpy_async(f->dev_ctrl, f->pin_ctrl, sizeof(MgStepCtrl), GL_MEMCPY_H2D, (GlStream)f->st);
}
#endif
static bool step_impl(MgForward *f, MgSeq *const *seqs, const uint32_t *lens, uint32_t runs, const int32_t *tokens,
                      const MgSpan *spans, uint32_t n_spans, uint32_t keep_from, char *err)
{
  gl_clear(err);
  if (!f)
    return gl_fail(err, "mg: no forward");
  f->kv_full = false, f->rows = 0;
  if (!seqs || !lens || !tokens || !runs || runs > MG_MAX_RUNS)
    return gl_fail(err, "mg: invalid step arguments or past MG_MAX_RUNS");
  if (n_spans && (!spans || !f->vision))
    return gl_fail(err, "mg: vision spans given without vision enabled");
  if (!overflow_settle(&f->ovf, err))
    return false;

  StepRunIn in[MG_MAX_RUNS];
  for (uint32_t r = 0; r < runs; r++)
  {
    MgSeq *s = seqs[r];
    in[r] = s ? (StepRunIn){s->f, s, s->pos, lens[r], s->prompt_end, s->broken, &s->kv} : (StepRunIn){0};
  }
  MgSpanCheckCtx chk = {spans, n_spans};
  StepPlan plan;
  if (!step_validate_and_reserve(in, runs, MG_MAX_RUNS, f, tokens, f->w->geo.n_vocab, f->max_tokens, f->max_ctx,
                                 f->logit_rows, keep_from, true, n_spans ? mg_step_extra : NULL, &chk, f->kv_pool,
                                 f->st, &f->kv_full, f->slot, &plan, err))
    return false;
  const uint32_t n = plan.n_tokens, kept = plan.kept;
  MgRun run[MG_MAX_RUNS];
  for (uint32_t r = 0; r < runs; r++)
    run[r] = (MgRun){seqs[r], plan.off[r], lens[r]};
  memcpy(f->pin_tok, tokens, (size_t)n * 4u);

  enum { MG_SPIN_WAIT_TOKENS = 96u, MG_PROF_READ_TOKENS = 32u };
  const double t0 = f->pf.on > 0 ? gl_now_s() : 0.0;
  bool ok = true;
  bool graphed = false;
#ifdef GL_HAS_GPU_GRAPHS
  const MgGeometry *g = &f->w->geo;
  uint32_t max_len = 0, swa_need = 0, glob_need = 0;
  for (uint32_t r = 0; r < runs; r++)
  {
    if (run[r].len > max_len)
      max_len = run[r].len;
    const uint32_t p0 = (uint32_t)run[r].s->pos, p1 = p0 + run[r].len - 1u;
    if (g->n_swa)
    {
      const uint32_t lo0 = p0 + 1u > (uint32_t)g->window ? (p0 + 1u - (uint32_t)g->window) : 0u;
      const uint32_t sp = (p1 / 128u) - (lo0 / 128u) + 1u;
      if (sp > swa_need)
        swa_need = sp;
    }
    if (g->n_global)
    {
      const uint32_t sp = mg_glob_chunk(p1) + 1u;
      if (sp > glob_need)
        glob_need = sp;
    }
  }
  const uint32_t swa_ch = !g->n_swa ? 0u : (swa_need <= 8u ? 8u : (swa_need <= 18u ? 18u : ((swa_need + 3u) & ~3u)));
  const uint32_t glob_ch = !g->n_global ? 0u : ((glob_need + 7u) & ~7u);
  const uint64_t cap_ch = (f->attn_scratch_bytes / sizeof(float)) / ((uint64_t)g->n_heads * 130ull);
  const bool use_graph = !f->graphs_off && !n_spans && !f->tap && f->pf.on < 2 &&
                         n <= MG_GRAPH_MAX_TOK && max_len >= 1u && max_len <= 16u && kept == n &&
                         (!g->n_global || f->kv_type != MG_KV_Q8_0) &&
                         (!g->n_swa || (uint64_t)n * swa_ch <= cap_ch) &&
                         (!g->n_global || (uint64_t)n * glob_ch <= cap_ch);
  if (use_graph)
  {
    MgStepCtrl *pc = f->pin_ctrl;
    memcpy(pc->tok, tokens, (size_t)n * 4u);
    for (uint32_t r = 0; r < runs; r++)
    {
      MgSeq *s = run[r].s;
      pc->pos0[r] = s->pos;
      pc->off[r] = run[r].off;
      pc->len[r] = run[r].len;
      pc->pages[r] = s->kv.d_pages;
      pc->swa_k_slab[r] = s->swa_k_slab;
      pc->swa_v_slab[r] = s->swa_v_slab;
      pc->swa_layer_bytes[r] = s->swa_layer_bytes;
      for (uint32_t t = 0; t < run[r].len; t++)
        pc->run_of[run[r].off + t] = r;
    }
    const uint32_t len_bucket = max_len == 1u ? 1u : (max_len <= 8u ? 8u : 16u);
    const MgGraphShape gs = {runs, n, len_bucket, swa_ch, glob_ch};
    void *exec = NULL;
    for (uint32_t i = 0; i < f->n_graphs; i++)
      if (f->graphs[i].runs == gs.runs && f->graphs[i].n == gs.n && f->graphs[i].len_bucket == gs.len_bucket &&
          f->graphs[i].swa_ch == gs.swa_ch && f->graphs[i].glob_ch == gs.glob_ch)
      {
        exec = f->graphs[i].exec;
        if (i + 1u < f->n_graphs)
        {
          MgGraphEntry hit = f->graphs[i];
          memmove(&f->graphs[i], &f->graphs[i + 1u], (f->n_graphs - 1u - i) * sizeof hit);
          f->graphs[f->n_graphs - 1u] = hit;
        }
        break;
      }
    bool capture_ok = exec != NULL;
    if (!exec)
    {
      const uint32_t need = (max_len == 1u || runs == 1u) ? MG_GRAPH_WARM_DEC : MG_GRAPH_WARM_VER;
      uint32_t wi = f->n_graph_warm;
      for (uint32_t i = 0; i < f->n_graph_warm; i++)
        if (f->graph_warm[i].shape.runs == gs.runs && f->graph_warm[i].shape.n == gs.n &&
            f->graph_warm[i].shape.len_bucket == gs.len_bucket && f->graph_warm[i].shape.swa_ch == gs.swa_ch &&
            f->graph_warm[i].shape.glob_ch == gs.glob_ch)
        {
          wi = i;
          break;
        }
      uint32_t hits = 1u;
      if (wi < f->n_graph_warm)
      {
        hits = ++f->graph_warm[wi].hits;
        if (wi + 1u < f->n_graph_warm)
        {
          MgGraphWarm w = f->graph_warm[wi];
          memmove(&f->graph_warm[wi], &f->graph_warm[wi + 1u], (f->n_graph_warm - 1u - wi) * sizeof w);
          f->graph_warm[f->n_graph_warm - 1u] = w;
        }
      }
      else
      {
        if (f->n_graph_warm == MG_GRAPH_WARM_CAP)
        {
          memmove(&f->graph_warm[0], &f->graph_warm[1], (MG_GRAPH_WARM_CAP - 1u) * sizeof f->graph_warm[0]);
          f->n_graph_warm--;
        }
        f->graph_warm[f->n_graph_warm++] = (MgGraphWarm){gs, 1u};
      }
      capture_ok = hits >= need;
    }
    if (capture_ok)
      ok = mg_ctrl_sync(f);
    if (capture_ok && ok)
    {
      if (exec)
      {
        graphed = true;
        ok = gl_rt_graph_launch((GlGraphExec)exec, (GlStream)f->st);
      }
      else
      {
        if (gl_rt_graph_begin((GlStream)f->st))
        {
          ok = launches(f, run, runs, n, kept, NULL, 0, &gs);
          GlGraph gr = NULL;
          const bool eend = gl_rt_graph_end((GlStream)f->st, &gr);
          GlGraphExec ge = NULL;
          if (ok && eend && gr && gl_rt_graph_instantiate(gr, &ge))
          {
            if (f->n_graphs == MG_GRAPH_CAP)
            {
              gl_rt_graph_exec_destroy((GlGraphExec)f->graphs[0].exec);
              memmove(&f->graphs[0], &f->graphs[1], (MG_GRAPH_CAP - 1u) * sizeof f->graphs[0]);
              f->n_graphs--;
            }
            f->graphs[f->n_graphs++] = (MgGraphEntry){gs.runs, gs.n, gs.len_bucket, gs.swa_ch, gs.glob_ch, (void *)ge};
            graphed = true;
            ok = gl_rt_graph_launch(ge, (GlStream)f->st);
          }
          if (gr)
            gl_rt_graph_destroy(gr);
        }
        if (!graphed)
        {
          f->graphs_off = true;
          (void)gl_rt_last_error_ok();
          ok = true;
        }
      }
    }
  }
#endif
  if (!graphed)
    ok = ok && launches(f, run, runs, n, kept, spans, n_spans, NULL);
  const bool drained = gpu_stream_wait(f->wait_ev, f->st, n <= MG_SPIN_WAIT_TOKENS);
  if (drained)
    f->st_busy = false;
  ok = ok && drained;
  const int32_t over = ok ? f->pin_flags[0] : 0;
  f->rows = ok && !over ? n : 0;
  if (!ok || over)
  {
    const bool st_ok = drained || gpu_stream_drain(f->st);
    if (st_ok)
      f->st_busy = false;
    for (uint32_t r = 0; r < runs; r++)
      run[r].s->broken = true;
    if (st_ok)
    {
      if (f->kv_pool)
        for (uint32_t r = 0; r < runs; r++)
          kv_pool_trim(f->kv_pool, &run[r].s->kv, (uint64_t)run[r].s->pos);
      char rerr[GL_ERR_CAP] = "";
      overflow_reset(&f->ovf, rerr);
    }
    else
      f->ovf.owed = true;
    return gl_fail(err, "%s", over ? "mg: activation past f16 range (step refused)"
                                      : "mg: GPU call failed in step (sequences refused until load)");
  }
  if (f->pf.on > 0)
  {
    const double dt = gl_now_s() - t0;
    if (n > MG_PROF_READ_TOKENS)
      f->pf.read_steps++, f->pf.read_wall_s += dt;
    else
      f->pf.dec_steps++, f->pf.dec_wall_s += dt;
  }
  f->steps++;
  const uint32_t max_back = f->swa_ring - (uint32_t)f->w->geo.window;
  for (uint32_t r = 0; r < runs; r++)
  {
    MgSeq *s = run[r].s;
    s->step_pos0 = s->pos, s->step_t0 = run[r].off, s->step_n = run[r].len, s->step_id = f->steps;
    s->pos += (int32_t)run[r].len;
    s->back = run[r].len >= max_back || s->back >= max_back - run[r].len ? max_back : s->back + run[r].len;
  }
  return true;
}

bool mg_step_runs(MgForward *f, MgSeq *const *seqs, const uint32_t *lens, uint32_t runs, const int32_t *tokens,
                  char err[GL_ERR_CAP])
{
  return step_impl(f, seqs, lens, runs, tokens, NULL, 0, 0, err);
}

bool mg_step_spans(MgForward *f, MgSeq *const *seqs, const uint32_t *lens, uint32_t runs, const int32_t *tokens,
                   const MgSpan *spans, uint32_t n_spans, char err[GL_ERR_CAP])
{
  return step_impl(f, seqs, lens, runs, tokens, spans, n_spans, 0, err);
}

bool mg_step(MgForward *f, MgSeq *s, const int32_t *tokens, uint32_t n, uint32_t rows, char err[GL_ERR_CAP])
{
  gl_clear(err);
  if (f)
    f->kv_full = false;
  if (!f || !s || !n || !rows || rows > n || rows > f->logit_rows)
    return gl_fail(err, "mg: invalid step token/row count");
  if (s->f != f)
    return gl_fail(err, "mg: sequence of another forward");
  if (s->prompt_end && (uint64_t)s->pos + (n - rows) + 1u < s->prompt_end)
    return gl_fail(err, "mg_step: requested rows suppressed by prompt_end");
  const uint32_t V = (uint32_t)f->w->geo.n_vocab;
  if (!kept_ensure_pin_logits(&f->bufs, f->ledger, &f->pin_logits, &f->fixed_bytes, f->logit_rows, V, err))
    return false;
  if (!step_impl(f, &s, &n, 1, tokens, NULL, 0, n - rows, err))
    return false;
  return kept_copy_host_logits(f->pin_logits, f->logits, rows, V, err);
}

const float *mg_logits(const MgForward *f) { return f ? f->pin_logits : NULL; }

static bool mg_kept_settle(void *ctx)
{
  MgForward *f = ctx;
  const bool ok = gpu_stream_wait(f->wait_ev, f->st, true);
  if (ok)
    f->st_busy = false;
  return ok;
}

void mg_kept(const MgForward *f, KeptView *k)
{
  if (!k)
    return;
  *k = (KeptView){0};
  if (f)
    *k = (KeptView){f->slot,   f->rows,    f->logits, (uint32_t)f->w->geo.n_vocab, f->ids,
                    f->argmax, f->st,      f->pin_ids, mg_kept_settle,             (void *)f, NULL};
}

const float *mg_row_logits(const MgForward *f, uint32_t row)
{
  KeptView k;
  mg_kept(f, &k);
  return kept_row(&k, row);
}

bool mg_greedy(MgForward *f, uint32_t row0, uint32_t rows, int32_t *ids, char err[GL_ERR_CAP])
{
  KeptView k;
  mg_kept(f, &k);
  return kept_greedy_err(&k, row0, rows, ids, err);
}
