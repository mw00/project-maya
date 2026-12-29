/* SPDX-License-Identifier: MIT */
#include "gl_rt_c.h"
/* Muse-Glimmer-1.5 forward creation, GPU uniform-Q4_K -> FQ4 repack, identity, and reverse-order teardown */
#define _GNU_SOURCE
#include <stdio.h>
#include <stdlib.h>
#include <string.h>


#include "mg_impl.h"
#include "err.h"
#include "ops.h"
#include "q4x_ops.h"
#include "upload.h"
#include "fnv.h"
#include "gpu_util.h"

static uint64_t compute_identity(const MgForward *f)
{
  const MgWeights *w = f->w;
  const MgGeometry *g = &w->geo;
  const uint64_t fields[] = {
      (uint64_t)g->n_layers, (uint64_t)g->n_embd,   (uint64_t)g->n_vocab,    (uint64_t)g->n_ff,
      (uint64_t)g->native_ctx,(uint64_t)g->n_heads, (uint64_t)g->n_kv_heads, (uint64_t)g->head_dim,
      (uint64_t)g->rope_dim, (uint64_t)g->window,   (uint64_t)g->n_swa,      (uint64_t)g->n_global,
      (uint64_t)f->kv_type,  (uint64_t)(f->int4 ? (f->w4a8 ? 3u : 2u) : f->w4a8 ? 1u : 0u),
  };
  uint64_t h = fnv(fields, sizeof fields, FNV_SEED);
  uint32_t fb[5];
  memcpy(&fb[0], &g->rms_eps, 4);
  memcpy(&fb[1], &g->post_norm_eps, 4);
  memcpy(&fb[2], &g->rope_base, 4);
  memcpy(&fb[3], &g->logit_scale, 4);
  memcpy(&fb[4], &g->softcap, 4);
  h = fnv(fb, sizeof fb, h);
  h = fnv(g->is_swa, (size_t)g->n_layers * sizeof g->is_swa[0], h);
  if (f->w4a8)
    h = fnv_u64(FQ4_ACT_NUMERICS, h);
  for (int i = 0; i < w->model->n_files; i++)
    h = fnv_file(w->model->paths[i], h);
  return h;
}

enum { MG_LAYER_MATS = 8 }; /* q, k, v, gate, out, ffn_gate, ffn_up, ffn_down */

static MgFq4Want fq4_want(const MgForward *f, const GgufTensor *t, uint32_t rows, uint32_t cols, bool with_next)
{
  const bool asked = t != NULL;
  return (MgFq4Want){.t = t, .src = asked ? mg_dev(f, t) : NULL, .rows = rows, .cols = cols, .with_next = with_next};
}

static uint32_t fq4_wants(const MgForward *f, MgFq4Want *out)
{
  const MgGeometry *g = &f->w->geo;
  const uint32_t D = (uint32_t)g->n_embd, ff = (uint32_t)g->n_ff;
  const uint32_t qdim = (uint32_t)(g->n_heads * g->head_dim), kvdim = (uint32_t)(g->n_kv_heads * g->head_dim);
  uint32_t n = 0;
  for (int l = 0; l < g->n_layers; l++)
  {
    const MgLayer *L = &f->w->layer[l];
    out[n++] = fq4_want(f, L->q, qdim, D, false), out[n++] = fq4_want(f, L->k, kvdim, D, false);
    out[n++] = fq4_want(f, L->v, kvdim, D, false), out[n++] = fq4_want(f, L->gate, qdim, D, false);
    out[n++] = fq4_want(f, L->out, D, qdim, false), out[n++] = fq4_want(f, L->ffn_gate, ff, D, true);
    out[n++] = fq4_want(f, L->ffn_up, ff, D, false), out[n++] = fq4_want(f, L->ffn_down, D, ff, false);
  }
  /* The output head too if it is uniform Q4_K (stock Muse INT4 uses Q8_0) */
  out[n++] = fq4_want(f, f->w->output, (uint32_t)g->n_vocab, D, false);
  return n;
}

static bool repack_fq4(MgForward *f, char *err)
{
  MgFq4Want want[MG_MAX_LAYERS * MG_LAYER_MATS + 1];
  const uint32_t n = fq4_wants(f, want);
  if (!mg_fq4_scan(f, want, n, err))
    return false;
  for (uint32_t i = 0; i < n; i++)
  {
    if (!want[i].uniform)
      continue; /* non-uniform Q4_K: keep original Q4_K weight for W4A16 fallback */
    const size_t idx = (size_t)(want[i].t - f->w->model->tensors);
    if (!mg_fq4_repack(f, &want[i], &f->fq4[idx], err))
      return false;
    ledger_free(f->ledger, f->dev[idx]);
    f->dev[idx] = NULL;
    f->in_fq4[idx] = true;
    f->w4a8 = true;
  }
  f->all_ffn_fq4 = f->w->geo.n_layers > 0;
  for (int l = 0; l < f->w->geo.n_layers; l++)
  {
    const MgLayer *L = &f->w->layer[l];
    if (!mg_fq4(f, L->ffn_gate) || !mg_fq4(f, L->ffn_up) || !mg_fq4(f, L->ffn_down))
      f->all_ffn_fq4 = false;
  }
  return true;
}

static bool try_repack_w4a4_one(MgForward *f, const GgufTensor *t, uint32_t rows, uint32_t cols, bool *repacked,
                                char *err)
{
  *repacked = false;
  if (!t || !w4a4_takes(t->type, rows, cols))
    return true;
  const size_t idx = (size_t)(t - f->w->model->tensors);
  if (!f->dev[idx])
    return true;
  if (!mg_alloc(&f->bufs, &f->w4a4[idx], w4a4_mat_bytes(rows, cols)))
    return gpu_fail_alloc(f->ledger, err, "GPU memory refused (W4A4 repack)");
  if (!w4a4_repack(t->type, f->dev[idx], rows, cols, f->w4a4[idx], f->st) || !gpu_stream_drain(f->st))
    return gl_fail(err, "mg: W4A4 repack failed on %s", t->name);
  ledger_free(f->ledger, f->dev[idx]);
  f->dev[idx] = NULL;
  f->in_fq4[idx] = true;
  *repacked = true;
  return true;
}

static bool repack_weights(MgForward *f, bool want_int4, bool no_w4a8, char *err)
{
  const MgGeometry *g = &f->w->geo;
  const size_t nt = f->w->model->n_tensors ? f->w->model->n_tensors : 1;
  if (!(f->fq4 = calloc(nt, sizeof *f->fq4)) || !(f->w4a4 = calloc(nt, sizeof *f->w4a4)) ||
      !(f->in_fq4 = calloc(nt, sizeof *f->in_fq4)))
    return gl_fail(err, "out of memory (repack table)");
  if (want_int4)
  {
    const uint32_t D = (uint32_t)g->n_embd, ff = (uint32_t)g->n_ff;
    const uint32_t qdim = (uint32_t)(g->n_heads * g->head_dim);
    bool any_w4 = false, all_ffn = g->n_layers > 0, ok = true;
    for (int l = 0; ok && l < g->n_layers; l++)
    {
      const MgLayer *L = &f->w->layer[l];
      /* Keep state-boundary projections (KV writers k/v and post-attention out) out of W4A4 so they keep source
         precision (or lossless FQ4 W4A8 below when uniform Q4_K) */
      const struct
      {
        const GgufTensor *t;
        uint32_t r, c;
        bool is_ffn;
      } mats[] = {
          {L->q, qdim, D, false},        {L->gate, qdim, D, false},     {L->ffn_gate, ff, D, true},
          {L->ffn_up, ff, D, true},      {L->ffn_down, D, ff, true},
      };
      for (size_t i = 0; ok && i < sizeof mats / sizeof *mats; i++)
      {
        bool rep = false;
        ok = try_repack_w4a4_one(f, mats[i].t, mats[i].r, mats[i].c, &rep, err);
        if (rep)
          any_w4 = true;
        else if (mats[i].is_ffn)
          all_ffn = false;
      }
    }
    if (!ok)
      return false;
    /* Keep output (lm_head) and embed high-precision under --int4; fall through so skipped uniform-Q4_K tensors
       (k/v/out/output) repack to lossless FQ4 (W4A8) rather than raw W4A16 */
    f->int4 = any_w4;
    f->all_ffn_w4a4 = all_ffn;
  }
  f->w4a8 = false, f->all_ffn_fq4 = false;
  return no_w4a8 || repack_fq4(f, err);
}

static void print_profile(const MgForward *f)
{
  if (f->pf.on <= 0 || (!f->pf.dec_steps && !f->pf.read_steps))
    return;
  fprintf(stderr, "mg profile (MG_PROFILE=%d, int4=%d, w4a8=%d, kv=%d):\n", f->pf.on, f->int4 ? 1 : 0,
          f->w4a8 ? 1 : 0, (int)f->kv_type);
  if (f->pf.dec_steps)
    fprintf(stderr, "  decode steps: %llu, avg %.3f ms\n", (unsigned long long)f->pf.dec_steps,
            1e3 * f->pf.dec_wall_s / (double)f->pf.dec_steps);
  if (f->pf.read_steps)
    fprintf(stderr, "  read steps:   %llu, avg %.3f ms\n", (unsigned long long)f->pf.read_steps,
            1e3 * f->pf.read_wall_s / (double)f->pf.read_steps);
  if (f->pf.seed_calls)
    fprintf(stderr, "  dflash seed:  %llu, avg %.3f ms\n", (unsigned long long)f->pf.seed_calls,
            1e3 * f->pf.seed_wall_s / (double)f->pf.seed_calls);
  if (f->pf.draft_calls)
    fprintf(stderr, "  dflash draft: %llu, avg %.3f ms\n", (unsigned long long)f->pf.draft_calls,
            1e3 * f->pf.draft_wall_s / (double)f->pf.draft_calls);
  if (f->pf.on < 2)
    return;
  static const char *const names[MG_PARTS] = {"embed+norm", "attn qkvg", "qk rope+kv", "attention",
                                              "attn out",   "post+pre",  "ffn",        "head"};
  const uint64_t tot = f->pf.dec_steps + f->pf.read_steps;
  double sum = 0.0;
  for (int i = 0; i < MG_PARTS; i++)
    sum += f->pf.part_s[i];
  if (sum > 0.0 && tot > 0)
    for (int i = 0; i < MG_PARTS; i++)
      fprintf(stderr, "    %-14s %7.3f ms (%4.1f%%)\n", names[i], 1e3 * f->pf.part_s[i] / (double)tot,
              100.0 * f->pf.part_s[i] / sum);
}

void mg_forward_destroy(MgForward *f)
{
  if (!f)
    return;
  if (f->st)
    (void)gpu_stream_drain(f->st);
#ifdef GL_HAS_GPU_GRAPHS
  for (uint32_t i = 0; i < f->n_graphs; i++)
    if (f->graphs[i].exec)
      gl_rt_graph_exec_destroy((GlGraphExec)f->graphs[i].exec);
  f->n_graphs = 0;
#endif
  if (f->st)
    gl_rt_stream_destroy((GlStream)f->st);
  print_profile(f);
  gpu_event_destroy(f->wait_ev);
  attn_core_destroy(f->attn_swa);
  attn_core_destroy(f->attn_glob);
  df_buffers_free(&f->d);
  if (f->df)
    gpu_free_table(f->ledger, f->df->model, f->df_dev, f->df_in_joint);
  if (f->w)
    gpu_free_table(f->ledger, f->w->model, f->dev, f->in_fq4);
  kv_pool_destroy(f->kv_pool);
  gpu_bufs_free(&f->bufs);
  free(f->fq4), free(f->w4a4), free(f->in_fq4), free(f->df_fq4), free(f->df_in_joint), free(f->slot);
  free(f);
}

MgForward *mg_forward_create(const MgWeights *w, const MgOptions *o, char err[GL_ERR_CAP])
{
  gl_clear(err);
  if (!w || !o || !o->max_tokens || !o->max_ctx || o->max_tokens > o->max_ctx)
    return gl_fail(err, "mg: no weights or options, or max_tokens past max_ctx"), NULL;
  if (o->int4 && o->no_w4a8)
    return gl_fail(err, "mg: both int4 and no_w4a8 given"), NULL;
  if (o->kv_type != MG_KV_Q4_1 && o->kv_type != MG_KV_Q8_0 && o->kv_type != MG_KV_F16)
    return gl_fail(err, "mg: unknown kv_type"), NULL;
  const MgGeometry *g = &w->geo;
  if (o->max_ctx > OPS_ATTN_MAX_KEYS || o->max_ctx > g->native_ctx)
    return gl_fail(err, "mg: max_ctx past model native_ctx or OPS_ATTN_MAX_KEYS"), NULL;

  MgForward *f = calloc(1, sizeof *f);
  if (!f)
    return gl_fail(err, "out of memory"), NULL;
  f->ledger = o->ledger, f->bufs.ledger = o->ledger, f->w = w;
  f->max_tokens = o->max_tokens, f->max_ctx = o->max_ctx;
  f->logit_rows = o->logit_rows && o->logit_rows < o->max_tokens ? o->logit_rows : o->max_tokens;
  f->kv_type = o->kv_type, f->vision = o->vision;
  f->pf.on = gl_env_int("MG_PROFILE", 0, 0, 2);
  /* On unified APUs (68 ms dense steps), HIP graph capture (~30 ms) outweighs <0.5 ms launch savings; keep discrete */
  f->graphs_off = o->no_graphs || !gl_rt_graphs_supported() || (f->ledger && !ledger_is_discrete(f->ledger)) || gl_env_int("MAYA_GLIMMER_NO_GRAPHS", 0, 0, 1) != 0;
  const uint32_t pad_ring = o->max_tokens > MG_MAX_BACK ? o->max_tokens : MG_MAX_BACK;
  f->swa_ring = (uint32_t)g->window + pad_ring;

  int si = 0, gi = 0;
  for (int l = 0; l < g->n_layers; l++)
  {
    f->tap_of[l] = -1;
    if (g->is_swa[l])
      f->swa_of[l] = si++, f->glob_of[l] = -1;
    else
      f->swa_of[l] = -1, f->glob_of[l] = gi++;
  }

  Q4xDflashGeometry df_gw = {0};
  uint64_t df_scratch = 0;
  bool ok = mg_df_validate(f, o->dflash, o->dflash_window, &df_gw, &df_scratch, err);
  ok = ok && (gl_rt_stream_create((GlStream *)&f->st) || gl_fail(err, "mg: stream not created"));
  ok = ok && ((f->wait_ev = gpu_event_create()) != NULL || gl_fail(err, "mg: wait event not created"));
  ok = ok && gpu_upload_table(f->ledger, w->model, GPU_READ_PIECE, NULL, NULL, &f->dev, err);
  ok = ok && repack_weights(f, o->int4, o->no_w4a8, err);
  ok = ok && mg_kv_make(f, o->kv_tokens, o->kv_bytes, err);
  ok = ok && mg_bufs_make(f, o->dflash ? &df_gw : NULL, df_scratch, err);
  ok = ok && mg_df_make(f, o->dflash, &df_gw, !o->no_w4a8, err);
  ok = ok && (gl_rt_device_sync() || gl_fail(err, "mg: GPU sync failed at create"));
  if (ok)
  {
    f->identity = compute_identity(f);
    f->fixed_bytes = gpu_table_bytes(w->model, f->dev, f->in_fq4) + f->bufs.bytes + f->d.bufs.bytes + f->df_bytes;
  }
  if (!ok)
    return mg_forward_destroy(f), (err && !*err ? gl_fail(err, "mg: forward not created") : false), NULL;
  return f;
}

uint64_t mg_forward_bytes(const MgForward *f) { return f ? f->fixed_bytes : 0; }
uint64_t mg_forward_kv_bytes(const MgForward *f) { return f ? f->kv_bytes : 0; }
uint32_t mg_forward_kv_pages(const MgForward *f) { return f && f->kv_pool ? (uint32_t)kv_pool_total(f->kv_pool) : 0; }
uint32_t mg_forward_kv_used(const MgForward *f) { return f && f->kv_pool ? kv_pool_used(f->kv_pool) : 0; }
bool mg_forward_kv_full(const MgForward *f) { return f && f->kv_full; }
bool mg_forward_w4a8(const MgForward *f) { return f && f->w4a8; }
bool mg_forward_int4(const MgForward *f) { return f && f->int4; }
uint64_t mg_identity(const MgForward *f) { return f ? f->identity : 0; }
