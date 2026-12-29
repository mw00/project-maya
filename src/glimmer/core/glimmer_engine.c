/* SPDX-License-Identifier: MIT */
#include "glimmer_engine.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "dflash_llama.h"
#include "dflash_types.h"
#include "err.h"
#include "fit.h"
#include "fq4.h"
#include "gl_gguf.h"
#include "gl_rt_c.h"
#include "gpu_util.h"
#include "kept.h"
#include "kv_pool.h"
#include "ledger.h"
#include "mg_forward.h"
#include "mg_weights.h"
#include "ops.h"

struct GlEngine
{
  GlLedger *ledger;
  Gguf *g;
  MgWeights *w;
  Gguf *dg;
  Q4xDflash *df;
  MgForward *f;
  GlDeviceInfo dev;
  uint32_t round_tokens;
  uint32_t draft_block;
  uint32_t seed_window;
  MgKvType kv_type;
  int32_t bos_id;
  int32_t eos_ids[GL_MAX_EOS];
  uint32_t n_eos;
  void *samp_scratch;
  uint64_t samp_scratch_bytes;
  int32_t *samp_dev_ids;
  uint32_t samp_cap_rows;
  uint64_t model_file_bytes;
  uint64_t draft_file_bytes;
};

struct GlSeq
{
  GlEngine *e;
  MgSeq *ms;
};

static void read_special_ids(const Gguf *g, int32_t *bos_out, int32_t eos[GL_MAX_EOS], uint32_t *n_eos)
{
  *bos_out = -1;
  *n_eos = 0;
  int64_t v = -1;
  const GgufKv *kb = gguf_kv(g, "tokenizer.ggml.bos_token_id");
  if (kb && gguf_int(kb, 0, &v) && v >= 0 && v <= INT32_MAX)
    *bos_out = (int32_t)v;
  const char *keys[2] = {"tokenizer.ggml.eos_token_id", "tokenizer.ggml.eot_token_id"};
  for (int k = 0; k < 2; k++)
  {
    const GgufKv *kv = gguf_kv(g, keys[k]);
    if (!kv)
      continue;
    const size_t cnt = kv->type == GGUF_ARRAY ? kv->n : 1u;
    for (size_t i = 0; i < cnt && *n_eos < GL_MAX_EOS; i++)
    {
      if (gguf_int(kv, i, &v) && v >= 0 && v <= INT32_MAX)
      {
        const int32_t id = (int32_t)v;
        bool dup = false;
        for (uint32_t j = 0; j < *n_eos; j++)
          if (eos[j] == id)
            dup = true;
        if (!dup)
          eos[(*n_eos)++] = id;
      }
    }
  }
}

static uint64_t sum_gguf_bytes(const Gguf *g)
{
  if (!g)
    return 0;
  uint64_t s = 0;
  for (size_t i = 0; i < g->n_tensors; i++)
    s += g->tensors[i].bytes;
  return s;
}

static MgKvType map_kv_type(GlKvFormat fmt)
{
  if (fmt == GL_KV_Q8_0)
    return MG_KV_Q8_0;
  if (fmt == GL_KV_F16)
    return MG_KV_F16;
  return MG_KV_Q4_1;
}

GlEngine *gl_engine_create(const GlEngineConfig *cfg, char err[GL_ERR_CAP])
{
  gl_clear(err);
  if (!cfg || !cfg->model_path || !cfg->model_path[0])
    return gl_fail(err, "glimmer: missing model path"), NULL;
  if (!gl_rt_init(cfg->device_id, err, GL_ERR_CAP))
    return NULL;

  GlEngine *e = calloc(1, sizeof *e);
  if (!e)
    return gl_fail(err, "out of memory"), NULL;

  if (!gl_rt_device_info(cfg->device_id, &e->dev))
    return gl_engine_destroy(e), gl_rt_fail(err, "glimmer: device query"), NULL;

  const uint64_t ram_kept = cfg->reserve_gb > 0.0 ? (uint64_t)(cfg->reserve_gb * (double)(1ull << 30)) : FIT_RAM_FREE;
  if (!(e->ledger = ledger_create(ram_kept, err)))
    return gl_engine_destroy(e), NULL;
  if (cfg->budget_gb > 0.0)
  {
    const uint64_t cap = (uint64_t)(cfg->budget_gb * (double)(1ull << 30));
    ledger_cap(e->ledger, cap ? cap : 1ull);
  }

  if (!(e->g = gguf_create(cfg->model_path, err)))
    return gl_engine_destroy(e), NULL;
  if (!(e->w = mg_weights_create(e->g, err)))
    return gl_engine_destroy(e), NULL;

  read_special_ids(e->g, &e->bos_id, e->eos_ids, &e->n_eos);
  e->model_file_bytes = sum_gguf_bytes(e->g);

  const MgGeometry *g = &e->w->geo;
  if (cfg->draft_path && cfg->draft_path[0])
  {
    const Q4xDflashTarget t = {g->n_embd, g->n_vocab, g->n_layers, 0, false, false};
    if (!(e->dg = gguf_create(cfg->draft_path, err)))
      return gl_engine_destroy(e), NULL;
    e->df = q4x_dflash_llama_is(e->dg)
                ? q4x_dflash_llama_create_for(e->dg, &t, Q4X_DF_FEATURE_FILE, err)
                : q4x_dflash_create_for(e->dg, &t, err);
    if (!e->df)
      return gl_engine_destroy(e), NULL;
    e->draft_file_bytes = sum_gguf_bytes(e->dg);
  }

  const uint32_t max_ctx = cfg->max_context ? cfg->max_context : 32768u;
  const uint32_t eff_ctx = max_ctx < g->native_ctx ? max_ctx : g->native_ctx;
  uint32_t step = cfg->prefill_chunk ? cfg->prefill_chunk : 2048u;
  if (step > eff_ctx)
    step = eff_ctx;
  const uint32_t par = cfg->parallel ? cfg->parallel : 1u;
  const uint32_t raw_blk = e->df ? (uint32_t)(e->df->geo.block - 1) : 0u;
  e->draft_block = raw_blk < MG_MAX_BACK ? raw_blk : MG_MAX_BACK;
  e->seed_window = e->df ? (uint32_t)e->df->geo.window : 0u;

  uint32_t want_lr = e->df ? (par * (e->draft_block + 1u)) : par;
  if (want_lr < 16u)
    want_lr = 16u;
  if (want_lr > step)
    want_lr = step;
  e->round_tokens = want_lr;
  e->kv_type = map_kv_type(cfg->kv_format);

  uint64_t kv_bytes = 0;
  uint32_t kv_tokens = cfg->kv_tokens;
  if (cfg->kv_gb > 0.0)
    kv_bytes = (uint64_t)(cfg->kv_gb * (double)(1ull << 30));
  else if (!kv_tokens)
  {
    const uint64_t left = ledger_left(e->ledger);
    uint64_t weight_est = e->model_file_bytes + e->draft_file_bytes;
    if (cfg->int4)
      weight_est += weight_est / 2u; /* guard sub-4-bit GGUFs expanding to W4H32 on GPU */
    const uint64_t swa_ring = (uint64_t)(g->window > 0 ? g->window : 0) + (uint64_t)step;
    const uint64_t swa_lane = (uint64_t)g->n_swa * swa_ring * (uint64_t)g->n_kv_heads * (uint64_t)g->head_dim * 4ull;
    const uint64_t scratch_res = (256ull << 20) + (uint64_t)par * swa_lane;
    const uint64_t need_other = weight_est + scratch_res;
    kv_tokens = kv_tokens_auto(eff_ctx, par, mg_kv_page_bytes(g, e->kv_type),
                               left > need_other ? left - need_other : 0u);
  }

  const MgOptions mo = {
      .max_tokens = step,
      .max_ctx = eff_ctx,
      .logit_rows = want_lr,
      .kv_tokens = kv_tokens,
      .kv_bytes = kv_bytes,
      .kv_type = e->kv_type,
      .no_w4a8 = cfg->no_w4a8,
      .int4 = cfg->int4,
      .vision = false,
      .ledger = e->ledger,
      .dflash = e->df,
      .dflash_window = 0,
      .no_graphs = cfg->no_graphs,
  };
  if (!(e->f = mg_forward_create(e->w, &mo, err)))
    return gl_engine_destroy(e), NULL;

  e->samp_cap_rows = want_lr;
  e->samp_scratch_bytes = ops_sample_scratch(want_lr);
  if (!ledger_malloc(e->ledger, &e->samp_scratch, e->samp_scratch_bytes) ||
      !ledger_malloc(e->ledger, (void **)&e->samp_dev_ids, (size_t)want_lr * sizeof(int32_t)))
    return gl_engine_destroy(e), gl_fail(err, "GPU memory refused (sampler scratch)"), NULL;

  return e;
}

void gl_engine_destroy(GlEngine *e)
{
  if (!e)
    return;
  if (e->samp_dev_ids)
    ledger_free(e->ledger, e->samp_dev_ids);
  if (e->samp_scratch)
    ledger_free(e->ledger, e->samp_scratch);
  mg_forward_destroy(e->f);
  q4x_dflash_destroy(e->df);
  gguf_destroy(e->dg);
  mg_weights_destroy(e->w);
  gguf_destroy(e->g);
  ledger_destroy(e->ledger);
#if defined(GLIMMER_HAVE_SM120A)
  gl_fq4_tma_cleanup();
#endif
  free(e);
}

void gl_engine_stats(const GlEngine *e, GlEngineStats *out)
{
  if (!out)
    return;
  memset(out, 0, sizeof *out);
  if (!e || !e->w || !e->f)
    return;
  const MgGeometry *g = &e->w->geo;
  out->vocab = (uint32_t)g->n_vocab;
  out->max_context = g->native_ctx;
  out->round_tokens = e->round_tokens;
  out->draft_block = e->draft_block;
  out->seed_window = e->seed_window;
  out->kv_pages = mg_forward_kv_pages(e->f);
  out->kv_used = mg_forward_kv_used(e->f);
  out->kv_page_tokens = KV_PAGE_TOKENS;
  out->weights_bytes = e->model_file_bytes;
  out->drafter_bytes = e->draft_file_bytes;
  out->kv_bytes = mg_forward_kv_bytes(e->f);
  const uint64_t total_fixed = mg_forward_bytes(e->f);
  const uint64_t non_act = out->kv_bytes + out->weights_bytes + out->drafter_bytes;
  out->act_bytes = total_fixed > non_act ? (total_fixed - non_act) : 0u;
  uint64_t vf = 0, vt = 0;
  if (gl_rt_mem_info(&vf, &vt))
    out->vram_free = vf, out->vram_total = vt;
  else
    out->vram_total = e->dev.total_vram;
  out->bos_id = e->bos_id;
  out->n_eos = e->n_eos;
  for (uint32_t i = 0; i < e->n_eos; i++)
    out->eos_ids[i] = e->eos_ids[i];
  out->device_id = e->dev.device_id;
  snprintf(out->pci, sizeof out->pci, "%.31s", e->dev.pci);
  snprintf(out->device_name, sizeof out->device_name, "%.127s", e->dev.name);
  snprintf(out->kv_name, sizeof out->kv_name, "%s",
           e->kv_type == MG_KV_Q8_0 ? "q8_0" : e->kv_type == MG_KV_F16 ? "f16" : "q4_1");
  snprintf(out->backend, sizeof out->backend, "%s", e->dev.is_hip ? "hip" : "cuda");
  out->discrete = ledger_is_discrete(e->ledger);
  out->w4a8 = mg_forward_w4a8(e->f);
  out->int4 = mg_forward_int4(e->f);
  out->has_drafter = e->df != NULL;

  const DraftWidths dw = mg_draft_widths(e->f);
  out->draft_widths.n = dw.n <= GL_DRAFT_WIDTHS_MAX ? dw.n : GL_DRAFT_WIDTHS_MAX;
  for (uint32_t i = 0; i < out->draft_widths.n; i++)
    out->draft_widths.w[i].rows = dw.w[i].rows, out->draft_widths.w[i].us = dw.w[i].us;
  out->draft_widths.step = dw.step;
  out->draft_widths.step_us = dw.step_us;
  out->draft_widths.base_us = dw.base_us;
  out->draft_widths.lane_us = dw.lane_us;
}

uint64_t gl_engine_identity(const GlEngine *e) { return e && e->f ? mg_identity(e->f) : 0u; }
bool gl_engine_kv_full(const GlEngine *e) { return e && e->f && mg_forward_kv_full(e->f); }

GlSeq *gl_seq_create(GlEngine *e, char err[GL_ERR_CAP])
{
  gl_clear(err);
  if (!e || !e->f)
    return gl_fail(err, "glimmer: no engine"), NULL;
  GlSeq *s = calloc(1, sizeof *s);
  if (!s)
    return gl_fail(err, "out of memory"), NULL;
  s->e = e;
  if (!(s->ms = mg_seq_create(e->f, err)))
    return free(s), NULL;
  return s;
}

void gl_seq_destroy(GlSeq *s)
{
  if (!s)
    return;
  mg_seq_destroy(s->ms);
  free(s);
}

bool gl_seq_reset(GlSeq *s, char err[GL_ERR_CAP])
{
  return s && s->ms ? mg_seq_reset(s->ms, err) : gl_fail(err, "glimmer: no sequence");
}

int32_t gl_seq_position(const GlSeq *s) { return s && s->ms ? mg_seq_position(s->ms) : 0; }
uint32_t gl_seq_pages(const GlSeq *s) { return s && s->ms ? mg_seq_pages(s->ms) : 0u; }
uint32_t gl_seq_reach(const GlSeq *s) { return s && s->ms ? mg_seq_reach(s->ms) : 0u; }
bool gl_seq_prompt(GlSeq *s, uint32_t end) { return s && s->ms && mg_seq_prompt(s->ms, end); }
bool gl_seq_rollback(GlSeq *s, uint32_t n_toks) { return s && s->ms && mg_seq_rollback(s->ms, n_toks); }
bool gl_seq_draft_ready(const GlSeq *s) { return s && s->ms && mg_seq_draft_ready(s->ms); }

uint64_t gl_seq_state_bytes(const GlSeq *s) { return s && s->ms ? mg_seq_state_bytes(s->ms) : 0u; }

typedef struct MemIo
{
  uint8_t *buf;
  const uint8_t *cbuf;
  uint64_t pos, cap;
} MemIo;

static bool mem_sink(void *ctx, const void *data, size_t n)
{
  MemIo *m = ctx;
  if (n > m->cap - m->pos)
    return false;
  memcpy(m->buf + m->pos, data, n);
  m->pos += n;
  return true;
}

static bool mem_source(void *ctx, void *data, size_t n)
{
  MemIo *m = ctx;
  if (n > m->cap - m->pos)
    return false;
  memcpy(data, m->cbuf + m->pos, n);
  m->pos += n;
  return true;
}

bool gl_seq_save_mem(const GlSeq *s, void *dst, uint64_t bytes, char err[GL_ERR_CAP])
{
  gl_clear(err);
  if (!s || !s->ms || !dst)
    return gl_fail(err, "glimmer: invalid save buffer");
  MemIo io = {(uint8_t *)dst, NULL, 0u, bytes};
  return mg_seq_save_to(s->ms, mem_sink, &io, err);
}

bool gl_seq_load_mem(GlSeq *s, const void *src, uint64_t bytes, char err[GL_ERR_CAP])
{
  gl_clear(err);
  if (!s || !s->ms || !src)
    return gl_fail(err, "glimmer: invalid load buffer");
  MemIo io = {NULL, (const uint8_t *)src, 0u, bytes};
  return mg_seq_load_from(s->ms, bytes, mem_source, &io, err);
}

bool gl_engine_step_runs(GlEngine *e, GlSeq *const *seqs, const uint32_t *lens, uint32_t n_runs, const int32_t *toks,
                         char err[GL_ERR_CAP])
{
  gl_clear(err);
  if (!e || !e->f || !seqs || !lens || !toks || !n_runs || n_runs > MG_MAX_RUNS)
    return gl_fail(err, "glimmer: invalid step arguments");
  MgSeq *ms[MG_MAX_RUNS];
  for (uint32_t i = 0; i < n_runs; i++)
  {
    if (!seqs[i] || !seqs[i]->ms)
      return gl_fail(err, "glimmer: null sequence in step");
    ms[i] = seqs[i]->ms;
  }
  return mg_step_runs(e->f, ms, lens, n_runs, toks, err);
}

bool gl_engine_prefill(GlEngine *e, GlSeq *s, const int32_t *toks, uint32_t n, char err[GL_ERR_CAP])
{
  return gl_engine_step_runs(e, &s, &n, 1u, toks, err);
}

bool gl_engine_batch(GlEngine *e, GlSeq **seqs, const int32_t *toks, uint32_t n, char err[GL_ERR_CAP])
{
  if (n > MG_MAX_RUNS)
    return gl_fail(err, "glimmer: batch size exceeds MG_MAX_RUNS");
  uint32_t lens[MG_MAX_RUNS];
  for (uint32_t i = 0; i < n; i++)
    lens[i] = 1u;
  return gl_engine_step_runs(e, seqs, lens, n, toks, err);
}

float gl_draw_uniform(uint64_t seed, uint64_t pos_key) { return ops_draw_uniform(seed, pos_key); }

bool gl_engine_greedy(GlEngine *e, uint32_t row0, uint32_t n_rows, int32_t *out, char err[GL_ERR_CAP])
{
  gl_clear(err);
  if (!e || !e->f || !out || !n_rows)
    return gl_fail(err, "glimmer: invalid greedy arguments");
  return mg_greedy(e->f, row0, n_rows, out, err);
}

bool gl_engine_sample_batch(GlEngine *e, uint32_t row0, uint32_t n_rows, const GlSampling *samp, uint64_t pos_base,
                            int32_t *out, char err[GL_ERR_CAP])
{
  gl_clear(err);
  if (!e || !e->f || !samp || !out || !n_rows || n_rows > e->samp_cap_rows)
    return gl_fail(err, "glimmer: invalid sample_batch arguments");
  if (samp->temperature <= 0.0f)
    return mg_greedy(e->f, row0, n_rows, out, err);

  KeptView k;
  mg_kept(e->f, &k);
  if (row0 + n_rows > k.rows)
    return gl_fail(err, "glimmer: sample row past last step");
  for (uint32_t r = 0; r < n_rows; r++)
    if (k.slot[row0 + r] < 0 || k.slot[row0 + r] != k.slot[row0] + (int32_t)r)
      return gl_fail(err, "glimmer: sampled row logits not kept contiguously");

  float u_stack[64];
  float *u = n_rows <= 64u ? u_stack : malloc((size_t)n_rows * sizeof(float));
  if (!u)
    return gl_fail(err, "out of memory");
  for (uint32_t r = 0; r < n_rows; r++)
    u[r] = ops_draw_uniform(samp->seed, pos_base + r);

  const float *src = k.logits + (uint64_t)(uint32_t)k.slot[row0] * k.V;
  const float top_p = (samp->top_p > 0.0f && samp->top_p <= 1.0f) ? samp->top_p : 1.0f;
  const bool ok =
      ops_sample_batch(src, k.V, n_rows, k.V, samp->temperature, top_p, samp->top_k, samp->min_p, u, e->samp_dev_ids,
                       e->samp_scratch, k.stream) &&
      gl_rt_memcpy_async(out, e->samp_dev_ids, (size_t)n_rows * sizeof(int32_t), GL_MEMCPY_D2H, (GlStream)k.stream) &&
      (k.settle ? k.settle(k.settle_ctx) : gpu_stream_drain(k.stream));
  if (u != u_stack)
    free(u);
  if (!ok)
    return gl_fail(err, "glimmer: GPU sampling failed");
  for (uint32_t r = 0; r < n_rows; r++)
    if (out[r] < 0)
      return gl_fail(err, "glimmer: NaN in logits during sampling");
  return true;
}

bool gl_engine_logits(GlEngine *e, uint32_t row, float *out_vocab, char err[GL_ERR_CAP])
{
  gl_clear(err);
  if (!e || !e->f || !out_vocab)
    return gl_fail(err, "glimmer: invalid logits arguments");
  KeptView k;
  mg_kept(e->f, &k);
  const float *dev = kept_row(&k, row);
  if (!dev)
    return gl_fail(err, "glimmer: row logits not kept");
  if (!gl_rt_memcpy_async(out_vocab, dev, (uint64_t)k.V * sizeof(float), GL_MEMCPY_D2H, (GlStream)k.stream) ||
      !(k.settle ? k.settle(k.settle_ctx) : gpu_stream_drain(k.stream)))
    return gl_rt_fail(err, "glimmer: logits D2H copy");
  return true;
}

bool gl_engine_draft_seed(GlEngine *e, GlSeq *s, int32_t from, int32_t to, char err[GL_ERR_CAP])
{
  gl_clear(err);
  if (!e || !e->f || !s || !s->ms)
    return gl_fail(err, "glimmer: invalid draft_seed arguments");
  return mg_dflash_seed(e->f, s->ms, from, to, err);
}

bool gl_engine_draft_seed_all(GlEngine *e, GlSeq *const *seqs, const int32_t *from, const int32_t *to, uint32_t n,
                              char err[GL_ERR_CAP])
{
  gl_clear(err);
  if (!e || !e->f || !seqs || !from || !to || !n || n > MG_MAX_RUNS)
    return gl_fail(err, "glimmer: invalid draft_seed_all arguments");
  MgSeq *ms[MG_MAX_RUNS];
  for (uint32_t i = 0; i < n; i++)
    ms[i] = seqs[i]->ms;
  return mg_dflash_seed_all(e->f, ms, from, to, n, err);
}

bool gl_engine_draft_all(GlEngine *e, GlSeq *const *seqs, const int32_t *toks, uint32_t n, uint32_t max_draft,
                         float conf_min, float cum_min, int32_t (*dr)[GL_MAX_BLOCK], float (*cf)[GL_MAX_BLOCK],
                         int *cnt_out, char err[GL_ERR_CAP])
{
  gl_clear(err);
  if (!e || !e->f || !e->df || !seqs || !toks || !n || !dr || !cf || !cnt_out)
    return gl_fail(err, "glimmer: invalid draft_all arguments");
  const uint32_t want = (max_draft && max_draft < e->draft_block) ? max_draft : e->draft_block;
  if (!want)
  {
    for (uint32_t i = 0; i < n; i++)
      cnt_out[i] = 0;
    return true;
  }
  for (uint32_t off = 0; off < n; off += MG_DRAFT_LANES)
  {
    const uint32_t m = n - off < MG_DRAFT_LANES ? n - off : MG_DRAFT_LANES;
    MgSeq *ms[MG_DRAFT_LANES];
    for (uint32_t i = 0; i < m; i++)
      ms[i] = seqs[off + i]->ms;
    if (!mg_dflash_draft_all(e->f, ms, toks + off, m, want, conf_min, cum_min, &dr[off][0], &cf[off][0], GL_MAX_BLOCK,
                             cnt_out + off, err))
      return false;
  }
  return true;
}
