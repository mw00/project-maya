/* SPDX-License-Identifier: MIT */
#ifndef GLIMMER_MG_FORWARD_H
#define GLIMMER_MG_FORWARD_H

/* Meta Muse-Glimmer-1.5 dense forward on one GPU: Q4_K weights auto-repacked at load into 16-row tiled FQ4 (gs=256)
   for native W4A8 (gfx1151 v_wmma_i32_16x16x16_iu8 + sudot4) with W4A16 fallback; hybrid KV cache (39x SWA-2048 F16
   rings + 13x Global NoPE paged Q4_1 / Q8_0 / F16); optional DFlash-2 (B=16) drafter and vision embedding spans. */

#include "err.h"
#include <stdbool.h>
#include <stdint.h>

#include "kept.h"
#include "mg_weights.h"
#include "state_io.h"
#include "draft.h"

#define MG_MAX_BACK 16   /* rollback reach at least (DFlash-2 B=16: 15 drafts + 1 anchor); mg_seq_reach: the SWA ring's slack */
#define MG_MAX_RUNS 64   /* concurrent sequences per step at most */
#define MG_DRAFT_LANES 8 /* concurrent sequences drafted in one DFlash-2 pass at most */

typedef struct MgForward MgForward;
typedef struct MgSeq MgSeq;
struct Q4xDflash;
struct GlLedger;

typedef enum MgKvType
{
  MG_KV_Q4_1 = 0, /* Meta QAT fractional_q4 gs=32 (4.26 GiB @ 1M for 13 global layers) */
  MG_KV_Q8_0 = 1, /* ggml Q8_0 gs=32 (7.25 GiB @ 1M) */
  MG_KV_F16 = 2,  /* IEEE F16 (13.0 GiB @ 1M) */
} MgKvType;

typedef struct MgSpan
{
  uint32_t t, n;     /* step token index range [t, t + n) replaced before embd_norm */
  const float *rows; /* [n][n_embd] F32 host pointer */
} MgSpan;

typedef struct MgOptions
{
  uint32_t max_tokens;           /* max tokens per step (required > 0) */
  uint32_t max_ctx;              /* max context per sequence (required > 0) */
  uint32_t logit_rows;           /* kept logits rows on device (0: max_tokens) */
  uint32_t kv_tokens;            /* global paged KV pool capacity in tokens (0: max_ctx) */
  uint64_t kv_bytes;             /* optional global KV pool byte cap (0: use kv_tokens; mutually exclusive) */
  MgKvType kv_type;              /* global NoPE KV storage format (default MG_KV_Q4_1) */
  bool no_w4a8;                  /* disable FQ4 W4A8 iu8/sudot4 path; use W4A16 (for golden/KLD A/B) */
  bool int4;                     /* opt-in W4A4 native iu4/RHT32 execution (mutually exclusive with no_w4a8) */
  bool vision;                   /* allow MgSpan image embeddings in steps */
  struct GlLedger *ledger;    /* borrowed GPU/pinned accounting ledger (NULL: uncounted) */
  const struct Q4xDflash *dflash; /* borrowed DFlash-2 drafter (NULL: disabled) */
  uint32_t dflash_window;        /* drafter SWA context ring override (0: file's sliding_window) */
  bool no_graphs;
} MgOptions;

MgForward *mg_forward_create(const MgWeights *w, const MgOptions *o, char err[GL_ERR_CAP]);
void mg_forward_destroy(MgForward *f);

uint64_t mg_forward_bytes(const MgForward *f);
uint64_t mg_kv_page_bytes(const MgGeometry *g, MgKvType kv_type);
uint64_t mg_forward_kv_bytes(const MgForward *f);
uint32_t mg_forward_kv_pages(const MgForward *f);
uint32_t mg_forward_kv_used(const MgForward *f);
bool mg_forward_kv_full(const MgForward *f);
bool mg_forward_w4a8(const MgForward *f);
bool mg_forward_int4(const MgForward *f);
uint64_t mg_identity(const MgForward *f);
/* the verify steps' times as measured, n 0 where they were not (a discrete GPU, --int4, a matrix not FQ4) */
DraftWidths mg_draft_widths(const MgForward *f);

MgSeq *mg_seq_create(MgForward *f, char err[GL_ERR_CAP]);
void mg_seq_destroy(MgSeq *s);
bool mg_seq_reset(MgSeq *s, char err[GL_ERR_CAP]);
int32_t mg_seq_position(const MgSeq *s);
uint32_t mg_seq_pages(const MgSeq *s);
uint32_t mg_seq_reach(const MgSeq *s);
bool mg_seq_prompt(MgSeq *s, uint32_t end);
bool mg_seq_rollback(MgSeq *s, uint32_t n);
bool mg_seq_draft_ready(const MgSeq *s);
void mg_seq_fail(MgSeq *s);

/* Forward execution: 0-ULP invariant across batch sizes, stream splits, and read vs decode. */
bool mg_step_runs(MgForward *f, MgSeq *const *seqs, const uint32_t *lens, uint32_t runs, const int32_t *tokens,
                  char err[GL_ERR_CAP]);
bool mg_step_spans(MgForward *f, MgSeq *const *seqs, const uint32_t *lens, uint32_t runs, const int32_t *tokens,
                   const MgSpan *spans, uint32_t n_spans, char err[GL_ERR_CAP]);
bool mg_step(MgForward *f, MgSeq *s, const int32_t *tokens, uint32_t n, uint32_t rows, char err[GL_ERR_CAP]);

const float *mg_logits(const MgForward *f);
void mg_kept(const MgForward *f, KeptView *k);
const float *mg_row_logits(const MgForward *f, uint32_t row);
bool mg_greedy(MgForward *f, uint32_t row0, uint32_t rows, int32_t *ids, char err[GL_ERR_CAP]);

typedef void (*mg_tap_fn)(void *arg, int layer, const float *dev_h, uint32_t n, uint32_t dim);
void mg_forward_tap(MgForward *f, mg_tap_fn fn, void *arg);

/* DFlash-2 drafter seeding and batched drafting (requires MgOptions.dflash != NULL) */
bool mg_dflash_seed(MgForward *f, MgSeq *s, int32_t from, int32_t to, char err[GL_ERR_CAP]);
bool mg_dflash_seed_all(MgForward *f, MgSeq *const *s, const int32_t *from, const int32_t *to, uint32_t lanes,
                        char err[GL_ERR_CAP]);
int mg_dflash_draft(MgForward *f, MgSeq *s, int32_t y, uint32_t max, float conf_min, float cum_min, int32_t *drafts,
                    float *conf, char err[GL_ERR_CAP]);
bool mg_dflash_draft_all(MgForward *f, MgSeq *const *s, const int32_t *y, uint32_t lanes, uint32_t max,
                         float conf_min, float cum_min, int32_t *drafts, float *conf, uint32_t stride, int *counts,
                         char err[GL_ERR_CAP]);

/* Full sequence state serialization (Global KV + SWA rings) and prefix-cache marks */
uint64_t mg_seq_state_bytes(const MgSeq *s);
bool mg_seq_save_to(const MgSeq *s, StateSink sink, void *ctx, char err[GL_ERR_CAP]);
bool mg_seq_load_from(MgSeq *s, uint64_t bytes, StateSource src, void *ctx, char err[GL_ERR_CAP]);
uint64_t mg_seq_mark_bytes(const MgSeq *s);
bool mg_seq_mark_save(const MgSeq *s, void *out, uint64_t bytes, char err[GL_ERR_CAP]);
bool mg_seq_mark_load(MgSeq *s, const void *in, uint64_t bytes, char err[GL_ERR_CAP]);

#endif
