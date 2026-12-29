/* SPDX-License-Identifier: MIT */
#ifndef GLIMMER_GPU_STEP_COMMON_H
#define GLIMMER_GPU_STEP_COMMON_H

/* Shared step validation, kept-row slot construction, KV pool reservation, monotonic clock, and kept-logits/greedy
   helpers (src/mem/hip_step_common.c) across engine families */

#include <stdbool.h>
#include <stdint.h>

#include "err.h"
#include "bufs.h"
#include "kept.h"
#include "kv_pool.h"
#include "ledger.h"

#ifdef __cplusplus
extern "C" {
#endif

#define STEP_COMMON_MAX_RUNS 64u

typedef struct StepRunIn
{
  const void *owner; /* seq->f (compared against expected_owner) */
  const void *seq;   /* unique sequence pointer for duplicate-sequence rejection */
  int32_t pos;
  uint32_t len;
  uint32_t prompt_end;
  bool broken;
  KvSeqPages *kv;
} StepRunIn;

typedef struct StepPlan
{
  uint32_t n_tokens;
  uint32_t kept;
  uint32_t off[STEP_COMMON_MAX_RUNS];
} StepPlan;

/* Optional family-specific pre-KV validation callback (e.g. MV_MAX_GROUP check or vision span bounds) */
typedef bool (*StepExtraCheck)(void *ctx, uint32_t n_tokens, uint32_t kept, char err[GL_ERR_CAP]);

/* Validate runs (non-empty, owner match, unbroken, distinct seqs, max_tokens, max_ctx, logit_rows, vocab bounds),
   run optional extra_check, reserve needed KV pages (when kv_pool != NULL), and populate slot_out[0..n-1] (when
   slot_out != NULL) ONLY after all checks and KV reservation succeed. */
bool step_validate_and_reserve(const StepRunIn *in, uint32_t runs, uint32_t max_runs, const void *expected_owner,
                               const int32_t *tokens, int32_t vocab, uint32_t max_tokens, uint32_t max_ctx,
                               uint32_t logit_rows, uint32_t keep_from, bool honor_prompt, StepExtraCheck extra_check,
                               void *extra_ctx, KvPool *kv_pool, void *stream, bool *kv_full, int32_t *slot_out,
                               StepPlan *plan_out, char err[GL_ERR_CAP]);

/* Run kept_greedy() and convert any error string into gl_fail(err, ...) */
bool kept_greedy_err(const KeptView *k, uint32_t row0, uint32_t rows, int32_t *ids, char err[GL_ERR_CAP]);

/* Lazily allocate pinned host logits buffer [logit_rows][vocab] in bufs (accounting delta into *fixed_bytes if non-NULL) */
bool kept_ensure_pin_logits(GpuBufs *bufs, GlLedger *l, float **pin_logits, uint64_t *fixed_bytes,
                            uint32_t logit_rows, uint32_t vocab, char err[GL_ERR_CAP]);

/* Copy [rows][vocab] F32 logits from device to pinned host buffer */
bool kept_copy_host_logits(float *pin_logits, const float *dev_logits, uint32_t rows, uint32_t vocab,
                           char err[GL_ERR_CAP]);

/* Monotonic wall clock in seconds (CLOCK_MONOTONIC) */
double gl_now_s(void);

#ifdef __cplusplus
}
#endif

#endif
