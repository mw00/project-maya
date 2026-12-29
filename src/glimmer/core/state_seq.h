/* SPDX-License-Identifier: MIT */
#ifndef GLIMMER_GPU_STATE_SEQ_H
#define GLIMMER_GPU_STATE_SEQ_H

/* shared sequence state & lightweight mark orchestrator (src/mem/hip_state_seq.c):
   unifies null/broken checks, header read/validation, byte-size validation, stream drain,
   KV pool trim/reserve, state_parts_{save,load,mark_save,mark_load_ex} with exact wrote_device
   tracking (replacing fragile error-string matching), and error rollback across all 8 families */

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "err.h"
#include "state_parts.h"
#include "kv_pool.h"
#include "ledger.h"
#include "state_io.h"

#ifdef __cplusplus
extern "C" {
#endif

#define STATE_SEQ_MAX_HEAD 1024u
#define STATE_SEQ_MAX_PARTS 2048

typedef struct StateSeqOps
{
  size_t state_head_bytes;
  size_t mark_head_bytes;
  void *stream;        /* primary GPU stream passed to state_parts_* and kv_pool_reserve_one_gpu */
  GlLedger *ledger; /* borrowed ledger for bounce buffer (nullable) */
  KvPool *kv_pool;     /* shared KV page pool (nullable for all-SWA models) */
  bool *kv_full;       /* forward->kv_full flag cleared on load entry and set on pool full (nullable) */

  bool (*is_broken)(const void *seq);
  void (*mark_broken)(void *seq); /* optional: called when pre-load/mark-load drain fails */
  bool (*drain)(const void *seq); /* optional: custom/multi-GPU drain before save/load/mark */
  void (*reset)(void *seq);       /* empties sequence on refused/failed state load or partial mark write */
  void (*on_partial_mark)(void *seq); /* optional: overrides reset() when mark load fails after GPU write */
  bool (*pre_save)(const void *seq, bool is_mark, char err[GL_ERR_CAP]); /* optional pre-check/prep */
  bool (*pre_load)(void *seq, bool is_mark, char err[GL_ERR_CAP]);       /* optional pre-check/prep */
  void (*before_kv)(void *seq);                                         /* optional hook before KV trim/reserve */
  void (*post_save)(const void *seq, bool is_mark);                     /* optional hook after successful save */

  void (*fill_head)(const void *seq, void *head, bool is_mark);
  const char *(*check_head)(const void *seq, const void *head, bool is_mark);
  int32_t (*head_pos)(const void *head, bool is_mark);
  int (*parts)(const void *seq, const void *head, bool is_mark, bool for_load, StatePart *out, int cap);
  KvSeqPages *(*seq_kv)(void *seq);
  void (*commit)(void *seq, const void *head, bool is_mark);
} StateSeqOps;

uint64_t state_seq_bytes(const StateSeqOps *ops, const void *seq, bool is_mark);
bool state_seq_save(const StateSeqOps *ops, const void *seq, StateSink sink, void *ctx, char err[GL_ERR_CAP]);
bool state_seq_load(const StateSeqOps *ops, void *seq, uint64_t bytes, StateSource src, void *ctx, char err[GL_ERR_CAP]);
bool state_seq_mark_save(const StateSeqOps *ops, const void *seq, void *out, uint64_t bytes, char err[GL_ERR_CAP]);
bool state_seq_mark_load(const StateSeqOps *ops, void *seq, const void *in, uint64_t bytes, char err[GL_ERR_CAP]);

#ifdef __cplusplus
}
#endif

#endif
