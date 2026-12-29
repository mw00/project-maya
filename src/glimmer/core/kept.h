/* SPDX-License-Identifier: MIT */
#ifndef GLIMMER_GPU_KEPT_H
#define GLIMMER_GPU_KEPT_H

/* a step's kept rows (src/mem/hip_kept.c): which rows of a family's last step kept logits, and the one way to read a
   row and pick its greatest token - every family's (the engine reads a family's view, never its copies) */

#include <stdbool.h>
#include <stdint.h>

typedef struct KeptView
{
  const int32_t *slot;  /* [rows]: a row's slot in logits, or -1 (not kept) */
  uint32_t rows;        /* the step's rows */
  const float *logits;  /* device, [slots][V] */
  uint32_t V;
  int32_t *dev_ids;     /* device scratch for a run's picks (a step's rows at most) */
  void *argmax;         /* ops_argmax's scratch */
  void *stream;         /* the stream the pick is queued on (NULL: the default) */
  int32_t *host_ids;    /* pinned host memory the picks are copied into, or NULL: straight into the caller's ids */
  bool (*settle)(void *ctx); /* the family's wait for the stream's work (DeepSeek's spins on a decode's), */
  void *settle_ctx;          /* or NULL: gpu_stream_drain */
  /* scores the rows of slots slot .. slot + n - 1 on the stream as far as a reader needs (kept_need), its ctx settle's;
     NULL: the step scored them */
  bool (*need)(void *ctx, uint32_t slot, uint32_t n, float margin);
} KeptView;

/* row's logits (device, V floats), NULL for a row past rows or not kept */
const float *kept_row(const KeptView *k, uint32_t row);
/* before rows row0 .. row0 + n - 1 (kept, their slots one run) are read: every score at most margin under its row's
   greatest is exact, every other exact or -inf, a NaN never hidden; INFINITY the whole row exact. false: a GPU call
   failed */
bool kept_need(const KeptView *k, uint32_t row0, uint32_t n, float margin);
/* the margin past which ops_sample's draw at temperature and min_p gives a score no chance, whatever its top_k and
   top_p; INFINITY when it has none (no min_p: the sum runs over every score) */
float kept_margin(float temperature, float min_p);
/* the greatest token of each of rows row0 .. row0 + n - 1 (the lowest among equals; ops_argmax on the view's stream,
   the ids copied out, the family's wait) into ids: NULL, or why (rows past the step's, a row not kept or kept rows
   not one run of slots, a GPU call failed, a NaN in a row) */
const char *kept_greedy(const KeptView *k, uint32_t row0, uint32_t n, int32_t *ids);
/* gather the kept rows (slot[r] >= 0, 0 <= r < n) from h [n][dim] into scratch [kept][dim] on stream: returns a
   direct zero-copy pointer into h when all kept rows form one contiguous span, scratch after coalesced D2D copies
   otherwise, or NULL on copy/argument failure */
const float *kept_gather_device(const float *h, uint32_t dim, const int32_t *slot, uint32_t n, uint32_t kept,
                                float *scratch, void *stream);

#endif
