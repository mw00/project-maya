/* SPDX-License-Identifier: MIT */
#ifndef GLIMMER_DFLASH_CORE_H
#define GLIMMER_DFLASH_CORE_H

/* DFlash2's drafter for any target (src/dflash/hip_dflash_core.c: z-lab's DFlash2DraftModel on the q4x_df_* kernels):
   its buffers, its context's seed and its block's draft - the math one, the target's own calls (its matrices, its
   embedding and head, its stream, its checks) through a DfHost: q4x's (src/q4x/hip_q4x_draft_dflash.c), Ink2's
   (src/ink2/hip_ink2_dflash.c), and LFM3's (src/lfm3/hip_lfm3_draft.c) */

#include <stdbool.h>
#include <stdint.h>

#include "attn_core.h"
#include "bufs.h"
#include "overflow.h"
#include "ledger.h"
#include "dflash_types.h"

/* the drafter's buffers: a seed's max_tokens context rows, a block's, the selector's, pinned copies out - each made
   through one ledger and freed by name, never as an array of the struct's first pointers */
typedef struct DfBuf
{
  float *th;            /* [max_tokens][n_embd]: the context's taps through fc, then its hidden norm */
  float *k, *v;         /* [max(max_tokens, block)][kv]: a layer's keys and values (the context's, the block's) */
  float *h, *x, *xc, *dyn, *q, *att, *a, *gate, *up, *hn; /* the block's: residual, normed, convolved, .. its out */
  float *logits, *hp, *val; /* the head's at the block's drafts' places, the selector's projection, the top-k */
  float *top_p;             /* each place's greatest token's probability (q4x_top: a draft's confidence's) */
  /* DSpark's (geo.confidence): each place's markov row W1[prev] (F32), its W2 term, the confidence head's two dots;
     the argmax's scratch; the confidences' parts and bias out */
  float *mrow, *mlog, *c1, *c2;
  void *amax;
  /* lanes (df_draft_lanes: block buffers sized for g.block rows in all - lanes x the drafter's block): a row's
     position (each lane's from its anchor) and each lane's anchor, on the device and pinned */
  int32_t *lpos, *pin_lpos, *yl, *pin_yl;
  int32_t *spos, *pin_spos; /* batched seed positions (seed_cap entries; allocated only when !f16) */
  uint32_t seed_cap;
  uint32_t block_cap;   /* allocated block rows (B = lanes * block) */
  uint64_t mlog_floats; /* d->mlog capacity in floats (B * V) */
  float *pin_c1, *pin_c2;
  const float *conf_bias_dev; /* device address cached in conf_bias (uploaded once at load) */
  float conf_bias;
  void *top_part;           /* q4x_top_fast's scratch */
  int32_t *idx, *path;
  int32_t *tok; /* device: the block's tokens (y, then masks) */
  int32_t *pin_tok, *pin_path, *pin_idx; /* pinned: the block's anchor in; its path, the top-k's ids, values, p out */
  float *pin_val, *pin_p;
  GpuBufs bufs;        /* the device buffers' record (glimmer/gpu/bufs.h: its ledger the pinned ones' too) */
  uint8_t *scratch;    /* owned scratch arena when not borrowing caller's, else NULL */
  float *attn_scratch; /* split-K scratch for DSpark's GQA-16 attention, or NULL (DFlash2 uses LDS) */
  AttnCore *attn;      /* the layers' attention (the core's draft block: the rings' ring rows, the window) */
  void *wait_ev;       /* spin-wait event for low-latency draft completion (glimmer/run/gpu.h) */
  void *seed_ev;       /* completion event for pin_spos -> spos copy (df_seed_lanes) */
} DfBuf;

/* a target's calls the drafter's math goes through - each on its own stream, its own matrices' path */
typedef struct DfHost
{
  void *ctx;
  void *stream;
  const void *(*dev)(void *ctx, const GgufTensor *t); /* a drafter tensor's bytes on the device */
  bool (*mat)(void *ctx, const GgufTensor *t, uint32_t rows, uint32_t cols, const float *x, uint32_t xs, uint32_t n,
              float *y, uint32_t ys);
  /* two matrices on one x (a fused call where the target has one), or NULL: two mats */
  bool (*mat2)(void *ctx, const GgufTensor *t0, uint32_t rows0, float *y0, uint32_t ys0, const GgufTensor *t1,
               uint32_t rows1, float *y1, uint32_t ys1, uint32_t cols, const float *x, uint32_t xs, uint32_t n);
  bool (*embed)(void *ctx, const int32_t *tok, uint32_t n, float *h);                 /* the target's embedding */
  bool (*head)(void *ctx, const float *x, uint32_t xs, uint32_t n, float *logits);    /* the target's head */
  void (*seen)(void *ctx, const float *hn, uint64_t n);   /* the block's normed output (a probe), or NULL */
  bool (*before_sync)(void *ctx);                         /* queued before the draft's sync, or NULL */
  bool (*after_sync)(void *ctx, char *err);               /* checked after it (an overflow's), or NULL */
  uint32_t (*type)(void *ctx, const GgufTensor *t);       /* a drafter tensor's type as held (a copy's: MiniCPM5's
                                                             Q8_0), or NULL: the file's */
  void *x16;                                              /* caller's shared f16 activation buffer (mm), or NULL */
  int32_t *overflow;                                      /* the drafter's f16 overflow flag: x16's and the F16 rings' */
  bool (*mat_n)(void *ctx, const GgufTensor *const *t, const uint32_t *rows, float *const *y, const uint32_t *ys,
                uint32_t k, uint32_t cols, const float *x, uint32_t xs, uint32_t n, bool ready);
  bool (*head_ready)(void *ctx, const float *x, uint32_t xs, uint32_t n, float *logits, bool ready);
  uint32_t x16_rows;   /* caller's x16 row capacity (0: defaults to MM_MAX_TOKENS) */
  uint32_t head_vocab; /* DFlash2 shortlist vocab rows scored by head/topk/softmax (0: full vocab_of(g)) */
  bool f32_layer_in;   /* conv drafters: keep F32 d->xc / d->att (skip x16 on conv/attn/seed_th) for FQ4/W4A4 layers */
  /* optional fused FFN (gate + up + SwiGLU + down -> out [n, D]), or NULL for default ffn_block */
  bool (*ffn)(void *ctx, const Q4xDflashLayer *L, uint32_t D, uint32_t ff, uint32_t n, const float *x, float *out);
} DfHost;

/* a sequence's drafter rings: each layer's keys and values (ring rows, position p at p % ring) */
typedef struct DfRings
{
  float *const *k, *const *v;
  uint32_t ring;
} DfRings;

uint64_t df_buffers_scratch_bytes(const Q4xDflashGeometry *g, uint32_t max_tokens, uint32_t max_ctx, uint32_t ring);
bool df_buffers_on(DfBuf *d, GlLedger *l, const Q4xDflashGeometry *g, uint32_t max_tokens, uint32_t max_ctx,
                   uint32_t ring, void *scratch, uint64_t scratch_bytes);
bool df_buffers(DfBuf *d, GlLedger *l, const Q4xDflashGeometry *g, uint32_t max_tokens, uint32_t max_ctx,
                uint32_t ring);
void df_buffers_free(DfBuf *d);
bool df_seed(const DfHost *h, const Q4xDflash *df, DfBuf *d, const DfRings *r, const float *taps, int32_t from,
             uint32_t n);
bool df_seed_lanes(const DfHost *h, const Q4xDflash *df, DfBuf *d, const DfRings *r, uint32_t lanes,
                   const float *taps, const int32_t *from, const uint32_t *n);
int df_draft(const DfHost *h, const Q4xDflash *df, DfBuf *d, const DfRings *r, int32_t y, int32_t pos0,
             int32_t ctx_from, uint32_t n, float conf_min, float cum_min, int32_t *drafts, float *conf, char *err);
/* DSpark or DFlash2 draft for `lanes` sequences in one pass (each lane its rings r[i], anchor y[i] at pos0[i], context
   from ctx_from[i], up to n[i] drafts - each n[i] at least 1); lane i's drafts at drafts + i * stride, its confidences
   at conf + i * stride, its count counts[i]: the bits of df_draft on it alone. the buffers' block rows at least lanes
   x the drafter's block (df_buffers' g.block). false with why */
bool df_draft_lanes(const DfHost *h, const Q4xDflash *df, DfBuf *d, const DfRings *r, uint32_t lanes, const int32_t *y,
                    const int32_t *pos0, const int32_t *ctx_from, const uint32_t *n, float conf_min, float cum_min,
                    int32_t *drafts, float *conf, uint32_t stride, int *counts, char *err);

/* shared drafter setup, ring allocation, and cursor/bounds helpers */
bool df_validate_taps(const Q4xDflashGeometry *dg, int n_layers, bool final_tap, int *tap_of, int tap_of_cap,
                      char *err);
uint64_t df_rings_bytes(const Q4xDflashGeometry *dg, uint32_t ring_rows);
bool df_rings_alloc(GpuBufs *bufs, GlLedger *l, const Q4xDflashGeometry *dg, uint32_t ring_rows, float **dk,
                    float **dv);
void df_rings_free(GlLedger *l, float **dk, float **dv);
bool df_seed_bounds_ok(uint64_t step_id, uint64_t f_steps, uint32_t step_n, int32_t step_pos0, int32_t pos,
                       int32_t from, int32_t to, char *err);

static inline uint32_t df_ring_size(uint32_t window, uint32_t margin, uint32_t max_ctx)
{
  const uint64_t want = (uint64_t)window + margin;
  return want < max_ctx ? (uint32_t)want : max_ctx;
}

/* advance a sequence's drafter cursor after seeding [from, to): a gap resets df_lo to from */
static inline void df_cursor_advance(int32_t *df_lo, int32_t *df_pos, int32_t from, int32_t to)
{
  *df_lo = from > *df_pos ? from : from < *df_lo ? from : *df_lo;
  *df_pos = to;
}

/* drop drafter context past a rolled-back position */
static inline void df_cursor_rollback(int32_t *df_lo, int32_t *df_pos, int32_t pos)
{
  if (*df_pos > pos)
    *df_pos = pos, *df_lo = *df_lo < pos ? *df_lo : pos;
}

/* drafts a round can propose at pos0 within block, max_ctx, caller max, and an optional extra reach cap */
static inline uint32_t df_draft_count(uint32_t block, uint32_t max_ctx, int32_t pos0, uint32_t max_req,
                                      uint32_t extra_cap)
{
  const int32_t room = (int32_t)max_ctx - 1 - pos0; /* a draft's position below max_ctx */
  uint32_t n = block - 1 < max_req ? block - 1 : max_req;
  n = room <= 0 ? 0 : (uint32_t)room < n ? (uint32_t)room : n;
  return extra_cap < n ? extra_cap : n;
}

/* earliest ring position visible to a block starting at pos0 */
static inline int32_t df_ctx_from(int32_t pos0, uint32_t window, int32_t df_lo)
{
  const int32_t lo = pos0 - (int32_t)window;
  return lo > df_lo ? lo : df_lo;
}

/* Concatenate each layer's (k, v) and (gate, up) drafter matrices into contiguous device slices for mv_joint.
   types (optional): per-tensor uploaded qtype overriding model tensor type; in_joint[idx] set true on concatenated
   tensors; slots[0..slots_cap-1]: caller-owned pointer slots (must outlive gpu_bufs_free(bufs), >= 2 * n_layers). */
bool df_join_kv(GpuBufs *bufs, GlLedger *l, const Q4xDflash *df, void **dev, const uint32_t *types, bool *in_joint,
                void **slots, uint32_t slots_cap, char err[GL_ERR_CAP]);

/* Check once at init whether every drafter layer matrix is taken by the caller's matrix-core predicate */
bool df_all_mm_ok(const Q4xDflash *df, const uint32_t *types,
                  bool (*takes)(void *ctx, uint32_t type, uint32_t rows, uint32_t cols), void *ctx);

/* Standard DfHost implementation shared by families storing drafter tensors in df_dev[] (+ optional df_type[]) */
typedef struct DfStdHost
{
  const Q4xDflash *df;
  void *const *df_dev;
  const uint32_t *df_type; /* optional per-tensor qtype overrides (NULL: tensor's GGUF type) */
  void *stream;
  void *x16;
  uint32_t x16_rows;
  int32_t *df_overflow;
  const int32_t *df_pin_overflow;
  bool mm;
  bool bf16_mv; /* BF16 matrices on the matvecs, never the matrix cores (Ink2 whose dense weights are not BF16) */
  bool all_mm;
  bool ovf_hit;
  void *fam_ctx;
  bool (*embed)(void *fam_ctx, const int32_t *tok, uint32_t n, float *h);
  bool (*head)(void *fam_ctx, const float *x, uint32_t xs, uint32_t n, float *logits);
  bool (*head_ready)(void *fam_ctx, const float *x, uint32_t xs, uint32_t n, float *logits, bool ready);
  void (*seen)(void *fam_ctx, const float *hn, uint64_t n);
  uint32_t head_vocab;
  DfHost host;
} DfStdHost;

void df_std_host_init(DfStdHost *s);

/* Per-sequence view passed to shared df_seed_all_exec / df_draft_all_exec orchestration */
typedef struct DfSeqView
{
  const void *id;   /* unique sequence pointer for duplicate-lane rejection */
  bool broken;
  uint64_t step_id;
  uint32_t step_n;
  uint32_t step_t0;
  int32_t step_pos0;
  int32_t pos;
  bool use_lane_cap; /* when true, lane_cap overrides DfBatchCtx.max_draft_cap for this lane */
  uint32_t lane_cap;
  DfCursor *cursor;
  DfRings rings;
} DfSeqView;

typedef struct DfBatchCtx
{
  const Q4xDflash *df;
  DfBuf *d;
  uint32_t df_ring;
  uint32_t window_override; /* optional override for df->geo.window (0: use df->geo.window) */
  uint32_t max_ctx;
  uint32_t max_draft_cap; /* extra cap per draft round (e.g. max_tokens - 1 or UINT32_MAX) */
  uint32_t seed_mm_min;   /* 0: always use mm if supported (Q4x/Ink2); MV_MAX_TOKENS: mm iff n > MV_MAX_TOKENS (LFM3/MC5) */
  bool seed_mm_retry;     /* true (LFM3/MC5): sync+check+F32-retry when seed uses mm; false (Q4x/Ink2): async seed */
  bool draft_mm_retry;    /* true (LFM3/MC5): retry draft on F32 matvec on F16 overflow; false (Q4x/Ink2): 0 drafts */
  bool require_seeded;    /* true (Q4x): fail closed if cursor->pos != pos; false (Ink2/LFM3/MC5): return 0 drafts */
  uint64_t f_steps;
  const float *taps_base;
  float *stage_buf;       /* optional device scratch for non-contiguous multi-lane tap gather */
  uint64_t stage_floats;
  void *stream;
  bool *st_busy;          /* optional stream-busy flag updated on launch/wait */
  const int32_t *df_pin_overflow;
  DfOvfTracker *ovf;
  void *host_ctx;
  bool (*make_host)(void *host_ctx, bool use_mm, DfHost *out);
  bool (*ovf_hit)(void *host_ctx);
  bool (*settle_ovf)(void *host_ctx, char err[GL_ERR_CAP]);
  bool (*reset_ovf)(void *host_ctx, char err[GL_ERR_CAP]);
  void (*cleanup_err)(void *host_ctx);
  uint64_t (*next_gen)(void *host_ctx); /* optional: lineage generator when invalidating poisoned cursor */
} DfBatchCtx;

bool df_seed_all_exec(const DfBatchCtx *b, const DfSeqView *lanes, const int32_t *from, const int32_t *to,
                      uint32_t n_lanes, char err[GL_ERR_CAP]);
bool df_draft_all_exec(const DfBatchCtx *b, const DfSeqView *lanes, const int32_t *y, uint32_t n_lanes,
                       uint32_t max_drafts, float conf_min, float cum_min, int32_t *drafts, float *conf,
                       uint32_t stride, int *counts, char err[GL_ERR_CAP]);

/* Standard DfBatchCtx bridge shared by families using DfStdHost + OverflowFlag + stream busy flag (LFM3, MC5, MG,
   Ink2): eliminates per-family make_host / ovf_hit / settle_ovf / reset_ovf / cleanup_err / next_gen boilerplate */
typedef struct DfStdBridge
{
  DfStdHost proto;
  DfStdHost std;
  OverflowFlag *df_ovf;
  bool *st_busy;
  bool *tok_busy;        /* optional (LFM3) */
  uint64_t *df_gen;
  bool mm_gate_all;      /* true (LFM3): pass use_mm && proto.all_mm to DfStdHost.mm */
  void (*customize_host)(void *fam_ctx, DfHost *host); /* optional post-init override (MG FQ4) */
} DfStdBridge;

void df_std_batch_bind(DfBatchCtx *b, DfStdBridge *br);

/* Shared drafter taps + coherent mapped overflow flag + DfBuf-on-scratch + overflow_reset initialization */
bool df_common_bufs_init(GpuBufs *bufs, GlLedger *l, const Q4xDflashGeometry *gw, uint32_t max_tokens,
                         uint32_t max_ctx, uint32_t df_ring, void *scratch, uint64_t scratch_bytes, float **taps_out,
                         int32_t **pin_ovf_out, int32_t **dev_ovf_out, OverflowFlag *ovf_out, DfBuf *d_out,
                         char err[GL_ERR_CAP]);

#endif

/*
df_buffers, df_buffers_free
  every buffer for a drafter of geometry g on a forward of max_tokens a step and max_ctx positions, its sequences'
  rings of ring rows (the attention's core made for them; the block's
  tokens after its anchor the mask, iota 0 .. max_ctx + block on the device); false where the GPU refused one (the
  caller's message). free: each NULL or freed, the struct then zeros.

df_seed
  the context at positions from .. from + n - 1 from their taps (n rows of n_taps x n_embd): fc and the hidden norm,
  then each layer's k (normed, rotated) and v into the rings - the GPU's part of q4x_dflash_seed's contract, its
  caller's checks and context bounds its own. false for a GPU call failed.

df_draft
  a block at pos0 - y and the mask after it - through the drafter's layers (attention over the rings from ctx_from
  within its window, and the block's own), the target's head at the block's places after y, the selector's greedy
  path from y: up to n drafts (n at most block - 1, the caller's caps applied), each kept while its confidence is at
  least conf_min and their product at least cum_min - the count, or -1 with why. DSpark's (geo.confidence): no
  convolutions; the head at every place from y's (n at most block); the markov chain over the whole vocabulary on the
  GPU - place i's logits plus W2 W1[prev] (prev y, then the pick before), its argmax the pick (a NaN row ends the
  drafts there); a draft's confidence the confidence head's, sigmoid(conf [h_i ; W1[prev]] + b).

df_draft_lanes
  DSpark's or DFlash2's df_draft for several sequences at once: the lanes' blocks one set of rows (lane-major) through
  every matrix, norm, per-lane convolution, rotation (each row its own position) and the head - each row's arithmetic
  its own, whatever the rows beside it - each lane's attention over its own rings; DSpark runs the markov chain a place
  at a time over every lane, DFlash2 runs top-k, per-lane selector and softmax probability, one wait. a lane's drafts,
  confidences and count the bits of its df_draft.
*/
