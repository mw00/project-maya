/* SPDX-License-Identifier: MIT */
#ifndef GL_GPU_Q4X_OPS_H
#define GL_GPU_Q4X_OPS_H

#include "attn_shape.h"
#include <stdbool.h>
#include <stdint.h>

/* an op's output also as mm's f16 activations (mm.h's x16: tiled, rows of `cols`), the very values mm_x16 would make
   of it - so the matmul after it skips the conversion; NULL: none. an f16 overflow sets *overflow, as mm_x16's */
typedef struct Q4xX16
{
  void *x16;
  int32_t *overflow;
  uint32_t cols;
  uint32_t row0; /* the op's first row in x16: a step's sequence's (q4x_step), its tokens' first */
} Q4xX16;

/* a context's most keys: four times the model's native 262,144 (YaRN's factor 4, the model card's for 1M; q4x_rope)
   - a context's bound, not a kernel's (QSA's picks a token's 2,051 keys at most) */
#define OPS_Q4X_MAX_KEYS 1048576
/* q4x_attn's own most keys (its offsets 64-bit, its chunks a grid's z under 65,536): LFM3's 2M context (its Qwen
   callers OPS_Q4X_MAX_KEYS') */
#define OPS_ATTN_MAX_KEYS 4194304

/* Qwen3.8-Flash-Next's own steps (DESIGN.md, "Qwen's forward, op by op"), F32 on the GPU, queued on `stream` */

bool q4x_hc_norm(const float *h, const float *w, uint32_t n_tok, uint32_t hc, uint32_t dim, float eps, float *xn,
                 const Q4xX16 *side, void *stream);
bool q4x_scale_silu(float *x, uint64_t n, float scale, const Q4xX16 *side, void *stream);
bool q4x_hc_gated_mean(const float *xn, const float *gate, uint32_t n_tok, uint32_t hc, uint32_t dim, float *out,
                       const Q4xX16 *side, void *stream);
bool q4x_hc_norm_inject(float *h, const float *out, const float *inject, uint32_t n_tok, uint32_t hc, uint32_t dim,
                        float inject_scale, const float *w, float eps, float *xn, const Q4xX16 *side, const float *winj,
                        float *inj, bool combine, void *stream);
bool q4x_hc_norm_inject_t(float *h, const float *out, const float *inject, uint32_t n_tok, uint32_t hc, uint32_t dim,
                          float inject_scale, const float *w, float eps, float *xn, const Q4xX16 *side,
                          uint32_t winj_type, const void *winj, float *inj, bool combine, void *stream);
bool q4x_hc_combine_norm(float *h, const float *out, const float *inject, uint32_t n_tok, uint32_t hc, uint32_t dim,
                         float inject_scale, const float *w, float eps, float *xn, const Q4xX16 *side, void *stream);
bool q4x_hc_combine(float *h, const float *out, const float *inject, uint32_t n_tok, uint32_t hc, uint32_t dim,
                    float inject_scale, void *stream);

#define Q4X_SSM_RUNS_MAX 16 /* q4x_conv_runs / q4x_delta_runs' most runs in one launch (chunked past it) */

typedef struct Q4xConvRun
{
  const float *x;
  float *ring;
  float *y;
  uint32_t n_tok;
  uint32_t cur;
} Q4xConvRun;

typedef struct Q4xDeltaRun
{
  const float *qkv, *g, *b;
  float *qk, *ring, *out;
  uint32_t n_tok;
  uint32_t cur;
} Q4xDeltaRun;

typedef struct Q4xSsmPrepRun
{
  const float *x, *alpha, *beta; /* alpha/beta NULL when dt/a NULL (gates skipped) */
  float *ring, *y, *qk, *g, *b;  /* y: V-head channels [2*k_heads*dim .. ch) written; Q/K go straight to qk */
  uint32_t n_tok;
  uint32_t cur;
} Q4xSsmPrepRun;

typedef struct Q4xDeltaNormRun
{
  const float *qkv, *g, *b, *z; /* z NULL when norm_w NULL (no fused gated_norm) */
  float *qk, *ring, *out;       /* out: gated_norm output when norm_w != NULL, else raw delta output */
  uint32_t n_tok;
  uint32_t cur;
  uint32_t row0; /* token offset into side->x16 when norm_w != NULL and side != NULL */
} Q4xDeltaNormRun;

bool q4x_conv(const float *x, uint32_t n_tok, uint32_t ch, uint32_t taps, uint32_t dilation, const float *w,
              float *ring, uint32_t slots, uint32_t cur, float *y, void *stream);
bool q4x_conv_runs(const Q4xConvRun *runs, uint32_t n_runs, uint32_t ch, uint32_t taps, uint32_t dilation,
                   const float *w, uint32_t slots, void *stream);
bool q4x_ssm_gates(const float *alpha, const float *beta, const float *dt, const float *a, uint32_t n_tok,
                   uint32_t heads, float *g, float *b, void *stream);
bool q4x_ssm_prep_runs(const Q4xSsmPrepRun *runs, uint32_t n_runs, uint32_t k_heads, uint32_t v_heads, uint32_t dim,
                       uint32_t taps, const float *conv_w, const float *dt, const float *a, float eps, uint32_t slots,
                       void *stream);
bool q4x_delta(const float *qkv, const float *g, const float *b, uint32_t n_tok, uint32_t k_heads, uint32_t v_heads,
               uint32_t dim, float eps, float *qk, float *ring, uint32_t slots, uint32_t cur, float *out, void *stream);
bool q4x_delta_runs(const Q4xDeltaRun *runs, uint32_t n_runs, uint32_t k_heads, uint32_t v_heads, uint32_t dim,
                    float eps, uint32_t slots, void *stream);
bool q4x_delta_fused_runs(const Q4xDeltaNormRun *runs, uint32_t n_runs, uint32_t k_heads, uint32_t v_heads,
                          uint32_t dim, float eps, uint32_t slots, bool skip_qk, const float *norm_w,
                          const Q4xX16 *side, void *stream);

/* Device-control-table Qwen4 DeltaNet & PLE conv dispatches for CUDA Graph capture/replay (0-ULP identical to *_runs). */
typedef struct Q4xConvCtrl
{
  const float *x;
  float *y;
  float *const *rings;             /* device [n_runs]: per-run conv ring pointers */
  const uint32_t *off, *len, *cur; /* device [n_runs] */
  uint32_t n_runs, max_len;
} Q4xConvCtrl;

bool q4x_conv_ctrl(const Q4xConvCtrl *ctrl, uint32_t ch, uint32_t taps, uint32_t dilation, const float *w,
                   uint32_t slots, void *stream);

typedef struct Q4xSsmPrepCtrl
{
  const float *x, *alpha, *beta;   /* alpha/beta NULL when dt/a NULL */
  float *y, *qk, *g, *b;
  float *const *rings;             /* device [n_runs]: per-run conv ring pointers */
  const uint32_t *off, *len, *cur; /* device [n_runs] */
  uint32_t n_runs;
  bool all_one;
} Q4xSsmPrepCtrl;

bool q4x_ssm_prep_ctrl(const Q4xSsmPrepCtrl *ctrl, uint32_t k_heads, uint32_t v_heads, uint32_t dim, uint32_t taps,
                       const float *conv_w, const float *dt, const float *a, float eps, uint32_t slots, void *stream);

typedef struct Q4xDeltaFusedCtrl
{
  const float *qkv, *g, *b, *z;
  float *qk, *out;
  float *const *rings;             /* device [n_runs]: per-run ssm ring pointers */
  const uint32_t *off, *len, *cur; /* device [n_runs] */
  uint32_t n_runs, n_tok, max_len;
} Q4xDeltaFusedCtrl;

bool q4x_delta_fused_ctrl(const Q4xDeltaFusedCtrl *ctrl, uint32_t k_heads, uint32_t v_heads, uint32_t dim, float eps,
                          uint32_t slots, const float *norm_w, const Q4xX16 *side, void *stream);
bool q4x_gated_norm(const float *x, const float *w, const float *z, uint32_t n_tok, uint32_t heads, uint32_t dim,
                    float eps, float *y, const Q4xX16 *side, void *stream);

bool q4x_top(const float *logits, uint32_t n, uint32_t rows, uint32_t stride, int32_t *id, float *p, void *stream);
uint64_t q4x_top_scratch(uint32_t rows);
bool q4x_top_fast(const float *logits, uint32_t n, uint32_t rows, uint32_t stride, int32_t *id, float *p, void *scratch,
                  void *stream);
bool q4x_top_sum_given_max(const float *logits, uint32_t n, uint32_t rows, uint32_t stride, const float *max_vals,
                           uint32_t max_stride, float softcap, float *p, void *scratch, void *stream);
bool q4x_join(const float *e, const float *h, uint32_t n_tok, uint32_t hc, uint32_t dim, float *out, void *stream);
bool q4x_mtp_head_in(const float *emb, const float *enorm, const float *hin, const float *hnorm, const int32_t *h_idx,
                     uint32_t n_tok, uint32_t hc, uint32_t dim, float eps, float *join, const Q4xX16 *side,
                     void *stream);

/* a rotation (q4x_rope): its dims (a head's first), its angles' step, and YaRN's - none: ext_factor 0, freq_scale and
   mscale 1 (the plain rotation's bits) */
/* a pair's angle step, as each model's reference forms it: ggml's (theta_scale^i, a running product - llama.cpp's,
   Qwen's reference) or transformers' (1 / base^(2i / dim) in F32 - Liquid's modeling code, LFM3's) */
#define Q4X_ROPE_PAIRS_MAX 128 /* a rotation's pairs at most (a 256 head's) */
typedef enum Q4xTheta
{
  Q4X_THETA_GGML,
  Q4X_THETA_HF,
} Q4xTheta;

typedef struct Q4xRope
{
  uint32_t dim;
  uint32_t pairs;         /* the pairs rotated, the first ones (dim / 2: all; LFM3's full layers 32 of 64, the rest
                             unrotated - its zero tail, theta still the whole dim's progression) */
  float theta_scale;      /* base^(-2 / dim): theta_i a running product of it */
  float freq_scale;       /* YaRN's 1 / factor */
  float ext_factor;       /* YaRN's extrapolation mix */
  float corr_lo, corr_hi; /* its ramp: the correction dims */
  float mscale;           /* a rotated pair's magnitude: 1 + 0.1 ln(factor) */
  Q4xTheta theta;         /* its angle step's form */
  float inv_freq[Q4X_ROPE_PAIRS_MAX]; /* Q4X_THETA_HF's: pair i's 1 / base^(2i / dim), formed on the host in F32 (the
                                         reference's own powf: the device's may differ by an ulp) */
  uint8_t axis[Q4X_ROPE_PAIRS_MAX]; /* with a position table (a run's mpos: image rows), pair i's axis of a token's
                                       (t, h, w) - interleaved M-RoPE's (mrope_imrope); read only with one */
} Q4xRope;
bool q4x_rope(uint32_t dim, uint32_t pairs, float base, uint32_t native_ctx, uint32_t ctx, Q4xTheta theta,
              Q4xRope *rope);
#define Q4X_QK_HEAD_NARROW 128 /* q4x_qk's other head (LFM3's): its heads Q4X_HEAD_DIM wide or this */
#define Q4X_ATTN_RUNS_MAX 32   /* q4x_qk_runs / q4x_kv_put_runs' most runs in one launch (chunked past it) */

/* a run's rotary positions (mpos, every *Run's below): NULL, each token at its cell (pos0 + t: text's, the bits as
   ever); else [n_tok][3] its tokens' (t, h, w), rope.axis' per pair (glimmer/model/mrope.h) - QSA's pooled keys reading
   back to its block's first member (rows before pos0: the table's from there) */
typedef struct Q4xQkRun
{
  const float *qfull, *k;
  float *q, *gate, *k_out;
  uint32_t n_tok;
  int32_t pos0;
  const int32_t *mpos;
} Q4xQkRun;

bool q4x_qk(const float *qfull, const float *k, uint32_t n_tok, uint32_t heads, uint32_t kv_heads, uint32_t dim,
            const Q4xRope *rope, const float *q_norm, const float *k_norm, float eps, int32_t pos0, float *q,
            float *gate, float *k_out, void *stream);
bool q4x_qk_runs(const Q4xQkRun *runs, uint32_t n_runs, uint32_t heads, uint32_t kv_heads, uint32_t dim,
                 const Q4xRope *rope, const float *q_norm, const float *k_norm, float eps, void *stream);
#define Q4X_KV_BLOCK 32       /* the cache's Q8_0: 32 values a block */
#define Q4X_KV_BLOCK_BYTES 34 /* its f16 scale, then 32 int8 */
uint64_t q4x_kv_row_bytes(uint32_t values);

typedef struct Q4xKvPutRun
{
  const float *k, *v;
  void *kc, *vc;
  uint32_t n_tok;
  int32_t pos0;               /* logical token 0 position (used when block_table != NULL) */
  const int32_t *block_table; /* physical page table (NULL: contiguous kc/vc at token 0) */
  uint32_t page_size;         /* tokens per physical page (power of 2; 0 iff block_table == NULL) */
} Q4xKvPutRun;

/* fused q4x_qk_runs + q4x_kv_put_runs: rotates q/k and quantizes k (and v when non-NULL) straight into paged Q8_0
   kc/vc by wave reduction (0-ULP identical to separate launches; k_out may be NULL to skip writing F32 rotated k) */
typedef struct Q4xQkKvRun
{
  const float *qfull, *k, *v;
  float *q, *gate, *k_out;
  void *kc, *vc;
  uint32_t n_tok;
  int32_t pos0;
  const int32_t *block_table;
  uint32_t page_size;
  const int32_t *mpos;
} Q4xQkKvRun;
bool q4x_qk_kv_put_runs(const Q4xQkKvRun *runs, uint32_t n_runs, uint32_t heads, uint32_t kv_heads, uint32_t dim,
                        const Q4xRope *rope, const float *q_norm, const float *k_norm, float eps, void *stream);

/* Device-control-table QK norm+rope+Q8_0 KV put for CUDA Graph capture/replay (0-ULP identical to *_runs). */
typedef struct Q4xQkKvCtrl
{
  const float *qfull, *k, *v;
  float *q, *gate;
  void *kc, *vc;
  const int32_t *pos0;         /* device [n_runs] */
  const uint32_t *off, *len;   /* device [n_runs] */
  const int32_t *const *pages; /* device [n_runs] */
  uint32_t page_size, n_runs, max_len;
} Q4xQkKvCtrl;

bool q4x_qk_kv_put_ctrl(const Q4xQkKvCtrl *ctrl, uint32_t heads, uint32_t kv_heads, uint32_t dim, const Q4xRope *rope,
                        const float *q_norm, const float *k_norm, float eps, void *stream);

bool q4x_kv_put(const float *k, const float *v, uint32_t n_tok, uint32_t values, void *kc, void *vc, void *stream);
bool q4x_kv_put_runs(const Q4xKvPutRun *runs, uint32_t n_runs, uint32_t values, void *stream);
/* QSA's picks (q4x_ix_pick): a token's blocks of `ratio` keys, `blocks` at most - sel[t][i] ascending, npick[t] of
   them; npick[t] the token's visible blocks every one (none read from sel) */
typedef struct Q4xPick
{
  const int32_t *sel, *npick;
  uint32_t ratio, blocks;
} Q4xPick;
/* the attention over the cache (q4x_attn, q4x_attn_lists - every key, QSA's picks, a window and ring, LSA's lists):
   the attention core's heads block now (glimmer/gpu/attn_core.h, kernels/attn_core_heads.h) */

#define Q4X_IX_DIM 128 /* an indexer head's dim (qwen4exp.attention.indexer.key_length) */
/* the kernels' fixed shapes - the loader refuses a model past them (q4x_geo.h), never a step */
#define Q4X_HEAD_DIM 256    /* an attention head's dim: q4x_attn's threads, a value a thread (attention.key_length) */
#define Q4X_GQA_MAX 16      /* query heads a key head at most: q4x_attn's tile (head_count / head_count_kv) */
#define Q4X_SSM_STATE 128   /* a DeltaNet head's state: q4x_ssm's (ssm.state_size) */
#define Q4X_IX_HEADS_MAX 4  /* indexer heads at most: q4x_qsa's score tile (attention.indexer.head_count) */
#define Q4X_CONV_TAPS_MAX 8 /* a conv's taps (and dilation) at most: q4x_ssm's (ssm.conv_kernel, ple.conv_kernel) */
#define Q4X_FF_TILE 16      /* an expert's width in whole tiles of: q4x_moe's (mm's MM_TILE) */
#define Q4X_EXPERTS_MAX 1024 /* routed experts at most: moe_tiles / q4x_route LDS limit */
#define Q4X_USED_MAX 32      /* experts picked per token at most: q4x_route / wave_pick limit */
/* the types q4x_rows decodes a row of (the n-gram table's and token_embd's) */
#define Q4X_ROWS_TYPES                                                                                                 \
  ((1ull << 7) | (1ull << 8) | (1ull << 12) | (1ull << 13) | (1ull << 14) | (1ull << 20) | (1ull << 30) |              \
   (1ull << 60)) /* Q5_1, Q8_0, Q4_K, Q5_K, Q6_K, IQ4_NL, BF16, FP8_128 */
#define Q4X_IX_RUNS_MAX 16 /* q4x_ix_*_runs' most runs in one launch (chunked past it) */

typedef struct Q4xIxQRun
{
  const float *x;
  float *q;
  uint32_t n_tok;
  int32_t pos0;
  const int32_t *mpos;
} Q4xIxQRun;

typedef struct Q4xIxPoolRun
{
  const float *raw;
  float *ring, *pooled;
  uint32_t n_tok;
  int32_t pos0;
  const int32_t *block_table; /* physical page table for pooled (NULL: contiguous) */
  uint32_t page_size;         /* tokens per physical page (multiple of ratio; 0 iff block_table == NULL) */
  const int32_t *mpos;        /* or NULL: its rows from the first pooled block's first member (pos0 - pos0 % ratio) */
} Q4xIxPoolRun;

typedef struct Q4xIxPickRun
{
  const float *q, *pooled;
  int32_t *sel, *npick;
  uint32_t n_tok;
  int32_t pos0;
  const int32_t *block_table; /* physical page table for pooled (NULL: contiguous) */
  uint32_t page_size;         /* tokens per physical page (multiple of ratio; 0 iff block_table == NULL) */
} Q4xIxPickRun;

bool q4x_ix_q(const float *x, uint32_t n_tok, uint32_t heads, const Q4xRope *rope, const float *norm, float eps,
              int32_t pos0, float *q, void *stream);
bool q4x_ix_q_runs(const Q4xIxQRun *runs, uint32_t n_runs, uint32_t heads, const Q4xRope *rope, const float *norm,
                   float eps, void *stream);
bool q4x_ix_pool(const float *raw, uint32_t n_tok, int32_t pos0, uint32_t ratio, float *ring, uint32_t ring_rows,
                 const Q4xRope *rope, const float *norm, float eps, float *pooled, void *stream);
bool q4x_ix_pool_runs(const Q4xIxPoolRun *runs, uint32_t n_runs, uint32_t ratio, uint32_t ring_rows,
                      const Q4xRope *rope, const float *norm, float eps, void *stream);
uint64_t q4x_ix_scratch(uint32_t max_ctx, uint32_t ratio);
uint32_t q4x_ix_piece(uint32_t n_tok, uint32_t nv_max, uint64_t scratch_floats);
void q4x_ix_score_naive(bool on); /* (tests, qxbench) q4x_ix_pick's scores on the plain kernel: the reference */
bool q4x_ix_pick(const float *q, const float *pooled, uint32_t n_tok, uint32_t heads, int32_t pos0, uint32_t ratio,
                 uint32_t blocks, float *scratch, uint64_t scratch_floats, int32_t *sel, int32_t *npick, void *stream);
bool q4x_ix_pick_runs(const Q4xIxPickRun *runs, uint32_t n_runs, uint32_t heads, uint32_t ratio, uint32_t blocks,
                      float *scratch, uint64_t scratch_floats, void *stream);

/* Device-control-table QSA indexer dispatches for CUDA Graph capture/replay (0-ULP identical to *_runs). */
typedef struct Q4xIxPoolCtrl
{
  const float *raw;
  float *pooled;
  float *const *rings;         /* device [n_runs]: per-run ixr ring pointers */
  const int32_t *pos0;         /* device [n_runs] */
  const uint32_t *off, *len;   /* device [n_runs] */
  const int32_t *const *pages; /* device [n_runs] */
  uint32_t page_size, n_runs, max_len;
} Q4xIxPoolCtrl;

bool q4x_ix_pool_ctrl(const Q4xIxPoolCtrl *ctrl, uint32_t ratio, uint32_t ring_rows, const Q4xRope *rope,
                      const float *norm, float eps, void *stream);

typedef struct Q4xIxQCtrl
{
  const float *x;
  float *q;
  const int32_t *pos0;       /* device [n_runs] */
  const uint32_t *off, *len; /* device [n_runs] */
  uint32_t n_runs, max_len;
} Q4xIxQCtrl;

bool q4x_ix_q_ctrl(const Q4xIxQCtrl *ctrl, uint32_t heads, const Q4xRope *rope, const float *norm, float eps,
                   void *stream);

typedef struct Q4xIxPickCtrl
{
  const float *q, *pooled;
  int32_t *sel, *npick;
  const int32_t *pos0;         /* device [n_runs] */
  const uint32_t *off, *len;   /* device [n_runs] */
  const uint32_t *nv_last;     /* device [n_runs] */
  const uint64_t *score_off;   /* device [n_runs] */
  const int32_t *const *pages; /* device [n_runs] */
  uint32_t page_size, n_runs, n_tok, max_len, nv_cap;
  bool chunked;
} Q4xIxPickCtrl;

bool q4x_ix_pick_ctrl(const Q4xIxPickCtrl *ctrl, uint32_t heads, uint32_t ratio, uint32_t blocks, float *scratch,
                      uint64_t scratch_floats, void *stream);

bool q4x_route(const float *logits, uint32_t n_tok, uint32_t n_exp, uint32_t k, int32_t *ids, float *w,
               int32_t *rows, void *stream);
bool q4x_route_tok(const float *logits, uint32_t n_tok, uint32_t n_exp, uint32_t k, uint32_t chunk,
                   const void *const *tab, int32_t *ids, float *w, int32_t *rows, int32_t *gidx, int32_t *sidx,
                   float *wsel, int32_t *cnt, int32_t *xrow, const void **wptr, int32_t *fault, const float *x,
                   uint32_t x_cols, int8_t *xq, float *xqd, void *stream);
#define Q4X_GROUP_TENSORS 3 /* an MoE's expert tensors: gate, up, down */
typedef struct Q4xExpertTiles
{
  const void *base[Q4X_GROUP_TENSORS]; /* each tensor's bytes: its experts one after another */
  uint64_t bytes[Q4X_GROUP_TENSORS];   /* an expert's */
  const void *const *tab[Q4X_GROUP_TENSORS]; /* or each tensor's experts' addresses, [n_exp], device (NULL: base's) */
  const void **ptr[Q4X_GROUP_TENSORS]; /* out: each tensor's entries' matrices */
  int32_t *cnt;                        /* out: an entry's tokens (0: past the live ones) */
  int32_t *gidx, *hidx;                /* out: a slot's token (the gate's and up's rows), its place (down's); -1 pad */
  uint32_t *xg, *yg, *xd, *yd;         /* out: an entry's x16 and y offsets, gate / up then down */
  int32_t *where;                      /* out: a pick's place */
  int32_t *off;                        /* scratch: an expert's first place, first slot and count (3 n_exp) */
  int32_t *fault;                      /* optional (NULL: off): set to 1 on out-of-range or pruned (NULL tab) pick */
  uint32_t *picks;                     /* optional (NULL: off): per-expert pick counts accumulated [n_exp] */
  uint32_t max_live;                   /* optional (0: n_exp): upper bound on active experts (pruned keep builds) */
  const float *wtok;                   /* optional (NULL: off): pick weights [n], scattered into wsel[where[i]] */
  float *wsel;                         /* optional (NULL: off): scattered pick weights [n], paired with wtok */
  uint32_t *run_live;                  /* optional (NULL: off): live entry count per tile run [Q4X_TILE_RUNS] */
} Q4xExpertTiles;

#define Q4X_TILE_RUNS 4 /* an expert part's tiles: 1, 2, 4 or 8 (16 to 128 tokens) - a launch each */
typedef struct Q4xExpertBounds
{
  uint32_t first[Q4X_TILE_RUNS], count[Q4X_TILE_RUNS]; /* each run's entries: where they start, their bound */
  uint32_t entries, slots;                             /* the tables' sizes */
} Q4xExpertBounds;

void q4x_expert_bounds(uint32_t n, uint32_t n_exp, Q4xExpertBounds *b);
bool q4x_expert_tiles(const int32_t *ids, uint32_t n, uint32_t k, uint32_t n_exp, uint32_t dim, uint32_t ff,
                      const Q4xExpertTiles *t, void *stream);
bool q4x_swiglu(const float *g, const float *u, uint64_t n, float *y, const Q4xX16 *side, void *stream);
bool q4x_spin(uint32_t us, void *stream); /* a test's: at least ~us of the stream's time, nothing computed */
bool q4x_swiglu_rows(const float *g, const float *u, uint32_t ff, const int32_t *idx, uint32_t slots, void *x16,
                     int32_t *overflow, void *stream);
bool q4x_moe_sum(const float *y, const int32_t *where, const float *w, uint32_t n_tok, uint32_t k, uint32_t dim,
                 const float *shared, const float *shared_logit, float *out, void *stream);

bool q4x_rows(uint32_t type, const void *table, uint64_t row_bytes, uint32_t row_values, const int32_t *rows,
              uint32_t n, float *out, void *stream);
bool q4x_ple_gate(const float *key, const float *query, const float *value, uint32_t n_tok, uint32_t hc, uint32_t dim,
                  float *gate, float *gated, void *stream);
bool q4x_ple_gate_norm(const float *key, const float *query, const float *value, const float *w_key,
                       const float *w_query, const float *w_conv, uint32_t n_tok, uint32_t hc, uint32_t dim, float eps,
                       float *gate, float *gated, float *nrm, void *stream);
bool q4x_add2(float *h, const float *a, const float *b, uint64_t n, void *stream);
bool q4x_streams(const float *x, uint32_t n_tok, uint32_t hc, uint32_t dim, float *h, void *stream);
bool q4x_tap(const float *h, uint32_t n_tok, uint32_t hc, uint32_t dim, float *taps, uint32_t stride, void *stream);

/* DFlash2's drafter (q4x_dflash.hip; glimmer/q4x/dflash.h): heads of Q4X_DF_HEAD, its own rope, convolutions,
   attention and selector */
#define Q4X_DF_HEAD 128 /* its heads' dim (Q4X_DFLASH_HEAD_DIM) */
#define Q4X_DF_TOPK 16  /* its selector's candidates at most (Q4X_DFLASH_TOPK_MAX) */
bool q4x_df_rope(float *x, uint32_t n_tok, uint32_t heads, uint32_t stride, const int32_t *pos, float base, void *stream);
bool q4x_df_rope_from(float *x, uint32_t n_tok, uint32_t heads, uint32_t stride, int32_t pos0, float base, void *stream);
bool q4x_df_conv(const float *x, uint32_t n_tok, uint32_t dim, uint32_t group, const float *base, const float *dyn,
                 uint32_t dyn_stride, float *y, void *stream);
bool q4x_df_conv_lanes(const float *x, uint32_t lanes, uint32_t block, uint32_t dim, uint32_t group, const float *base,
                       const float *dyn, uint32_t dyn_stride, float *y, void *stream);
bool q4x_df_conv_lanes_x16(const float *x, uint32_t lanes, uint32_t block, uint32_t dim, uint32_t group,
                           const float *base, const float *dyn, uint32_t dyn_stride, float *y, const Q4xX16 *side,
                           void *stream);
bool q4x_df_conv_add_rms_x16(const float *x, uint32_t lanes, uint32_t block, uint32_t dim, uint32_t group,
                             const float *base, const float *dyn, uint32_t dyn_stride, float *h, const float *w_next,
                             float eps, float *xn, const Q4xX16 *side, bool skip_anchor, void *stream);
bool q4x_df_ring(float *ring, uint32_t ring_rows, const float *x, uint32_t n, uint32_t row, int32_t pos0, void *stream);
#define Q4X_DF_RING_RUNS 16 /* max lanes per q4x_df_ring_runs launch (chunked past it) */
typedef struct Q4xDfRingRun
{
  float *rk, *rv;
  uint32_t ring_rows, t0, n;
  int32_t pos0;
} Q4xDfRingRun;
bool q4x_df_ring_runs(const Q4xDfRingRun *runs, uint32_t n_runs, const float *k, const float *v, uint32_t row,
                      void *stream);
bool q4x_df_qk_rms_rope(float *q, float *k, uint32_t n_tok, uint32_t hq, uint32_t hk, uint32_t q_stride,
                        uint32_t k_stride, const float *wq, const float *wk, float eps, const int32_t *pos,
                        int32_t pos0, float base, void *stream);
bool q4x_df_k_rms_rope_ring_f16(const Q4xDfRingRun *runs, uint32_t n_runs, const float *k, const float *v,
                                uint32_t hk, uint32_t kv_stride, const float *wk, float eps, float base,
                                int32_t *overflow, void *stream);
#define Q4X_DF_MARKOV_MAX_COLS 256
#define Q4X_DF_MARKOV_MAX_TOK 8
uint64_t q4x_df_markov_scratch(uint32_t n_tok);
bool q4x_df_markov_takes(uint32_t type, uint32_t cols, uint32_t n_tok);
bool q4x_df_markov_pick(uint32_t type, const void *w, const float *x, const float *logits, uint32_t logits_stride,
                        uint32_t rows, uint32_t cols, uint32_t n_tok, int32_t *out, void *scratch, void *stream);
bool q4x_df_markov_pick_finite(uint32_t type, const void *w, const float *x, const float *logits,
                               uint32_t logits_stride, uint32_t rows, uint32_t cols, uint32_t n_tok, int32_t *out,
                               void *scratch, void *stream);
bool q4x_df_markov_pick_finite_masked(uint32_t type, const void *w, const float *x, const float *logits,
                                      uint32_t logits_stride, uint32_t rows, uint32_t cols, uint32_t n_tok,
                                      int32_t *out, void *scratch, const uint32_t *live_mask, void *stream);
bool q4x_df_markov_pick_embed(uint32_t w2_type, const void *w2, uint32_t w1_type, const void *w1, const int32_t *prev,
                              float *mrow_out, const float *logits, uint32_t logits_stride, uint32_t rows,
                              uint32_t cols, uint32_t n_tok, int32_t *out, void *scratch, void *stream);
bool q4x_df_conf_dots(uint32_t type, const void *w1, uint32_t d1, const float *x1, uint32_t n1, float *c1,
                      const void *w2, uint32_t d2, const float *x2, uint32_t n2, float *c2, void *stream);
uint64_t q4x_df_topk_scratch(uint32_t rows);
bool q4x_df_topk(const float *logits, uint32_t rows, uint32_t vocab, uint32_t k, float *val, int32_t *idx, void *stream);
bool q4x_df_topk_fast(const float *logits, uint32_t rows, uint32_t vocab, uint32_t k, float *val, int32_t *idx,
                      void *scratch, void *stream);
bool q4x_df_select(const float *val, const int32_t *idx, uint32_t rows, uint32_t k, const float *hp, uint32_t rank,
                   const void *pred, const void *succ, uint32_t vocab, int32_t anchor, float post_softcap,
                   int32_t *path, void *stream);
bool q4x_df_select_lanes(const float *val, const int32_t *idx, uint32_t lanes, uint32_t rows_per_lane, uint32_t k,
                         const float *hp, uint32_t rank, const void *pred, const void *succ, uint32_t vocab,
                         const int32_t *anchors, float post_softcap, int32_t *path, void *stream);
bool q4x_df_select_lanes_typed(const float *val, const int32_t *idx, uint32_t lanes, uint32_t rows_per_lane, uint32_t k,
                               const float *hp, uint32_t rank, uint32_t cb_type, const void *pred, const void *succ,
                               uint32_t vocab, const int32_t *anchors, float post_softcap, int32_t *path, void *stream);

#endif

/*
the residual h: n_tok tokens of hc streams of dim, h[(t hc + s) dim + d]. false, nothing queued, for an empty shape,
hc past 8 or a launch refused.

(q4x_hc_norm, q4x_scale_silu, q4x_hc_gated_mean, q4x_gated_norm, q4x_swiglu, q4x_attn: `side` their output's f16
copy too, Q4xX16's - or NULL)

q4x_hc_norm
  xn[t][s][d] = h[t][s][d] / sqrt(mean over d of h[t][s][]^2 + eps) * w[s dim + d]: an RMS norm a stream, its
  weight a stream's own.

q4x_scale_silu
  x[i] = silu(x[i] * scale), in place: the mixer's rank after its down matrix (scale 1 / hc).

q4x_hc_gated_mean
  out[t][d] = (sum over s, in order, of xn[t][s][d] sigmoid(gate[t][s][d])) / hc: the streams' gated mean, the
  block's input.

q4x_df_rope
  each of n_tok tokens' heads (Q4X_DF_HEAD values, a head Q4X_DF_HEAD apart, a token `stride` apart) rotated in place
  by its half: value i (< 64) and i + 64 a pair by angle pos[t] * base^(-2i / Q4X_DF_HEAD) - (x_i cos - x_{i+64} sin,
  x_{i+64} cos + x_i sin), Hugging Face's rotate_half (not ops_rope's adjacent pairs). its frequency
  1 / base^(2i / 128) in double, rounded once to F32; the angle its F32 product.

q4x_df_conv
  DFlash2's grouped dynamic causal convolution over a block's n_tok tokens: y[t][c] = sum over off 0, 1 of
  (base[off][c] + dyn[t stride + off groups + c / group]) x[t - off][c], x before the block 0 - the sum off 0 then 1,
  each base's term then dyn's (z += base x; z += dyn x: its reference's order). base [2][dim]; dyn a token's 2 groups
  of dim / group weights (prepare's or finish's half of its kernel projection: dyn points at it).

q4x_df_ring, q4x_df_ring_runs
  n rows of x (row floats each) into a sequence's ring of ring_rows: x's row t at ring row (pos0 + t) % ring_rows;
  more rows than the ring: only the newest ring_rows written (each slot once). q4x_df_ring_runs writes both k and v
  rings for n_runs sequences in one launch (chunked by Q4X_DF_RING_RUNS).

q4x_df_markov_pick, q4x_df_markov_pick_finite, q4x_df_markov_pick_embed
  fused DSpark / DFly2.1 Markov step for n_tok (1 .. Q4X_DF_MARKOV_MAX_TOK) lanes: out[t] = argmax_r (logits[t * logits_stride + r]
  + dot(w[r], x[t])) for Q8_0 or BF16 w (rows x cols, cols % 32 == 0, cols <= Q4X_DF_MARKOV_MAX_COLS), matching
  mv_strided + ops_add_strided + ops_argmax bit for bit (lowest index on ties, -1 on any NaN; *_finite also returns -1
  when the winning sum is non-finite, matching hy4_dfly_add_argmax_fast) without writing mlog or
  logits. scratch needs at least q4x_df_markov_scratch(n_tok) bytes. q4x_df_markov_pick_embed fuses the preceding
  ops_embed(w1_type, w1, cols, prev, n_tok, 1, mrow_out) when w1_type == w2_type (BF16-rounded decoded row into xs and
  optionally mrow_out).

q4x_df_conf_dots
  fused DSpark confidence head dots for BF16 or F32 weights: c1[i] = dot(w1, x1[i]) (i < n1, dim d1) and c2[j] =
  dot(w2, x2[j]) (j < n2, dim d2) in one launch, matching two mv_strided(rows=1) calls bit for bit.

q4x_df_attn
  moved into the attention core (glimmer/gpu/attn_core.h's ATTN_BLOCK_DRAFT: kernels/attn_core_draft.h, its bits) - a
  desc of the ring's F32 rows, slots its rows, the window (at least the block); a step's keys.key0 the context's
  first position, own_k / own_v the block's

q4x_df_topk
  each of rows rows' (vocab logits, a row vocab apart) k greatest (k at most Q4X_DF_TOPK): val[r][j], idx[r][j]
  descending, a tie the lower id first; a NaN never one of them.

q4x_df_select
  DFlash2's candidate selector, greedy: from prev = anchor, row after row j < rows: each candidate c < k scored
  val[j][c] + sum over r < rank of pred[prev][r] hp[j][r] succ[idx[j][c]][r] (pred, succ Q8_0 rows of rank, by token
  id; hp [rows][rank]: the drafter's hidden through its selector projection), the best its pick (a tie the lower c),
  path[j] its id, then prev. one thread block: the path is a chain.

q4x_tap
  taps[t stride + d] = (h[t][0][d] + h[t][1][d] + .. + h[t][hc - 1][d]) * (1 / hc), the sum in that order in F32: a
  token's residual streams' mean (a drafter's feature, DFlash2's - its trainers' "the hc streams' mean"), each token's
  dim values at taps + t stride.

q4x_hc_combine
  h[t][s][d] += 2 sigmoid(inject[t hc + s] inject_scale) out[t][d]: the block's output into every stream, each by its
  own weight (2 sigmoid: 1 at an inject of 0, a plain residual add).

q4x_hc_norm_inject, q4x_hc_norm_inject_t
  q4x_hc_combine_norm (combine) or q4x_hc_norm, then the mixer's inject - mv_strided of winj (hc rows, hc dim columns;
  F32 for q4x_hc_norm_inject, F32 or Q8_0 for q4x_hc_norm_inject_t) over the xn it writes, into inj (n_tok x hc;
  inject, the step before's, read first) - one launch, a block a token: the same bits as the two calls (mv's lane order
  and tree), xn not read back. hc at most 8, dim a multiple of 8 (and of 32 for Q8_0; its values in LDS, at most
  12,288). false - nothing launched - past those or for another winj_type.

q4x_hc_combine_norm
  q4x_hc_combine, then q4x_hc_norm of the h it leaves, one launch: the same bits as the two (a value its combine's,
  the norm's sums in its order) - a block's output into the residual and the next mixer's norm of it.

the Gated DeltaNet (a layer's, its tokens in order). its states kept in a ring of `slots` (a state each): read from
slot cur; the state after token t written to slot (cur + 1 + t) % slots for the step's last min(n_tok, slots)
tokens (its last one, in place, when slots is 1) - a step of n tokens leaves the sequence's state in slot
(cur + n) % slots and the states before it behind, back to slots - 1 tokens: a rollback a slot index.

q4x_conv
  y[t][c] = silu(sum over k < taps, in order, of w[c taps + k] x'[t + k dilation][c]), x' the last (taps - 1)
  dilation inputs before (hist[i][c], oldest first) and then x: a depthwise causal conv, its current token the last
  tap (the DeltaNet's dilation 1; the n-gram layer's its n-gram size). hist (a ring's slot: (taps - 1) dilation x ch
  floats) read from slot cur; after token t, x''s last (taps - 1) dilation up to it - the conv state - into its slot.

q4x_ssm_gates
  b[t][h] = sigmoid(beta[t][h]); g[t][h] = softplus(alpha[t][h] + dt[h]) a[h] (a = -exp(A_log): g <= 0, a decay).

q4x_delta
  qkv a token's conv output: q (k_heads x dim), k (k_heads x dim), v (v_heads x dim). q and k each l2-normed a head
  (x / sqrt(sum x^2 + eps)); value head h reads key group h % k_heads; its state S (dim x dim, state[h][j][i] = S[i][j])
  a token at a time: S *= exp(g); delta_j = (v_j - sum_i S[i][j] k_i) b; S[i][j] += k_i delta_j; out[t][h][j] =
  sum_i S[i][j] q_i / sqrt(dim). S (a ring's slot: v_heads x dim x dim floats) read from slot cur; after token t,
  into its slot. qk: scratch, n_tok x 2 k_heads x dim floats (the normed q and k, made first, all tokens at once).

q4x_gated_norm
  y[t][h][d] = x[t][h][d] / sqrt(mean over d of x^2 + eps) w[d] sigmoid(z[t][h][d]): the DeltaNet's output norm a
  head, gated by z.

the MTP head's:

q4x_top
  rows rows of n logits (stride floats apart): id[r] row r's greatest (the lowest among equals; a NaN never taken - a
  draft is a proposal, the greedy pick is ops_argmax's, which refuses the row), p[r]
  its softmax probability - 1 / sum over i of exp(logits[i] - max), the sum in a fixed order (a draft's confidence;
  p NULL: not wanted - a greedy pick's).

q4x_join
  out[t][s] = [e[t] ; h[t][s]] (2 dim floats a stream): a token's normed embedding beside each stream's normed state,
  the head's eh_proj input (llama.cpp's concat of e, repeated a stream, and h).

the sparse attention (a layer's; one sequence's tokens at positions pos0, pos0 + 1, ...):

q4x_rope
  the rotation of a context of ctx positions: plain at or below the model's native_ctx; past it the model card's
  static YaRN at factor ctx / native_ctx (llama.cpp's: ext_factor 1, beta_fast 32 and beta_slow 1 its correction
  dims, ggml_rope_yarn_corr_dims' floor and ceil, mscale 1 + 0.1 ln(factor)) - a pair's angle theta's interpolation
  (freq_scale theta) and theta mixed by the ramp 1 - clamp((i - lo) / max(0.001, hi - lo), 0, 1), its cos and sin
  times mscale. false for a dim not even, no native context, or ctx past 64 times it.

q4x_qk
  qfull a token's attn_q: each head's q (dim) then its gate (dim), head after head. q[t][h] = rope(rms_norm(q) q_norm),
  gate[t][h] its gate; k_out[t][g] = rope(rms_norm(k[t][g]) k_norm) (k_out may be a cache's row pos0). q_norm and
  k_norm NULL (both, never one): no norm - q[t][h] = rope(q), k_out = rope(k) (MiniCPM5's); eps then unread. rope: the first
  rope->dim of a head, pairs (i, i + dim / 2), angle (pos0 + t) theta_i, theta_i = theta_scale^i as ggml builds it (a
  running product; YaRN's as q4x_rope says); IMRoPE's sections all the token's position (text) - this rotation. heads 0:
  the keys alone (qfull, q and gate unread: the MTP head's cache seeding). gate NULL: qfull plain q, a head after a head
  (LFM3's: its gate its own matrix). a head Q4X_HEAD_DIM or Q4X_QK_HEAD_NARROW wide; the pairs past rope->pairs
  unrotated, times rope->mscale (LFM3's zero tail: Liquid's YaRN scales it too).

q4x_kv_row_bytes, q4x_kv_put
  the attention's cache in Q8_0 (ggml's: a block of 32, d = max |x| / 127 as f16, q = x / d rounded to nearest):
  a row of `values` (a token's kv_heads x dim) q4x_kv_row_bytes of it; q4x_kv_put quantizes n_tok rows of k and of v
  (F32, values apart) into kc and vc - a row its own, so a token's the same whatever its batch. a quarter of F32's
  bytes, the cache a long context reads whole at each decode step.


QSA's indexer (llama.cpp's build_qsa_sel; DESIGN.md, "QSA"): a layer's keys pooled in blocks of `ratio` positions,
a token's keys its top `blocks` of them by score and its tail.

q4x_ix_q
  x[t][h] (heads of Q4X_IX_DIM: index_q_proj's) to q[t][h] = rope(rms_norm(x[t][h]) norm) at position pos0 + t - the
  rotation q4x_qk's (its first rope->dim, the same angles: YaRN's too).

q4x_ix_pool
  raw[t] (Q4X_IX_DIM: index_k_proj's, neither normed nor rotated) the raw keys of positions pos0 + t: each block j
  the step completes (ratio j + ratio - 1 in pos0 .. pos0 + n_tok - 1) pooled, pooled[j] = rope(rms_norm(m) norm) at
  position ratio j, m its members' raw keys summed in order times 1 / ratio - a member before pos0 from the ring
  (ring[p % ring_rows]: the sequence's last ring_rows positions' raw keys); then the step's last ring_rows positions'
  raw keys into the ring. ring_rows at least ratio - 1 plus a rollback's reach: a partial block's members held.

q4x_ix_scratch, q4x_ix_pick
  token t at position p = pos0 + t sees nv = (p + 1) / ratio blocks (those complete at or before it): with nv <=
  blocks, every one (npick[t] = nv, sel unwritten); else its scores, block j's the sum over heads in order of
  relu(q[t][h] . pooled[j]) / sqrt(Q4X_IX_DIM) (ggml_lightning_indexer), its top `blocks` by score - the lower block
  among equals - in sel[t] (row t `blocks` apart) ascending, npick[t] = blocks. scratch: scratch_floats of it, at least
  q4x_ix_scratch(max_ctx, ratio) (a token's scores; a step's tokens taken in pieces). a token's pick its own: its q,
  the pooled keys, its position.

the MoE (a token's k experts of n_exp: entry e = t k + j its j-th):

q4x_route
  softmax over a token's n_exp logits; its k most probable (the greater first, the lower id among equals) into ids
  [t][j]; their weights w[t][j] = p / (sum of the k p's, at least 6.103515625e-5); rows[e] = t (the token an entry
  reads).

q4x_expert_bounds, q4x_expert_tiles
  a step's n picks (ids: n_tok x k, token t's slots t k ..) as mm_group's tables, so each expert picked is read once for
  up to 128 of its tokens: the picks sorted by expert, then pick (stable) - where[pick] its place; each expert's slots
  its places packed (from its first, rounded up to whole tiles of MM_TILE: gidx the token, hidx the place, -1 past
  them); its places in parts of at most 128, an entry each, in the run of its tiles (1 to 16 tokens: run 0, to 32: 1, to
  64: 2, to 128: 3), each run's entries in expert order from bounds.first[r]: cnt[e] its tokens, xg / xd its first slot
  times dim / ff (halves: its tiles of the x16), yg / yd its first place times ff / dim (y's rows in place order), each
  tensor's matrix base[i] + expert bytes[i] - or, tab[i] given, tab[i][expert]: the experts wherever a membrane put
  them, base[i] and bytes[i] then not read. a run's entries past its live ones cnt 0, to its bound (q4x_expert_bounds:
  min(n, n_exp), min(n / 17, n_exp), min(n / 33, n_exp), n / 65), the slots past the live ones -1, to n + 15 min(n,
  n_exp) - the launches' and the tables'. a launch a run (mm_group, max_cnt 16 << r): a part's slab decoded once for its
  tiles. which picks share a part changes no bit: mm's tokens are their own.

q4x_swiglu
  y[i] = silu(g[i]) u[i].

q4x_swiglu_rows
  the experts' activation straight into the down's f16 (x16, slots rows of ff, mm's tiles): slot s's column c
  silu(g[r][c]) u[r][c] for its row r = idx[s] (-1: zero), rounded as mm_x16_rows rounds - q4x_swiglu then
  mm_x16_rows's bytes, without the F32 between them (overflow set past f16's range). ff a multiple of 16.

q4x_moe_sum
  out[t][d] = (sum over j, in order, of w[t][j] y[where[t k + j]][d]) + sigmoid(shared_logit[t]) shared[t][d]: the
  experts' weighted sum and the shared expert, gated.

the n-gram table (PLE):

q4x_rows
  out[i][] = row rows[i] of the table, decoded (row_values of the type's values, row_bytes apart): a token's heads'
  rows, one after another (its embedding: heads x row_values) - or a token's row of token_embd. Q5_1, Q8_0, Q4_K,
  Q5_K, Q6_K, IQ4_NL, BF16.

q4x_ple_gate
  key, query: [t][s][dim], each normed a stream already. s_ts = (sum over d, in order, of key[t][s][d] query[t][s][d])
  / sqrt(dim); gate[t][s] = sigmoid(sgn(s_ts) sqrt(max(|s_ts|, 1e-6))); gated[t][s][d] = value[t][d] gate[t][s].

q4x_add2
  h[i] += a[i] + b[i] (a + b first, as llama.cpp adds them).

q4x_streams
  h[t][s][d] = x[t][d] for every stream s: the residual a token starts with, its embedding in each.
*/
