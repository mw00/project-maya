/* SPDX-License-Identifier: MIT */
#ifndef GL_GPU_INK2_OPS_H
#define GL_GPU_INK2_OPS_H

#include "q4x_ops.h" /* (Q4xExpertTiles: ink2_moe_prep's tables) */
#include <stdbool.h>
#include <stdint.h>

#include "attn_core.h"
#include "ops.h"

/* Inkling-2-Small's own steps (DESIGN.md, "the forward, op by op"), F32 on the GPU, queued on `stream`: each held to
   transformers' own module (tools/convert/ink2_cases.py's files) */

#define INK2_MAX_TAPS 8   /* a short conv's taps at most (Inkling's 4) */
#define INK2_MAX_RES 16   /* attn_res's states a token at most (its blocks, then the partial one: Inkling's <= 9) */
#define INK2_MAX_QUERIES 4 /* attn_res's queries at once (a full layer's q, k, v; a loop's: q, k, v, the MoE's) */
#define INK2_RES_SPLIT_TOKENS 64 /* attn_res's steps of at most these split (its scratch's) */
#define INK2_RES_SCRATCH (INK2_RES_SPLIT_TOKENS * (1 + INK2_MAX_QUERIES) * INK2_MAX_RES) /* its floats */

/* a whole membrane's MoE tables' scales (q4x_expert_tiles the rest): n picks (ids, their weights w, their places
   where), scale [gate, up, down][n_exp] - sg[place], su[place] the pick's expert's gate and up scales, a[pick] its
   weight times the down's; picks[expert] counted (a layer's n_exp counters) */
/* a decode's or a verify's MoE preparation in one launch: ops_router_scored (sigmoid) of the n_tok tokens' logits into
   idx / w, q4x_expert_tiles of their n_tok x k picks into t, ink2_moe_scales of them - the same functions those run,
   so the same bits. false past q4x_expert_tiles' inline placing (n_tok x k > 256: the three launches then) */
bool ink2_moe_prep(const float *logits, const float *bias, uint32_t n_exp, uint32_t k, float route_scale, uint32_t n_tok,
                   int32_t *idx, float *w, uint32_t dim, uint32_t ff, const Q4xExpertTiles *t, const float *scale,
                   float *sg, float *su, float *a, uint32_t *picks, void *stream);
#define INK2_MOE_PREP_PICKS 256   /* ink2_moe_prep's most picks (n_tok x k): q4x_expert_tiles' inline placing */
#define INK2_MOE_PREP_EXPERTS 256u /* ink2_moe_prep's most experts: single-wave router LDS layout */
bool ink2_moe_scales(const int32_t *ids, const float *w, const int32_t *where, const float *scale, uint32_t n_exp,
                     uint32_t n, float *sg, float *su, float *a, uint32_t *picks, void *stream);
/* a loop's control of a core layer's input x by its message m: out = x - tanh(forget) x + tanh(gain) m, n values
   (gain and forget their matrices of the gate, pre-tanh); out may be x */
bool ink2_loop_ctrl(const float *x, const float *m, const float *gain, const float *forget, uint64_t n, float *out,
                    void *stream);
/* several controls of n values each in one launch (a decode's q, k and v): each part ink2_loop_ctrl's, its bits */
#define INK2_LOOP_CTRL_PARTS 4
bool ink2_loop_ctrl_many(const OpsCtrl *parts, uint32_t count, uint64_t n, void *stream);
bool ink2_swiglu(const float *g, const float *u, uint32_t n, float gcap, float ucap, uint32_t n_tok, float *h,
                 void *stream);
bool ink2_swiglu_rows(const float *g, const float *u, const float *sg, const float *su, uint32_t n, float gcap,
                      float ucap, uint32_t rows, float *h, void *stream);
bool ink2_swiglu_x16(const float *g, const float *u, const float *sg, const float *su, uint32_t n, float gcap,
                     float ucap, const int32_t *idx, uint32_t slots, void *x16, int32_t *overflow, void *stream);
bool ink2_moe_sum(float *y, const float *x, const float *a, const int32_t *row, uint32_t k, uint32_t n_tok,
                  uint32_t dim, void *stream);
bool ink2_gram(const float *x, uint32_t n_tok, uint32_t dim, float *h, void *stream);
bool ink2_conv(const float *x, uint32_t n_tok, uint32_t ch, uint32_t taps, const float *w, const float *hist,
               float res, float scale, float *y, void *stream);
bool ink2_conv_dyn(const float *x, uint32_t n_tok, uint32_t ch, uint32_t taps, uint32_t heads, const float *w,
                   const float *dyn, const float *hist, float res, float scale, float *y, void *stream);
bool ink2_conv_keep(const float *x, uint32_t n_tok, uint32_t ch, uint32_t taps, const float *w, const float *hist,
                    float res, float scale, const float *add, float *y, float *keep, void *stream);
bool ink2_moe_conv(const float *x, const float *a, const int32_t *row, uint32_t k, uint32_t n_tok, uint32_t ch,
                   uint32_t taps, const float *w, const float *hist, float res, float scale, const float *add, float *y,
                   float *keep, void *stream);
bool ink2_conv_dyn_keep(const float *x, uint32_t n_tok, uint32_t ch, uint32_t taps, uint32_t heads, const float *w,
                        const float *dyn, const float *hist, float res, float scale, float *y, float *keep,
                        void *stream);
bool ink2_attn_res(const float *query, uint32_t queries, const float *blocks, uint32_t n_blocks, uint32_t b_stride,
                   const float *partial, uint32_t n_tok, uint32_t dim, float eps, float scale, float *out, float *scratch,
                   void *stream);
bool ink2_axpy(float *y, const float *x, uint64_t n, float a, void *stream);
/* fused LM-head row slice [rows][VR] -> [rows][V] + softcap(cap * tanh(x / cap)) in one launch */
bool ink2_softcap_slice(float *dst, const float *src, uint32_t V, uint32_t VR, uint32_t rows, float cap, void *stream);
#define INK2_MAX_HEAD 128   /* attention's head dim at most (Inkling's 128) */
#define INK2_MAX_EXTENT 1024 /* the relative bias's extent at most (Inkling's 1,024) */
#define INK2_MAX_REL 32      /* a head's relative states at most (Inkling's 16) */
typedef struct Ink2Tau
{
  uint32_t pos0;     /* the step's first token's position */
  float alpha, floor; /* 1 + alpha ln(max(1, (pos + 1) / floor)); alpha 0: none (a sliding layer's) */
} Ink2Tau;
bool ink2_clip_rows(float *x, uint32_t n_tok, uint32_t per_tok, uint32_t dim, const float *w, float clip, Ink2Tau tau,
                    void *stream);
typedef struct Ink2Attn
{
  uint32_t heads, kv_heads, head_dim, d_rel, extent;
  uint32_t window; /* the keys a token sees, itself the last (0: every one before it) */
  float scaling;
} Ink2Attn;
bool ink2_attn(const Ink2Attn *a, const float *q, const float *rel, const float *sink, const float *gate,
               uint32_t n_tok, const float *k, const float *v, uint32_t n_keys, const float *rel_proj, float *out,
               void *stream);
bool ink2_to_f16(const float *x, uint64_t n, uint16_t *y, void *stream);
#define INK2_KV8_BLOCK ATTN_KV8_BLOCK   /* a Q8 record's values a scale (Q8_0's): the attention core's records */
#define INK2_KV8_RECORD ATTN_KV8_RECORD /* a head's row: its int8s, f16 scales */
bool ink2_to_kv8(const float *x, uint64_t rows, uint8_t *y, void *stream);
#define INK2_KV5_RECORD ATTN_KV5_RECORD /* nibbles, fifth bits, scales */
bool ink2_to_kv5(const float *x, uint64_t rows, uint8_t *y, void *stream);
typedef struct Ink2PrepKv
{
  const float *x, *w, *dyn, *hist; /* the projection's rows, the conv's weights (dyn NULL: the static conv's), the
                                      conv tail's last taps - 1 rows (NULL: zeros) */
  float *y, *keep;                 /* the conv's rows clipped (k) or normed (v); x's rows copied (NULL: none) */
  void *store;                     /* the cache's next n_tok rows */
} Ink2PrepKv;
typedef struct Ink2Prep
{
  uint32_t n_tok, heads, kv_heads, head_dim, d_rel, taps;
  float *q, *rel;           /* clipped in place */
  const float *q_w, *rel_w; /* their clips' weights */
  float q_clip, rel_clip, k_clip, eps, conv_res, conv_scale;
  Ink2Tau tau;  /* q's and rel's */
  bool records; /* the stores keys Q8, values Q5 records (a full layer's); else f16 (a window's) */
  bool v8;      /* with records, the values Q8 records too, not Q5 */
  Ink2PrepKv k, v;
  const int32_t *block_table; /* NULL: contiguous stores at offset 0; else paged pool indexed by (tau.pos0 + t) / page_size */
  uint32_t page_size;         /* 0 when contiguous; else power of two rows per physical page */
} Ink2Prep;
#define INK2_RUNS_MAX 16

typedef struct Ink2ConvRun
{
  const float *x, *hist, *add;
  float *y, *keep;
  uint32_t n_tok;
} Ink2ConvRun;
bool ink2_conv_keep_runs(const Ink2ConvRun *runs, uint32_t n_runs, uint32_t ch, uint32_t taps, const float *w,
                         float res, float scale, void *stream);

typedef struct Ink2MoeConvRun
{
  const float *a;
  const int32_t *row;
  const float *hist, *add;
  float *y, *keep;
  uint32_t n_tok;
} Ink2MoeConvRun;
bool ink2_moe_conv_runs(const float *x, uint32_t k, const Ink2MoeConvRun *runs, uint32_t n_runs, uint32_t ch,
                        uint32_t taps, const float *w, float res, float scale, void *stream);

typedef struct Ink2PrepShared
{
  uint32_t heads, kv_heads, head_dim, d_rel, taps;
  const float *q_w, *rel_w, *kw, *vw;
  float q_clip, rel_clip, k_clip, eps, conv_res, conv_scale, alpha, floor;
  bool records, v8;
  uint32_t page_size; /* 0: contiguous; else power of two rows per physical page */
} Ink2PrepShared;
typedef struct Ink2PrepRun
{
  uint32_t n_tok, pos0;
  float *q, *rel;
  const float *kx, *kdyn, *khist, *vx, *vdyn, *vhist;
  float *ky, *kkeep, *vy, *vkeep;
  void *kstore, *vstore;
  const int32_t *block_table; /* NULL when page_size == 0; else device page table */
} Ink2PrepRun;
bool ink2_attn_prep_runs(const Ink2PrepShared *sh, const Ink2PrepRun *runs, uint32_t n_runs, void *stream);

bool ink2_attn_prep(const Ink2Prep *p, void *stream);

/* the drafter's (kernels/ink2_mtp.hip; src/ink2/hip_ink2_draft.c) */
bool ink2_mtp_mix(const float *taps, uint32_t n_taps, const float *alpha, uint32_t n, uint32_t dim, float *out,
                  void *stream);
bool ink2_mtp_mix_ptrs(const float *const *taps, uint32_t lanes, uint32_t n_taps, const float *alpha, uint32_t dim,
                       float *out, void *stream);
bool ink2_mtp_fill_mask(float *x, const float *mask, uint32_t lanes, uint32_t block, uint32_t dim, void *stream);
bool ink2_mtp_pack_hf(const float *nrm, const float *f_rnn, uint32_t lanes, uint32_t block, uint32_t steps,
                      uint32_t dim, float *hf, float *head_in, void *stream);
bool ink2_mtp_pack_hf_x16(const float *nrm, const float *f_rnn, uint32_t lanes, uint32_t block, uint32_t steps,
                          uint32_t dim, float *hf, float *head_in, void *x16, int32_t *overflow, void *stream);
bool ink2_mtp_kv_put(uint16_t *ring, uint32_t ring_rows, const float *x, uint32_t n, uint32_t row, int32_t pos0,
                     void *stream);
bool ink2_mtp_kv_put_paged(uint16_t *pool, const int32_t *block_table, uint32_t page_size, const float *x, uint32_t n,
                           uint32_t row, int32_t pos0, void *stream);
typedef struct Ink2MtpPagedRun
{
  uint16_t *kpool, *vpool;
  const int32_t *block_table;
  uint32_t t0, n;
  int32_t pos0;
} Ink2MtpPagedRun;
#define INK2_MTP_STEP_MAX_RANK 1024u /* markov_step_many LDS cap (2 * rank floats) */
#define INK2_MTP_FOLD_MAX_RANK 512u  /* fold_pick_many LDS cap (lanes * rank floats) */
bool ink2_mtp_k_rms_rope_paged_runs(const Ink2MtpPagedRun *runs, uint32_t n_runs, uint32_t page_size, const float *k,
                                    const float *v, uint32_t kv_heads, uint32_t kv_stride, const float *wk, float eps,
                                    float rope_base, int32_t *overflow, void *stream);
bool ink2_mtp_markov_in(const float *state, const uint16_t *w1, const int32_t *prev, uint32_t rank, float *vec,
                        void *stream);
bool ink2_mtp_markov_in_many(const float *state, const uint16_t *w1, const int32_t *prev, uint32_t prev_stride,
                             uint32_t lanes, uint32_t rank, float *vec, void *stream);
bool ink2_mtp_markov_gru(const float *p, const float *inv, const float *bias, uint32_t rank, float *state,
                         float *latent, void *stream);
bool ink2_mtp_markov_gru_many(const float *p, const float *inv, uint32_t inv_stride, const float *bias, uint32_t lanes,
                              uint32_t rank, float *state, float *latent, void *stream);
bool ink2_mtp_markov_step_many(const float *state_in, const uint16_t *w1, const int32_t *prev, uint32_t prev_stride,
                               const float *w_sp, const float *inv, uint32_t inv_stride, const float *bias,
                               uint32_t lanes, uint32_t rank, float *state_out, float *latent, void *stream);
uint64_t ink2_mtp_pick_scratch(void);
bool ink2_mtp_markov_pick(const float *base, const float *corr, const float *fold_b, float cap, uint32_t n,
                          float *scratch, int32_t *id, float *p, void *stream);
bool ink2_mtp_markov_pick_many(const float *base, uint32_t base_stride, const float *corr, uint32_t corr_stride,
                               const float *fold_b, float cap, uint32_t n, uint32_t lanes, float *scratch, int32_t *id,
                               uint32_t id_stride, float *p, uint32_t p_stride, void *stream);
bool ink2_mtp_fold_pick_many(const void *fold_q8, const float *latent, uint32_t rank, const float *base,
                             uint32_t base_stride, const float *fold_b, float cap, uint32_t n, uint32_t lanes,
                             float *scratch, int32_t *id, uint32_t id_stride, float *p, uint32_t p_stride,
                             void *stream);
bool ink2_transpose_q8_0(const float *in, uint32_t rows, uint32_t cols, void *out, void *stream);

#endif

/*
ink2_swiglu
  h = gcap tanh(g / gcap) sigmoid(g) . ucap tanh(u / ucap) for n_tok rows of n (the experts' softcapped SwiGLU: 4 and
  25) - sigmoid of the raw gate, not the capped one.

ink2_swiglu_rows
  ink2_swiglu over rows of n with row r's gate times sg[r] and its up times su[r] first (each pick's expert's scales:
  ops_scale then ink2_swiglu, the same bits).

ink2_swiglu_x16
  ink2_swiglu_rows's values straight to f16 as mm_x16_rows puts them: slot s the row idx[s] (-1: zeros) of the rows
  of n (n a multiple of MM_TILE), its values past f16 flagged in overflow - the two launches' bytes in one.

ink2_moe_sum
  y[t] = the sum of a[t k + s] x[row[t k + s]] over a token's k slots in order, from zero - ink2_axpy after a zeroed
  y, slot after slot: the same bits.

ink2_gram
  h [dim][dim] += x^T x over n_tok rows of x [n_tok][dim]: a calibration's sums for GPTQ (ink2_run's HESS=).

ink2_conv
  the static short conv: y[t] = (sum_j w[c, j] x'[t + j] + res x[t]) scale over channels c (rows of ch), x' the taps - 1
  rows of hist (the sequence's last inputs, the oldest first; zeros for a new one) then x - tap taps - 1 the current
  token. the checkpoint's weights: res 1, scale 1 / sqrt(taps + 1); llama.cpp's (unsloth's GGUFs) fold both into them -
  (w + 1 at the current tap) / sqrt(taps + 1) - res 0, scale 1. w [ch][taps] (GGUF ne taps, ch).

ink2_conv_dyn
  a full layer's k / v conv: y[t] = (sum_j (w[j, c] + dyn[t, h(c) taps + j]) x'[t + taps - 1 - j] + res x[t]) scale -
  tap 0 the current token, w [taps][ch] (ne ch, taps), dyn [n_tok][heads taps] (a head's taps a token, h(c) = c / (ch /
  heads)). the checkpoint's: res 1, scale 1 / sqrt(2 taps + 1); llama.cpp's fold them into the static weights ((w + 1 at
  tap 0) / 3, stored [ch][taps] with tap 0 last) and the per-token ones (dyn / 3): res 0, scale 1.

ink2_conv_keep, ink2_conv_dyn_keep
  ink2_conv's and ink2_conv_dyn's y, and x's n_tok rows copied to keep as they are read (a tail's next rows: not
  hist's; NULL none) - the copy's launch saved. ink2_conv_keep's add (NULL: none): y = add + the conv, ink2_axpy's
  sum of the two (a residual's; add may be y) - the axpy's launch saved.

ink2_moe_conv
  ink2_conv_keep on ink2_moe_sum's rows (x, a, row, k as its), the sums never stored: each computed where the conv
  reads it, keep their copy - the two launches' bits in one.

ink2_attn_res
  the attention residual: a token's states (n_blocks rows of blocks [n_tok][b_stride][dim], then partial [n_tok][dim])
  each RMS-normalized (no weight, eps); query q (query [queries][dim]) weights them softmax(q . s scale) and out[q][t] =
  their weighted sum ([queries][n_tok][dim]). n_blocks + 1 <= INK2_MAX_RES, queries <= INK2_MAX_QUERIES, n_blocks <=
  b_stride (the buffer's blocks a token: the block states so far, its room for more). scratch (INK2_RES_SCRATCH floats,
  or NULL): a step of at most INK2_RES_SPLIT_TOKENS a block a sum, not a block a token - the same bits.

ink2_axpy
  y += a x - a routed expert's weighted sum.

ink2_softcap_slice
  dst[r][c] = cap tanh(src[r][c] / cap) for r in 0 .. rows, c in 0 .. V (src row stride VR >= V): fuses the LM head's
  vocab-slice copy and ops_softcap into one launch, the same bits.

ink2_clip_rows
  attention's rows before it, in place: n_tok tokens of per_tok rows of dim (row j of a token its head j's) - each
  times w[j][dim] (NULL: none), then L2-clipped to clip (x min(1, clip / (|x| + 1e-6)); 0: not), then times tau(pos)
  (a full layer's q and relative states). q (w q_clip, clip qk_l2_clip, tau), k (no w, clip, no tau), the relative
  states (w rel_clip, clip rel_l2_clip, tau); v is ops_rms with no weight.

ink2_attn
  the attention of n_tok tokens - q [n_tok][heads][head_dim], rel [n_tok][heads][d_rel] (clipped, tau's), sink
  [n_tok][heads] - over n_keys keys (k, v [n_keys][kv_heads][head_dim]: the step's own the last n_tok; GQA, heads /
  kv_heads a key head): token t is key n_keys - n_tok + t, and sees the keys at distance 0 .. window - 1 before it
  (window 0: all). logits q . k scaling + (rel . rel_proj[:, d] at distance d < extent, else 0), a sink logit of
  its own (value 0), softmax; out [n_tok][heads head_dim] the values' sum, times sigmoid(gate) (gate NULL: ungated).
  rel_proj [d_rel][extent].

ink2_to_f16, ink2_to_kv8, ink2_to_kv5
  the caches' rows the attention core reads (glimmer/gpu/attn_core.h: ATTN_ROWS_F16, _KV8, _KV5): f16 (IEEE half bits in
  uint16_t); Q8 records - F32 rows of INK2_MAX_HEAD (a key's KV heads), each its INK2_MAX_HEAD int8s then a f16 scale
  an INK2_KV8_BLOCK of them (Q8_0's: d = amax / 127, q = round(x / d)); Q5 records - a row's low nibbles (value i at
  byte i / 2, odd i the high one), its fifth bits (byte INK2_MAX_HEAD / 2 + i / 8, bit i % 8), a f16 scale an
  INK2_KV8_BLOCK - d = amax / 15, q = round(x / d) stored q + 16. the core loads a Q8 value as q d rounded to f16, a Q5
  one as (q - 16) d: f16 rows' bits on those values.

ink2_attn_prep
  a layer's attention inputs from its projections, one launch: q's and rel's ink2_clip_rows (q_w, q_clip / rel_w,
  rel_clip, tau); k's conv (ink2_conv_keep, or ink2_conv_dyn_keep given dyn: conv_res, conv_scale), its
  ink2_clip_rows (k_clip, no weight, no tau) and its store; v's conv, ops_rms (no weight, eps) and its store - the
  stores ink2_to_f16, or ink2_to_kv8 (k) and ink2_to_kv5 (v) when records. each value those ops' bits. head_dim
  INK2_MAX_HEAD; q [n_tok][heads][head_dim], rel [n_tok][heads][d_rel], k and v [n_tok][kv_heads head_dim].

ink2_mtp_mix
  out[t] = sum over k of alpha[k] taps[t][k] (taps [n][n_taps][dim]): a drafter layer's mixture of the target's taps
  (softmax(fuse_weight)'s row), before its dflare norm.

ink2_mtp_kv_put
  n rows of x (row values each, F32) into an f16 ring of ring_rows: x's row t at (pos0 + t) % ring_rows.

ink2_mtp_attn
  moved into the attention core (glimmer/gpu/attn_core.h's ATTN_BLOCK_DRAFT: kernels/attn_core_draft.h, its bits) - a
  desc of the ring's f16 rows, slots its rows, the window; a step's keys.key0 the context's first position, own_k /
  own_v the block's

ink2_mtp_markov_in, _gru, _pick
  the Markov head's step (TokenSpeed's sample_block): vec = [state | markov_w1[*prev]] (w1 BF16 [V][rank]); with p =
  rnn_proj's [state | prev] columns . vec and inv its [hidden | features] columns' product (the step's own row): g =
  sigmoid(p + inv + b), state = g state + (1 - g) tanh(.), latent = tanh(.) (gate, candidate, output thirds); the
  step's logits x = cap tanh((base + corr + fold_b) / cap) - the target head's, the fold's correction (lm_head .
  hidden_out: corr = fold . latent) and bias, softcapped - never stored: *id their greatest (the lowest id among
  equals), *p its probability 1 / sum exp(x - max), by slices a block each (scratch: ink2_mtp_pick_scratch's bytes)
  merged in order - the same bits every run.

ink2_transpose_q8_0
  out [cols][rows] = in [rows][cols] as Q8_0 (ggml's reference quantizer: a block of 32's d = amax / 127 as f16, each
  value round(x / d)): the fold's layout for the matvec, half BF16's bytes. false for rows not whole blocks.
*/
