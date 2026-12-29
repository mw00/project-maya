/* SPDX-License-Identifier: MIT */
#ifndef OPS_H
#define OPS_H

#include <stdbool.h>
#include <stdint.h>

#define OPS_MAX_HC 8
#define OPS_MAX_WINDOW 1024
#define OPS_MAX_EXPERTS 1024
#define OPS_MAX_TOPK 16
#define OPS_MAX_SELECT 1024
#define OPS_MAX_RATIO 16
#define OPS_MAX_KV_DIM 1024 /* ops_kv_finish's row, in a block's LDS (ds1017's: 512) */
#define OPS_ATTN_ROW(keys) (((keys) + 3) / 4 * 4) /* a score row: the keys, to a float4 */
/* the latent core's scores (attn_core.h's FP8 rows): n_tok tokens of heads heads, a row a head, then a denominator a head */
#define OPS_ATTN_SCRATCH(n_tok, heads, keys) ((uint64_t)(n_tok) * (heads) * (OPS_ATTN_ROW(keys) + 1))

bool ops_embed(uint32_t type, const void *table, uint32_t dim, const int32_t *ids, uint32_t n_tok, uint32_t hc,
               float *h, void *stream);
bool ops_rms(const float *x, uint32_t n, uint32_t x_stride, const float *w, float eps, uint32_t rows, float *y,
             uint32_t y_stride, void *stream);
bool ops_rms_ptrs(const float *const *xs, uint32_t rows, uint32_t n, const float *w, float eps, float *y,
                  uint32_t y_stride, void *stream);
/* a block's post-norm into the residual and the next norm, one launch: y's rows normed (w_post), added to h's, then
   h's normed (w_next) into xn - ops_rms, ops_add and ops_rms in turn, their bits; w_next NULL: no next norm (xn
   untouched); w_post NULL: no post-norm, y added as it is (MiniCPM5's: pre-norm blocks alone). y, h and xn dim floats a row (OPS_RMS_ADD_MAX_DIM at most), rows apart; y overwritten with its normed rows */
#define OPS_RMS_ADD_MAX_DIM 7168 /* ops_rms_add_rms's widest row: 28 values a thread of 256 (held in registers; covers Muse D=6656) */
bool ops_rms_add_rms(float *h, float *y, const float *w_post, const float *w_next, float eps, uint32_t dim, uint32_t rows,
                     float *xn, void *stream);
/* ops_rms_add_rms[_x16], optionally copying each updated h row into tap_dst + r * tap_stride (0-ULP fused tap) */
bool ops_rms_add_rms_tap(float *h, float *y, const float *w_post, const float *w_next, float eps, uint32_t dim,
                         uint32_t rows, float *xn, float *tap_dst, uint32_t tap_stride, void *stream);
/* ops_rms_add_rms, writing beside (or instead of, when xn is NULL) xn the tiled f16 mm_x16_whole would make of it
   (rows past `rows` to a whole tile zeroed; *overflow set past f16) when w_next and x16 are non-NULL */
bool ops_rms_add_rms_x16(float *h, float *y, const float *w_post, const float *w_next, float eps, uint32_t dim,
                         uint32_t rows, float *xn, void *x16, int32_t *overflow, void *stream);
bool ops_rms_add_rms_x16_tap(float *h, float *y, const float *w_post, const float *w_next, float eps, uint32_t dim,
                             uint32_t rows, float *xn, void *x16, int32_t *overflow, float *tap_dst,
                             uint32_t tap_stride, void *stream);
/* ops_rms_add_rms, writing beside xn the int8 blocks q8_round(xn) would make (lane.h's contract, dim % 32 == 0) */
bool ops_rms_add_rms_q8(float *h, float *y, const float *w_post, const float *w_next, float eps, uint32_t dim,
                        uint32_t rows, float *xn, int8_t *xq, float *xqd, void *stream);
/* ops_rms_add_rms writing BOTH tiled f16 (x16) and int8 blocks (xq/xqd) in one launch (0-ULP exact with both) */
bool ops_rms_add_rms_x16_q8(float *h, float *y, const float *w_post, const float *w_next, float eps, uint32_t dim,
                            uint32_t rows, float *xn, void *x16, int32_t *overflow, int8_t *xq, float *xqd,
                            void *stream);
bool ops_rms_x16(const float *x, uint32_t n, uint32_t x_stride, const float *w, float eps, uint32_t rows, float *y,
                 uint32_t y_stride, void *x16, int32_t *overflow, void *stream);
/* Inkling's loop control then a norm in one launch: row t's values out = x - tanh(forget) x + tanh(gain) m
   (ink2_loop_ctrl's expression; out may be x), then ops_rms_x16 of out - each part's bits; rows of n values */
typedef struct OpsCtrl
{
  const float *x, *m, *gain, *forget;
  float *out;
} OpsCtrl;
bool ops_rms_x16_ctrl(const OpsCtrl *c, uint32_t n, const float *w, float eps, uint32_t rows, float *y, uint32_t ys,
                      void *x16, int32_t *overflow, void *stream);
/* ops_rms_x16 into columns c0 .. c0 + n of an xts-wide x16 (two norms side by side, one matrix's input: Inkling's
   loop controls); c0 and n multiples of 16 */
bool ops_rms_x16_at(const float *x, uint32_t n, uint32_t x_stride, const float *w, float eps, uint32_t rows, float *y,
                    uint32_t y_stride, void *x16, uint32_t xts, uint32_t c0, int32_t *overflow, void *stream);
/* several ops_rms_x16_at in one launch (a decode's norms of a layer: one launch, not one a norm): each part its x
   (rows x_stride apart) normed (times w; NULL none) into y and into columns c0 .. c0 + n of its xts-wide x16 - every
   value ops_rms_x16_at's bits. at most OPS_RMS_MANY parts, one n, eps and rows */
#define OPS_RMS_MANY 8
typedef struct OpsRmsPart
{
  const float *x, *w;
  float *y;      /* or NULL (ops_rms_x16_many): the f16 alone, for a reader of x16 only */
  void *x16;
  uint32_t x_stride, y_stride, xts, c0;
} OpsRmsPart;
bool ops_rms_x16_many(const OpsRmsPart *parts, uint32_t count, uint32_t n, float eps, uint32_t rows,
                      int32_t *overflow, void *stream);
/* ops_rms_x16_many with per-part loop control (OpsCtrl; out may be NULL to skip writing F32 intermediate):
   each part computes ink2_loop_ctrl then ops_rms_x16_at in one launch - exact bits of both. */
bool ops_rms_x16_ctrl_many(const OpsCtrl *ctrls, const OpsRmsPart *parts, uint32_t count, uint32_t n, float eps,
                           uint32_t rows, int32_t *overflow, void *stream);
#define OPS_HC_PARTS 64
bool ops_hc_dot(const float *fn, const float *h, uint32_t hc, uint32_t dim, uint32_t n_tok, float *partial,
                void *stream);
bool ops_hc_mix(const float *partial, const float *scale, const float *base, uint32_t hc, uint32_t dim, float eps,
                float hc_eps, uint32_t iters, uint32_t n_tok, float *pre, float *post, float *comb, void *stream);
bool ops_hc_pre_rms(const float *h, const float *pre, uint32_t hc, uint32_t dim, const float *w, float eps,
                    uint32_t n_tok, float *x, void *stream);
bool ops_hc_pre_rms_x16(const float *h, const float *pre, uint32_t hc, uint32_t dim, const float *w, float eps,
                        uint32_t n_tok, float *x, void *x16, int32_t *overflow, void *stream);
bool ops_hc_pre(const float *h, const float *pre, uint32_t hc, uint32_t dim, uint32_t n_tok, float *x, void *stream);
bool ops_hc_mean(const float *h, uint32_t hc, uint32_t dim, uint32_t n_tok, float *out, uint32_t out_stride,
                 void *stream);
bool ops_hc_post(const float *y, const float *res, const float *post, const float *comb, uint32_t hc, uint32_t dim,
                 uint32_t n_tok, float *out, void *stream);
bool ops_hc_post_dot(const float *y, const float *res, const float *post, const float *comb, uint32_t hc, uint32_t dim,
                     uint32_t n_tok, float *out, const float *fn, float *partial, void *stream);
bool ops_hc_mix_pre_rms(const float *partial, const float *scale, const float *base, uint32_t hc, uint32_t dim,
                        float eps, float hc_eps, uint32_t iters, uint32_t n_tok, float *mpre, float *post, float *comb,
                        const float *h, const float *pre, const float *w, float *x, void *x16, int32_t *overflow,
                        int8_t *q8, float *q8d, void *stream);
bool ops_rope(float *x, uint32_t heads, uint32_t head_dim, uint32_t rope_dim, uint32_t stride, const float *freqs,
              const int32_t *pos, bool inverse, uint32_t n_tok, void *stream);
bool ops_fp8_round(float *x, uint64_t n, void *packed, uint32_t dim, void *stream);
bool ops_kv_finish(float *kv, uint32_t head_dim, const float *w, float eps, uint32_t rope_dim, const float *freqs,
                   const int32_t *pos, void *ring, uint32_t slots, float *q, uint32_t q_heads, uint32_t n_tok,
                   void *stream);
#define OPS_RUNS_MAX 16
typedef struct OpsKvFinishRun
{
  float *kv;
  const int32_t *pos;
  void *ring;
  float *q;
  uint32_t n_tok;
} OpsKvFinishRun;
bool ops_kv_finish_runs(const OpsKvFinishRun *runs, uint32_t n_runs, uint32_t head_dim, const float *w, float eps,
                        uint32_t rope_dim, const float *freqs, uint32_t slots, uint32_t q_heads, void *stream);
bool ops_fp4_round(float *x, uint64_t n, uint32_t block, bool e4m3_scale, void *packed, uint32_t dim, void *stream);
bool ops_rms_rope_fp4(const float *x, uint32_t dim, const float *w, float eps, uint32_t rope_dim, const float *freqs,
                      const int32_t *pos, uint32_t block, bool e4m3_scale, uint32_t n_tok, void *packed, void *stream);
bool ops_rope_fp4(float *x, uint32_t heads, uint32_t head_dim, uint32_t rope_dim, const float *freqs,
                  const int32_t *pos, uint32_t n_tok, void *stream);
bool ops_kv_pack(uint32_t fmt, const float *src, uint64_t rows, uint32_t dim, void *dst, void *stream);
bool ops_kv_unpack(uint32_t fmt, const void *src, uint64_t rows, uint32_t dim, float *dst, void *stream);
bool ops_kv_unpack_paged(uint32_t fmt, const void *src, uint64_t rows, uint32_t dim, const int32_t *block_table,
                         uint32_t page_rows, float *dst, void *stream);
bool ops_round_bf16(float *x, uint64_t n, void *stream);
bool ops_engram_gate(float *h, const float *kv, const float *gate, uint32_t hc, uint32_t dim, float eps,
                     uint32_t n_tok, void *stream);
bool ops_compress(const float *kvc, const float *sc, uint32_t slots, const int32_t *pos, uint32_t ratio, uint32_t dim,
                  uint32_t n_tok, float *out, void *stream);
typedef struct OpsCompressRun
{
  const float *kvc, *sc;
  const int32_t *pos;
  float *out;
  uint32_t n_tok;
} OpsCompressRun;
bool ops_compress_runs(const OpsCompressRun *runs, uint32_t n_runs, uint32_t slots, uint32_t ratio, uint32_t dim,
                       void *stream);
bool ops_put_rows(void *dst, uint32_t slots, const void *src, const int32_t *pos, uint32_t every, uint32_t fmt,
                  uint32_t dim, uint32_t n_tok, void *stream);
bool ops_put_rows_paged(void *dst, const int32_t *block_table, uint32_t page_rows, const void *src, const int32_t *pos,
                        uint32_t every, uint32_t fmt, uint32_t dim, uint32_t n_tok, void *stream);
typedef struct OpsPutRun
{
  void *dst;
  const void *src;
  const int32_t *pos;
  uint32_t n_tok;
  const int32_t *block_table; /* NULL: contiguous/ring (modulo slots) */
  uint32_t page_rows;         /* power-of-2 compressed rows/page when block_table != NULL (slots must be 0) */
} OpsPutRun;
bool ops_put_rows_runs(const OpsPutRun *runs, uint32_t n_runs, uint32_t slots, uint32_t every, uint32_t fmt,
                       uint32_t dim, void *stream);
bool ops_index_score(const float *q, const void *keys, uint32_t keys_fmt, const float *w, const int32_t *pos,
                     uint32_t ratio,
                     uint32_t max_n, uint32_t heads, uint32_t head_dim, uint32_t n_tok, float *score, uint32_t stride,
                     void *stream);
bool ops_index_score_fp4(const float *q, const void *keys, const float *w, const int32_t *pos, uint32_t ratio,
                         uint32_t max_n, uint32_t heads, uint32_t head_dim, uint32_t n_tok, float *score,
                         uint32_t stride, uint32_t *fallbacks, void *stream);
bool ops_index_score_fp4_paged(const float *q, const void *keys, const float *w, const int32_t *pos, uint32_t ratio,
                               uint32_t max_n, uint32_t heads, uint32_t head_dim, uint32_t n_tok, float *score,
                               uint32_t stride, uint32_t *fallbacks, const int32_t *block_table, uint32_t page_rows,
                               void *stream);
bool ops_index_score_dot4(const float *q, const void *keys, const float *w, const int32_t *pos, uint32_t ratio,
                          uint32_t max_n, uint32_t heads, uint32_t head_dim, uint32_t n_tok, float *score,
                          uint32_t stride, uint32_t *fallbacks, void *stream);
bool ops_index_score_dot4_paged(const float *q, const void *keys, const float *w, const int32_t *pos, uint32_t ratio,
                                uint32_t max_n, uint32_t heads, uint32_t head_dim, uint32_t n_tok, float *score,
                                uint32_t stride, uint32_t *fallbacks, const int32_t *block_table, uint32_t page_rows,
                                void *stream);
void ops_index_score_dot4_four(bool on);
bool ops_index_score_rows(const float *q, const void *keys, uint32_t keys_fmt, const float *w, const int32_t *pos,
                          uint32_t ratio, const uint32_t *list, const uint32_t *n_list, uint32_t list_stride,
                          uint32_t block, uint32_t heads, uint32_t head_dim, uint32_t n_tok, float *score,
                          uint32_t stride, void *stream);
bool ops_index_score_rows_paged(const float *q, const void *keys, uint32_t keys_fmt, const float *w, const int32_t *pos,
                                uint32_t ratio, const uint32_t *list, const uint32_t *n_list, uint32_t list_stride,
                                uint32_t block, uint32_t heads, uint32_t head_dim, uint32_t n_tok, float *score,
                                uint32_t stride, const int32_t *block_table, uint32_t page_rows, void *stream);
typedef struct OpsIndexRun
{
  const float *q;
  const void *keys;
  const float *w;
  const int32_t *pos;
  const uint32_t *list, *n_list;
  float *score;
  uint32_t n_tok, max_n;
  const int32_t *block_table; /* NULL: contiguous keys */
  uint32_t page_rows;         /* power-of-2 compressed rows/page when block_table != NULL */
} OpsIndexRun;
bool ops_index_score_dot4_runs(const OpsIndexRun *runs, uint32_t n_runs, uint32_t ratio, uint32_t heads,
                               uint32_t head_dim, uint32_t stride, uint32_t *fallbacks, void *stream);
bool ops_index_score_rows_runs(const OpsIndexRun *runs, uint32_t n_runs, uint32_t keys_fmt, uint32_t ratio,
                               uint32_t list_stride, uint32_t block, uint32_t heads, uint32_t head_dim,
                               uint32_t stride, void *stream);
bool ops_cand_list(const uint32_t *bits, uint32_t words, uint32_t n_tok, uint32_t *list, uint32_t list_stride,
                   uint32_t *n_list, void *stream);
uint64_t ops_select_scratch(uint32_t n_tok, uint32_t k);
bool ops_select_chunked(uint32_t n_tok, uint32_t max_items, uint32_t k);
bool ops_iota_sel(const int32_t *pos, uint32_t ratio, uint32_t n_tok, int32_t *sel, uint32_t sel_stride, int32_t *n_sel,
                  void *stream);
bool ops_topk(const float *score, uint32_t stride, const int32_t *pos, uint32_t ratio, uint32_t k, const uint32_t *keep,
              uint32_t block, uint32_t keep_words, uint32_t n_tok, int32_t *sel, uint32_t sel_stride, int32_t *n_sel,
              void *scratch, uint64_t scratch_bytes, void *stream);
bool ops_topk_rows(const float *score, uint32_t stride, const int32_t *pos, uint32_t ratio, uint32_t k,
                   const uint32_t *list, const uint32_t *n_list, uint32_t list_stride, uint32_t block, uint32_t n_tok,
                   int32_t *sel, uint32_t sel_stride, int32_t *n_sel, void *stream);
bool ops_cand_blocks(const float *score, uint32_t stride, const int32_t *pos, uint32_t ratio, uint32_t block,
                     uint32_t topk_blocks, uint32_t n_tok, uint32_t *keep, uint32_t keep_words, void *scratch,
                     uint64_t scratch_bytes, void *stream);
bool ops_cand_blocks_max(const float *score, uint32_t stride, const int32_t *pos, uint32_t ratio, uint32_t block,
                         uint32_t topk_blocks, uint32_t n_tok, uint32_t *keep, uint32_t keep_words, float *bmax,
                         uint32_t bstride, void *scratch, uint64_t scratch_bytes, void *stream);
bool ops_router(const float *logits, const float *bias, uint32_t n_exp, uint32_t k, float scale, uint32_t n_tok,
                int32_t *idx, float *w, void *stream);
typedef enum OpsScore
{
  OPS_SCORE_SQRT_SOFTPLUS,      /* DeepSeek-V4.1's */
  OPS_SCORE_SIGMOID,            /* Inkling-2 & Mistral-5 Nano's (keys = sigmoid(l) + bias) */
  OPS_SCORE_SIGMOID_LOGIT_BIAS, /* Mistral-5 Flash's (keys = l + bias; weights = unbiased sigmoid(l)) */
} OpsScore;
bool ops_router_scored(const float *logits, const float *bias, uint32_t n_exp, uint32_t k, float scale, OpsScore score,
                       uint32_t n_tok, int32_t *idx, float *w, void *stream);
bool ops_swiglu(const float *g, const float *u, uint32_t n, float lim, const float *scale, uint32_t n_tok, float *h,
                void *stream);
bool ops_swiglu_x16(const float *g, const float *u, uint32_t n, float lim, const float *scale, uint32_t n_tok,
                    float *h, void *x16, int32_t *overflow, void *stream);
bool ops_swiglu_x16_rows(const float *g, const float *u, uint32_t n, float lim, const float *scale,
                         const int32_t *idx, uint32_t slots, void *x16, int32_t *overflow, void *stream);
bool ops_swiglu_lane(const float *g, const float *u, uint32_t n, float lim, const float *scale, uint32_t n_tok,
                     float *h, void *stream);
bool ops_gather_rows(float *dst, const float *src, const int32_t *idx, uint32_t n, uint32_t len, void *stream);
bool ops_gather_sum(float *y, const float *src, const int32_t *idx, uint32_t m, uint32_t n, uint32_t dim,
                    void *stream);
bool ops_gather_sum_x16(float *y, const float *src, const int32_t *idx, uint32_t m, uint32_t n, uint32_t dim,
                        void *x16, int32_t *overflow, void *stream);
bool ops_gather_sum_add(float *y, const float *src, const int32_t *idx, uint32_t m, uint32_t n, uint32_t dim,
                        const float *add, void *stream);
bool ops_gather_sum_add_asc(float *y, const float *src, const int32_t *idx, uint32_t m, uint32_t n, uint32_t dim,
                            const float *add, void *stream);
/* Fused ops_gather_sum_add + residual add into h + optional strided tap write + optional next RMSNorm (+ optional x16):
   exact same per-element summation and RMS reduction order (0-ULP identical), eliminating f->y DRAM round-trip and
   separate tap D2D copies */
bool ops_gather_sum_add_rms_x16(float *h, const float *src, const int32_t *idx, uint32_t m, uint32_t n, uint32_t dim,
                                const float *add, const float *w_next, float eps, float *xn, void *x16,
                                int32_t *overflow, float *tap_dst, uint32_t tap_stride, void *stream);
bool ops_scale(float *x, uint64_t n, float s, void *stream);
bool ops_softcap(float *x, uint64_t n, float cap, void *stream);
bool ops_add(float *y, const float *a, uint64_t n, void *stream);
bool ops_add_strided(float *y, uint32_t y_stride, const float *a, uint32_t a_stride, uint32_t n, uint32_t rows,
                     void *stream);
bool ops_copy(void *dst, const void *src, uint64_t bytes, void *stream);
#define OPS_DRAFT_CAT_MAX 32
bool ops_draft_cat(float *cat, const float *xc, uint32_t xc_stride, uint32_t d, const uint16_t *mk_embed, uint32_t rank,
                   const int32_t *prev, uint32_t lanes, void *stream);
uint64_t ops_argmax_scratch(uint32_t rows);
uint64_t ops_argmax_margin_scratch(uint32_t rows);
bool ops_argmax(const float *x, uint32_t n, uint32_t rows, uint32_t stride, int32_t *out, void *scratch, void *stream);
bool ops_argmax_add_margin(const float *x, uint32_t x_stride, const float *a, uint32_t a_stride, uint32_t n,
                           uint32_t rows, int32_t *out, float *margin, void *scratch, void *stream);
float ops_draw_uniform(uint64_t seed, uint64_t position);
uint64_t ops_sample_scratch(uint32_t rows);
bool ops_sample(const float *x, uint32_t n, float temperature, float top_p, uint32_t top_k, float min_p, float u,
                int32_t *out, void *stream);
bool ops_sample_batch(const float *x, uint32_t n, uint32_t rows, uint32_t stride, float temperature, float top_p,
                      uint32_t top_k, float min_p, const float *u, int32_t *out, void *scratch, void *stream);
bool ops_wait(const uint32_t *flag, uint32_t value, void *stream);
bool ops_copy_rows(float *dst, const float *src, const int32_t *idx, uint32_t n, uint32_t len, void *stream);
/* Project out `rank` (1..8) orthonormal directions u[rank][cols] from n rows of y (row stride >= cols):
   y[t][c] -= strength * sum_{k=0}^{rank-1} (u[k] . y[t]) * u[k][c].
   Row-independent 0-ULP bit-exact (n=1 bits == n=N bits), zero stack spills, works for any cols > 0 and stride >= cols. */
#define OPS_PROJECT_MAX_RANK 8u
bool ops_project(float *y, const float *u, float strength, uint32_t n, uint32_t cols, uint32_t stride, uint32_t rank,
                 void *stream);

#endif

/*
ops
  the forward's small steps on the GPU, each ref.py's (oracle/ref.py) in F32: the same operations in the same order
  where the order is the model's (a norm's product then weight, a weight's division then scale), reductions in a
  fixed order (a thread's stride in turn, then a fixed tree) so a token's result is the same bits whatever the others
  beside it or the run. each queued on `stream` (a hipStream_t; NULL the default), not waited for; false - nothing
  queued - for arguments it cannot run (a zero size, a size past its limit) or a launch refused. buffers are the
  device's; a token's rows are contiguous ([n_tok][...]) unless a stride says otherwise. `pos` and `ids` are on the
  device, one a token.

ops_embed
  h[t][k][:] = the table's row ids[t], decoded (quant.h) and rounded to BF16 (the original model's embedding type, as
  ref_gguf.py rounds it), for each of the hc streams k.

ops_rms
  y = (x * 1 / sqrt(mean(x^2) + eps)) * w, a row at a time (w NULL: no weight).

ops_hc_dot
  the hyper-connection mixes' inputs: each of the (2 + hc) hc rows of fn (F32, [rows][hc * dim]) dotted with each
  token's stream h, and the stream with itself, in OPS_HC_PARTS fixed parts: partial[t][row][part] (row (2 + hc) hc
  the sum of squares), each a sum over its part in order. ops_hc_mix sums the parts in order.

ops_hc_mix
  the mixes from ops_hc_dot's partial: mix = the row's parts summed, times 1 / sqrt(the squares' parts summed /
  (hc dim) + eps); then pre = sigmoid(mix * scale[0] + base) + hc_eps, post = 2 sigmoid(mix * scale[1] + base), comb a
  softmax a row (+ hc_eps) and Sinkhorn: a column normalisation, then (iters - 1) times a row's and a column's.

ops_hc_pre_rms
  x = rms(sum over k of pre[k] h[k], w) - the stream mixed into the block's input.

ops_hc_pre
  x[t][d] = sum over k of pre[t][k] h[t][k][d], in k's order (ops_hc_pre_rms's sum, not normed): DSpark's collapse of
  its last block's streams.

ops_hc_mean
  out[t * out_stride + d] = the mean of token t's hc streams at d (summed in stream order, then / hc): DSpark's taps
  of the streams entering its target layers.

ops_hc_post
  out[j] = post[j] y + sum over i of comb[i][j] res[i] - the block's output mixed back into the hc streams.

ops_hc_post_dot
  ops_hc_post into out, then ops_hc_dot of fn on out into partial - their bits; below a tile of tokens (a decode's)
  one launch, a block a part of each token's streams computing the part's out and its dots over them.

ops_hc_mix_pre_rms
  ops_hc_mix (its pre into mpre, post, comb) and ops_hc_pre_rms(_x16) of h with `pre` (x16 and overflow both NULL, or
  both given: the x16 one's limits) - their bits, one launch, a block a token: the mixes, then the norm (pre may be
  mpre: the norm comes after). q8 and q8d (both NULL, or both given; dim a multiple of 32): x also as q8_round puts
  it (glimmer/gpu/q8.h: [token][dim] int8 and a scale a block of 32) - the lane's experts' input, its launch saved.

ops_rope
  each of the `heads` heads' last rope_dim values (a head head_dim apart, a token `stride` apart) rotated in place as
  adjacent pairs, pair i by pos[t] * freqs[i] (rope_freqs); `inverse` the other way.

ops_fp8_round
  each 32 values rounded as the reference's act_quant: a power-of-two scale (amax / 448, at least 1e-4, up to the next
  power of two), the values E4M3 (nearest, ties to even) under it. n a multiple of 32. `packed` (or NULL): the same
  values as KV_FP8 rows of dim (kvfmt.h; n a multiple of dim) - each the code and scale of the value x keeps. a value
  rounded already rounds to itself, its code the same value's: a row taken from elsewhere (the oracle's) packs too.

ops_kv_finish
  a window key's tail for n_tok tokens, one launch: ops_rms (w, eps) over head_dim, ops_rope of its last rope_dim at
  pos (not inverse), ops_fp8_round, then the row into ring (KV_FP8 rows: kvfmt.h) at row pos % slots (ops_put_rows,
  every 1) as well as kv - each step's bits. head_dim at most OPS_MAX_KV_DIM, a multiple of 32. q (or NULL): the
  same tokens' queries, q_heads heads of head_dim a token, roped in the same launch - ops_rope(q, q_heads, head_dim,
  rope_dim, q_heads * head_dim, freqs, pos, false)'s bits: a step's attention one launch fewer.

ops_fp4_round
  each `block` values rounded as the reference's fp4_act_quant: E2M1 values (nearest, ties to the even mantissa) under
  a scale - amax / 6 rounded to E4M3 (e4m3_scale; amax at least 6 * 2^-9), else up to the next power of two (amax
  at least 6 * 2^-126). n a multiple of block. `packed` (or NULL): the same values as rows of dim (n a multiple of
  dim) in KV_FP4_E4M3 (e4m3_scale, block 16) or KV_FP4_POW2 (block 32) - the codes and scales the rounding chose.

ops_kv_pack
  rows of dim values already on format fmt's grid (KV_FP8, KV_FP4_E4M3, KV_FP4_POW2: another's rounding - the
  oracle's, a probe's) packed so each reads back as itself, bit for bit: a block's scale the largest of the format's
  under which every value is its code's value times it. a block on no scale of the grid packs NaN's scale code (its
  values read back NaN: loud). rounding again would not do for FP4 with an E4M3 scale: at its subnormal scales a
  block's rounded amax can choose another scale.

ops_kv_unpack
  rows of dim values in format fmt (kvfmt.h) to F32 at dst: a code's value times its scale, the bits the rounding gave.

ops_round_bf16
  each value rounded to BF16 (nearest, ties to even), kept as F32.

ops_engram_gate
  Engram's update of the hc streams h ([n_tok][hc][dim], in place) from kv ([n_tok][hc + 1][dim]: a key a stream,
  then the value) and the gate ([hc][dim] F32: q k - ds1017's BF16 q and k multiplied at load, exact in F32; a
  llama.cpp GGUF's folded): h_k += sigmoid(signed sqrt(max(|dot|, 1e-6))) * value, dot = sum((h_k * gate_k) *
  key_k) * rstd(h_k) * rstd(key_k) * dim^-0.5 (rounded to F32 from double, as python's).

ops_sparse_attn
  moved into the attention core (glimmer/gpu/attn_core.h's FP8 rows: kernels/attn_core_latent.h, its bits) - a desc of
  kv_heads 1, dk = dv the latent, the window's ring FP8 (AttnKeys' k_wide: unpacked), the selected rows s_rows (FP4,
  or the drafter's own F32; rows_wide: unpacked), max_sel the top k, ATTN_SINK_HEAD, unit 0.

ops_compress
  for each token t whose position completes a compressed row ((pos[t] + 1) a multiple of ratio): the row from the
  ratio positions ending at it - position p at row p % slots of kvc and sc ([slots][dim]) - out[t] = sum over them of
  kvc * softmax(sc), the softmax a value at a time over the positions; any other token's out[t] zeros.

ops_put_rows
  each token t's row src[t] (dim values in format fmt: kvfmt.h's, F32 or packed - a row kv_row_bytes(fmt, dim)) into
  dst: every 1, at row pos[t] % slots (a ring); every r, only for a token completing a row of r positions, at row
  ((pos[t] + 1) / r - 1) % slots. a copy, so the bits.

ops_index_score
  for each token t (its q at q + t heads head_dim, its w at w + t heads) and its visible rows c < (pos[t] + 1) / ratio
  of keys (format keys_fmt: the indexer's KV_FP4_POW2, or KV_F32): score[t stride + c] = sum over heads h of relu(q_h .
  keys_c) * w_h (heads at most 32, head_dim a multiple of 16; the heads summed as a 32-lane xor tree sums them). max_n
  bounds the visible rows (at most stride).

ops_index_score_fp4
  ops_index_score's scores (its bits) for q FP4-rounded (ops_fp4_round, a power of two a 32: the forward's) and keys
  KV_FP4_POW2: each product exact, so the sums fused (fma) - half the instructions. an element whose products could
  leave the normal range (its slot's smallest nonzero |q| x its row's smallest |k| under 2^-126, or its largest at
  2^127) summed as ops_index_score sums it (counted into fallbacks, when not NULL). ops_index_score_rows the same.

ops_index_score_dot4
  ops_index_score_fp4's scores (ops_index_score's bits; q FP4-rounded, keys KV_FP4_POW2, head_dim 128) on packed int8
  dots: a 32-value block's values I 2^E (I -12 .. 12; a key's E its scale's - 1, q's checked on the grid), its dot an
  integer (v_dot4_i32_iu8, 4 codes a word: a quarter of the LDS reads a product) times 2^(Eq + Ek), the 4 blocks added
  in F32 - exact, so the sequential sum's bits, when the blocks both q and key code have Eq + Ek within 9 of each other
  and every E within +-55. an element outside (a spread past 9, a scale past the bounds or NaN's, a q block off the
  grid) summed as ops_index_score sums it (counted into fallbacks, when not NULL). select_rows' scoring of the unmasked
  index layers. a one-token step on its own tile (a block 256 rows of one token, where the 4-token tile at one token
  leaves 3/4 of it idle), and a tile's waves past the step's tokens (a verify's 5 or 6: its second tile half empty) skip
  their sums - the same bits; ops_index_score_dot4_four(true) keeps the 4-token tile at one token (tests, ixbench).

ops_index_score_rows
  ops_index_score_fp4 over only a token's listed blocks' rows (q FP4-rounded, as there) (list + t list_stride: n_list[t]
  block ids, each `block` rows; ops_cand_list's): score[t stride + c] for each visible row c of them, the bits
  ops_index_score gives that row; every other row's score left as it was. the candidate layers' scores (ops_topk under
  the same blocks' mask reads no other row): 16,384 rows a token, not all it sees.

ops_cand_list
  each token t's set bits of bits + t words, their indices ascending into list + t list_stride, how many into n_list[t]
  (at most list_stride: the rest dropped - ops_cand_blocks sets topk_blocks at most).

ops_topk
  for each token t: the k highest of score[t stride + 0 .. n) (n its visible rows, as ops_index_score's) - ties to
  the lower row - their rows ascending into sel + t sel_stride and how many into n_sel[t] (all n when n <= k; 0 for
  none visible). with keep (not NULL): a row c whose block c / block has no bit in keep + t keep_words (bit j of word
  j / 32) scores -inf - the candidate blocks' mask (ops_cand_blocks; the caller's kept rows at least k). deterministic:
  integer counts, a compaction in row order.

ops_topk_rows
  ops_topk under a mask, over the kept blocks' rows alone: list + t list_stride its n_list[t] blocks (ascending,
  ops_cand_list's), their visible rows the items - the rows ops_topk takes under those blocks' bits, in the same order
  (its masked rows -inf, never taken while the kept rows hold k: the candidate blocks' 16,384), without reading the
  rest (16,384 rows a token, not all it sees).

ops_cand_blocks
  the indexer's candidate blocks (ref.py's `candidates`) for each token t: its n visible rows in blocks of `block`, a
  block's key its rows' highest score, the last block (its own, partial or whole) highest of all; the topk_blocks
  highest blocks (ties to the lower block; all when there are no more) as bits into keep + t keep_words (bit j of word
  j / 32; the rest zero). keep_words at least the blocks of stride rows / 32, rounded up.

ops_cand_blocks_max
  ops_cand_blocks (its bits), its blocks' keys - each block's highest score - folded once into bmax (bmax + t bstride:
  a block's, bstride at least the stride's blocks) before the selection reads them, not again in each of its passes
  (NULL bmax: ops_cand_blocks itself).

ops_router
  scores = sqrt(softplus(logits)); the k experts of the highest score + bias (ties to the lower expert), in that
  order, into idx; w = their scores / (their sum + 1e-20) * scale.

ops_router_scored
  ops_router with the scores another family's: sqrt(softplus) (ops_router's), or sigmoid (Inkling-2's).

ops_swiglu
  h = silu(min(g, lim)) * clamp(u, -lim, lim), times scale[t] if scale is not NULL (a routed expert's weight: applied
  before the down projection, as ref.py does).

ops_swiglu_lane
  ops_swiglu in kernels/lane.h's operations (its own exp: the CPU lane's experts repeat it bit for bit), scale each
  row's (not NULL).

ops_gather_rows
  dst[i][:] = src[idx[i]][:] for the n rows of len: a copy, so the bits.

ops_gather_sum
  y[t][:] = sum over j < m of src[idx[t * m + j]][:], for t < n: from 0, in j's order (a batch's tokens' experts,
  each token's in ascending id - the same sums as a zeroed y and m ops_add calls).

ops_scale
  x *= s.

ops_softcap
  x[i] = cap * tanh(x[i] / cap), in place (false for no x, no n, or non-positive/NaN cap).

ops_add
  y += a.

ops_copy
  bytes from src to dst (not overlapping), as a kernel on the stream: any memory the GPU reaches, the runtime's or
  not (hipMemcpyAsync takes memory it did not allocate - the pool's, hip_slots' - for the host's, and copies it on
  the copy engine, outside the stream's kernels). dst and src 16-byte aligned; false for either not, or no bytes.

ops_argmax, ops_argmax_scratch
  out[r] = the index of row r's greatest value (rows of n, stride floats apart), the lowest index among equals - the
  first maximum a scan in order finds (-0 and +0 equal; a row all -inf: 0); -1 for a row with a NaN - a pick the
  caller refuses, never the greatest of what is left. both families' greedy pick. scratch: ops_argmax_scratch(rows)
  bytes of device memory (the row's slices' bests: two launches). false for no x, out or scratch, n 0 or past 2^31 - 2,
  no rows, or a stride under n.  ops_draw_uniform
  a sampled token's uniform in [0, 1): a counter-based hash (splitmix64) of the seed and the token's position in its
  sequence alone, 24 bits - the same draw however the steps that reach the position are cut, drafted or batched.

ops_sample
  out[0] = a token drawn from one row of n logits (device): p_i = exp((x_i - max) / temperature); top_k's first (0 every
  token): the k greatest p kept, every token tied with the k-th; then of those, kept p_i >= tau, tau the greatest whose
  kept mass is at least top_p of theirs (top_p 1: every one; ties all kept) - Hugging Face's order, then the first id in
  id order whose running sum of the kept p passes u times their sum - an inverse CDF, every sum in one fixed order (one
  block, its threads' contiguous slices), so a row's bits give one token. -inf a token never drawn; a row with a NaN or
  +inf, or all -inf: -1. false for no x or out, n 0 or past 2^31 - 2, temperature not > 0, top_p not in (0, 1], u not in
  [0, 1).

ops_wait
  the stream held until *flag - host memory the GPU maps (hipHostMalloc's) - holds value, or value with its top bit
  set (the host's mark of a failed job: the caller learns of it on the host): one thread polling it, a
  system-scope acquire, so what the host wrote before flag the kernels after see. the host must post the value:
  else the stream waits for ever.

ops_copy_rows
  rows idx[0 .. n) of src to the same rows of dst, len floats a row (src may be host memory the GPU maps): a copy.

ops_rms_x16, ops_hc_pre_rms_x16, ops_swiglu_x16
  as ops_rms, ops_hc_pre_rms, ops_swiglu, writing beside their F32 output the x16 mm_x16 would make of it (its rows
  and the rows past them to a whole tile zero; *overflow set past f16) - the launch of mm_x16 saved, its bits kept.
  the F32 row length (n, dim) a multiple of 16; at most MM_MAX_TOKENS rows.

ops_gather_sum_add
  ops_gather_sum, then add's values added to its sums (ops_add after it): one launch, the same bits.
*/
