/* SPDX-License-Identifier: MIT */
#ifndef MV_H
#define MV_H

#include <stdbool.h>
#include <stdint.h>

#define MV_MAX_TOKENS 8
#define MV_MAX_GROUP 65535
#define MV_JOINT_MAX 6

typedef struct MvOut
{
  float *y;      /* token t's slice at y + t * ys */
  uint32_t rows; /* this slice's rows in the concatenated W (in order) */
  uint32_t ys;   /* row stride of y (>= rows) */
} MvOut;

bool mv_run(uint32_t type, const void *w, uint32_t rows, uint32_t cols, const float *x, uint32_t n_tok, float *y,
            void *stream);
bool mv_group(uint32_t type, const void *const *w, uint32_t n, uint32_t rows, uint32_t cols, const float *x,
              uint32_t x_mat, uint32_t x_div, float *y, void *stream);
bool mv_group_tok(uint32_t type, const void *const *w, const int32_t *cnt, const int32_t *xrow, uint32_t n,
                  uint32_t max_cnt, uint32_t rows, uint32_t cols, const float *x, uint32_t xs, float *y, uint32_t ys,
                  void *stream);
bool mv_strided(uint32_t type, const void *w, uint32_t rows, uint32_t cols, const float *x, uint32_t x_stride,
                uint32_t n_tok, float *y, uint32_t y_stride, void *stream);
/* whether mv_joint takes the type (a row-major one) */
bool mv_joint_ok(uint32_t type);
/* concatenated matrices of one type and cols on the same x in one launch, each written to its own y buffer:
   exact bits of calling mv_strided on each slice alone */
bool mv_joint(uint32_t type, const void *w, uint32_t cols, const float *x, uint32_t x_stride, uint32_t n_tok,
              const MvOut *out, uint32_t n_out, void *stream);
/* 2 or 3 joint slabs, each of its own type, cols and x, in one launch: the bits of mv_joint on each */
#define MV_SLABS_MAX 3
typedef struct MvSlab
{
  uint32_t type;
  uint32_t cols;
  const void *w;    /* the slab's matrices concatenated, as mv_joint's */
  const float *x;
  uint32_t xs;      /* row stride of x (>= cols) */
  uint32_t n_out;
  const MvOut *out;
} MvSlab;
bool mv_slabs_ok(const MvSlab *s, uint32_t n, uint32_t n_tok);
bool mv_slabs(const MvSlab *s, uint32_t n, uint32_t n_tok, void *stream);
/* fused gate + up + SwiGLU (silu(wg x) * (wu x)) on the same x in one launch:
   exact 0-ULP bits of mv_strided(wg) + mv_strided(wu) + ops_swiglu(lim = INFINITY) */
bool mv_gate_up_swiglu_ok(uint32_t type);
bool mv_gate_up_swiglu(uint32_t type, const void *wg, const void *wu, uint32_t rows, uint32_t cols, const float *x,
                       uint32_t x_stride, uint32_t n_tok, float *y, uint32_t y_stride, void *stream);
/* fused gate + up + precomputed per-token residual add + SwiGLU: silu(wg x + zg) * (wu x + zu) (Q4_0 / Q8_0 / BF16);
   optional device live_mask (non-NULL): skips entire kernel when *live_mask == 0 */
bool mv_gate_up_add_swiglu(uint32_t type, const void *wg, const void *wu, uint32_t rows, uint32_t cols, const float *x,
                           uint32_t x_stride, uint32_t n_tok, const float *zg, const float *zu, uint32_t z_stride,
                           float *y, uint32_t y_stride, const uint32_t *live_mask, void *stream);
/* fused single-matrix decode matvec + clamped squared-ReLU (0-ULP identical to mv_strided + m5_clamped_relu2) */
bool mv_strided_crelu2_ok(uint32_t type);
bool mv_strided_crelu2(uint32_t type, const void *w, uint32_t rows, uint32_t cols, const float *x, uint32_t x_stride,
                       uint32_t n_tok, float clamp_scale, float *y, uint32_t y_stride, void *stream);

#endif

/*
mv
  the decode's matrix-vector products: y = W x for up to MV_MAX_TOKENS tokens at once (a step and DSpark's drafts),
  W in any of the weights' types (quant.h) or F32, as the GGUF stores it: `rows` rows of `cols` values, row-major.

mv_run
  y[t * rows + r] = sum over c of W[r, c] * x[t * cols + c], for t < n_tok, queued on `stream` (a hipStream_t; NULL
  the default) and not waited for. `w`, `x`, `y` device-readable; x and y F32. a row is summed the same way whatever
  n_tok, the stream or the run: one wave a row, each lane its chunks in order (fmaf), the lanes by a fixed tree - so a
  token's y is the same bits alone or beside others (schedule invariance) and every run (determinism). false, nothing
  queued, for a type not known, cols not whole blocks, n_tok 0 or past MV_MAX_TOKENS, or a launch refused.

mv_group
  n matrices of one type and shape at once, one vector each: y[m * rows + r] = sum over c of W_m[r, c] *
  x[(m / x_div) * x_mat + c], W_m at w[m] (`w` a device-readable table of n pointers - experts in the pool, say;
  x_mat 0: one x for all; x_div k: k matrices a vector, a batch's tokens' k experts each). a row summed as mv_run
  sums it: the same bits as n mv_run calls, in one launch. false, nothing queued, as mv_run, and for n 0 or past
  MV_MAX_GROUP, or x_div 0.

mv_group_tok
  n matrices of one type and shape, each over its own tokens: matrix m (w[m]) on cnt[m] (1 .. max_cnt <= MV_MAX_TOKENS;
  0: the entry skipped, nothing read or written - a table launched to its bound) rows of x from row xrow[m] (rows xs
  floats apart), into y's rows from xrow[m] (ys apart) - an expert read once for the tokens that picked it. each row
  mv_run's sums: a token's bits are those it takes alone. `w`, `cnt`, `xrow` on the device; x's rows past a matrix's are
  read, not used (rows up to xrow[m] + max_cnt must be readable). the routed experts' types and Q8_0, MXFP4.

mv_slabs
  independent projections as successive block ranges of one grid (a mixer's inputs beside the router's; DESIGN.md, "the
  decode step's launches"): s[0] the large one, Q8_0 or MXFP8, the others BF16. no slab may read what another writes.
  mv_slabs_ok: whether this build has the kernel for these types and n_tok (1 .. MV_MAX_TOKENS); false on CUDA and while
  a calibration tap is set. mv_slabs is false, nothing queued, where mv_slabs_ok is, and for what mv_joint refuses.

mv_strided
  mv_run with token t's x at x + t * x_stride and its y at y + t * y_stride (a slice of a wider row: the attention's
  grouped wo_a reads each group's 4,096 of a token's 32,768); the same sums, so the same bits. any n_tok: past
  MV_MAX_TOKENS (a prompt's), tiles of rows and tokens that share each decoded chunk of W and of x - each token's
  sums still its own alone, so the same bits as one call a token. also false for a stride that is not a multiple of
  8, or, with tokens > 1, that is shorter than its row.
*/
