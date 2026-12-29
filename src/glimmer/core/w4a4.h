/* SPDX-License-Identifier: MIT */
#ifndef GL_GPU_W4A4_H
#define GL_GPU_W4A4_H

/* Whole-engine opt-in W4A4 (--int4) via deterministic 32-element Randomized Hadamard Transform (RHT32) +
   gs=32 symmetric signed INT4 (W4H32) and native gfx1151 v_wmma_i32_16x16x16_iu4_w32 (CUDA port.h: the integer
   WMMA's lanes exact).

   Canonical W4H32 weight layout (16-row x 32-col sub-tiles, 288 B/sub-tile = 18 B/row = 4.50 bits/weight):
     Eligible shapes: rows % 16 == 0, cols % 32 == 0, any QTYPE_DECODE source type.
     For row tile r_tile = row / 16 and group g = col / 32 (ng = cols / 32):
       Sub-tile offset = (r_tile * ng + g) * W4A4_SUBTILE_BYTES  (16-byte aligned for every sub-tile).
       [0 .. 255]  : 16 rows x 16 B (uint4 per row r in 0..15): 32 signed two's-complement 4-bit nibbles
                     in native iu4 WMMA order:
                       word 0 (x): cols  0.. 7 (bits [4k+3 : 4k] = col k)
                       word 1 (y): cols  8..15
                       word 2 (z): cols 16..23
                       word 3 (w): cols 24..31
       [256 .. 287]: 16 f16 per-row group scales in WMMA D-output lane order:
                       hf = r & 1 (0..1), j = r >> 1 (0..7) -> half[hf * 8 + j]
                     so one uint4 (16 B) load per lane delivers all 8 row scales for that half-wave.
     Dequantized rotated weight: w'[r, 32g + k] = (float)d[r, g] * (float)q_i4[r, 32g + k],  q_i4 in [-7, +7].

   Deterministic RHT32 orthogonal transform (applied identically to W rows at load-time repack and to X rows at
   runtime activation quant; zero RNG state, zero LDS, zero barriers):
     1. Sign flip: v_k *= rht_sign(col_idx) in {-1, +1}  (splitmix hash of column index 0..cols-1).
     2. Normalized 32-point Walsh-Hadamard butterfly: v' = (H_32 * v) / sqrt(32).
     Because (H_32 D)^T (H_32 D) = I, inner products W' . x' == W . x exactly before 4-bit quantization.

   Activation quantization (W4a4Act, gs=32 symmetric signed INT4 in [-7, +7]):
     For each 32-element rotated group g of token t:
       amax = max_k |x'[t, 32g + k]|,  sx[t, g] = amax / 7.0f,  qa = clamp(rintf(x' * (1.0f / sx)), -7, +7).
     (A weight's scale is held as f16, clamped to [2^-24, 65504]: a group past f16's range saturates at +/-7 rather
      than a NaN row or a silently zero group.)
     Packed identically to weights (16 B = uint4 per 32-col group).
     Dot product (identical ascending g = 0 .. ng-1 FMA order across M=1 decode, M=2..16 verify, M>16 prefill):
       y[t, r] = sum_{g=0}^{ng-1} fmaf(d[r, g], (float)int32_dot(qw[r, g], qa[t, g]) * sx[t, g], acc).
     Guarantees strict 0-ULP invariance across M = 1..4096, concurrent streams, rollback, marks, and slots, on one
     backend. CUDA's port.h reproduces the integer iu4 WMMA lane for lane; the float steps (silu's expf, the RMS norm's
     1 / sqrt) are each backend's own math library's, so HIP and CUDA bits may differ there. */

#include <stdbool.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define W4A4_TILE_ROWS 16u
#define W4A4_GROUP 32u
#define W4A4_SUBTILE_BYTES 288u /* 16 * 16 B nibbles + 16 * 2 B f16 scales (16-byte aligned; 4.50 bpw) */
#define W4A4_JOINT_MAX 4u
#define W4A4_GROUP_CHUNK 64u    /* native BN=64 tile width of w4a4_group prefill WMMA */
#define W4A4_ROUTE_MAX_EXPERTS 1024u
#define W4A4_ROUTE_MAX_K 64u
#define W4A4_ROUTE_SCORED_MAX_EXPERTS 512u /* the fused scored route's widest token_wave: 32 lanes x 16 experts each */

/* Exact tight upper bound on w4a4_route non-zero entries (stride of wptr[3][max_ent] and w4a4_group n_mat). */
static inline uint32_t w4a4_route_max_entries(uint32_t nk, uint32_t n_exp, uint32_t chunk)
{
  if (!n_exp || !chunk || nk <= n_exp)
    return nk;
  return n_exp + (nk - n_exp) / chunk;
}

/* Quantized rotated activation bundle for up to cap_rows tokens of width cols (cols % W4A4_GROUP == 0). */
typedef struct W4a4Act
{
  uint8_t *q;    /* [cap_rows][cols / 2] packed signed 4-bit nibbles (16 B per 32-col group) */
  float *sx;     /* [cap_rows][cols / W4A4_GROUP] F32 per-32-col group scales */
  uint32_t cols;
  uint32_t cap_rows;
} W4a4Act;

typedef struct W4a4Out
{
  const void *w; /* W4H32 matrix [rows, cols] */
  uint32_t rows;
  float *y;
  uint32_t ys;
} W4a4Out;

/* Whether src_type and shape [rows, cols] can be repacked to W4H32 (QTYPE_DECODE, rows % 16 == 0, cols % 32 == 0). */
bool w4a4_takes(uint32_t src_type, uint32_t rows, uint32_t cols);

/* Byte size of a W4H32 matrix [rows, cols] (0 if shape not aligned to 16 x 32). */
static inline uint64_t w4a4_mat_bytes(uint32_t rows, uint32_t cols)
{
  if (!rows || !cols || (rows % W4A4_TILE_ROWS) || (cols % W4A4_GROUP))
    return 0;
  return (uint64_t)(rows / W4A4_TILE_ROWS) * (uint64_t)(cols / W4A4_GROUP) * (uint64_t)W4A4_SUBTILE_BYTES;
}

/* Activation buffer byte sizes (q bytes and sx bytes for cap_rows x cols). */
static inline uint64_t w4a4_act_q_bytes(uint32_t cap_rows, uint32_t cols)
{
  if (!cap_rows || !cols || (cols % W4A4_GROUP))
    return 0;
  return (uint64_t)cap_rows * (uint64_t)(cols / 2u);
}

static inline uint64_t w4a4_act_sx_bytes(uint32_t cap_rows, uint32_t cols)
{
  if (!cap_rows || !cols || (cols % W4A4_GROUP))
    return 0;
  return (uint64_t)cap_rows * (uint64_t)(cols / W4A4_GROUP) * sizeof(float);
}

/* Universal GPU load-time repack: decode any QTYPE_DECODE [rows, cols] -> RHT32 -> W4H32 at dst (must not alias src). */
bool w4a4_repack(uint32_t src_type, const void *src, uint32_t rows, uint32_t cols, void *dst, void *stream);

/* Quantize F32 x [n, cols] (row stride xs) via RHT32 into W4a4Act. */
bool w4a4_quant_x(const float *x, uint32_t xs, uint32_t n, uint32_t cols, const W4a4Act *act, void *stream);

/* Fused RMSNorm (optional weight w; NULL = weightless) -> optional F32 y + optional W4a4Act (cols <= 7168). */
bool w4a4_rms_quant(const float *x, uint32_t xs, const float *w, float eps, uint32_t n, uint32_t cols, float *y,
                    uint32_t ys, const W4a4Act *act, void *stream);

/* Fused optional post-RMSNorm (w_post == NULL: pure h += y) + residual + optional tap + optional next pre-RMSNorm
   (w_next, pre_eps) -> optional F32 xn + optional W4a4Act + optional tiled x16 (cols <= 7168). */
bool w4a4_post_add_pre(float *h, float *y, const float *w_post, float post_eps, const float *w_next, float pre_eps,
                       uint32_t n, uint32_t cols, float *xn, const W4a4Act *act, void *x16, int32_t *overflow,
                       float *tap_dst, uint32_t tap_stride, void *stream);

/* Fused SwiGLU silu(gate) * up -> optional F32 out + W4a4Act (RHT32). */
bool w4a4_swiglu_quant(const float *gate, const float *up, uint32_t n, uint32_t cols, float *out, const W4a4Act *act,
                       void *stream);

/* 0-ULP M=1..4096 W4A4 matrix multiply: y = W * act. */
bool w4a4_mat(const void *w, uint32_t rows, uint32_t cols, const W4a4Act *act, uint32_t n, float *y, uint32_t ys,
              void *stream);

/* Multi-output W4A4 sharing one act read (up to W4A4_JOINT_MAX outputs; 0-ULP identical to calling w4a4_mat each). */
bool w4a4_mat_multi(const W4a4Out *outs, uint32_t n_out, uint32_t cols, const W4a4Act *act, uint32_t n, void *stream);

/* Fused gate + up + SwiGLU directly into W4a4Act (zero intermediate F32 gate/up traffic; 0-ULP exact with
   w4a4_mat(wg) + w4a4_mat(wu) + w4a4_swiglu_quant). */
bool w4a4_gate_up_swiglu(const void *wg, const void *wu, uint32_t rows, uint32_t cols, const W4a4Act *in_act,
                         uint32_t n, const W4a4Act *out_act, void *stream);

/* Fused dense up + clamped squared-ReLU directly into W4a4Act (zero intermediate F32 up/act traffic; 0-ULP exact with
   w4a4_mat(wu) + m5_clamped_relu2(clamp_scale) + w4a4_quant_x; rows % W4A4_GROUP == 0). */
bool w4a4_mat_crelu2(const void *wu, uint32_t rows, uint32_t cols, const W4a4Act *in_act, uint32_t n, float clamp_scale,
                     const W4a4Act *out_act, void *stream);

/* Routed MoE 0-ULP M=1..4096 grouped W4A4 GEMM over resident W4H32 expert matrices w[0..n_mat-1].
   Entry m runs cnt[m] tokens (0..max_cnt) starting at output row xrow[m] (stride ys); token r's input in act is
   row xin ? xin[xrow[m] + r] : (xrow[m] + r). Dispatches count-bucketed regimes (1..16 small/dot1, 17..32 BN=32,
   >32 BN=64) so small-count experts never pay zero-padded WMMA cost. 0-ULP identical to calling w4a4_mat per token! */
bool w4a4_group(const void *const *w, const int32_t *cnt, const int32_t *xrow, const int32_t *xin, uint32_t n_mat,
                uint32_t max_cnt, uint32_t rows, uint32_t cols, const W4a4Act *act, float *y, uint32_t ys,
                void *stream);

/* Fused routed-MoE gate + up + optional clamped/scaled SwiGLU directly into out_act (0-ULP identical to
   w4a4_group(wg) + w4a4_group(wu) + ops_swiglu(lim, scale) + w4a4_quant_x; eliminates all F32 gate/up/h traffic).
   rows must be a multiple of W4A4_GROUP (32); lim == INFINITY disables clamping; scale == NULL skips weighting. */
bool w4a4_group_gate_up_swiglu(const void *const *wg, const void *const *wu, const int32_t *cnt, const int32_t *xrow,
                               const int32_t *xin, uint32_t n_mat, uint32_t max_cnt, uint32_t rows, uint32_t cols,
                               const W4a4Act *in_act, float lim, const float *scale, const W4a4Act *out_act,
                               void *stream);

/* Fused 2-part routed-MoE up + optional weighted clamped squared-ReLU directly into out_act (0-ULP identical to
   w4a4_group(wu) + m5_clamped_relu2(clamp_scale, scale) + w4a4_quant_x; rows % W4A4_GROUP == 0). */
bool w4a4_group_up_crelu2(const void *const *wu, const int32_t *cnt, const int32_t *xrow, const int32_t *xin,
                          uint32_t n_mat, uint32_t max_cnt, uint32_t rows, uint32_t cols, const W4a4Act *in_act,
                          float clamp_scale, const float *scale, const W4a4Act *out_act, void *stream);

/* Build 0-ULP MoE grouped GEMM routing tables for w4a4_group over resident W4H32 expert table tab[3][n_exp].
   - Works for n_tok = 1..4096, k <= W4A4_ROUTE_MAX_K, n_exp <= W4A4_ROUTE_MAX_EXPERTS, chunk = 1..W4A4_GROUP_CHUNK.
   - wptr has 3 tables of stride max_ent = w4a4_route_max_entries(n_tok * k, n_exp, chunk); cnt and xrow have max_ent.
   - Non-zero entries are grouped by cnt bucket, largest bucket first (33+, 17..32, 2..16, 1), for bucketed dispatch;
     order within a bucket is not by cnt.
   - Standard mode (scale_tab == NULL): writes gidx[nk], sidx[nk], and optional wsel[nk] (requires wtok if wsel != NULL).
   - Inkling mode (scale_tab != NULL, [3][n_exp]): writes sg[nk] into wsel, su[nk], and a[nk] = wtok[m]*scale_tab[2*E+e].
   - Optional picks[0..n_exp) (NULL skipped): adds per-expert pick counts (0 atomics).
   - Sets *fault = 1 and zeroes outputs if any pick is out-of-range, duplicated within a token, or NULL in tab. */
bool w4a4_route(const int32_t *idx, const float *wtok, uint32_t n_tok, uint32_t k, uint32_t n_exp, uint32_t chunk,
                const void *const *tab, const float *scale_tab, int32_t *gidx, int32_t *sidx, float *wsel, float *su,
                float *a, int32_t *cnt, int32_t *xrow, const void **wptr, int32_t *fault, uint32_t *picks,
                void *stream);

/* Fused ops_router_scored + w4a4_route + optional w4a4_quant_x in one launch (0-ULP identical to the 3 calls).
   score_kind takes OpsScore (OPS_SCORE_SQRT_SOFTPLUS / OPS_SCORE_SIGMOID / OPS_SCORE_SIGMOID_LOGIT_BIAS).
   n_exp <= W4A4_ROUTE_SCORED_MAX_EXPERTS (refused above it: callers take ops_router_scored + w4a4_route).
   idx_out and wtok_out may be NULL when not needed (required only when n_tok * k > W4A4_ROUTE_MAX_EXPERTS or probed);
   when x != NULL, quantizes [n_tok, cols] (stride cols) into x_act in the same launch. */
bool w4a4_route_scored_quant(const float *logits, const float *bias, uint32_t n_tok, uint32_t k, uint32_t n_exp,
                             float scale, int score_kind, uint32_t chunk, const void *const *tab, int32_t *idx_out,
                             float *wtok_out, int32_t *gidx, int32_t *sidx, float *wsel, int32_t *cnt, int32_t *xrow,
                             const void **wptr, int32_t *fault, uint32_t *picks, const float *x, uint32_t cols,
                             const W4a4Act *x_act, void *stream);

/* Fused q4x_route (softmax top-K with kSumFloor renorm) + w4a4_route + optional w4a4_quant_x in one launch (0-ULP
   identical to the 3 calls). Covers n_exp <= W4A4_ROUTE_SOFTMAX_MAX_EXPERTS (512) and k <= 32.
   wtok_out is required (written in pick order for q4x_moe_sum); idx_out may be NULL when n_tok * k <= 1024;
   when x != NULL, quantizes [n_tok, cols] into x_act on parallel CTAs in the same launch. */
#define W4A4_ROUTE_SOFTMAX_MAX_EXPERTS 512u
#define W4A4_ROUTE_SOFTMAX_MAX_K 32u
bool w4a4_route_softmax_quant(const float *logits, uint32_t n_tok, uint32_t k, uint32_t n_exp, uint32_t chunk,
                              const void *const *tab, int32_t *idx_out, float *wtok_out, int32_t *gidx, int32_t *sidx,
                              int32_t *cnt, int32_t *xrow, const void **wptr, int32_t *fault, const float *x,
                              uint32_t cols, const W4a4Act *x_act, void *stream);

#ifdef __cplusplus
}
#endif

#endif
