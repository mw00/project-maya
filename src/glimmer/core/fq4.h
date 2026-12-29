/* SPDX-License-Identifier: MIT */
#ifndef GL_GPU_FQ4_H
#define GL_GPU_FQ4_H

/* Uniform gs=256 fractional INT4 (FQ4) repack & native W4A8 GEMM/GEMV (gfx1151 v_wmma_i32_16x16x16_iu8,
   CUDA mma.sync.m16n8k32.s32.u8.s8 + __dp4a).

   Layout of FQ4 (16-row tiled, 256-column blocks; 136 B/row = 2176 B per 16x256 tile, 128-byte aligned):
     For tile t = row / 16, block b = col / 256:
       [0 .. 2047]   : 16 rows x 128 B of unsigned 4-bit nibbles (row r's col k in 0..255:
                       byte k/2, low nibble for even k, high nibble for odd k)
       [2048 .. 2111]: float d[16]   (per-row effective scale: Q4_K's f16(d) * sc)
       [2112 .. 2175]: float dm[16]  (per-row effective offset: Q4_K's f16(dmin) * m)
     Dequantized value: w = d[r] * (float)q - dm[r]  (0-ULP identical to uniform Q4_K).

   Packed layout (AMD; Fq4Mat.base != 0): d and dm in one 32-bit word, blocks in pairs so every read stays on its own
   128 B line. 4224 B per 16x512 pair:
       [0 .. 2047], [2048 .. 4095]: the even and the odd block's nibbles, as above
       [4096 .. 4159], [4160 .. 4223]: the even and the odd block's uint32 s[16]
     s = d's top 10 mantissa bits | (exp(d) - base) << 10 | dm's top 16 mantissa bits << 13 |
         (exp(dm) - exp(d) + 2) << 29
     Lossless or not used: fq4_pack_base answers 0 (the wide layout) for a matrix any of whose blocks s cannot hold.

   Activation quantization (FQ4_GROUP = 256 elements per group, or per-token):
     a[t, 256b + k] = round_clamp_i8(x[t, 256b + k] / sx[t, b]) in [-127, 127],
     xsum[t, b] = sum_{k=0..255} x[t, 256b + k]  (or sx[t, b] * sum a).
     Dot product:
       y[t, r] = sum_{b=0}^{K/256 - 1} (d[r, b] * sx[t, b] * (float)int32_dot(q[r, b], a[t, b]) - dm[r, b] * xsum[t, b])
     Because int32_dot is exact integer arithmetic and blocks sum in fixed b = 0..K/256-1 order, M=1 decode
     and M=2..2048 verify/prefill produce 0-ULP identical bits with zero FP16 overflow. */

#include <stdbool.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define FQ4_TILE_ROWS 16
#define FQ4_GROUP 256
#define FQ4_ACT_GROUP 32u /* sub-block activation quant group (8 per FQ4_GROUP -> 1 wave32, zero barriers!) */
#define FQ4_ACT_NUMERICS 2u /* W4A8's arithmetic, in a saved state's identity: raised when its bits change (2: xsum of the
                               quantized activations) */
#define FQ4_TILE_BYTES 2176u /* 16 * 128 B nibbles + 16 * 8 B (d, dm) */
#define FQ4_NIBBLE_BYTES 2048u
#define FQ4_PACKED_PAIR_BYTES 4224u /* 2 * FQ4_NIBBLE_BYTES + 2 * 16 * 4 B (s) */
#define FQ4_JOINT_MAX 4

/* An FQ4 matrix as the kernels read it. */
typedef struct Fq4Mat
{
  void *w;
  uint32_t base; /* 0: the wide layout; else packed, and the biased exponent s counts d's from */
} Fq4Mat;

/* What fq4_scan_q4k found over a matrix's blocks; start from FQ4_SCAN_INIT. */
typedef struct Fq4Scan
{
  int32_t uniform;       /* every block one (sc, m): FQ4 takes the matrix */
  int32_t packs;         /* every block's (d, dm) fits s, given a base within reach of all of them */
  uint32_t e_min, e_max; /* biased exponents of d */
} Fq4Scan;
#define FQ4_SCAN_INIT ((Fq4Scan){1, 1, UINT32_MAX, 0u})

/* Quantized activation bundle for n rows of width cols (cols % 256 == 0). */
typedef struct Fq4Act
{
  int8_t *q;    /* [n][cols] row-major symmetric int8 in [-127, 127] (gs=32) */
  float *sx;    /* [n][cols / FQ4_ACT_GROUP] F32 per-32-element group scales */
  float *xsum;  /* [n][cols / FQ4_GROUP] F32 per-256-element group sums of the quantized activations, sum_g(sx_g * sum(q)) */
  uint32_t cols;
  uint32_t cap_rows;
  float *part;  /* optional [n][cols / FQ4_ACT_GROUP] scratch for 1-pass split-wave fq4_gate_up_swiglu (NULL ok) */
} Fq4Act;

typedef struct Fq4Out
{
  const Fq4Mat *w; /* [rows, cols] */
  uint32_t rows;
  float *y;
  uint32_t ys;
} Fq4Out;

/* Scan Q4_K matrix [rows, cols] into *out (device-visible, FQ4_SCAN_INIT before the call). */
bool fq4_scan_q4k(const void *q4k, uint32_t rows, uint32_t cols, Fq4Scan *out, void *stream);

/* The base to pack a scanned matrix of `cols` with, or 0 for the wide layout (always 0 on CUDA). */
uint32_t fq4_pack_base(const Fq4Scan *scan, uint32_t cols);

uint64_t fq4_mat_bytes(uint32_t base, uint32_t rows, uint32_t cols);

/* Repack uniform Q4_K [rows, cols] (rows % 16 == 0, cols % 256 == 0) into FQ4 at dst->w, in dst->base's layout. */
bool fq4_repack_q4k(const void *q4k, uint32_t rows, uint32_t cols, const Fq4Mat *dst, void *stream);

/* Quantize F32 x [n, cols] (stride xs) into Fq4Act (per-256-group symmetric int8 + exact F32 group sum). */
bool fq4_quant_x(const float *x, uint32_t xs, uint32_t n, uint32_t cols, const Fq4Act *act, void *stream);

/* Fused RMSNorm (optional weight w; NULL = weightless embd_norm) -> F32 y (optional) + Fq4Act (optional). */
bool fq4_rms_quant(const float *x, uint32_t xs, const float *w, float eps, uint32_t n, uint32_t cols, float *y,
                   uint32_t ys, const Fq4Act *act, void *stream);

/* Fused post-RMSNorm (w_post, post_eps) + residual h += normed(y) + optional tap capture + optional next pre-RMSNorm
   (w_next, pre_eps) -> F32 xn (optional) + Fq4Act (optional) + tiled f16 x16 (optional).
   Supports cols up to OPS_RMS_ADD_MAX_DIM (7168). */
bool fq4_post_add_pre(float *h, float *y, const float *w_post, float post_eps, const float *w_next, float pre_eps,
                      uint32_t n, uint32_t cols, float *xn, const Fq4Act *act, void *x16, int32_t *overflow,
                      float *tap_dst, uint32_t tap_stride, void *stream);

/* Fused SwiGLU silu(gate) * up -> optional F32 out + Fq4Act. */
bool fq4_swiglu_quant(const float *gate, const float *up, uint32_t n, uint32_t cols, float *out, const Fq4Act *act,
                      void *stream);

/* W4A8 matrix multiply: y = W * act (0-ULP identical for n = 1 .. 2048). */
bool fq4_mat(const Fq4Mat *w, uint32_t rows, uint32_t cols, const Fq4Act *act, uint32_t n, float *y, uint32_t ys,
             void *stream);

/* Multi-output W4A8 sharing one act read (e.g. Q+K+V+Gate or Gate+Up). Exact bits of calling fq4_mat per slice;
   slices of both layouts run as a launch each. */
bool fq4_mat_multi(const Fq4Out *outs, uint32_t n_out, uint32_t cols, const Fq4Act *act, uint32_t n, void *stream);

/* Fused gate + up + SwiGLU directly into Fq4Act (zero intermediate F32 gate/up traffic; 0-ULP exact with
   fq4_mat(wg) + fq4_mat(wu) + fq4_swiglu_quant). wg and wu in one layout, else refused. */
bool fq4_gate_up_swiglu(const Fq4Mat *wg, const Fq4Mat *wu, uint32_t rows, uint32_t cols, const Fq4Act *in_act,
                        uint32_t n, const Fq4Act *out_act, void *stream);

/* Muse-Glimmer QK-RMSNorm + optional normal (adjacent-pair) RoPE + hybrid KV cache write (SWA F16 ring or Global
   paged Q4_1 / Q8_0 / F16). Separate runs per sequence for 0-ULP invariance. */
typedef struct MgKvRun
{
  float *q;               /* [n_tok][heads * head_dim] in-place Q-norm (+ RoPE if is_swa) */
  const float *k, *v;     /* [n_tok][kv_heads * head_dim] */
  void *k_cache, *v_cache;/* SWA ring or global paged pool */
  const int32_t *pages;   /* NULL for SWA ring; global physical page table for paged global KV */
  uint32_t n_tok;
  int32_t pos0;
} MgKvRun;

bool mg_qk_rope_kv_runs(const MgKvRun *runs, uint32_t n_runs, uint32_t heads, uint32_t kv_heads, uint32_t head_dim,
                        const float *wq, const float *wk, float eps, bool is_swa, float rope_base, uint32_t kv_fmt,
                        uint32_t ring_slots, uint32_t page_size, void *stream);

/* Device-control-table variant of mg_qk_rope_kv_runs for CUDA Graph capture/replay (0-ULP identical). */
typedef struct MgKvCtrl
{
  float *q;
  const float *k, *v;
  void *global_kc, *global_vc;
  const int32_t *pos0;
  const uint32_t *off, *len;
  const int32_t *const *pages;
  uint8_t *const *swa_k_slab;
  uint8_t *const *swa_v_slab;
  const uint64_t *swa_layer_bytes;
  uint32_t layer_idx;
  uint32_t n_runs, max_tok;
} MgKvCtrl;

bool mg_qk_rope_kv_ctrl(const MgKvCtrl *ctrl, uint32_t heads, uint32_t kv_heads, uint32_t head_dim, const float *wq,
                        const float *wk, float eps, bool is_swa, float rope_base, uint32_t kv_fmt, uint32_t ring_slots,
                        uint32_t page_size, void *stream);

/* Output scale + tanh softcap in one launch: x[i] = cap > 0 ? cap * tanhf((x[i] * scale) / cap) : x[i] * scale */
bool mg_scale_softcap(float *x, uint64_t n, float scale, float cap, void *stream);


#ifdef GLIMMER_HAVE_SM120A
typedef struct Fq4TmaMatArgs {
  const void *w[FQ4_JOINT_MAX];
  uint32_t rows[FQ4_JOINT_MAX];
  float *y[FQ4_JOINT_MAX];
  uint32_t ys[FQ4_JOINT_MAX];
  uint32_t n_out;
  uint32_t total_tiles;
} Fq4TmaMatArgs;
bool gl_fq4_tma_mat_sm120a(const Fq4TmaMatArgs *args, uint32_t nb, uint32_t n, const Fq4Act *act, void *stream);
bool gl_fq4_tma_gate_up_sm120a(const void *wg, const void *wu, uint32_t nb, uint32_t ob, uint32_t n,
                               const Fq4Act *in_act, const Fq4Act *out_act, void *stream);
void gl_fq4_tma_cleanup(void);
#endif

#ifdef __cplusplus
}
#endif

#endif
