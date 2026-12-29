/* SPDX-License-Identifier: MIT */
#ifndef GLIMMER_GPU_MAT_DISPATCH_H
#define GLIMMER_GPU_MAT_DISPATCH_H

/* Shared dense single and paired matrix projection dispatch (src/mem/hip_mat_dispatch.c):
   unifies W4A4 quant+mat/mat_multi, WMMA x16 whole-step reuse (mm_x16_whole + mm_tokens_x16 vs mm_tokens),
   and mv_strided fallback across engine families while preserving 0-ULP kernel launch equivalence */

#include <stdbool.h>
#include <stdint.h>

#include "w4a4.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct GpuMatCtx
{
  void *stream;
  void *x16;
  int32_t *overflow;
  uint32_t x16_tokens; /* max n for whole-step x16 reuse via mm_x16_whole */
  bool allow_bf16_mm;  /* true: also accept QTYPE_BF16 on mm_* */
  bool bf16_split;     /* true: that BF16 as MM_BF16_SPLIT (its bits) */
  bool prefer_mm_tile; /* true (MC5/MG): use mm_tokens directly when !*ready && n <= MM_MAX_TOKENS */
  W4a4Act w4_act;      /* q == NULL when W4A4 disabled */
} GpuMatCtx;

bool gpu_mat_mm_ok(const GpuMatCtx *c, uint32_t type, uint32_t rows, uint32_t cols);

/* Single matrix projection (no x16 reuse across calls; ready=false) */
bool gpu_mat_one(const GpuMatCtx *c, uint32_t type, bool is_w4, const void *w, uint32_t rows, uint32_t cols,
                 const float *x, uint32_t xs, uint32_t n, float *y, uint32_t ys, bool read);

/* Single matrix projection with optional whole-step x16 caching through *ready */
bool gpu_mat_on(const GpuMatCtx *c, uint32_t type, bool is_w4, const void *w, uint32_t rows, uint32_t cols,
                const float *x, uint32_t xs, uint32_t n, float *y, uint32_t ys, bool read, bool *ready);

/* Paired matrix projection sharing input x (2-output w4a4_mat_multi or paired mm_tokens[_x16] when matching,
   else sequential gpu_mat_on fallback) */
bool gpu_mat_pair(const GpuMatCtx *c, uint32_t ty0, bool w4_0, const void *w0, uint32_t r0, float *y0, uint32_t ys0,
                  uint32_t ty1, bool w4_1, const void *w1, uint32_t r1, float *y1, uint32_t ys1, uint32_t cols,
                  const float *x, uint32_t xs, uint32_t n, bool read, bool *ready);

#ifdef __cplusplus
}
#endif

#endif
