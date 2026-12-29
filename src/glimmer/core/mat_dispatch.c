/* SPDX-License-Identifier: MIT */
/* glimmer/gpu/mat_dispatch.h: shared dense single and paired matrix projection dispatch */
#include <stddef.h>

#include "mat_dispatch.h"
#include "mm.h"
#include "mv.h"
#include "qtype.h"

bool gpu_mat_mm_ok(const GpuMatCtx *c, uint32_t type, uint32_t rows, uint32_t cols)
{
  return (mm_known(type) || (c->allow_bf16_mm && type == QTYPE_BF16)) && mm_fits(type, rows, cols);
}

static uint32_t mm_type(const GpuMatCtx *c, uint32_t type)
{
  return c->bf16_split && type == QTYPE_BF16 ? MM_BF16_SPLIT : type;
}

bool gpu_mat_one(const GpuMatCtx *c, uint32_t type, bool is_w4, const void *w, uint32_t rows, uint32_t cols,
                 const float *x, uint32_t xs, uint32_t n, float *y, uint32_t ys, bool read)
{
  if (is_w4)
  {
    W4a4Act act = c->w4_act;
    act.cols = cols;
    return w4a4_quant_x(x, xs, n, cols, &act, c->stream) && w4a4_mat(w, rows, cols, &act, n, y, ys, c->stream);
  }
  if (read && gpu_mat_mm_ok(c, type, rows, cols))
    return mm_tokens(mm_type(c, type), w, rows, y, ys, NULL, 0, NULL, 0, cols, x, xs, n, c->x16, c->overflow, false,
                     c->stream);
  return mv_strided(type, w, rows, cols, x, xs, n, y, ys, c->stream);
}

bool gpu_mat_on(const GpuMatCtx *c, uint32_t type, bool is_w4, const void *w, uint32_t rows, uint32_t cols,
                const float *x, uint32_t xs, uint32_t n, float *y, uint32_t ys, bool read, bool *ready)
{
  if (is_w4 || !read || !gpu_mat_mm_ok(c, type, rows, cols))
    return gpu_mat_one(c, type, is_w4, w, rows, cols, x, xs, n, y, ys, read);
  if (ready && *ready && (c->prefer_mm_tile || n <= c->x16_tokens))
  {
    const bool ok = mm_tokens_x16(mm_type(c, type), w, rows, y, ys, NULL, 0, NULL, 0, cols, c->x16, n, c->stream);
    if (!c->prefer_mm_tile)
      *ready = ok;
    return ok;
  }
  if ((!c->prefer_mm_tile && n <= c->x16_tokens) || (c->prefer_mm_tile && n > MM_MAX_TOKENS && n <= c->x16_tokens))
  {
    const bool ok = mm_x16_whole(x, xs, n, cols, c->x16, c->overflow, c->stream) &&
                    mm_tokens_x16(mm_type(c, type), w, rows, y, ys, NULL, 0, NULL, 0, cols, c->x16, n, c->stream);
    if (ready)
      *ready = ok;
    return ok;
  }
  const bool ok =
      mm_tokens(mm_type(c, type), w, rows, y, ys, NULL, 0, NULL, 0, cols, x, xs, n, c->x16, c->overflow, false,
                     c->stream);
  if (ready)
    *ready = c->prefer_mm_tile ? (ok && n <= MM_MAX_TOKENS) : false;
  return ok;
}

bool gpu_mat_pair(const GpuMatCtx *c, uint32_t ty0, bool w4_0, const void *w0, uint32_t r0, float *y0, uint32_t ys0,
                  uint32_t ty1, bool w4_1, const void *w1, uint32_t r1, float *y1, uint32_t ys1, uint32_t cols,
                  const float *x, uint32_t xs, uint32_t n, bool read, bool *ready)
{
  if (w4_0 && w1 && w4_1)
  {
    W4a4Act act = c->w4_act;
    act.cols = cols;
    const W4a4Out outs[2] = {{w0, r0, y0, ys0}, {w1, r1, y1, ys1}};
    return w4a4_quant_x(x, xs, n, cols, &act, c->stream) && w4a4_mat_multi(outs, 2, cols, &act, n, c->stream);
  }
  const bool both = w1 && read && !w4_0 && !w4_1 && ty1 == ty0 && gpu_mat_mm_ok(c, ty0, r0, cols) &&
                    gpu_mat_mm_ok(c, ty1, r1, cols);
  if (!both)
    return gpu_mat_on(c, ty0, w4_0, w0, r0, cols, x, xs, n, y0, ys0, read, ready) &&
           (!w1 || gpu_mat_on(c, ty1, w4_1, w1, r1, cols, x, xs, n, y1, ys1, read, ready));
  if (ready && *ready && (c->prefer_mm_tile || n <= c->x16_tokens))
  {
    const bool ok = mm_tokens_x16(mm_type(c, ty0), w0, r0, y0, ys0, w1, r1, y1, ys1, cols, c->x16, n, c->stream);
    if (!c->prefer_mm_tile)
      *ready = ok;
    return ok;
  }
  if ((!c->prefer_mm_tile && n <= c->x16_tokens) || (c->prefer_mm_tile && n > MM_MAX_TOKENS && n <= c->x16_tokens))
  {
    const bool ok = mm_x16_whole(x, xs, n, cols, c->x16, c->overflow, c->stream) &&
                    mm_tokens_x16(mm_type(c, ty0), w0, r0, y0, ys0, w1, r1, y1, ys1, cols, c->x16, n, c->stream);
    if (ready)
      *ready = ok;
    return ok;
  }
  const bool ok =
      mm_tokens(mm_type(c, ty0), w0, r0, y0, ys0, w1, r1, y1, ys1, cols, x, xs, n, c->x16, c->overflow, false,
                     c->stream);
  if (ready)
    *ready = c->prefer_mm_tile ? (ok && n <= MM_MAX_TOKENS) : false;
  return ok;
}
