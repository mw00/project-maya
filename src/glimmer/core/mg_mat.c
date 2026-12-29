/* SPDX-License-Identifier: MIT */
/* Muse-Glimmer-1.5 projection dispatch (FQ4 W4A8 + W4A16 fallback) and probe hook */
#include "mg_impl.h"
#include "mm.h"
#include "gpu_util.h"

bool mg_mm_takes(const MgForward *f, const GgufTensor *t, uint32_t rows, uint32_t cols)
{
  const uint32_t type = mg_type(f, t);
  return t && mm_known(type) && mm_fits(type, rows, cols);
}

bool mg_mat_fq4_or_fb(MgForward *f, const GgufTensor *t, uint32_t rows, uint32_t cols, const float *x,
                      const Fq4Act *act, const W4a4Act *w4, uint32_t n, float *y, bool *x16_ready)
{
  const void *mw = mg_w4a4(f, t);
  if (mw && w4 && w4->q)
    return w4a4_mat(mw, rows, cols, w4, n, y, rows, f->st);
  const Fq4Mat *fw = mg_fq4(f, t);
  if (fw && act && act->q)
    return fq4_mat(fw, rows, cols, act, n, y, rows, f->st);
  const GpuMatCtx c = {.stream = f->st,
                       .x16 = f->x16,
                       .overflow = f->overflow,
                       .x16_tokens = f->x16_rows,
                       .allow_bf16_mm = false,
                       .prefer_mm_tile = true};
  return gpu_mat_on(&c, mg_type(f, t), false, mg_dev(f, t), rows, cols, x, cols, n, y, rows, true, x16_ready);
}

bool mg_mat_pair_or_fb(MgForward *f, const GgufTensor *t0, uint32_t r0, float *y0, const GgufTensor *t1, uint32_t r1,
                       float *y1, uint32_t cols, const float *x, const Fq4Act *act, const W4a4Act *w4, uint32_t n,
                       bool *x16_ready)
{
  const bool p0 = (mg_w4a4(f, t0) && w4 && w4->q) || (mg_fq4(f, t0) && act && act->q);
  const bool p1 = (mg_w4a4(f, t1) && w4 && w4->q) || (mg_fq4(f, t1) && act && act->q);
  if (p0 || p1)
    return mg_mat_fq4_or_fb(f, t0, r0, cols, x, act, w4, n, y0, x16_ready) &&
           mg_mat_fq4_or_fb(f, t1, r1, cols, x, act, w4, n, y1, x16_ready);
  const GpuMatCtx c = {.stream = f->st,
                       .x16 = f->x16,
                       .overflow = f->overflow,
                       .x16_tokens = f->x16_rows,
                       .allow_bf16_mm = false,
                       .prefer_mm_tile = true};
  return gpu_mat_pair(&c, mg_type(f, t0), false, mg_dev(f, t0), r0, y0, r0, mg_type(f, t1), false, mg_dev(f, t1), r1,
                      y1, r1, cols, x, cols, n, true, x16_ready);
}

