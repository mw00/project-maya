/* SPDX-License-Identifier: MIT */
#include "kept.h"
#include "gl_rt_c.h"
#include "gpu_util.h"
#include "ops.h"

#include <float.h>
#include <math.h>
#include <string.h>

const float *kept_row(const KeptView *k, uint32_t row)
{
  return k && row < k->rows && k->slot[row] >= 0 ? k->logits + (uint64_t)k->slot[row] * k->V : NULL;
}

bool kept_need(const KeptView *k, uint32_t row0, uint32_t n, float margin)
{
  if (!k || !k->need)
    return k != NULL;
  if (!n || !k->slot || row0 >= k->rows || n > k->rows - row0 || k->slot[row0] < 0)
    return false;
  for (uint32_t r = 1; r < n; r++)
    if (k->slot[row0 + r] != k->slot[row0] + (int32_t)r)
      return false;
  return k->need(k->settle_ctx, (uint32_t)k->slot[row0], n, margin);
}

#define MARGIN_SLACK 1e-5

float kept_margin(float temperature, float min_p)
{
  if (!(min_p >= FLT_MIN && min_p <= 1.0f) || !(temperature >= FLT_MIN && isfinite(temperature)))
    return INFINITY;
  return (float)((double)temperature * (-log((double)min_p) * (1.0 + MARGIN_SLACK) + MARGIN_SLACK));
}

const char *kept_greedy(const KeptView *k, uint32_t row0, uint32_t n, int32_t *ids)
{
  if (!k || !ids || !n || row0 + n < row0 || row0 + n > k->rows)
    return "no forward or ids, or rows past the last step's";
  for (uint32_t r = 0; r < n; r++)
    if (k->slot[row0 + r] < 0 || k->slot[row0 + r] != k->slot[row0] + (int32_t)r)
      return "a row the last step kept no logits of";
  const GlStream st = (GlStream)k->stream;
  int32_t *out = k->host_ids ? k->host_ids : ids;
  if (!kept_need(k, row0, n, 0.0f) ||
      !ops_argmax(k->logits + (uint64_t)k->slot[row0] * k->V, k->V, n, k->V, k->dev_ids, k->argmax, k->stream) ||
      !gl_rt_memcpy_async(out, k->dev_ids, (size_t)n * 4u, GL_MEMCPY_D2H, st) ||
      !(k->settle ? k->settle(k->settle_ctx) : gpu_stream_drain(st)))
    return "a GPU call failed (the greedy pick)";
  if (out != ids)
    memcpy(ids, out, (size_t)n * 4u);
  for (uint32_t r = 0; r < n; r++)
    if (ids[r] < 0)
      return "a NaN in a row's logits";
  return NULL;
}

const float *kept_gather_device(const float *h, uint32_t dim, const int32_t *slot, uint32_t n, uint32_t kept,
                                float *scratch, void *stream)
{
  if (!h || !slot || !dim || !kept || kept > n)
    return NULL;
  if (kept == n)
    return h;
  uint32_t first = n, last = 0, cnt = 0;
  for (uint32_t r = 0; r < n; r++)
    if (slot[r] >= 0)
    {
      if (first == n)
        first = r;
      last = r, cnt++;
    }
  if (cnt != kept)
    return NULL;
  if (last - first + 1 == kept)
    return h + (uint64_t)first * dim;
  if (!scratch)
    return NULL;
  const GlStream st = (GlStream)stream;
  for (uint32_t r = 0; r < n;)
  {
    if (slot[r] < 0)
    {
      r++;
      continue;
    }
    const int32_t s0 = slot[r];
    uint32_t run = 1;
    while (r + run < n && slot[r + run] == s0 + (int32_t)run)
      run++;
    if (!gl_rt_memcpy_async(scratch + (uint64_t)s0 * dim, h + (uint64_t)r * dim,
                            (uint64_t)run * dim * sizeof(float), GL_MEMCPY_D2D, st))
      return NULL;
    r += run;
  }
  return scratch;
}
